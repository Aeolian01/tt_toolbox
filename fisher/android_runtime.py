# SPDX-License-Identifier: GPL-3.0-only
"""Cancellable fishing loop; input stays bound to one emulator and the game."""
from collections import deque
from dataclasses import dataclass
import queue
import threading
import time

from toolbox.android import AdbUnavailable, PACKAGE
from toolbox.game import GameRecovery, WAIT_FOR_GAME
from toolbox.navigation import HomeNavigator
from toolbox.recognition import RecognitionWait, RecognitionWatch
from toolbox.video import VideoFrame, VideoStream
from .android import AndroidDetector
from .config import ROOT, DEFAULTS, validate_config
from .controller import Controller, Decision
from .vision import LABELS


def android_config(**overrides):
    cfg = dict(DEFAULTS, continuous_fishing=False, max_casts=20,
               input_latency_ms=60, adaptive_latency=False, max_session_minutes=60)
    cfg.update(overrides)
    return validate_config(cfg)


@dataclass
class FishingProgress:
    casts: int = 0
    results: int = 0
    rounds: int = 0
    elapsed: float = 0.0
    result_open: bool = False
    open_round: bool = False

    def clear(self):
        self.casts = self.results = self.rounds = 0
        self.elapsed = 0.0
        self.result_open = self.open_round = False


class AndroidRuntime:
    def __init__(self, device, cfg, video_delay_ms=60, progress=None):
        self.device, self.cfg = device, dict(cfg)
        if not 0 <= video_delay_ms <= 250:
            raise ValueError("画面延迟应为 0～250 毫秒。")
        self.video_delay = video_delay_ms/1000
        self.stop = threading.Event()
        self.cancel = threading.Event()
        self.cancel.set()
        self.commands = queue.Queue()
        self.messages = queue.Queue(maxsize=8)
        self.thread = threading.Thread(target=self.run, name="fishing-controller", daemon=True)
        self.active = False
        self.reason = "正在连接模拟器…"
        self.scene = None
        self.frame = None
        self.read_after = float("-inf")
        self.pending = None
        self.stream = None
        self.focus = (False, 0.0)
        self.game_focus = (None, False, 0.)
        self.game = GameRecovery(device)
        self.navigator = HomeNavigator(device, "fish")
        self.watch = RecognitionWatch()
        self.focus_thread = None
        self.actions = deque(maxlen=100)
        self.controller = Controller(self.cfg)
        self.size = None
        self.progress = progress if progress is not None else FishingProgress()
        self.active_since = None
        self.restore_counters()
        self.completed_rounds = self.progress.rounds
        self.open_round = False

    def restore_counters(self):
        self.controller.cast_count = self.progress.casts
        self.controller.result_count = self.progress.results

    def command(self, name, value=None):
        if name in ("pause", "disconnect"):
            self.cancel.set()  # Immediate: do not wait for the worker queue.
        if name == "disconnect":
            self.stop.set()
        self.commands.put((name, value))

    def emit(self, kind, value):
        if self.messages.full():
            try:
                self.messages.get_nowait()
            except queue.Empty:
                pass
        self.messages.put_nowait((kind, value))

    def pause(self, reason, *, reset_watch=True):
        if self.active_since is not None:
            if not self.cfg["dry_run"]:
                self.progress.casts = self.controller.cast_count
                self.progress.results = self.controller.result_count
                self.progress.rounds = self.completed_rounds
                self.progress.elapsed += time.perf_counter() - self.active_since
                self.progress.result_open = self.controller.state == "RESULT"
                self.progress.open_round = self.open_round
            self.active_since = None
        self.active = False
        self.cancel.set()
        self.pending = None
        self.game.reset()
        self.navigator.reset()
        if reset_watch:
            self.watch.reset()
        self.reason = reason
        self.emit("notice", reason)

    def focus_ok(self, now=None):
        now = time.perf_counter() if now is None else now
        good, checked = self.focus
        return good and 0 <= now-checked <= .4

    def _watch_focus(self):
        while not self.stop.is_set():
            disconnected = False
            try:
                package = self.device.focused_app()
            except OSError as exc:
                package = None
                disconnected = isinstance(exc, AdbUnavailable)
            now = time.perf_counter()
            self.focus = package == PACKAGE, now
            self.game_focus = package, disconnected, now
            self.stop.wait(.12)

    def recovery_allowed(self):
        return self.active and not (self.cfg["dry_run"] or self.cancel.is_set() or self.stop.is_set())

    def game_exited(self, now):
        casts, results = self.controller.cast_count, self.controller.result_count
        self.controller.reset(self.controller.started)
        self.controller.cast_count, self.controller.result_count = casts, results
        self.open_round = False
        self.pending = None
        self.read_after = now
        self.navigator.reset()

    def _commands(self, now):
        while not self.commands.empty():
            name, value = self.commands.get_nowait()
            if name == "pause":
                self.pause("已暂停")
            elif name == "new" and not self.active and not self.stop.is_set():
                self.progress.clear()
                self.restore_counters()
                self.completed_rounds = 0
                self.open_round = False
                self.reason = "已新建钓鱼轮次，按 F8 开始。"
            elif name == "start" and not self.stop.is_set():
                if not self.focus_ok(now):
                    self.pause("请在模拟器中打开塔塔冒险队，再点开始。")
                    continue
                if self.frame is None or now-self.frame.received_at > .35:
                    self.pause("画面尚未就绪，请稍后再试。")
                    continue
                navigation = None
                if self.scene is None or self.scene.observation.state == "UNKNOWN":
                    if self.frame.image is not None:
                        navigation = self.navigator.step(self.frame.image, self.size, now, lambda: False)
                    if navigation is None:
                        reason = "请打开游戏主页或钓鱼界面，再点开始。"
                        hint = self.watch.observe(reason, now, self.frame.image)
                        self.pause(hint or reason, reset_watch=False)
                        continue
                if not self.active:
                    self.navigator.reset()
                    issue = navigation if isinstance(navigation, RecognitionWait) else None
                    hint = self.watch.observe(issue, now, self.frame.image)
                    previous = self.controller
                    last_press, pending_ack = previous.last_press, previous.pending_ack
                    shot_target = previous.shot_target if previous.state == "TIMING" and previous.shot_locked else None
                    if value is not None:
                        self.cfg, delay_ms = value
                        self.video_delay = delay_ms / 1000
                        self.controller = Controller(self.cfg)
                    self.controller.reset(now - self.progress.elapsed)
                    self.controller.entered = now
                    self.controller.last_press = last_press
                    if pending_ack and now - pending_ack[1] <= self.cfg["action_ack_timeout_s"]:
                        self.controller.pending_ack = pending_ack
                    if self.progress.result_open:
                        self.controller.state = "RESULT"
                    if shot_target is not None:
                        self.controller.state = "TIMING"
                        self.controller.target = shot_target
                        self.controller.phase.target = shot_target
                        self.controller.contact.target = shot_target
                        self.controller.commit("HIT", last_press)
                    self.restore_counters()
                    self.completed_rounds = self.progress.rounds
                    self.active_since = now
                    self.open_round = self.progress.open_round
                    self.pending = None
                    self.scene = self.frame = None
                    self.read_after = now
                    self.cancel.clear()
                    self.active = True
                    self.reason = hint or ("仅观察，不点击" if self.cfg["dry_run"] else "自动钓鱼运行中")
                    self.emit("notice", self.reason)

    def guard(self):
        now = time.perf_counter()
        return (self.active and not self.cancel.is_set() and not self.stop.is_set()
                and self.focus_ok(now) and self.scene is not None
                and self.scene.observation.state != "UNKNOWN"
                and self.frame is not None and 0 <= now-self.frame.received_at < .35)

    def dispatch(self, decision):
        if self.cfg["dry_run"] or not self.guard():
            self.pending = None
            return False
        now = time.perf_counter()
        if decision.send_at is not None and now < decision.send_at:
            self.pending = decision
            return False
        if decision.valid_until is not None and now > decision.valid_until:
            self.pending = None  # A new frame must confirm the next opportunity.
            return False
        expected = {"CAST": "IDLE", "HOOK": "BITE", "HIT": "TIMING", "CLOSE": "RESULT"}
        if self.scene.observation.state != expected.get(decision.action):
            self.pending = None
            return False
        point = self.scene.tap_point(decision.action, self.size)
        checked = False

        def cancelled():
            return not self.guard() or (decision.valid_until is not None and time.perf_counter() > decision.valid_until)

        def guard():
            nonlocal checked
            checked = not cancelled()
            return checked

        try:
            sent = self.device.tap(point, cancelled, guard)
        except OSError:
            # The tap may have reached the game even if ADB timed out.
            self.pending = None
            if checked:
                self.controller.commit(decision.action, now)
                if decision.action == "CAST":
                    self.open_round = True
            self.reason = "模拟器操作超时，正在重新核对钓鱼画面"
            self.emit("notice", self.reason)
            return False
        self.pending = None
        if sent:
            # Commit from request time: the configured input latency covers ADB transport.
            self.controller.commit(decision.action, now)
            if decision.action == "CAST":
                self.open_round = True
            elapsed = (time.perf_counter()-now)*1000
            self.actions.append((decision.action, round(elapsed, 1)))
            self.emit("action", {"action": decision.action, "ms": elapsed,
                                 "casts": self.controller.cast_count, "results": self.controller.result_count})
        return sent

    def static_probe(self, detector, number):
        # Only a native static page can replace the stream. Timing decisions need video timestamps.
        if not self.device.foreground():
            return None, None
        started = time.perf_counter()
        image = self.device.screenshot(self.size)
        self.read_after = time.perf_counter()
        if not self.device.foreground():
            return None, None
        scene = detector.detect(image)
        frame = VideoFrame(image, started, number)
        if scene.observation.state in {"IDLE", "RESULT"} and time.perf_counter() - started < .35:
            return frame, scene
        return frame, None

    def run(self):
        last_number = -1
        last_detect = last_ui = 0.0
        last_focus_check = 0.
        focus_reason = WAIT_FOR_GAME
        samples = deque(maxlen=20)
        decision = Decision()
        try:
            self.size = self.device.dimensions()
            detector = AndroidDetector(ROOT/"assets/templates", self.cfg["template_threshold"])
            self.stream = VideoStream(self.device, self.size)
            self.stream.start()
            self.focus_thread = threading.Thread(target=self._watch_focus, name="game-focus", daemon=True)
            self.focus_thread.start()
            self.reason = "已连接 · 仅预览；点开始后才会操作"
            self.emit("notice", self.reason)
            connected_at = time.perf_counter()
            restarted = False
            while not self.stop.is_set():
                now = time.perf_counter()
                self._commands(now)
                package, disconnected, checked_at = self.game_focus
                if self.active and checked_at != last_focus_check:
                    last_focus_check = checked_at
                    if disconnected:
                        self.game.connection_lost()
                    previous_reason = focus_reason
                    try:
                        focus_reason = self.game.update(package, checked_at, self.recovery_allowed, self.game_exited)
                    except OSError:
                        focus_reason = "正在重新核对游戏和模拟器连接。"
                    if focus_reason and focus_reason != previous_reason:
                        self.emit("notice", focus_reason)
                if self.stream.error:
                    raise OSError(self.stream.error)
                latest = self.stream.latest
                if self.active and not self.focus_ok(now):
                    self.pending = None
                    self.watch.reset()
                last_frame_at = latest.received_at if latest is not None else connected_at
                if latest is None or now - last_frame_at > .35:
                    self.pending = None
                    if now - last_frame_at >= 10 and now >= self.stream.renewing_until:
                        if restarted:
                            raise OSError("重开视频后仍未收到新画面，请检查模拟器后重新连接。")
                        self.emit("notice", "已连续 10 秒没有新画面，正在重开视频连接。")
                        self.stream.close()
                        if self.stop.is_set():
                            break
                        self.stream = VideoStream(self.device, self.size)
                        self.stream.start()
                        self.frame = self.scene = None
                        self.controller.candidate_count = 0
                        self.controller.pending_timing = None
                        self.watch.reset()
                        last_number = -1
                        connected_at = self.read_after = time.perf_counter()
                        restarted = True
                    self.stop.wait(.01)
                    continue
                restarted = False
                if self.pending is not None and self.active:
                    self.dispatch(self.pending)
                if (latest.number != last_number and now-last_detect >= .075
                        and (not self.active or latest.received_at > self.read_after)):
                    self.frame = latest
                    self.scene = detector.detect(latest.image)
                    last_number, last_detect = latest.number, now
                    samples.append(now)
                    self.pending = None  # Unknown/changed states always invalidate an old plan.
                    frame_time = latest.received_at-self.video_delay
                    if self.active and not self.cancel.is_set() and self.focus_ok(now):
                        if self.scene.observation.state != "UNKNOWN":
                            self.navigator.reset()
                        navigation = (self.navigator.step(latest.image, self.size, now, self.recovery_allowed)
                                      if self.scene.observation.state == "UNKNOWN" else None)
                        unknown = self.scene.observation.state == "UNKNOWN" and not navigation
                        if unknown and self.watch.probe(now):
                            try:
                                native, static = self.static_probe(detector, latest.number)
                            except OSError:
                                native, static = None, None
                            if static is not None:
                                self.frame, self.scene = native, static
                                frame_time = native.received_at
                        decision = (Decision(reason=navigation) if navigation else
                                    self.controller.step(self.scene.observation, frame_time, time.perf_counter()))
                        issue = decision.reason if isinstance(decision.reason, RecognitionWait) else None
                        if unknown and self.scene.observation.state == "UNKNOWN":
                            ack = self.controller.pending_ack
                            if (now >= self.navigator.opening_until
                                    and (not ack or now - ack[1] >= self.cfg["action_ack_timeout_s"])):
                                issue = "钓鱼页面待识别"
                        hint = self.watch.observe(None if self.cancel.is_set() else issue, now, self.frame.image)
                        if hint and not decision.pause:
                            decision.reason = hint
                    else:
                        if not self.active and self.scene.observation.state != "UNKNOWN":
                            self.watch.reset()
                        decision = Decision(reason=(focus_reason or WAIT_FOR_GAME) if self.active else self.reason)
                    if decision.pause:
                        reason = decision.reason.replace("空格映射", "触摸位置和延迟设置").replace("按键", "点击")
                        self.pause(reason)
                    if (self.open_round and self.controller.state == "IDLE"
                            and self.scene.observation.state == "IDLE"
                            and self.controller.pending_ack is None):
                        self.completed_rounds += 1
                        self.open_round = False
                    if decision.action and self.active:
                        self.dispatch(decision)
                    if now-last_ui >= .2:
                        fps = (len(samples)-1)/(samples[-1]-samples[0]) if len(samples)>1 else 0
                        self.emit("frame", {"image": self.frame.image, "scene": self.scene,
                                  "state": LABELS[self.scene.observation.state], "active": self.active,
                                  "reason": decision.reason if self.active else self.reason,
                                  "fps": fps, "casts": self.controller.cast_count,
                                  "results": self.controller.result_count,
                                  "rounds": self.completed_rounds,
                                  "confidence": self.scene.observation.confidence})
                        last_ui = now
                self.stop.wait(.005)
        except Exception as exc:
            self.pause(str(exc))
            self.emit("error", str(exc))
        finally:
            self.pause(self.reason)
            self.stop.set()
            if self.stream:
                self.stream.close()
            if self.focus_thread:
                self.focus_thread.join(timeout=4)
            self.emit("finished", self.reason)
