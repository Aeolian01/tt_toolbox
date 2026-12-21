# SPDX-License-Identifier: GPL-3.0-only
"""Connect the expedition controller to the selected emulator."""
from copy import deepcopy
from dataclasses import dataclass
import queue
import threading
import time

import cv2
import numpy as np

from toolbox.android import AdbUnavailable, PACKAGE
from toolbox.game import GameRecovery
from toolbox.mumu_capture import MuMuCapture
from toolbox.navigation import HomeNavigator
from toolbox.video import VideoFrame, VideoStream
from toolbox.ocr import WindowsOcr
from toolbox.recognition import RecognitionWait, RecognitionWatch
from .ruins import ACTION_LABELS, ANYWHERE_REWARD_POINT, SCREEN_SIZE, RuinsDetector, Scene
from .ruins_bag import read_backpack

MAX_FRAME_AGE = .55
WAIT_FOR_GAME = "等待塔塔冒险队回到前台，画面确认后自动继续。"


@dataclass(frozen=True)
class Status:
    image: np.ndarray | None
    scene: Scene
    active: bool
    can_start: bool
    reason: str
    action: str
    budget: int | None
    spent: int
    rounds: int
    has_s_treasure: bool | None


class RuinsRuntime:
    def __init__(self, device, expedition, observe=False, *, mumu=None):
        self.device = device
        self.mumu = mumu
        self.renderer = None
        self.expedition = expedition
        self.observe = observe
        self.stop = threading.Event()
        self.cancel = threading.Event()
        self.cancel.set()
        self.commands = queue.SimpleQueue()
        self.thread = threading.Thread(target=self.run, name="ruins-runtime", daemon=True)
        self.stream = None
        self.game = GameRecovery(device)
        self.navigator = HomeNavigator(device, "ruins")
        self.watch = RecognitionWatch()
        self.size = None
        self.active = False
        self.reason = "正在连接模拟器…"
        self.last_action = ""
        self.status = self.snapshot(None, Scene("unknown"))

    def snapshot(self, image, scene, can_start=False):
        return Status(image, scene, self.active, can_start, self.reason, self.last_action,
                      self.expedition.budget, self.expedition.spent, self.expedition.rounds,
                      self.expedition.has_s_treasure)

    def command(self, name, value=None):
        if name in ("pause", "disconnect"):
            self.cancel.set()
        if name == "disconnect":
            self.stop.set()
        self.commands.put((name, value))

    def pause(self, reason):
        self.cancel.set()
        self.active = False
        self.game.reset()
        self.navigator.reset()
        self.reason = reason

    def _commands(self, stable):
        started = False
        while not self.commands.empty():
            name, value = self.commands.get_nowait()
            if name == "pause":
                self.pause("已暂停")
            elif name == "new" and not self.active:
                if self.expedition.pending and (not stable or stable.state != "entrance"):
                    self.reason = "上一操作仍待确认，请先在游戏里处理。"
                else:
                    self.expedition.reset(value)
                    self.last_action = ""
                    self.reason = "已新建运行，点开始后执行。"
            elif name == "start":
                if self.active or self.stop.is_set():
                    continue
                if isinstance(value, tuple):
                    budget, *thresholds = value
                    if budget is not None and budget < self.expedition.spent:
                        self.reason = "火把预算不能低于本轮已用数量。"
                        continue
                    self.expedition.set_retreat_threshold(*thresholds)
                    self.expedition.budget = budget
                elif value is not None:
                    self.expedition.set_retreat_threshold(value)
                self.expedition.reset_backpack_check()
                self.cancel.clear()
                self.active = True
                self.last_action = ""
                self.reason = "已收到开始请求，正在确认遗迹画面。"
                started = True
        return started

    @staticmethod
    def fresh(frame):
        return frame is not None and 0 <= time.perf_counter() - frame.received_at <= MAX_FRAME_AGE

    def _live(self):
        return self.active and not self.cancel.is_set() and not self.stop.is_set()

    def recovery_allowed(self):
        return self._live() and not self.observe

    def game_exited(self, now):
        # An interrupted paid click remains counted. Reopening does not confirm an old settlement.
        self.expedition.pending = None
        self.expedition.entered_multiplier = None
        self.expedition.expect_arrival = False
        self.expedition.reset_backpack_check()
        self.expedition.ready_at = now
        self.navigator.reset()

    def _capture(self, number):
        # A lossless capture preserves the small floor, balance and bonus glyphs.
        pending = self.expedition.pending
        # Always use an independent ADB reading to confirm an unchanged paid click.
        retry = number == -1 and pending is not None and pending.move.action == "advance"
        if self.renderer is not None and not retry:
            self.device.verify_instance()
            started = time.perf_counter()
            image = self.renderer.capture()
            if image is None:
                self.renderer.close()
                self.renderer = None
            elif (time.perf_counter() - started <= MAX_FRAME_AGE and image[::16, ::16].any()
                  and (number != -1 or self._matches_preview(image))):
                return VideoFrame(image, started, number)
        image = self.device.screenshot(self.size, fast=True)
        return VideoFrame(image, time.perf_counter(), number)

    def _matches_preview(self, image):
        # If the renderer is frozen or showing a different screen, get the
        # pre-click frame from ADB. The detailed button/odds checks still follow.
        latest = self.stream.latest
        if not self.fresh(latest):
            return False
        a, b = (cv2.resize(frame, (36, 80), interpolation=cv2.INTER_AREA)
                for frame in (image, latest.image))
        return cv2.absdiff(a, b).mean() < 18

    def _sample(self, previous, detector):
        # Large reward and settlement controls survive video compression. Never count
        # one frame twice or use a frame that predates the last click.
        latest = self.stream.latest
        pending = self.expedition.pending
        if (self.renderer is None and self._live() and previous is not None and self.fresh(latest)
                and latest.received_at > previous.received_at
                and (pending is None or latest.received_at > pending.sent_at)
                and detector.identify(detector.canvas(latest.image)) in ("reward", "reward_accept", "settlement")):
            return latest
        return self._capture(0 if previous is None else previous.number + 1)

    def _read_scene(self, frame, detector, *, check_payment=False, before_advance=False):
        canvas = detector.canvas(frame.image)
        state = detector.identify(canvas)
        pending = self.expedition.pending
        # Read the warning before each paid input and while its outcome is unresolved.
        checking_payment = check_payment or (
            pending is not None and pending.move.action in ("enter", "advance")
            and state not in ("reward", "reward_accept", "encounter", "settlement"))
        if self._live() and checking_payment and detector.torch_shortage(canvas):
            return Scene("torch_empty")
        # Compare counters only when an advance still lacks a screen transition, or before recording a press.
        read_counters = state == "advance" and (before_advance or (
            pending is not None and pending.move.action == "advance" and not pending.saw_wait))
        return detector.read(canvas, state, raw=frame.image, read_counters=read_counters)

    def _send(self, move, scene, detector):
        if self.observe or not self._live():
            return
        if self.device.dimensions() != self.size:
            raise OSError("模拟器分辨率已变更。")
        if not self.device.foreground():
            self.reason = WAIT_FOR_GAME
            return
        frame = self._capture(-1)
        current = self._read_scene(frame, detector, check_payment=move.action in ("enter", "advance"),
                                   before_advance=move.action == "advance")
        if current.state == "torch_empty":
            self._progress(current, time.perf_counter(), detector)
            return
        pending = self.expedition.pending
        retrying_advance = move.action == "advance" and pending is not None
        scene_matches = scene.rechecks(current) if retrying_advance else scene.same_action(current)
        if not scene_matches:
            if move.action == "close_bag" and current.inventory_s is True:
                self.expedition.track_treasure(current, frame.received_at)
            self.reason = RecognitionWait("点击前画面或读数变化，正在重新识别。", frame=frame.image)
            return
        if retrying_advance and not pending.same_advance(current):
            updated, reason = self.expedition.step(current, time.perf_counter())
            if updated != move:
                if reason and not self.expedition.pending:
                    self.pause(reason)
                else:
                    self.reason = reason or "点击前画面变化，正在重新识别。"
                return
        if move.action in ("dismiss", "open_all", "open_group", "collect"):
            target = current.reward_button
            if target is None and move.action == "dismiss" and current.state in ("reward", "reward_popup", "reward_lobby"):
                target = ANYWHERE_REWARD_POINT
        else:
            target = dict(current.action_points).get(move.action)
        if target is None:
            message = ("胜率决策需要核对品级，正在查找探险背包入口。" if move.action == "open_bag"
                       else "未确认按钮位置，正在重新识别。")
            self.reason = RecognitionWait(message, frame=frame.image)
            return
        x, y = target
        width, height = self.size
        point = (round(x * width / SCREEN_SIZE[0]), round(y * height / SCREEN_SIZE[1]))
        checked = False
        guard_frame = frame.image
        guard_reason = "点击条件暂未满足，正在重新核对画面。"

        def guard():
            nonlocal checked, guard_frame, guard_reason, now
            newest = self.stream.latest
            if not self.fresh(frame):
                guard_reason = "点击前截图已过期，正在重新截图。"
                return False
            if self.fresh(newest) and newest.received_at >= frame.received_at:
                guard_frame = newest.image
                canvas = detector.canvas(newest.image)
                if current.state == "reward_group":
                    # Consecutive groups have the same button. Verify the count at dispatch.
                    latest_group = detector.read_reward_buttons(canvas)
                    if latest_group is None or not current.same_action(latest_group):
                        return False
                elif current.reward_button is not None:
                    if current.state == "reward_confirm" and not detector.has_gacha_results(canvas):
                        return False
                    if not detector.reward_button_unchanged(detector.canvas(frame.image), canvas,
                                                           current.reward_button):
                        return False
                elif current.action_points:
                    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
                    latest_points = detector.action_points(gray, current.state)
                    if not current.controls_match(latest_points, tolerance=5):
                        guard_reason = "点击前按钮位置或可见状态变化，正在重新核对。"
                        return False
                    buttons = dict(latest_points)
                    bag = buttons.get("open_bag")
                    if bag and detector.backpack_open(gray, bag):
                        guard_reason = "点击前探险背包已展开，正在重新核对。"
                        return False
                    if move.action == "close_bag":
                        holding = read_backpack(canvas, buttons["close_bag"])
                        if holding is True:
                            self.expedition.has_s_treasure = True
                        if holding != current.inventory_s:
                            return False
                    if (current.state == "encounter" and move.action in ("battle", "retreat")
                            and not detector.encounter_odds_unchanged(detector.canvas(frame.image), canvas,
                                                                     current.action_points)):
                        # Moving cards and video compression can change pixels around identical digits.
                        odds = detector.read_encounter(canvas, newest.image, None, latest_points)
                        if (not odds.ready or odds.base_chance != current.base_chance
                                or odds.bonus != current.bonus):
                            guard_reason = "点击前胜率或加成变化，或未能读全，正在重新核对。"
                            return False
                        # OCR can span several video frames. Check the screen that arrived during the read.
                        final = self.stream.latest
                        if self.fresh(final) and final.received_at > newest.received_at:
                            guard_frame = final.image
                            final_canvas = detector.canvas(final.image)
                            gray = cv2.cvtColor(final_canvas, cv2.COLOR_BGR2GRAY)
                            points = detector.action_points(gray, "encounter")
                            if (not current.controls_match(points, tolerance=5)
                                    or detector.backpack_open(gray, dict(points).get("open_bag"))
                                    or not detector.encounter_odds_unchanged(canvas, final_canvas, latest_points)):
                                guard_reason = "胜率复读期间遇敌画面变化，正在重新核对。"
                                return False
                elif detector.identify(canvas) not in (scene.state, "unknown", "wait"):
                    return False
            if not self._live() or not self.device.foreground():
                guard_reason = "点击前运行状态或游戏前台变化，正在重新核对。"
                return False
            if not self.fresh(frame):
                guard_reason = "点击前截图已过期，正在重新截图。"
                return False
            checked = True
            now = time.perf_counter()
            return True

        now = time.perf_counter()
        try:
            sent = self.device.tap(point, lambda: not self._live(), guard)
        except OSError:
            # A timed-out ADB command may already have reached Android.
            if checked:
                self.expedition.record(move, current, now)
            raise
        if sent:
            self.expedition.record(move, current, now)
            label = ACTION_LABELS[move.action]
            if move.action == "close_bag" and current.inventory_s is None and not self.expedition.has_s_treasure:
                label = f"背包核对超时，已收起 · 本次采用无 S 阈值 {self.expedition.retreat_below}%"
            self.last_action = f"{label} · 我方胜率 {scene.chance}%" if scene.chance is not None else label
            self.reason = "等待画面确认上次点击。"
        elif self._live():
            self.reason = RecognitionWait(guard_reason, frame=guard_frame)

    def _progress(self, stable, now, detector, image=None):
        scene = stable or Scene("unknown")
        expedition = deepcopy(self.expedition) if self.observe else self.expedition
        move, reason = expedition.step(scene, now)
        if reason:
            if scene.state == "torch_empty":
                self.pause(reason)
            elif self.expedition.pending or not scene.ready:
                self.reason = reason
            else:
                if isinstance(reason, RecognitionWait):
                    reason = self.watch.observe(reason, now, image) or reason
                self.pause(reason)
        elif move and self.observe:
            self.reason = f"仅观察 · 建议{ACTION_LABELS[move.action]}"
        elif move:
            self._send(move, scene, detector)
        elif self.expedition.pending:
            self.reason = "等待画面确认上次点击。"
        elif not scene.ready:
            self.reason = "正在重新确认遗迹画面。"
        else:
            self.reason = "仅观察" if self.observe else "自动探险运行中"

    def _monitor(self, detector):
        self.watch.reset()
        frame = None
        scene = Scene("unknown")
        stable = previous = None
        next_sample = 0.
        self.reason = "正在恢复画面…" if self._live() else "已连接 · 点击开始后执行"
        while not self.stop.is_set():
            if self._commands(stable):
                self.watch.reset()
                frame = None
                stable = previous = None
                next_sample = 0.
            if self.stream.error:
                raise OSError("视频预览中断。")
            now = time.perf_counter()
            if now >= next_sample:
                # Count capture and recognition time toward the interval while running.
                next_sample = now + .15
                frame = self._sample(frame, detector)
                foreground = not self._live() or self.device.foreground()
                focus = PACKAGE if foreground else self.device.focused_app()
                recovery = self.game.update(focus, frame.received_at, self.recovery_allowed, self.game_exited)
                scene = self._read_scene(frame, detector) if foreground else Scene("unknown")
                if scene.s_treasure or scene.inventory_s is True:
                    # A verified S can be visible for just one frame before the panel disappears.
                    self.expedition.track_treasure(scene, frame.received_at)
                in_activity = scene.state != "unknown"
                navigation = None
                if foreground and self._live():
                    pending = self.expedition.pending
                    # Let ruins account for a confirmed reward. An unrelated pending action
                    # must not prevent the shared popup handler from dismissing an overlay.
                    reward_ready = scene.state == "reward_ok" and (
                        pending is None or pending.accepted_by(scene, frame.received_at))
                    navigation = self.game.startup_popup(frame.image, self.size, frame.received_at,
                                                         self.recovery_allowed, in_activity=in_activity,
                                                         handled_by_activity=reward_ready or scene.state == "torch_empty")
                if in_activity or navigation:
                    self.navigator.reset()
                elif foreground and self._live() and frame.image is not None:
                    navigation = self.navigator.step(frame.image, self.size, frame.received_at, self.recovery_allowed)
                last_sample = time.perf_counter()
                if not self._live():
                    next_sample = last_sample + .25
                if not foreground or navigation:
                    self.expedition.bag_unread_since = None
                    stable = previous = None
                    self.reason = navigation or recovery or WAIT_FOR_GAME
                else:
                    stable = scene if scene.state == "torch_empty" else scene.stable_with(previous)
                    previous = scene
                    if self.observe and stable:
                        self.expedition.track_treasure(stable, last_sample)
                    if self._live():
                        self._progress(stable, last_sample, detector, frame.image)
                    elif stable and not self.observe:
                        self.expedition.acknowledge(stable, last_sample)
                issue = navigation if self._live() and isinstance(navigation, RecognitionWait) else None
                confirming = False
                if foreground and self._live() and not navigation:
                    pending = self.expedition.pending
                    if isinstance(self.reason, RecognitionWait):
                        issue = self.reason
                    elif pending:
                        if last_sample - pending.sent_at >= pending.timeout:
                            issue = f"上次「{ACTION_LABELS[pending.move.action]}」的结果待确认"
                    elif scene.state == "unknown":
                        if last_sample >= max(self.navigator.opening_until, self.expedition.ready_at):
                            issue = "遗迹页面待识别"
                    elif scene.state not in {"wait", "arrival", "torch_empty"} and not scene.ready:
                        missing = {"encounter": "胜率", "entrance": "倍率", "advance": "倍率",
                                   "reward_gacha": "奖励按钮", "backpack": "背包品级"}
                        issue = self.reason if stable else f"遗迹{missing.get(scene.state, '关键读数')}待识别"
                    elif scene.ready and stable is None:
                        issue, confirming = "遗迹页面或关键读数不稳定", True
                hint = self.watch.observe(issue, last_sample, frame.image, confirming=confirming)
                if hint:
                    self.reason = hint
            latest = self.stream.latest
            can_start = stable is not None and stable.ready and self.fresh(frame)
            preview = latest.image if self.fresh(latest) else (frame.image if frame else None)
            self.status = self.snapshot(preview, scene, can_start)
            self.stop.wait(.035)

    def _connect(self, detector):
        self.expedition.reset_backpack_check()
        self.size = self.device.dimensions()
        if abs(self.size[0] / self.size[1] - SCREEN_SIZE[0] / SCREEN_SIZE[1]) > .008:
            raise ValueError("请使用 9:20 竖屏分辨率，例如 1080×2400 或 720×1600。")
        ocr = WindowsOcr(retry_empty=self.watch.probe)
        try:
            detector.ocr = ocr
            self.stream = VideoStream(self.device, self.size)
            self.stream.start()
            self.renderer = MuMuCapture.open(self.device, self.mumu, self.size)
            self._monitor(detector)
        finally:
            try:
                if self.renderer is not None:
                    self.renderer.close()
                    self.renderer = None
                if self.stream is not None:
                    self.stream.close()
            finally:
                self.stream = None
                ocr.close()

    def run(self):
        unknown = Scene("unknown")
        try:
            detector = RuinsDetector(None)
            delay = .5
            while not self.stop.is_set():
                started = time.perf_counter()
                try:
                    self._connect(detector)
                except (OSError, ValueError, cv2.error) as exc:
                    if isinstance(exc, AdbUnavailable) and self.recovery_allowed():
                        self.game.connection_lost()
                    if time.perf_counter() - started >= 10:
                        delay = .5
                    detail = str(exc).removesuffix("，请重新连接。").removesuffix("，已停止操作。")
                    self.reason = f"正在自动重连 · {detail}"
                    deadline = time.perf_counter() + delay
                    while not self.stop.is_set() and time.perf_counter() < deadline:
                        self._commands(None)
                        self.status = self.snapshot(self.status.image, unknown)
                        self.stop.wait(min(.05, delay))
                    delay = min(2 * delay, 5)
        except (OSError, ValueError, cv2.error) as exc:
            self.pause(str(exc))
        finally:
            self.stop.set()
            self.cancel.set()
            self.active = False
            self.status = self.snapshot(self.status.image, self.status.scene)
