# SPDX-License-Identifier: GPL-3.0-only
"""Read-only preview, reconnects, and opt-in control of one emulator."""
from dataclasses import dataclass, replace
from math import dist
from pathlib import Path
import queue
import subprocess
import threading
from time import perf_counter

import cv2

from toolbox.android import AdbUnavailable, PACKAGE
from toolbox.game import GameRecovery
from toolbox.local import DEFAULT_HUNT_EXIT_SECONDS
from toolbox.navigation import HomeNavigator
from toolbox.ocr import WindowsOcr
from toolbox.recognition import RecognitionWait, RecognitionWatch
from toolbox.video import VideoStream
from .density import SweepTrack
from .diagnostics import HuntLog
from .runtime import Controller
from .session import CAROUSEL_ACTIONS, Ledger, TOTAL_BUDGET_BLOCK, Scene, Session
from .sweep import NATIVE_CHECK_AGE, SweepMonitor
from .touch import HeldTouch
from .vision import Profile, Reading, SHAMAN_EDGES, login_interrupted


FARM_BALANCE_INTERVAL = 3


@dataclass(frozen=True)
class Status:
    reason: str
    scene: Scene = Scene()
    image: object = None
    running: bool = False
    resumable: bool = False
    spent: int = 0
    spend_incomplete: bool = False
    reserved: int = 0
    budget: int | None = None
    exit_seconds: float = DEFAULT_HUNT_EXIT_SECONDS


class ScoreMonitor:
    """Keep a short-lived kill confirmation from the room's video stream."""
    def __init__(self, device, size, badges, gray_edge):
        self.video = VideoStream(device, size)
        self.badges = badges
        self.gray_edge = gray_edge
        self.stop = threading.Event()
        self.event = None
        self.consumed = 0
        self.thread = threading.Thread(target=self.run, name="hunt-scores", daemon=True)
        self.video.start()
        self.thread.start()

    def run(self):
        last_frame = 0
        while not self.stop.is_set() and not self.video.error:
            frame = self.video.latest
            if frame and frame.number != last_frame:
                last_frame = frame.number
                for actor, badge in self.badges.items():
                    if badge.visible(frame.image):
                        self.event = frame.received_at, frame.number, actor
                        break
                else:
                    if self.gray_edge and self.gray_edge.observe(frame.image, frame.received_at):
                        self.event = frame.received_at, frame.number, "other"
            self.stop.wait(.05)

    def consume(self):
        event = self.event
        if event:
            received, frame, actor = event
            if frame > self.consumed and perf_counter() - received < 2.5:
                self.consumed = frame
                return actor
        return None

    def close(self):
        self.stop.set()
        self.video.close()
        self.thread.join(1)


class PortraitWatch:
    """Prepare the lock while waiting, then verify the portrait and HUD in the video."""
    def __init__(self, device, profile, screen, templates):
        self.device = device
        self.profile = profile
        self.screen = screen
        self.video = VideoStream(device, profile.size)
        self.size = profile.size
        self.searches = [(template, template.edge_regions(self.size[0])) for template in templates]
        spec = profile.screens[screen]
        balance_anchor = spec["fields"]["coins"]["anchor"]
        self.hud_regions = [(profile.templates[name].region, .84) for name in spec["anchors"]
                            if name != balance_anchor]
        self.exit_regions = tuple(self.hud_regions)
        self.hud_regions.append((profile.templates[spec["controls"]["lock"]].region, .87))
        self.blockers = [profile.templates[name] for name in spec.get("blocked_by", ())]
        self.active = True
        self.firing = False
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.latest = None
        self.prepared = None
        self.exit_prepared = None
        self.sighting = None
        self.exit_sighting = None
        self.absent_at = None
        self.opening_portrait = None
        self.only_opening_at = None
        self.opening_reticle = None
        self.error = None
        self.used_frame = 0
        self.used_exit_frame = 0
        self.thread = threading.Thread(target=self.run, name="hunt-portraits", daemon=True)
        self.preparer = threading.Thread(target=self.prepare, name="hunt-lock-preparation", daemon=True)
        self.video.start()
        self.thread.start()
        self.preparer.start()

    def prepare(self):
        ocr = None
        previous = None
        try:
            ocr = WindowsOcr()
            while not self.stop.is_set():
                if not self.active:
                    previous = None
                    self.prepared = None
                    self.exit_prepared = None
                    self.stop.wait(.1)
                    continue
                foreground = self.device.foreground()
                image = self.device.screenshot(fast=True) if foreground else None
                captured_at = perf_counter()
                firing = self.firing
                reading = (self.profile.read(image, ocr, exit_only=firing, seek_portrait=not firing,
                                             prepare_lock=not firing, prepare_exit=firing,
                                             read_lobby_coins=firing)
                           if foreground else Reading(Scene(), {}))
                reading = replace(reading, balance_captured_at=captured_at, image=image)
                stable = reading.stable_with(previous)
                previous = reading
                self.prepared = None
                scene = stable.scene
                if not foreground or reading.scene.screen in {"lobby", "reward"} or image.shape[1::-1] != self.size:
                    self.exit_prepared = None
                elif self.active and stable.screen_name == self.screen and "exit" in stable.controls:
                    exit_reading = replace(stable, controls={"exit": stable.controls["exit"]})
                    self.exit_prepared = captured_at, exit_reading, self.hud_patches(image, self.exit_regions)
                if (not firing and self.active and stable.screen_name == self.screen and scene.lock_active is False
                        and scene.locks and "lock" in stable.controls):
                    self.prepared = captured_at, stable, self.hud_patches(image)
                self.latest = reading, foreground, image
                self.ready.set()
        except (OSError, ValueError, subprocess.SubprocessError, cv2.error) as exc:
            self.error = str(exc)
            self.prepared = None
            self.ready.set()
        finally:
            if ocr:
                ocr.close()

    def hud_patches(self, image, regions=None):
        patches = []
        scale = 432 / self.size[0]
        canvas = cv2.resize(image, (432, round(self.size[1] * scale / 2) * 2), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        for (x, y, w, h), threshold in self.hud_regions if regions is None else regions:
            rows = slice(round(y * scale), round((y + h) * scale))
            cols = slice(round(x * scale), round((x + w) * scale))
            if rows.start == rows.stop or cols.start == cols.stop:
                return ()
            patches.append((rows, cols, gray[rows, cols].copy(), threshold))
        return tuple(patches)

    @staticmethod
    def hud_matches(image, patches):
        if not patches:
            return False
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        for rows, cols, reference, threshold in patches:
            # MuMu's video encoder can shift the rendered HUD by a few preview pixels.
            nearby = gray[max(0, rows.start - 3):rows.stop + 3, max(0, cols.start - 3):cols.stop + 3]
            h, w = reference.shape
            if nearby.shape[0] < h or nearby.shape[1] < w:
                return False
            _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(nearby, reference, cv2.TM_CCOEFF_NORMED))
            if score < threshold or cv2.mean(cv2.absdiff(nearby[y:y+h, x:x+w], reference))[0] > 24:
                return False
        return True

    def run(self):
        last_frame = 0
        while not self.stop.is_set() and not self.video.error and not self.error:
            frame = self.video.latest
            if self.active and frame and frame.number != last_frame:
                last_frame = frame.number
                if self.firing:
                    self.observe_exit(frame)
                    continue
                self.absent_at = self.exit_sighting = None
                prepared = self.prepared
                self.sighting = None
                if prepared and 0 <= perf_counter() - frame.received_at < .25:
                    captured_at, reading, patches = prepared
                    if not 0 <= frame.received_at - captured_at < 1.5 or not self.hud_matches(frame.image, patches):
                        continue
                    image = cv2.resize(frame.image, self.size, interpolation=cv2.INTER_LINEAR)
                    point = next((p for template, regions in self.searches for region in regions
                                  if (p := template.position(image, region=region)) is not None), None)
                    if point is not None and not any(template.match(image) for template in self.blockers):
                        self.sighting = frame.received_at, frame.number, replace(reading, image=frame.image), point
                        self.ready.set()
            self.stop.wait(.025)

    def observe_exit(self, frame):
        prepared = self.exit_prepared
        if not prepared or not 0 <= perf_counter() - frame.received_at < .25:
            return
        captured_at, reading, patches = prepared
        if perf_counter() - captured_at >= 1.8 or not self.hud_matches(frame.image, patches):
            return
        image = cv2.resize(frame.image, self.size, interpolation=cv2.INTER_LINEAR)
        if any(template.match(image) for template in self.blockers):
            return
        present, locked, point, portrait = self.profile.video_shaman(image, self.screen)
        scene = reading.scene
        other = None
        observed_at = frame.received_at
        if locked:
            related = point
            self.opening_reticle = observed_at, point
        else:
            related = self.follow_opening_reticle(image, point, observed_at, portrait=portrait)
        if related is not None:
            present = locked = True
            point = related
        if present:
            shaman = True
            self.absent_at = None
            if self.opening_portrait is not None:
                started, last_seen, opening = self.opening_portrait
                if related is not None or 0 <= observed_at - last_seen < 1.35:
                    current = opening if related is None else tuple(round(coord * self.size[0] / 432) for coord in related)
                    original, other = self.profile.video_other_shaman(image, self.screen, current,
                                                                    tracked=related is not None)
                    if original:
                        self.opening_portrait = started, observed_at, opening
                    if other is False:
                        confirmed = (self.only_opening_at is not None
                                     and 0 < observed_at - self.only_opening_at < .85)
                        self.only_opening_at = observed_at
                        if not confirmed:
                            other = None
                    else:
                        self.only_opening_at = None
                else:
                    self.opening_portrait = self.only_opening_at = None
        else:
            clear = self.absent_at is not None and 0 < observed_at - self.absent_at < .85
            shaman = False if clear else None
            self.absent_at = observed_at
            if (clear and self.opening_portrait is not None and observed_at - self.opening_portrait[1] >= 1.1
                    and (self.opening_reticle is None or observed_at - self.opening_reticle[0] >= 1.1)):
                self.opening_portrait = self.only_opening_at = None
        prior = self.exit_sighting
        prior_point = prior[2].scene.reticle_point if prior else None
        reticle_stable = (point is not None and prior_point is not None
                          and 0 < observed_at - prior[0] < .85 and dist(point, prior_point) <= 50)
        scene = replace(scene, shaman=shaman, lock_on_shaman=locked, reticle_point=point,
                        reticle_stable=reticle_stable,
                        lock_active=True if locked or scene.lock_active is True else None, other_shaman=other)
        self.exit_sighting = (frame.received_at, frame.number,
                              replace(reading, scene=scene, exit_from_video=True, exit_image=frame.image,
                                      image=frame.image))
        self.ready.set()

    def follow_opening_reticle(self, image, point, observed_at, *, portrait=None):
        previous = self.opening_reticle
        recent = previous is not None and 0 < observed_at - previous[0] < 1.1
        opening = self.opening_portrait
        if recent:
            expected = previous[1]
        else:
            if previous is not None or opening is None:
                return None
            started, last_seen, position = opening
            if observed_at - started > 2.6 and observed_at - last_seen >= 1.1:
                return None
            expected = tuple(round(coord * 432 / self.size[0]) for coord in position)
        if point is None or dist(point, expected) > 67:
            detector = self.profile.reticles[self.screen]
            point = detector.near_position(image, expected)
            if point is None and opening is not None:
                last_seen, position = opening[1:]
                same_portrait = portrait is not None and dist(position, portrait) <= self.size[0] * .09
                just_hidden = portrait is None and (recent or observed_at - last_seen < 1.1)
                if same_portrait or just_hidden:
                    nearby = tuple(round(coord * detector.scale) for coord in (portrait if same_portrait else position))
                    point = detector.covered_position(image, nearby, after_portrait=just_hidden)
                    if point is not None and recent and dist(point, expected) > 50:
                        point = None
        if point is None:
            return None
        confirmed = recent and dist(point, expected) <= 50
        self.opening_reticle = observed_at, point
        return point if confirmed else None

    def consume_exit(self, now):
        sighting = self.exit_sighting
        if self.active and self.firing and self.exit_prepared and sighting:
            received, number, reading = sighting
            captured_at, current, _ = self.exit_prepared
            if (number > self.used_exit_frame and 0 <= now - received < .48
                    and 0 <= now - captured_at < 1.8 and reading.controls == current.controls):
                self.used_exit_frame = number
                return sighting
        return None

    def consume(self, now):
        sighting = self.sighting
        if self.active and self.prepared and sighting:
            seen_at, number, reading, opening = sighting
            captured_at, current, _ = self.prepared
            if (number > self.used_frame and 0 <= now - seen_at < .22
                    and 0 <= now - captured_at < 1.5 and current == reading):
                self.used_frame = number
                self.opening_portrait = seen_at, seen_at, opening
                self.only_opening_at = None
                self.opening_reticle = None
                return seen_at, number, reading
        return None

    def close(self):
        self.stop.set()
        self.video.close()
        self.thread.join(1)
        self.preparer.join(4)


class Worker:
    def __init__(self, device, data, *, log_path=None):
        self.device = device
        self.touch = HeldTouch(device)
        self.game = GameRecovery(device)
        self.navigator = HomeNavigator(device, "hunt")
        self.watch = RecognitionWatch()
        self.data = Path(data)
        self.stop = threading.Event()
        self.command = queue.SimpleQueue()
        self.diagnostics = HuntLog(log_path) if log_path is not None else None
        self.request = None
        self.active = None
        self.resetting = False
        self.profile = None
        self.ocr = None
        self.score_monitor = None
        self.portrait_watch = None
        self.sweep_monitor = None
        self.sweep_track = SweepTrack()
        self.sweep_stock_check = None
        self.sweep_retry_at = 0.
        self.farm_balance = None
        self.portrait_preview = None
        self.portrait_fallback_until = 0
        self.video_tracking_since = None
        self.portrait_prechecked = False
        self.controller = None
        self.image = None
        self.size_mismatch = False
        self.status = Status("正在连接模拟器")
        self.thread = threading.Thread(target=self.run, name="hunt-worker", daemon=True)

    def begin(self, budget, stock, new, exit_seconds=DEFAULT_HUNT_EXIT_SECONDS):
        if not self.resetting:
            self.request_run(budget, stock, new, exit_seconds, activate=True)

    def reset_round(self, budget, stock, exit_seconds=DEFAULT_HUNT_EXIT_SECONDS):
        if not self.resetting:
            self.resetting = True
            self.request_run(budget, stock, True, exit_seconds, activate=False)

    def request_run(self, budget, stock, new, exit_seconds, *, activate):
        token = object()
        self.request = token
        self.touch.release()
        self.command.put((token, budget, stock, new, exit_seconds, activate))

    def pause(self):
        self.request = None
        self.resetting = False
        self.touch.release()

    def game_exited(self, _now):
        self.touch.release()
        self.navigator.reset()
        self.controller.disconnected()
        session = self.controller.session
        if session is None:
            return
        if session.pending and session.pending.action in {"sweep", "enter_1", "enter_200"} | CAROUSEL_ACTIONS:
            session.pending = None
        self.controller.ledger.save(session)
        if self.diagnostics:
            self.diagnostics.record("游戏退出", session, Scene(), 原因="等待重开游戏并核对围猎记录")

    def allowed(self):
        return (self.active is not None and self.active is self.request
                and self.profile is not None
                and (self.profile.verified or self.profile.verified_1x) and not self.stop.is_set())

    def action_block(self, action, scene):
        if not self.profile.verified and (scene.multiplier == 200 and scene.screen == "arena"
                                          or action in {"enter_200", "select_higher"}):
            return "200 倍场尚未核验萨满和锁定目标"
        return None

    def send(self, device, points):
        cancelled = lambda: not self.allowed()
        action = self.controller.session.pending.action
        if action == "sweep":
            watch = self.sweep_monitor
            if watch and (latest := watch.current(perf_counter())) is not None:
                return latest[1] is not None and self.touch.aim(latest[1], cancelled)
            (x0, y0), (x1, y1) = points
            return self.touch.aim(((x0 + x1) // 2, (y0 + y1) // 2), cancelled)
        if action == "rage" and self.touch.holding:
            return self.touch.tap_secondary(points, cancelled)
        self.touch.release(wait=True)
        return device.tap(points, cancelled, device.foreground)

    def load(self):
        profile_file = self.data / "profile.json"
        if profile_file.is_file():
            try:
                self.profile = Profile(profile_file)
            except (OSError, ValueError, KeyError, TypeError, AttributeError, cv2.error) as exc:
                return f"校准文件无法加载 · {exc}"
        if not self.profile or not (self.profile.verified or self.profile.verified_1x):
            return "仅观察 · 等待核验当前国服围猎画面和控件"
        return None

    def begin_session(self, token, budget, stock, new, device_key, *, exit_seconds=DEFAULT_HUNT_EXIT_SECONDS, activate=True):
        previous = self.controller.session
        if new or previous is None:
            updated = Session(device_key, budget, stock, exit_seconds=exit_seconds)
        else:
            if previous.device != device_key:
                return "此记录属于另一台模拟器，请连接原模拟器继续"
            if budget is not None and previous.spend_incomplete:
                return "本轮含未确认扣费，启用总预算前请开始新一轮"
            reserved = previous.pending.reserved if previous.pending else 0
            if budget is not None and budget < previous.spent + reserved:
                return "总预算不能低于已扣费和已预留金额"
            updated = replace(previous, budget=budget, stock_goal=stock, exit_seconds=exit_seconds)
        self.controller.ledger.save(updated)
        self.controller.session = updated
        self.active = token if activate else None
        if new:
            self.controller.disconnected()
            self.controller.latest_balance_at = None
            self.farm_balance = None
        if new and self.diagnostics:
            self.diagnostics.last_wait = None
            self.diagnostics.record("新一轮已清零", updated, Scene(), 上轮累计已扣=previous.spent if previous else 0)
        return None

    def next_reading(self, device):
        """Use the video for time-sensitive inputs while the native precheck runs."""
        self.portrait_prechecked = False
        session = self.controller.session if self.controller else None
        previous = self.controller.previous if self.controller else None
        seeking = (self.allowed() and previous is not None and previous.scene.reticle_mode
                   and (previous.scene.screen, previous.scene.multiplier) == ("arena", 200)
                   and session is not None and session.room == 200 and not session.lobby_seen
                   and session.pending is None and session.auto_balance is None
                   and not session.rotate and session.auto_started_at is None)
        tracking = (self.allowed() and session is not None and session.room == 200 and not session.lobby_seen
                    and session.auto_firing and session.auto_started_at is not None
                    and (session.pending is None or session.pending.action == "lock")
                    and (self.portrait_watch is not None or previous is not None and previous.scene.reticle_mode))
        if not (seeking or tracking) or perf_counter() < self.portrait_fallback_until:
            self.video_tracking_since = None
            if self.portrait_watch:
                self.portrait_watch.active = False
            return self.reading(device)
        if self.portrait_watch is None:
            name = previous.screen_name
            spec = self.profile.screens[name]
            signals = self.profile.scaled_signals.get(name, {})
            edges = [detector for signal, detector in signals.items() if signal in SHAMAN_EDGES]
            if (not edges or not {"lock", "exit"} <= spec.get("controls", {}).keys()
                    or not {"coins", "locks"} <= spec.get("fields", {}).keys()):
                return self.reading(device)
            self.portrait_watch = PortraitWatch(device, self.profile, name, edges)
        watch = self.portrait_watch
        watch.active = True
        watch.firing = tracking
        if tracking and self.video_tracking_since is None:
            self.video_tracking_since = perf_counter()
        watch.ready.wait(.15)
        watch.ready.clear()
        if watch.error or watch.video.error:
            self.close_portraits()
            self.portrait_fallback_until = perf_counter() + 2
            return self.reading(device)
        now = perf_counter()
        if (tracking and session.pending is None and (prepared := watch.exit_prepared) is not None
                and prepared[1].scene.lock_active is False):
            # The video can verify an exit, but only the native HUD confirms the effect ended.
            return self.reading(device)
        if tracking and (sighting := watch.consume_exit(now)) is not None:
            return sighting[2], True
        if not tracking and (sighting := watch.consume(now)) is not None:
            _, _, reading = sighting
            self.portrait_prechecked = True
            return replace(reading, scene=replace(reading.scene, shaman=True, shaman_lock_ready=True)), True
        latest = watch.latest
        if latest is not None and latest is not self.portrait_preview:
            self.portrait_preview = latest
            reading, foreground, self.image = latest
            self.size_mismatch = self.image is not None and self.image.shape[1::-1] != self.profile.size
            if not foreground or reading.scene.screen in {"lobby", "reward"} or self.size_mismatch:
                self.close_portraits()
                return reading, foreground
            if not tracking:
                return reading, foreground
        if tracking:
            last = watch.exit_sighting
            last_at = last[0] if last else self.video_tracking_since
            if now - last_at >= 1.0:
                return self.reading(device)
        return None, True

    def reading(self, device, *, exit_only=False, recheck_balance=False):
        self.portrait_prechecked = False
        foreground = device.foreground()
        if not foreground:
            if self.sweep_monitor:
                self.sweep_monitor.deadline = 0.
            self.touch.release()
            self.close_sweep_video()
            self.close_scores()
            self.close_portraits()
        previous = self.controller.previous if self.controller else None
        hunt_200 = (foreground and self.allowed() and previous is not None
                    and (previous.scene.screen, previous.scene.multiplier) == ("arena", 200)
                    and previous.scene.reticle_mode)
        image = device.screenshot(fast=True) if hunt_200 else device.screenshot()
        captured_at = perf_counter()
        self.image = image
        self.size_mismatch = self.profile is not None and image.shape[:2][::-1] != self.profile.size
        if not foreground or self.profile is None:
            self.farm_balance = None
            return Reading(Scene(), {}), foreground
        if self.size_mismatch:
            self.farm_balance = None
            if self.sweep_monitor:
                self.sweep_monitor.deadline = 0.
            self.touch.release()
            self.close_sweep_video()
            self.close_scores()
            self.close_portraits()
            return Reading(Scene(), {}, image=image), foreground
        if self.ocr is None:
            self.ocr = WindowsOcr(retry_empty=self.watch.probe)
        recheck_exit = exit_only and hunt_200 and previous.scene.auto_spend_rate is not None
        session = self.controller.session if self.controller else None
        cached = self.farm_balance
        read_farm_coins = cached is None or captured_at >= cached[1]
        reading = self.profile.read(image, self.ocr, exit_only=exit_only, recheck_exit=recheck_exit,
                                    sweep_track=self.sweep_track, sweep_at=captured_at,
                                    read_farm_coins=read_farm_coins,
                                    read_lobby_coins=session is not None and session.auto_balance is not None,
                                    recheck_balance=recheck_balance)
        scene = reading.scene
        if (scene.screen, scene.multiplier) == ("arena", 1):
            coins, abbreviated = scene.coins, scene.coins_abbreviated
            if (coins is None and abbreviated is None and cached and cached[0] == reading.screen_name
                    and (not read_farm_coins or cached[2] == 0)):
                coins, abbreviated = cached[2:]
                scene = replace(scene, coins=coins, coins_abbreviated=abbreviated)
                reading = replace(reading, scene=scene)
            if read_farm_coins:
                self.farm_balance = reading.screen_name, captured_at + FARM_BALANCE_INTERVAL, coins, abbreviated
            elif cached[0] != reading.screen_name:
                self.farm_balance = None
        elif scene.screen != "unknown":
            self.farm_balance = None
        exit_image = (image if "exit" in reading.controls
                      and (reading.scene.screen, reading.scene.multiplier) == ("arena", 200) else None)
        reading = replace(reading, balance_captured_at=captured_at, exit_image=exit_image, image=image)
        if self.portrait_watch and (not self.allowed() or scene.screen in {"lobby", "reward"}):
            self.close_portraits()
        if self.allowed() and not scene.reticle_mode and (scene.screen, scene.multiplier) == ("arena", 200):
            if self.score_monitor is None:
                detectors = self.profile.scaled_signals.get(reading.screen_name, {})
                badges = {actor: detectors[f"shaman_score_{actor}"] for actor in ("self", "other")
                          if f"shaman_score_{actor}" in detectors}
                gray_edge = self.profile.gray_edge_detector(reading.screen_name)
                if badges or gray_edge:
                    self.score_monitor = ScoreMonitor(device, self.profile.size, badges, gray_edge)
            previous = self.controller.previous
            if (self.score_monitor and previous and previous.screen_name == reading.screen_name
                    and (actor := self.score_monitor.consume())):
                reading = replace(reading, scene=replace(scene, shaman_outcome="kill", shaman_kill_by=actor))
        elif scene.screen != "unknown" or not self.allowed():
            self.close_scores()
        watch = self.sweep_monitor
        steering = self.can_sweep(scene) or self.continuing_sweep(reading)
        if steering:
            if watch and watch.screen == reading.screen_name and (latest := watch.current(perf_counter())) is not None:
                controls = {key: point for key, point in reading.controls.items() if key != "sweep"}
                if latest[1] is not None:
                    controls["sweep"] = latest[1], latest[1]
                reading = replace(reading, controls=controls)
        else:
            self.sweep_track = SweepTrack()
            self.sweep_stock_check = None
            if watch:
                watch.deadline = 0.
        if self.touch.holding and (not steering or "sweep" not in reading.controls):
            self.touch.release()
        return reading, foreground

    def can_sweep(self, scene):
        session = self.controller.session if self.controller else None
        return (self.allowed() and session is not None and (scene.screen, scene.multiplier) == ("arena", 1)
                and scene.locks is not None and scene.locks < session.stock_goal and scene.coins != 0)

    def continuing_sweep(self, reading):
        # A brief OCR miss can only keep an existing touch with a recent stock check.
        scene = reading.scene
        check = self.sweep_stock_check
        return (check is not None and check[0] == reading.screen_name and perf_counter() < check[1]
                and self.allowed() and self.touch.holding and (scene.screen, scene.multiplier) == ("arena", 1)
                and scene.locks is None and scene.coins != 0)

    def update_sweep_video(self, device, stable):
        scene, name = stable.scene, stable.screen_name
        watch = self.sweep_monitor
        now = perf_counter()
        if watch and (watch.error or watch.video.error):
            self.close_sweep_video()
            self.sweep_retry_at = perf_counter() + 2
            watch = None
        if not self.can_sweep(scene):
            if watch and not self.continuing_sweep(stable):
                watch.deadline = 0.
                if not self.allowed() or scene.screen in {"lobby", "reward"} or scene.multiplier == 200:
                    self.close_sweep_video()
            return
        if watch and watch.screen != name:
            self.close_sweep_video()
            watch = None
        deadline = now + NATIVE_CHECK_AGE
        self.sweep_stock_check = name, deadline
        if name not in self.profile.sweep_floors or "multiplier" in self.profile.screens[name].get("fields", {}):
            return
        if watch is None and now >= self.sweep_retry_at:
            watch = self.sweep_monitor = SweepMonitor(device, self.profile, name, self.touch, self.allowed)
        if watch:
            watch.deadline = deadline

    def close_sweep_video(self):
        self.sweep_stock_check = None
        if self.sweep_monitor:
            watch, self.sweep_monitor = self.sweep_monitor, None
            watch.close()

    def publish(self, reason, scene=Scene()):
        session = self.controller.session if self.controller else None
        if self.diagnostics and session:
            self.diagnostics.wait(session, scene, reason)
        if session and session.budget is not None and reason == TOTAL_BUDGET_BLOCK:
            margin = scene.auto_total_margin or scene.auto_stop_margin
            if margin is not None:
                reason += f"（剩余 {session.remaining_budget:,}，需高于退场预留 {margin:,} 金猎币）"
        self.status = Status(
            reason, scene, self.image, self.allowed(), session is not None,
            session.spent if session else 0,
            session.spend_incomplete if session else False,
            session.pending.reserved if session and session.pending else 0,
            session.budget if session else None,
            session.exit_seconds if session else DEFAULT_HUNT_EXIT_SECONDS,
        )

    def run(self):
        profile_hold = self.load()
        ledger = Ledger(self.data / "session.json")
        try:
            session = ledger.load()
            ledger_hold = None
        except (OSError, ValueError, KeyError, TypeError) as exc:
            session = None
            ledger_hold = f"本轮记录读不到，保留原文件 · {exc}"
        self.controller = Controller(ledger, session, self.diagnostics)
        hold = ledger_hold or profile_hold
        device = None
        device_key = None
        start_error = None
        start_request = None
        try:
            while not self.stop.is_set():
                if self.request is None:
                    start_error = None
                try:
                    while not self.command.empty():
                        request = self.command.get_nowait()
                        if request[0] is self.request:
                            self.watch.reset()
                            if request[3] or not hold:
                                start_request = request
                                start_error = None
                                self.controller.disconnected()
                    if start_request and start_request[3]:
                        token, budget, stock, new, exit_seconds, activate = start_request
                        if token is self.request:
                            if device_key is None:
                                instance = self.device.instance or self.device.instance_name()
                                device_key = f"{self.device.serial}/{instance}"
                            self.begin_session(token, budget, stock, new, device_key,
                                               exit_seconds=exit_seconds, activate=activate)
                            ledger_hold = None
                            hold = profile_hold
                            self.resetting = False
                            if not activate:
                                start_error = "本轮记录已清零。按 F8 开始。"
                                self.publish(start_error)
                        start_request = None
                    if device is None:
                        device_key = f"{self.device.serial}/{self.device.instance_name()}"
                        device = self.device
                    native_probe = self.watch.probe(perf_counter())
                    if native_probe or self.controller.balance_review is not None:
                        reading, foreground = self.reading(device)
                    else:
                        reading, foreground = self.next_reading(device)
                    if reading is None:
                        continue
                    stable = self.controller.update(reading)
                    session = self.controller.session

                    def can_navigate():
                        return (not (hold or start_error or self.stop.is_set())
                                and (session is None or session.device == device_key)
                                and (self.allowed() or start_request is not None and start_request[-1]
                                     and start_request[0] is self.request))

                    focus = PACKAGE if foreground else device.focused_app() if can_navigate() else None
                    now = perf_counter()
                    recovery = self.game.update(focus, now, can_navigate, self.game_exited)
                    navigation = None
                    if foreground and can_navigate() and self.image is not None and not self.size_mismatch:
                        in_activity = reading.scene.screen != "unknown"
                        if not in_activity and login_interrupted(self.image, self.ocr):
                            navigation = "游戏提示已在另一台设备登录，请手动重新登录。"
                        else:
                            navigation = self.game.startup_popup(self.image, self.profile.size, now, can_navigate,
                                                                 in_activity=in_activity)
                        if in_activity or navigation:
                            self.navigator.reset()
                        else:
                            navigation = self.navigator.step(self.image, self.profile.size, now, can_navigate)
                    if (not self.allowed() and session and session.device == device_key
                            and (session.pending or session.auto_firing or session.lock_end_balance is not None)):
                        self.controller.reconcile(stable)
                        self.controller.ledger.save(session)
                    if start_request is not None:
                        token, budget, stock, new, exit_seconds, activate = start_request
                        if token is not self.request:
                            start_request = None
                        elif stable.scene.screen != "unknown":
                            start_request = None
                            start_error = self.begin_session(token, budget, stock, new, device_key,
                                                             exit_seconds=exit_seconds, activate=activate)
                    session = self.controller.session
                    if foreground and not hold and not start_error and session and session.device == device_key:
                        self.update_sweep_video(device, stable)
                    if ledger_hold:
                        reason = ledger_hold
                    elif stable.scene.screen == "reward" and not self.allowed():
                        reason = "已识别围猎奖励页，等待手动关闭"
                    elif hold:
                        reason = hold
                        if (stable.scene.multiplier == 200 and stable.scene.coins_abbreviated
                                and stable.scene.coins_quantized is None):
                            reason += " · 金猎币采用缩写，无法确认自动开火扣费"
                    elif start_error:
                        reason = start_error
                    elif not foreground:
                        reason = recovery or "等待国服游戏回到前台"
                    elif navigation:
                        reason = navigation
                    elif self.size_mismatch:
                        reason = "原始截图分辨率与校准不符，等待恢复校准分辨率"
                    elif start_request is not None:
                        reason = "开始前正在重新核对围猎画面"
                    elif not self.allowed():
                        session = self.controller.session
                        reason = "仅观察 · 已有本轮记录，F8 继续" if session else "仅观察 · F8 开始"
                        if (session and session.device == device_key
                                and (session.auto_firing or session.lock_end_balance is not None)):
                            if stable.scene.screen == "lobby" and session.auto_balance is not None:
                                reason = session.lobby_debit_wait(stable.scene)
                            elif session.auto_firing:
                                reason = "已暂停输入 · 游戏可能仍在自动开火，请在游戏里退场"
                            elif not session.final_debit_confirmed(stable.scene):
                                reason = "已暂停输入 · 正在核对锁定结束后的扣费"
                    elif self.controller.session.device != device_key:
                        reason = "连接到了另一台模拟器，等待原模拟器重连"
                    else:
                        reason = self.controller.step(
                            lambda: self.reading(device)[0],
                            lambda point: self.send(device, point),
                            self.allowed,
                            self.action_block,
                            holding_aim=self.touch.holding,
                            refresh_exit=lambda: self.reading(device, exit_only=True)[0],
                            refresh_balance=lambda: self.reading(device, recheck_balance=True)[0],
                            portrait_prechecked=self.portrait_prechecked,
                        )
                    issue = None
                    confirming = False
                    evidence = self.controller.previous or reading
                    if foreground and can_navigate() and (not navigation or isinstance(navigation, RecognitionWait)):
                        if self.size_mismatch or isinstance(navigation, RecognitionWait):
                            issue = reason
                        elif (evidence.scene.screen != "unknown" and self.controller.stable is not None
                              and self.controller.stable.scene.screen == "unknown"):
                            issue, confirming = "正在核对围猎画面", True
                        elif isinstance(reason, RecognitionWait):
                            issue = reason
                        elif (evidence.scene.screen == "unknown" and not (session and session.pending)
                              and perf_counter() >= self.navigator.opening_until):
                            issue = "围猎页面待识别"
                    hint = self.watch.observe(issue, perf_counter(), evidence.image, confirming=confirming)
                    self.publish(hint or reason, stable.scene)
                    delay = .35
                    if self.allowed() and reading.scene.screen == "arena":
                        if reading.scene.reticle_mode:
                            delay = .05
                        elif reading.scene.multiplier == 1 or self.controller.session.auto_firing:
                            delay = .18
                    if not self.portrait_watch or not self.portrait_watch.active:
                        self.stop.wait(delay)
                except (OSError, ValueError, subprocess.SubprocessError, cv2.error) as exc:
                    self.watch.reset()
                    if isinstance(exc, AdbUnavailable):
                        self.game.connection_lost()
                    self.touch.release()
                    self.controller.disconnected()
                    device = None
                    self.image = None
                    self.farm_balance = None
                    self.publish(f"自动重试连接或识别 · {exc}")
                    self.close_scores()
                    self.close_portraits()
                    self.close_sweep_video()
                    self.close_ocr()
                    self.stop.wait(1.5)
        finally:
            self.active = None
            try:
                self.touch.release(wait=True)
            except (OSError, subprocess.SubprocessError):
                pass
            self.close_scores()
            self.close_portraits()
            self.close_sweep_video()
            self.close_ocr()
            if self.diagnostics:
                self.diagnostics.close()

    def close_scores(self):
        if self.score_monitor:
            self.score_monitor.close()
            self.score_monitor = None

    def close_portraits(self):
        if self.portrait_watch:
            self.portrait_watch.close()
            self.portrait_watch = None
            self.portrait_preview = None

    def close_ocr(self):
        if self.ocr:
            try:
                self.ocr.close()
            except (OSError, subprocess.SubprocessError):
                pass
            self.ocr = None
