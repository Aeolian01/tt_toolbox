# SPDX-License-Identifier: GPL-3.0-only
"""One guarded screenshot worker for scheduled Stink Wave runs."""
from dataclasses import dataclass
from datetime import datetime
from math import dist
import threading
import time

import cv2

from .android import AdbUnavailable, PACKAGE
from .diagnostics import LocalLog
from .game import GameRecovery
from .navigation import SIZE
from .recognition import RecognitionWait, RecognitionWatch
from .wave import Detector, Run, Scene, beijing_now, current_slot, next_slot, slot_at


MANUAL_START_SECONDS = 60


@dataclass(frozen=True)
class ManualRequest:
    slot: datetime
    until: float


class Immediate:
    def __init__(self):
        self.lock = threading.Lock()
        self.request = None
        self.notice = ""

    def begin(self, wall):
        with self.lock:
            if self.request is None:
                slot = current_slot(wall)
                if slot is None:
                    self.notice = self.closed_notice(wall)
                    return
                self.request = ManualRequest(slot, time.monotonic() + MANUAL_START_SECONDS)
                self.notice = f"正在尝试立即匹配，计入 {self.request.slot:%H:%M} 场次。"

    @staticmethod
    def closed_notice(wall):
        return f"臭潮尚未开放。下一场北京时间 {next_slot(wall):%H:%M}。"

    def cancel(self):
        with self.lock:
            self.request = None
            self.notice = ""

    def finish(self, request, message):
        with self.lock:
            if self.request is request:
                self.notice = message
                self.request = None

    def check(self, run, wall, tick):
        request = self.request
        if request is None:
            return None
        if run.pending:
            if run.entry["slot"] != request.slot.isoformat():
                self.finish(request, "上一场臭潮仍待完成。")
        elif not run.can_submit(request.slot):
            status = "次数已用完" if run.exhausted else "已有匹配记录"
            self.finish(request, f"{request.slot:%H:%M} 场次{status}。")
        else:
            slot = current_slot(wall)
            if slot != request.slot or tick >= request.until:
                message = self.closed_notice(wall) if slot is None else "本次立即挂机未能及时开始。"
                if run.visit:
                    # Keep enough permission to return to camp after leaving for this match.
                    with self.lock:
                        if self.request is request:
                            self.notice = message
                else:
                    self.finish(request, message)
                return None
        return self.request

    def completed(self, request, run):
        if run.exhausted:
            note = f"{request.slot:%H:%M} 场次次数已用完，已返回营地。"
        elif run.entry["state"] == "complete":
            note = f"已挂机并返回营地，计入 {request.slot:%H:%M} 场次。"
        else:
            note = f"{request.slot:%H:%M} 场次已提交匹配，未确认结算。"
        self.finish(request, note)

    def valid(self, request):
        return request is not None and self.request is request and time.monotonic() < request.until


@dataclass(frozen=True)
class Status:
    frame: object = None
    scene: Scene = Scene()
    message: str = "正在连接模拟器。"


def canvas(image):
    return cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)


class Actions:
    def __init__(self, device, clock, log):
        self.device, self.clock, self.log = device, clock, log

    def send(self, action, read, run, size, tick, allowed):
        width, height = size
        x, y = action.point
        native = round(x * width / SIZE[0]), round(y * height / SIZE[1])
        previous = run.entry
        changed = False
        storage_error = None

        def cancelled():
            if not allowed():
                return True
            read_slot = current_slot if action.manual else slot_at
            return action.slot is not None and read_slot(self.clock()) != action.slot

        def guard():
            nonlocal changed, storage_error
            if cancelled() or not self.device.foreground():
                return False
            scene = read(canvas(self.device.screenshot(size)))
            point = scene.back if action.kind == "back" else scene.point
            if (scene.kind != action.scene.kind or point is None or dist(point, action.point) > 4
                    or cancelled() or not self.device.foreground()):
                return False
            try:
                if action.kind == "match":
                    if not run.can_submit(action.slot):
                        return False
                    run.store({"slot": action.slot.isoformat(), "state": "submitted"})
                    changed = True
                elif action.kind == "result" and previous["state"] != "returning":
                    run.store({**previous, "state": "returning"})
                    changed = True
            except OSError as exc:
                storage_error = exc
                return False
            return True

        try:
            sent = self.device.tap(native, cancelled, guard)
        except OSError:
            if changed and action.kind == "match":
                run.submitted_at = tick
                self.log("匹配指令回显不明，保留场次记录", 场次=run.entry["slot"])
            raise
        if storage_error:
            raise storage_error
        if not sent:
            if changed:
                run.store(previous)  # The input subprocess never started.
            return False
        if action.kind == "match":
            run.submitted_at = tick
            self.log("已提交自动匹配", 场次=run.entry["slot"], 难度=1)
        elif action.kind == "confirm":
            self.log("已确认臭潮入场", 场次=run.entry["slot"])
        elif action.kind == "result":
            self.log("已点击臭潮结算", 场次=run.entry["slot"])
        return True


class Runtime:
    def __init__(self, device, data, *, observe=False, clock=None):
        self.device, self.data, self.observe = device, data, observe
        self.clock = clock or beijing_now
        self.enabled = threading.Event()
        self.stop = threading.Event()
        self.immediate = Immediate()
        self.thread = threading.Thread(target=self.run, name="wave-monitor", daemon=True)
        self.game = GameRecovery(device)
        self.watch = RecognitionWatch()
        self.log = LocalLog(data / "logs" / "wave.jsonl")
        self.actions = Actions(device, self.clock, self.log.write)
        self.status = Status()

    def begin(self):
        self.enabled.set()

    def pause(self):
        self.enabled.clear()
        self.immediate.cancel()

    def disconnect(self):
        self.pause()
        self.stop.set()

    def allowed(self):
        return (not self.observe and not self.stop.is_set()
                and (self.enabled.is_set() or self.immediate.request is not None))

    def monitor(self, detector, run):
        size = self.device.dimensions()
        if abs(size[0] / size[1] - SIZE[0] / SIZE[1]) > .008:
            raise ValueError("请使用 9:20 竖屏分辨率，例如 1080×2400。")
        previous = last_action = None
        retry_at = 0.
        last_scene = None
        while not self.stop.is_set():
            native = self.device.screenshot(size)
            frame = canvas(native)
            scene = detector.read(frame)
            tick = time.monotonic()
            if not self.allowed():
                previous = None
                self.watch.reset()
                self.game.reset()
                message = "取消「仅观察」后按 F8 开始。" if self.observe else "按 F8 开始或继续臭潮挂机。"
            else:
                wall = self.clock()
                request = self.immediate.check(run, wall, tick)
                scheduled = self.enabled.is_set() and self.immediate.request is None
                due = request.slot if request else slot_at(wall) if scheduled else None
                focus = self.device.focused_app()
                recovery = self.game.update(focus, tick, self.allowed, lambda _: None)
                if focus != PACKAGE:
                    previous = None
                    self.watch.reset()
                    message = recovery
                elif popup := self.game.startup_popup(
                    frame, size, tick, self.allowed, in_activity=scene.kind not in {"unknown", "camp", "candy"},
                    allow_close_mark=not run.pending and run.can_submit(due),
                ):
                    previous = None
                    self.watch.reset()
                    message = popup
                elif scene != previous:
                    previous = scene
                    message = "正在复核当前画面。"
                else:
                    if scene.kind != last_scene:
                        self.log.write("画面状态", 页面=scene.kind)
                        last_scene = scene.kind
                    pending = run.pending
                    action, message = run.step(scene, wall, tick, start=scheduled,
                                               manual_slot=request.slot if request else None)
                    if request and pending and not run.pending:
                        self.immediate.completed(request, run)
                    if action is not None and (action != last_action or tick >= retry_at):
                        last_action, retry_at = action, tick + 2

                        def can_send():
                            return self.allowed() and (not action.manual or self.immediate.valid(request))

                        if not self.actions.send(action, detector.read, run, size, tick, can_send):
                            previous = None
                            message = "画面或匹配时间已变化，正在重新核对。"
                    issue = message if isinstance(message, RecognitionWait) else None
                    message = self.watch.observe(issue, tick, native) or message
            self.status = Status(frame, scene, message)
            self.stop.wait(.3 if self.allowed() else .7)

    def run(self):
        detector = run = None
        try:
            while not self.stop.is_set():
                try:
                    if detector is None:
                        detector = Detector()
                    if run is None:
                        run = Run(self.data / "wave-slots.json", self.device.instance, self.log.write)
                    self.monitor(detector, run)
                except (OSError, ValueError, cv2.error) as exc:
                    if isinstance(exc, AdbUnavailable) and self.allowed():
                        self.game.connection_lost()
                    self.status = Status(self.status.frame, message=f"臭潮挂机等待恢复 · {exc}")
                self.stop.wait(1)
        finally:
            self.log.close()
