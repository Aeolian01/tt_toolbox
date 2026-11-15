# SPDX-License-Identifier: GPL-3.0-only
"""Read the emulator and dispatch one checked action at a time."""
from dataclasses import dataclass
import threading
import time

import cv2
import numpy as np

from toolbox.android import PACKAGE
from toolbox.ocr import WindowsOcr
from .session import Session
from .vision import Detector, SCREEN_SIZE, Scene


EXIT_GRACE = 1.5
RECENT_GAME_FOCUS = 8
RELAUNCH_INTERVAL = 15


@dataclass(frozen=True)
class Status:
    frame: np.ndarray | None
    state: str
    message: str
    count: int


class Runtime:
    def __init__(self, device, observe=False, session=None):
        self.device = device
        self.observe = observe
        self.enabled = threading.Event()
        self.stop = threading.Event()
        self.session = session if session is not None else Session()
        self.status = Status(None, "unknown", "正在连接模拟器…", self.session.count)
        self.thread = threading.Thread(target=self.run, name="rally-monitor", daemon=True)
        self.last_game_focus = None
        self.missing_since = None
        self.recovering = False
        self.next_relaunch = 0.0

    def disconnect(self):
        self.enabled.clear()
        self.stop.set()

    def capture(self, size):
        return cv2.resize(self.device.screenshot(size), SCREEN_SIZE, interpolation=cv2.INTER_AREA)

    def live(self):
        return self.enabled.is_set() and not self.stop.is_set()

    def send(self, action, detector, size):
        if self.observe or not self.live():
            return False
        checked = False
        width, height = size

        def scale(point):
            x, y = point
            return round(x * width / SCREEN_SIZE[0]), round(y * height / SCREEN_SIZE[1])

        def guard():
            nonlocal checked
            checked = (self.live() and self.device.foreground()
                       and action.valid_for(detector.read(self.capture(size)))
                       and self.device.foreground() and self.live())
            return checked

        try:
            if action.swipe_to is None:
                sent = self.device.tap(scale(action.point), lambda: not self.live(), guard)
            else:
                sent = self.device.swipe(scale(action.point), scale(action.swipe_to),
                                         lambda: not self.live(), guard)
        except OSError:
            if checked:
                # Android may have received an input before ADB reports an error.
                self.session.record(action, time.monotonic())
            raise
        if sent:
            self.session.record(action, time.monotonic())
        return sent

    def recover_on_launcher(self, focus, now):
        waiting = "等待游戏回到前台。"
        recent = self.last_game_focus is not None and now - self.last_game_focus <= RECENT_GAME_FOCUS
        if self.observe or not (self.recovering or recent):
            return waiting
        if not focus or focus != self.device.launcher_package:
            self.missing_since = None
            if focus:
                self.last_game_focus = None
                self.recovering = False
            return waiting
        if self.device.game_running():
            self.missing_since = None
            return "等待游戏启动。" if self.recovering else waiting
        if self.missing_since is None:
            self.missing_since = now
        if now - self.missing_since < EXIT_GRACE:
            return "正在核对游戏是否已退出。"
        if not self.recovering:
            self.session.game_exited(now)
            self.recovering = True
        if now < self.next_relaunch:
            return "等待再次打开游戏。"
        self.next_relaunch = now + RELAUNCH_INTERVAL
        launched = self.device.launch_game(lambda: not self.live())
        return "游戏已退出，正在重新打开。" if launched else "正在重新核对安卓桌面。"

    def monitor(self, detector, size):
        previous = None
        while not self.stop.is_set():
            frame = self.capture(size)
            scene = detector.read(frame)
            stable = scene == previous
            previous = scene
            message = "已连接，按 F8 开始。"
            if self.live():
                now = time.monotonic()
                focus = self.device.focused_app()
                if focus != PACKAGE:
                    previous = None
                    message = self.recover_on_launcher(focus, now)
                else:
                    self.last_game_focus = now
                    self.missing_since = None
                    if stable and scene.kind in {"map", "chat"}:
                        self.recovering = False
                    routable = stable and (scene.kind != "home" or self.recovering)
                    action, message = self.session.step(scene if routable else Scene("unknown"), now)
                    if scene.kind == "unknown" and self.recovering:
                        message = "等待游戏加载到营地或夺金地图。"
                    if action and not self.observe and not self.send(action, detector, size):
                        message = "画面有变化，重新核对。"
                    if self.observe:
                        message = "仅观察 · " + message
            else:
                self.last_game_focus = None
                self.missing_since = None
                self.recovering = False
            self.status = Status(frame, scene.kind, message, self.session.count)
            self.stop.wait(.3)

    def run(self):
        detector = None
        while not self.stop.is_set():
            ocr = None
            try:
                size = self.device.dimensions()
                if abs(size[0] / size[1] - SCREEN_SIZE[0] / SCREEN_SIZE[1]) > .008:
                    raise ValueError("请使用 Pixel 8 的竖屏比例（1080×2400）。")
                ocr = WindowsOcr()
                if detector is None:
                    detector = Detector(ocr)
                else:
                    detector.ocr = ocr
                self.monitor(detector, size)
            except (OSError, ValueError, cv2.error) as exc:
                message = str(exc).removesuffix("，请重新连接。").removesuffix("，已停止操作。")
                self.status = Status(self.status.frame, "unknown", f"自动重连 · {message}",
                                     self.session.count)
            finally:
                if ocr:
                    ocr.close()
            self.stop.wait(1)
