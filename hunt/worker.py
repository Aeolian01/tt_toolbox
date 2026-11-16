# SPDX-License-Identifier: GPL-3.0-only
"""Read-only preview, reconnects, and opt-in control of one emulator."""
from dataclasses import dataclass
from pathlib import Path
import queue
import subprocess
import threading

import cv2

from toolbox.ocr import WindowsOcr
from .runtime import Controller
from .session import Ledger, Scene, Session
from .vision import Profile, Reading


@dataclass(frozen=True)
class Status:
    reason: str
    scene: Scene = Scene()
    image: object = None
    running: bool = False
    resumable: bool = False
    spent: int = 0
    room_spent: int = 0
    reserved: int = 0
    room: int | None = None


class Worker:
    def __init__(self, device, data):
        self.device = device
        self.data = Path(data)
        self.stop = threading.Event()
        self.command = queue.SimpleQueue()
        self.request = None
        self.active = None
        self.profile = None
        self.ocr = None
        self.controller = None
        self.image = None
        self.size_mismatch = False
        self.status = Status("正在连接模拟器")
        self.thread = threading.Thread(target=self.run, name="hunt-worker", daemon=True)

    def begin(self, budget, stock, new):
        token = object()
        self.request = token
        self.command.put((token, budget, stock, new))

    def pause(self):
        self.request = None

    def allowed(self):
        return (self.active is not None and self.active is self.request
                and self.profile is not None
                and self.profile.verified and not self.stop.is_set())

    def load(self):
        profile_file = self.data / "profile.json"
        if profile_file.is_file():
            try:
                self.profile = Profile(profile_file)
            except (OSError, ValueError, KeyError, TypeError, AttributeError, cv2.error) as exc:
                return f"校准文件无法加载 · {exc}"
        if not self.profile or not self.profile.verified:
            return "仅观察 · 等待核验当前国服围猎画面和控件"
        return None

    def begin_session(self, token, budget, stock, new, device_key, stable):
        previous = self.controller.session
        if previous and not new and previous.device != device_key:
            return "此记录属于另一台模拟器，请连接原模拟器继续"
        if previous and new:
            if previous.pending:
                return "原运行有待确认操作，请先继续原运行核对"
            if stable.scene.screen != "lobby":
                return "请先回到已识别的围猎大厅，再开始新一轮"
        reserved = previous.pending.reserved if previous and previous.pending else 0
        if previous and not new and budget < previous.spent + reserved:
            return "总预算不能低于已扣费和已预留金额"
        if previous is None or new:
            self.controller.session = Session(device_key, budget, stock)
            if previous is not None and previous.device == device_key:
                self.controller.session.room = previous.room
                self.controller.session.room_spent = previous.room_spent
                self.controller.session.lobby_seen = True
        else:
            previous.budget, previous.stock_goal = budget, stock
        self.controller.ledger.save(self.controller.session)
        self.active = token
        return None

    def reading(self, device):
        foreground = device.foreground()
        image = device.screenshot()
        self.image = image
        self.size_mismatch = self.profile is not None and image.shape[:2][::-1] != self.profile.size
        if not foreground or self.profile is None:
            return Reading(Scene(), {}), foreground
        if self.size_mismatch:
            return Reading(Scene(), {}), foreground
        if self.ocr is None:
            self.ocr = WindowsOcr()
        return self.profile.read(image, self.ocr), foreground

    def publish(self, reason, scene=Scene()):
        session = self.controller.session if self.controller else None
        self.status = Status(
            reason, scene, self.image, self.allowed(), session is not None,
            session.spent if session else 0,
            session.room_spent if session else 0,
            session.pending.reserved if session and session.pending else 0,
            session.room if session else None,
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
        self.controller = Controller(ledger, session)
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
                        if request[0] is self.request and not hold:
                            start_request = request
                            start_error = None
                            self.controller.disconnected()
                    if device is None:
                        device_key = f"{self.device.serial}/{self.device.instance_name()}"
                        device = self.device
                    reading, foreground = self.reading(device)
                    stable = self.controller.update(reading)
                    if start_request is not None:
                        token, budget, stock, new = start_request
                        if token is not self.request:
                            start_request = None
                        elif stable.scene.screen != "unknown":
                            start_error = self.begin_session(token, budget, stock, new,
                                                             device_key, stable)
                            start_request = None
                    if hold:
                        reason = hold
                    elif start_error:
                        reason = start_error
                    elif not foreground:
                        reason = "等待国服游戏回到前台"
                    elif self.size_mismatch:
                        reason = "原始截图分辨率与校准不符，等待恢复校准分辨率"
                    elif start_request is not None:
                        reason = "开始前正在重新核对围猎画面"
                    elif not self.allowed():
                        reason = ("仅观察 · 已有本轮记录，F8 继续"
                                  if self.controller.session else "仅观察 · F8 开始")
                    elif self.controller.session.device != device_key:
                        reason = "连接到了另一台模拟器，等待原模拟器重连"
                    else:
                        reason = self.controller.step(
                            lambda: self.reading(device)[0],
                            lambda point: device.tap(point, lambda: not self.allowed(),
                                                     device.foreground),
                            self.allowed,
                        )
                    self.publish(reason, stable.scene)
                    self.stop.wait(.35)
                except (OSError, ValueError, subprocess.SubprocessError, cv2.error) as exc:
                    self.controller.disconnected()
                    device = None
                    self.image = None
                    self.publish(f"自动重试连接或识别 · {exc}")
                    self.close_ocr()
                    self.stop.wait(1.5)
        finally:
            self.active = None
            self.close_ocr()

    def close_ocr(self):
        if self.ocr:
            try:
                self.ocr.close()
            except (OSError, subprocess.SubprocessError):
                pass
            self.ocr = None
