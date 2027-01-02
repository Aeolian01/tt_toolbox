# SPDX-License-Identifier: GPL-3.0-only
"""Read the emulator and dispatch one checked action at a time."""
from dataclasses import dataclass
import threading
import time

import cv2
import numpy as np

from toolbox.android import AdbUnavailable, PACKAGE
from toolbox.game import GameRecovery
from toolbox.ocr import WindowsOcr
from toolbox.recognition import RecognitionWait, RecognitionWatch
from .diagnostics import RallyLog, no_log
from .session import NAVIGATION_DESTINATIONS, Session
from .vision import RESULT_TARGETS, Detector, SCREEN_SIZE, Scene, button_ink, crop
from .wave import Trip


@dataclass(frozen=True)
class Status:
    frame: np.ndarray | None
    state: str
    message: str
    count: int


class Runtime:
    def __init__(self, device, observe=False, session=None, log_path=None, wave_path=None):
        self.device = device
        self.observe = observe
        self.enabled = threading.Event()
        self.recheck = threading.Event()
        self.stop = threading.Event()
        self.session = session if session is not None else Session()
        self.status = Status(None, "unknown", "正在连接模拟器…", self.session.count)
        self.thread = threading.Thread(target=self.run, name="rally-monitor", daemon=True)
        self.game = GameRecovery(device)
        self.watch = RecognitionWatch()
        self.native_frame = None
        self.diagnostics = RallyLog(log_path) if log_path is not None else None
        self.log = self.diagnostics.write if self.diagnostics else no_log
        self.wave = Trip(device, wave_path, self.log) if wave_path is not None else None
        self.screen_size = None
        self.last_error = None
        self.connected = False
        self.last_mode = None
        self.last_scene = None
        self.game_focused = None
        self.last_availability = None
        self.chat_buttons = ()
        self.next_chat_read = 0.0

    def pause(self):
        self.enabled.clear()
        if self.wave is not None:
            self.wave.immediate.cancel()

    def disconnect(self):
        self.pause()
        self.stop.set()

    def begin(self, *, after_restart=False):
        if not after_restart:
            self.recheck.set()
        self.enabled.set()

    def capture(self, size):
        image = self.device.screenshot()
        actual = image.shape[1::-1]
        self.note_screen_size(actual)
        if actual != size:
            raise OSError("模拟器截图无效或尺寸已变化，正在重连。")
        self.native_frame = image
        return cv2.resize(image, SCREEN_SIZE, interpolation=cv2.INTER_AREA)

    def note_screen_size(self, size):
        if self.screen_size is None:
            self.log("模拟器分辨率", 像素=size)
        elif size != self.screen_size:
            self.log("模拟器分辨率变化", 之前=self.screen_size, 现在=size)
        self.screen_size = size

    def live(self):
        return self.enabled.is_set() and not self.stop.is_set() and not self.recheck.is_set()

    def note_mode(self):
        mode = "仅观察" if self.observe else "监听中" if self.live() else "已暂停"
        if mode != self.last_mode:
            self.last_mode = mode
            self.log("运行状态", 状态=mode, 累计=self.session.count)

    def read_scene(self, detector, frame, native_frame=None):
        pending = self.session.pending
        key = self.session.target if pending and pending.kind in {"select", "apply"} else None
        return detector.read(frame, pending_list_key=key, last_group=self.session.last_group,
                             native_frame=native_frame)

    def wave_step(self, detector, frame, size, scene, stable, now, allowed):
        if (self.wave is None or self.observe or scene.kind in RESULT_TARGETS
                or scene.kind in {"result_wait", "result_covered", "rally_failure_wait"}):
            return None
        priority = scene.kind == "grouped_rewards" or self.session.result_since is not None
        pending = self.session.pending
        arrived = (pending is not None and not pending.submits
                   and scene.kind in NAVIGATION_DESTINATIONS.get(pending.kind, ()))
        safe = stable and not priority and scene.kind in {"home", "chat"} and (pending is None or arrived)
        message = self.wave.step(frame, size, now, scene.kind, lambda image: self.read_scene(detector, image),
                                 allowed, safe=safe, rally_priority=priority, handle_popup=self.game.startup_popup)
        if message and stable and scene.kind == "home" and self.session.result_since is not None:
            self.session.finish_result(scene.kind, now, self.log)
        if message and safe and arrived:
            self.session.step(scene, now, self.log)
        return message

    def note_scene(self, detector, frame, scene, now):
        if not self.diagnostics:
            return
        if scene.kind != self.last_scene:
            self.last_scene = scene.kind
            self.log("画面状态", 页面=scene.kind)
            if scene.kind == "login_interrupted":
                self.log("登录中断", 原因="另一台设备登录", 状态="等待手动重新登录")
        if scene.kind in {"chat", "list"}:
            available = sum(invite.key not in self.session.skipped for invite in scene.invites)
            availability = scene.kind, available, len(scene.ignored) + len(scene.unavailable_chat)
            if availability != self.last_availability:
                self.last_availability = availability
                self.log("场次检查", 页面=scene.kind, 可处理=available, 不可用=availability[2])
        else:
            self.last_availability = None
        for key, reason in scene.ignored:
            self.log("跳过", 场次=key, 页面=scene.kind, 原因=reason)
        if scene.kind != "chat" or now < self.next_chat_read:
            return
        buttons = tuple((key, hash(button_ink(crop(frame, (150, y + 75, 373, y + 105))).tobytes()))
                        for key, y in scene.unavailable_chat)
        if buttons == self.chat_buttons:
            return
        self.chat_buttons = buttons
        self.next_chat_read = now + 2
        try:
            reasons = detector.chat_unavailable_reasons(frame, scene.unavailable_chat)
        except (OSError, ValueError, cv2.error):
            reasons = tuple((key, "禁用按钮状态未核实") for key, _ in scene.unavailable_chat)
        for key, reason in reasons:
            self.log("跳过", 场次=key, 页面="chat", 原因=reason)

    def send(self, action, detector, size):
        if self.observe or not self.live():
            return False
        checked = False
        reason = "输入已取消"
        width, height = size
        target = action.invite.key if action.invite is not None else action.invite_key

        def scale(point):
            x, y = point
            return round(x * width / SCREEN_SIZE[0]), round(y * height / SCREEN_SIZE[1])

        def guard():
            nonlocal checked, reason
            if self.live():
                if action.kind == "apply" and (action.invite_key is None or action.invite_key != self.session.target):
                    reason = "选中的总攻邀请已变化"
                    return False
                reason = "游戏不在前台"
                if self.device.foreground():
                    reason = "点击前画面复核失败"
                    fresh = self.capture(size)
                    current = self.read_scene(detector, fresh, self.native_frame)
                    if not self.device.foreground() or not self.live():
                        return False
                    if action.kind == "apply":
                        self.session.observe_detail(current, self.log)
                        if action.invite_key != self.session.target:
                            reason = "小队信息已变化，返回重新匹配邀请"
                            return False
                    checked = action.valid_for(current)
                    if checked:
                        reason = "输入已取消"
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
                if action.submits:
                    self.log("申请", 场次=target, 页面=action.source, 结果="发送状态未确认",
                             原因="ADB 输入报错，等待核对游戏")
            raise
        if sent:
            self.session.record(action, time.monotonic())
            if action.submits:
                self.log("申请", 场次=target, 页面=action.source, 结果="已发送，等待游戏确认")
            elif action.kind == "uncover_result":
                self.log("结算弹窗", 状态="已点详情返回，等待显示确定按钮")
            elif action.kind == "open_all":
                self.log("扭蛋奖励", 状态="已点开启全部，等待关闭")
            elif action.kind == "open_group":
                opened, total = action.group_progress
                self.log("扭蛋奖励", 状态="已点再开一组，等待进度更新", 进度=f"{opened}/{total}")
            elif action.kind == "confirm_group":
                self.log("扭蛋奖励", 状态="已确认最后一组")
            elif action.kind == "dismiss_result":
                if action.source == "rally_failure":
                    self.log("总攻失败弹窗", 标题="总攻未完成", 状态="已点确定，等待关闭")
                elif action.source == "daily_report":
                    self.log("昨日战报", 状态="已点空白处，等待关闭")
                elif action.source == "day_card":
                    self.log("夺金天数提示", 标题=action.day_heading, 状态="已点标题下方空白处，等待关闭")
                else:
                    self.log("结算弹窗", 状态="已点确定，等待关闭")
        elif target is not None:
            self.log("跳过", 场次=target, 页面=action.source, 原因=reason)
        return sent

    def monitor(self, detector, size):
        def can_navigate():
            return self.live() and not self.observe

        self.watch.reset()
        previous = None
        while not self.stop.is_set():
            if self.recheck.is_set():
                self.watch.reset()
                self.recheck.clear()
                previous = None
                self.game.reset()
            self.note_mode()
            frame = self.capture(size)
            native_frame = self.native_frame
            scene = self.read_scene(detector, frame, native_frame)
            if not self.connected or self.last_error is not None:
                event = "重连成功" if self.last_error is not None else "连接成功"
                self.log(event, 像素=self.screen_size, 页面=scene.kind)
                self.last_error = None
                self.connected = True
            stable = scene.stable_after(previous)
            previous = scene
            state = scene.kind
            message = "已连接，按 F8 开始。"
            issue = None
            if self.live():
                now = time.monotonic()
                focus = self.device.focused_app()
                in_game = focus == PACKAGE
                if in_game != self.game_focused:
                    self.game_focused = in_game
                    self.log("游戏前台", 状态="在前台" if in_game else "离开前台")
                recovery = self.game.update(focus, now, can_navigate,
                                            lambda at: self.session.game_exited(at, self.log))
                if not in_game:
                    previous = None
                    message = recovery
                elif scene.kind == "login_interrupted":
                    self.watch.reset()
                    message = "已在另一台设备登录，请手动重新登录。返回后继续监听。"
                    if stable and not self.observe:
                        self.session.game_exited(now, self.log, reason="另一台设备登录")
                elif wave := self.wave_step(detector, frame, size, scene, stable, now, can_navigate):
                    issue = wave if isinstance(wave, RecognitionWait) else None
                    state, message = "wave", self.watch.observe(issue, now, native_frame) or wave
                elif popup := self.game.startup_popup(
                    frame, size, now, can_navigate, in_activity=scene.kind not in {"unknown", "home"},
                    handled_by_activity=scene.kind in {"grouped_rewards", "daily_report", "day_card"},
                    allow_close_mark=self.wave is None or not self.wave.active,
                ):
                    previous = None
                    self.watch.reset()
                    message = popup
                else:
                    log = no_log if self.observe else self.log
                    if not stable:
                        # A first frame can identify the squad, but cannot authorize a click.
                        self.session.observe_detail(scene, log)
                    action, message = self.session.step(scene if stable else Scene("unknown"), now, log)
                    if action and not self.observe and not self.send(action, detector, size):
                        message = "画面有变化，重新核对。"
                        if self.native_frame is not native_frame:
                            message = RecognitionWait(message, frame=self.native_frame)
                    confirming = False
                    if scene.kind == "unknown":
                        if self.session.pending is None and not self.session.waiting_for_result_close(now):
                            issue = "总攻页面或控件待确认"
                    elif not stable:
                        issue = "总攻页面或控件待确认"
                        confirming = True
                    if not action and self.session.pending and now - self.session.sent_at >= 10:
                        issue = message
                        confirming = False
                    elif isinstance(message, RecognitionWait):
                        issue = message
                        confirming = False
                    hint = self.watch.observe(issue if self.live() else None, now, native_frame, confirming=confirming)
                    if hint:
                        message = hint
                    if self.observe:
                        message = "仅观察 · " + message
            else:
                self.game.reset()
                self.game_focused = None
            if not self.live() or not self.game_focused:
                self.watch.reset()
            self.status = Status(frame, state, message, self.session.count)
            if stable and state != "wave":
                self.note_scene(detector, frame, scene, time.monotonic())
            self.stop.wait(.3)

    def run(self):
        self.log("监听启动", 仅观察=self.observe)
        if self.game.framework_restarted:
            self.log("安卓系统进程重启", 状态="恢复总攻监听", 累计=self.session.count)
        try:
            self.reconnect()
        finally:
            self.log("监听停止", 累计=self.session.count)
            if self.diagnostics is not None:
                self.diagnostics.close()

    def reconnect(self):
        detector = None
        while not self.stop.is_set():
            ocr = None
            stage = "读取模拟器尺寸"
            try:
                self.note_mode()
                size = self.device.dimensions()
                if abs(size[0] / size[1] - SCREEN_SIZE[0] / SCREEN_SIZE[1]) > .008:
                    self.note_screen_size(size)
                    raise ValueError("请使用 9:20 竖屏分辨率，例如 1080×2400 或 720×1600。")
                stage = "启动 OCR 或识别模板"
                ocr = WindowsOcr(retry_empty=self.watch.probe)
                if detector is None:
                    detector = Detector(ocr)
                else:
                    detector.ocr = ocr
                stage = "读取画面、识别或发送操作"
                self.monitor(detector, size)
            except (OSError, ValueError, cv2.error) as exc:
                if isinstance(exc, AdbUnavailable) and self.live() and not self.observe:
                    self.game.connection_lost()
                message = str(exc).removesuffix("，请重新连接。").removesuffix("，已停止操作。")
                self.status = Status(self.status.frame, "unknown", f"自动重连 · {message}",
                                     self.session.count)
                reason = next((label for label in ("模拟器连接中断", "模拟器响应超时",
                                                    "模拟器截图无效或尺寸已变化", "请使用竖屏",
                                                    "请使用 9:20 竖屏分辨率") if label in message),
                              type(exc).__name__)
                error = stage, reason
                if not self.stop.is_set() and error != self.last_error:
                    disconnected = self.connected and reason in {"模拟器连接中断", "模拟器响应超时"}
                    self.log("连接中断" if disconnected else "重连等待", 阶段=stage, 原因=reason)
                    self.last_error = error
            finally:
                if ocr:
                    ocr.close()
            self.stop.wait(1)
