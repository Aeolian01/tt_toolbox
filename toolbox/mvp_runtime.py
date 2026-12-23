# SPDX-License-Identifier: GPL-3.0-only
"""Run the MVP gift task using the selected emulator's input gate."""
from dataclasses import dataclass, replace
from datetime import datetime
from math import dist
import threading
import time

import cv2

from .android import AdbUnavailable, PACKAGE
from .diagnostics import LocalLog
from .game import FAST_POPUP_RETRY, GameRecovery
from .mumu_capture import MuMuCapture
from .mvp import BEIJING, FINAL_RESULTS, PASSES, POLL_SECONDS, SETTLEMENT_TEXT, WEEK_SECONDS, Run
from .mvp_vision import Detector, SIZE
from .ocr import WindowsOcr
from .recognition import RecognitionWatch


ACTIONS_WAIT = 2.0
VISIT_WAIT = 18.0
SEARCH_RESULT_WAIT = 4.0
GIFT_FOCUS_WAIT = 1.5
RECEIPT_WAIT = 2.5
FAST_LEAD_SECONDS = 10
FAST_FRAME_DELAY = .08
RETURN_PAGES = {"settlement", "map", "chat", "profile", "visitor", "gift", "hall"}
SEARCH_PAGES = {"friends", "results"}
OWN_PAGES = SEARCH_PAGES | {"home"}
VISIT_PAGES = {"home", "friends", "editor", "results", "profile", "visitor"}
CAMP_STAGES = {"visitor", "retry_visit", "camp"}
RECEIPT_PAGES = FINAL_RESULTS | {"claim", "confirm_gift", "receipt"}


@dataclass(frozen=True)
class Status:
    frame: object = None
    phase: str = "等待画面"
    message: str = "准备连接模拟器。"
    count: int = 0
    total: int = 0


@dataclass(frozen=True)
class Input:
    point: tuple[int, int] | None = None
    uid: str | None = None
    next_stage: str | None = None
    claim: bool = False
    android_back: bool = False
    clear_uid: bool = False


class Journey:
    def __init__(self):
        self.reset()

    def reset(self):
        self.target = None
        self.stage = "start"
        self.changed_at = 0.
        self.last_marker_at = 0.
        self.can_go_back = False

    def bind(self, uid, tick):
        if uid != self.target:
            self.reset()
            self.target, self.changed_at = uid, tick

    def step(self, run, scene, tick):
        kind = scene.kind
        if self.stage == "return":
            if kind in OWN_PAGES:
                self.reset()
                if run.target is None:
                    return None, "已退出访客营地。"
                self.bind(run.target, tick)
            else:
                back = (scene.point if kind in {"editor", "receipt", "claimed"} else None) or scene.back
                if back:
                    return Input(back), "退出拜访，返回找朋友。"
                if self.can_go_back and tick - self.changed_at >= RECEIPT_WAIT:
                    return Input(android_back=True), "尝试退出领取画面。"
                return None, "退出拜访，返回找朋友。"
        uid = self.target
        if kind in FINAL_RESULTS and self.stage in {"gift", "receipt", "acknowledged"}:
            if kind != "claimed" or run.awaiting_receipt:
                self.can_go_back = run.awaiting_receipt
                run.finish_target(kind)
                self.stage, self.changed_at = "return", tick
                point = (scene.point or scene.back) if kind == "claimed" else None
                return (Input(point) if point else None, "已记录游戏回显。")
        if kind == "confirm_gift" and self.stage in {"gift", "receipt"} and run.awaiting_receipt:
            return Input(scene.point, next_stage="acknowledged"), "确认礼盒，等待「恭喜获得」。"
        if self.stage in {"receipt", "acknowledged"} and tick - self.changed_at >= RECEIPT_WAIT:
            run.finish_target("unconfirmed")
            self.stage, self.changed_at, self.can_go_back = "return", tick, True
            point = (scene.point if kind == "receipt" else None) or scene.back
            return (Input(point) if point else None, "暂未确认到账，退出后继续走访。")
        if kind == "home" and self.stage not in {"receipt", "acknowledged"}:
            self.stage = "start"
        if tick - self.changed_at > VISIT_WAIT:
            run.finish_target("unavailable")
            self.stage = "return"
            return None, "本次走访未核实可领结果，返回营地。"
        if kind == "home" and scene.point:
            return Input(scene.point, next_stage="search"), "打开找朋友。"
        if kind in SEARCH_PAGES and scene.search_button:
            if self.stage in {"start", "search"}:
                return Input((100, scene.search_button[1]), next_stage="typing"), "打开 UID 输入框。"
            if self.stage == "typed":
                if kind == "friends":
                    return Input(scene.search_button, next_stage="results"), "搜索已输入的 UID。"
                if scene.back:
                    return Input(scene.back, next_stage="search"), "清除尚未刷新的搜索结果。"
        if kind == "editor" and self.stage == "typing":
            if scene.uid_empty:
                return Input(uid=uid, next_stage="typed"), "输入目标 UID。"
            return Input(clear_uid=True), "清空上一位玩家的 UID。"
        if kind == "editor" and self.stage == "typed" and not scene.uid_empty:
            return Input(scene.point), "确认 UID 输入。"
        if kind in SEARCH_PAGES and self.stage == "results":
            if kind == "results" and scene.point:
                return Input(scene.point, next_stage="profile"), "打开该 UID 的玩家资料。"
            if tick - self.changed_at >= SEARCH_RESULT_WAIT:
                run.finish_target("unavailable")
                self.stage = "return"
                return None, "暂无该 UID 的搜索结果，继续走访。"
        if kind == "profile":
            if self.stage == "profile":
                return Input(scene.point, next_stage="visitor"), "拜访玩家营地。"
            # The visit button can move as the player's badges finish loading.
            if self.stage == "visitor" and tick - self.changed_at >= ACTIONS_WAIT:
                return Input(scene.point, next_stage="retry_visit"), "资料卡仍在，重新点击拜访。"
            if self.stage in {"visitor", "retry_visit"}:
                return None, "等待进入访客营地。"
        if kind == "visitor" and self.stage in CAMP_STAGES:
            if self.stage != "camp":
                self.stage, self.changed_at = "camp", tick
            # Only time out a blank camp. A late marker can still be tapped, and
            # a flash during the tap check must not consume its last chance.
            if scene.point:
                self.last_marker_at = tick
                return Input(scene.point, next_stage="gift"), "打开聚会厅上的礼盒标记。"
            if scene.back and tick - max(self.changed_at, self.last_marker_at) >= GIFT_FOCUS_WAIT:
                return Input(scene.back, next_stage="return"), "营地未发现礼盒，退出后继续走访。"
            return None, "等待游戏自动聚焦礼盒。"
        if kind == "claim" and self.stage == "gift" and not run.awaiting_receipt:
            return Input(scene.point, next_stage="receipt", claim=True), "选择祝福并等待领取回显。"
        if (kind == "visitor" and self.stage == "gift" and not scene.point and scene.back
                and tick - self.changed_at >= 3):
            return Input(scene.back, next_stage="return"), "礼盒未打开，已回到访客营地，继续走访。"
        if kind == "hall" and self.stage == "gift" and tick - self.changed_at >= 3:
            run.finish_target("unavailable")
            self.stage = "return"
            return None, "聚会厅暂无可确认的礼盒。"
        if kind == "editor" and self.stage == "start":
            return Input(scene.point), "关闭先前打开的 UID 输入框。"
        if kind in {"settlement", "map", "chat"} or (self.stage == "start" and kind in {
            "results", "profile", "visitor", "gift", "confirm_gift", "claim", "hall",
        }):
            return (Input(scene.back) if scene.back else None, "返回营地，准备拜访。")
        return None, "等待核对搜索结果、礼盒或领取回显。"


class Runtime:
    def __init__(self, device, data, *, observe=False, mumu=None):
        self.device, self.data, self.observe = device, data, observe
        self.mumu = mumu
        self.renderer = None
        self.enabled, self.stop = threading.Event(), threading.Event()
        self.uids = ()
        self.thread = threading.Thread(target=self.run, name="mvp-gift", daemon=True)
        self.watch = RecognitionWatch()
        self.game = GameRecovery(device)
        self.log = LocalLog(data / "logs" / "mvp.jsonl")
        self.pending_marker_uid = None
        self.status = Status()

    def begin(self, uids):
        self.uids = tuple(uids)
        self.enabled.set()

    def pause(self):
        self.enabled.clear()

    def disconnect(self):
        self.pause()
        self.stop.set()

    def allowed(self):
        return not self.observe and not self.stop.is_set() and self.enabled.is_set() and self.device.gate.enabled

    def camp_frame(self, size):
        # Sample more than one or two frames during auto-focus. All input guards
        # still use ADB, including the last check before leaving an empty camp.
        if self.mumu is not None:
            if self.renderer is None:
                self.renderer = MuMuCapture.open(self.device, self.mumu, size)
            if self.renderer is not None:
                self.device.verify_instance()
                image = self.renderer.capture()
                if image is not None and image[::16, ::16].any():
                    return image
                self.renderer.close()
                self.renderer = None
            self.mumu = None
        return self.device.screenshot(size, fast=True)

    def finish_marker_check(self, opened_scene=None):
        if self.pending_marker_uid is not None:
            self.log.write("礼盒入口复核", UID=self.pending_marker_uid,
                           结果="已打开" if opened_scene else "未确认打开", 回显=opened_scene)
            self.pending_marker_uid = None

    def send(self, action, scene, size, read, run):
        width, height = size

        def scale(point):
            return round(point[0] * width / SIZE[0]), round(point[1] * height / SIZE[1])

        marked = False

        def guard():
            nonlocal marked
            if not self.allowed() or not self.device.foreground():
                return False
            current = read(self.device.screenshot(size, fast=True))
            # Only ignore a moving marker when leaving an already finished visit.
            returning = scene.kind == "visitor" and action.point == scene.back and action.next_stage is None
            if (not same_scene(scene, current, check_point=not returning)
                    or not self.device.foreground() or not self.allowed()):
                return False
            if action.claim:
                if run.awaiting_receipt:
                    return False
                run.mark_submitted()
                marked = True
            return True

        cancelled = lambda: not self.allowed()
        if action.clear_uid:
            sent = self.device.clear_uid(cancelled, guard)
        elif action.uid is not None:
            sent = self.device.type_uid(action.uid, cancelled, guard)
        elif action.android_back:
            sent = self.device.press_back(cancelled, guard)
        elif action.point is not None:
            sent = self.device.tap(scale(action.point), cancelled, guard)
        else:
            return False
        if marked and not sent:
            run.undo_submission()
        if sent and action.next_stage == "return":
            run.finish_target("unavailable")
        if sent and action.next_stage == "gift" and scene.marker_scale is not None:
            self.pending_marker_uid = run.target
            self.log.write("点击营地礼盒", UID=run.target, 倍率=scene.marker_scale,
                           识别坐标=scene.point, 点击坐标=scale(action.point))
        return sent

    def monitor(self, detector, run, size):
        previous = last_action = None
        retry_at = 0.
        scheduled = False
        finishing = False
        journey = Journey()
        while not self.stop.is_set():
            if journey.stage in CAMP_STAGES and self.allowed():
                native = self.camp_frame(size)
            else:
                native = self.device.screenshot(size, fast=True)
            frame = cv2.resize(native, SIZE, interpolation=cv2.INTER_AREA)
            tick, now = time.monotonic(), time.time()
            fast = False
            looking_for_gift = self.allowed() and (run.target is not None or journey.stage == "return")
            resume_uid = run.target if journey.stage == "start" and run.awaiting_receipt else None
            gift_open = looking_for_gift and (
                resume_uid is not None or journey.stage in {"gift", "receipt", "acknowledged", "return"}
            )
            scene = detector.read(frame, looking_for_gift=looking_for_gift, gift_open=gift_open,
                                  handle_notices=self.allowed())
            phase, message = "夺金 MVP 红包", f"按 F8 等待夺金结算（{SETTLEMENT_TEXT}）。"
            if not self.allowed():
                previous = last_action = None
                scheduled = False
                finishing = False
                journey.reset()
                self.game.reset()
                self.watch.reset()
                if self.observe:
                    message = "仅观察 · " + message
                elif run.entry and run.entry.complete:
                    message = "本期任务已完成。"
            elif (focus := self.device.focused_app()) != PACKAGE:
                previous = None
                message = self.game.update(focus, tick, self.allowed, lambda _: journey.reset())
            else:
                self.game.update(focus, tick, self.allowed, lambda _: journey.reset())
                if (self.pending_marker_uid is not None and self.pending_marker_uid == journey.target
                        and journey.stage == "gift"
                        and scene.kind in {"claim", "confirm_gift", "claimed", "receipt", "empty", "expired", "already"}):
                    self.finish_marker_check(scene.kind)
                stable = same_scene(previous, scene)
                if not scheduled or (not finishing and now >= run.entry.end + WEEK_SECONDS):
                    run.schedule(now)
                    scheduled = True
                fast = -FAST_LEAD_SECONDS <= now - run.entry.end < POLL_SECONDS
                if journey.stage != "return" or scene.kind in OWN_PAGES:
                    before = run.entry
                    target = run.target
                    visiting = journey.stage != "return" and (
                        target is not None and journey.target == target
                        or (run.awaiting_receipt and scene.kind != "home")
                    )
                    run.advance(now, self.uids, visiting=visiting)
                    if target and journey.target == target and target not in self.uids:
                        journey.stage, journey.changed_at = "return", tick
                    if before and not before.complete and run.entry.complete:
                        finishing = True
                entry = run.entry
                action = None
                popup_enabled = (scene.kind == "unknown"
                                 and journey.stage not in CAMP_STAGES
                                 and journey.stage not in {"gift", "receipt", "acknowledged"}
                                 and (fast or journey.stage == "return" or (journey.stage == "start" and not run.target)))
                popup = self.game.startup_popup(native, size, tick, self.allowed, in_activity=False,
                                                handled_by_activity=not popup_enabled, quick=fast)
                if popup or scene.kind == "notice":
                    if journey.target is not None:
                        journey.changed_at = tick
                    phase = "处理游戏弹窗"
                    message = popup or f"正在核对「{scene.notice}」的关闭位置。"
                    if scene.kind == "notice" and stable and scene.back:
                        action = Input(scene.back)
                        message = f"关闭「{scene.notice}」。"
                elif journey.stage == "return" or run.target:
                    if journey.stage != "return":
                        journey.bind(run.target, tick)
                        if resume_uid == run.target and run.awaiting_receipt and scene.kind in RECEIPT_PAGES:
                            journey.stage, journey.changed_at = "receipt", tick
                    phase = f"走访 UID {journey.target}" if journey.target else phase
                    receipt = (scene.kind == "claimed" and run.awaiting_receipt
                               and journey.stage in {"gift", "receipt", "acknowledged"})
                    # The input guard captures a second frame before sending navigation.
                    navigation = scene.kind in VISIT_PAGES or (journey.stage == "return" and scene.back)
                    if stable or receipt or navigation:
                        action, message = journey.step(run, scene, tick)
                    else:
                        message = "正在复核访客画面。"
                elif finishing:
                    if scene.kind in OWN_PAGES and stable:
                        self.pause()
                        self.device.gate.set(False)
                        message = "本期任务已完成。"
                    elif stable and scene.back:
                        action, message = Input(scene.back), "退出拜访，结束本期任务。"
                    else:
                        message = "本期任务已完成，正在退出拜访。"
                elif entry and not entry.complete and now >= entry.end:
                    after = entry.end + PASSES[max(0, entry.pass_index) + 1]
                    message = f"等待下一轮补查 · 北京时间 {datetime.fromtimestamp(after, BEIJING):%H:%M:%S}。"
                    if stable and scene.back and scene.kind in RETURN_PAGES:
                        action = Input(scene.back)
                else:
                    if stable and scene.back and scene.kind in RETURN_PAGES:
                        action = Input(scene.back)
                    message = f"等待夺金结算 · 北京时间 {datetime.fromtimestamp(entry.end, BEIJING):%m-%d %H:%M}。"

                issue = message if scene.kind == "unknown" and not popup else None
                sample = native
                action_key = (action, scene.kind, scene.notice)
                if action is not None and (action_key != last_action or tick >= retry_at):
                    def read(image):
                        nonlocal sample
                        if action.next_stage == "return":
                            sample = image
                        canvas = cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)
                        return detector.read(canvas, looking_for_gift=looking_for_gift, gift_open=gift_open,
                                             handle_notices=self.allowed())

                    delay = FAST_POPUP_RETRY if fast and scene.kind == "notice" else ACTIONS_WAIT
                    last_action, retry_at = action_key, tick + delay
                    if self.send(action, scene, size, read, run):
                        journey.changed_at = time.monotonic()
                        if action.next_stage:
                            journey.stage = action.next_stage
                        if action.next_stage == "return":
                            issue = message
                        if action.android_back:
                            journey.can_go_back = False
                    elif action.next_stage in {"gift", "return"}:
                        last_action = None
                        journey.last_marker_at = tick
                        if self.allowed():
                            issue = "礼盒复核时画面变化，继续识别。"
                    previous = None
                else:
                    previous = None if popup else scene
                message = self.watch.observe(issue, tick, sample) or message
            if journey.stage != "gift" or journey.target != self.pending_marker_uid:
                self.finish_marker_check()
            total = len(self.uids or (run.entry.uids if run.entry else ()))
            self.status = Status(frame, phase, message, run.count, total)
            active_visit = self.allowed() and (run.target is not None or journey.stage == "return")
            self.stop.wait(FAST_FRAME_DELAY if fast or active_visit else .65)

    def run(self):
        state = None
        try:
            while not self.stop.is_set():
                ocr = None
                try:
                    size = self.device.dimensions()
                    if abs(size[0] / size[1] - SIZE[0] / SIZE[1]) > .008:
                        raise ValueError("请使用 9:20 竖屏分辨率，例如 1080×2400 或 720×1600。")
                    if state is None:
                        state = Run(self.data / "mvp-periods.json", self.device.instance, self.log.write)
                    ocr = WindowsOcr(retry_empty=self.watch.probe)
                    self.monitor(Detector(ocr), state, size)
                except (OSError, ValueError, cv2.error) as exc:
                    if isinstance(exc, AdbUnavailable) and self.enabled.is_set():
                        self.game.connection_lost()
                    self.status = replace(self.status, message=f"红包任务等待恢复 · {exc}")
                    self.stop.wait(1)
                finally:
                    self.finish_marker_check()
                    if self.renderer is not None:
                        self.renderer.close()
                        self.renderer = None
                    if ocr is not None:
                        ocr.close()
        finally:
            self.log.close()


def same_scene(first, second, *, check_point=True):
    if first is None:
        return False
    if (first.kind, first.notice, first.uid_empty) != (second.kind, second.notice, second.uid_empty):
        return False
    points = [(first.back, second.back), (first.search_button, second.search_button)]
    if check_point:
        points.append((first.point, second.point))
    return all((a is None and b is None) or (a is not None and b is not None and dist(a, b) <= 5)
               for a, b in points)
