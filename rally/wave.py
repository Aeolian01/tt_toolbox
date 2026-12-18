# SPDX-License-Identifier: GPL-3.0-only
"""Temporarily hand the rally worker's input over to Stink Wave."""
from threading import Event

from toolbox.wave import Action, Detector, Run, beijing_now, slot_at
from toolbox.wave_runtime import Actions, Immediate


class Trip:
    def __init__(self, device, path, log, clock=None):
        self.device, self.path, self.log = device, path, log
        self.clock = clock or beijing_now
        self.enabled = Event()
        self.actions = Actions(device, self.clock, log)
        self.immediate = Immediate()
        self.run = self.detector = None
        self.active = False
        self.previous = self.last_action = None
        self.retry_at = 0.

    def configure(self, enabled):
        if enabled:
            self.enabled.set()
        else:
            self.enabled.clear()

    def step(self, frame, size, now, rally_kind, read_rally, allowed, *, safe, rally_priority=False,
             handle_popup=None):
        enabled = self.enabled.is_set()
        if not enabled and not self.active and self.immediate.request is None:
            return None
        if self.run is None:
            try:
                self.run = Run(self.path, self.device.instance, self.log)
                self.detector = Detector()
            except (OSError, ValueError) as exc:
                self.run = None
                self.configure(False)
                if request := self.immediate.request:
                    self.immediate.finish(request, f"臭潮挂机暂不可用 · {exc}")
                self.log("臭潮挂机暂不可用", 原因=str(exc))
                return f"臭潮挂机暂不可用 · {exc}"
        run = self.run
        wall = self.clock()
        request = self.immediate.check(run, wall, now)
        enabled = enabled and self.immediate.request is None
        slot = request.slot if request else slot_at(wall)
        due = (enabled or request is not None) and run.can_submit(slot)

        def read(image):
            return self.detector.read(image, read_rally(image).kind)

        if not self.active and not run.pending:
            if not due or (not safe and rally_kind not in {"unknown", "grouped_rewards"}):
                return None
        scene = self.detector.read(frame, rally_kind)
        if rally_priority and scene.kind in {"unknown", "rally-chat", "rally-map"}:
            self.previous = None
            return None
        if handle_popup is not None and rally_kind != "grouped_rewards":
            popup = handle_popup(frame, size, now, allowed,
                                 in_activity=scene.kind not in {"unknown", "camp", "candy"}, allow_close_mark=True)
            if popup:
                self.previous = None
                return popup
        on_rally = scene.kind in {"rally-chat", "rally-map"}
        if not self.active:
            # A fresh manual request may arrive after reconnecting on the difficulty screen.
            resume_prepare = request is not None and scene.kind in {"prepare", "difficulty", "ready"}
            if run.pending:
                if on_rally or scene.kind == "unknown":
                    if on_rally and request:
                        if run.exhausted:
                            run.returned()
                            self.immediate.completed(request, run)
                        else:
                            self.immediate.finish(request, f"{request.slot:%H:%M} 场次已有匹配记录。")
                    return None
            elif not resume_prepare and scene.kind != "no_attempts" and (
                not safe or scene.kind not in {"camp", "candy", "rally-chat"} or (on_rally and scene.back is None)
            ):
                return None
            self.active = True
            self.previous = self.last_action = None
            self.log("暂离总攻，处理立即臭潮" if request else "暂离总攻，处理定时臭潮")

        if not due and not run.pending and not run.visit:
            self.active = False
            return None
        if scene != self.previous:
            self.previous = scene
            return "正在复核臭潮切换画面。"
        if on_rally:
            if not due or run.pending:
                self.active = False
                return None
            action = Action("back", scene.back, scene, slot, manual=request is not None) if scene.back else None
            message = "退出夺金，前往臭潮。" if action else "等待识别夺金的关闭位置。"
        else:
            pending = run.pending
            action, message = run.step(scene, wall, now, start=due and not pending and request is None,
                                       manual_slot=request.slot if due and request else None)
            if request and pending and not run.pending:
                self.immediate.completed(request, run)
            if scene.kind == "camp" and not run.pending and (pending or not due):
                self.active = False
                self.log("臭潮流程结束，恢复总攻监听")
                return "已回到营地，继续监听总攻。"

        if action is not None and (action != self.last_action or now >= self.retry_at):
            self.last_action, self.retry_at = action, now + 2

            def can_send():
                if not allowed():
                    return False
                if action.manual:
                    return self.immediate.valid(request)
                return action.slot is None or self.enabled.is_set()

            if not self.actions.send(action, read, run, size, now, can_send):
                self.previous = None
                return "画面、开关或匹配时间已变化，正在重新核对。"
        return message
