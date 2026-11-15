# SPDX-License-Identifier: GPL-3.0-only
"""Track submitted applications separately from navigating between screens."""
from dataclasses import dataclass

from .vision import DETAILS, Invite, Scene

NAVIGATION_DESTINATIONS = {
    "open_gold": {"map", "chat"}, "open_chat": {"chat"}, "inspect": DETAILS | {"list"},
    "back": {"map", "chat", "list"}, "close_list": {"map", "chat"},
}


@dataclass(frozen=True)
class Action:
    kind: str
    source: str
    point: tuple[int, int]
    invite: Invite | None = None
    swipe_to: tuple[int, int] | None = None
    viewport: tuple[tuple[str, int], ...] | None = None

    def valid_for(self, scene: Scene):
        return (scene.kind == self.source and (self.invite is None or self.invite in scene.invites)
                and (self.viewport is None or self.viewport == scene.viewport)
                and (self.kind != "close_list" or self.point == scene.close))


class Session:
    def __init__(self):
        self.target = None
        self.pending = None
        self.sent_at = 0.0
        self.skipped = {}
        self.count = 0
        self.list_origin = None
        self.scanning_up = True
        self.list_exhausted = False

    def game_exited(self, now):
        if self.pending and self.pending.kind == "select" and self.pending.invite.can_submit:
            self.skipped[self.target] = now + 360
        self.pending = None
        self.target = None
        self.list_origin = None
        self.scanning_up = True
        self.list_exhausted = False

    def record(self, action, now):
        self.pending = action
        self.sent_at = now
        if action.kind in ("inspect", "select"):
            self.target = action.invite.key
            if action.kind == "inspect":
                self.list_origin = self.target
                self.scanning_up = True
                self.list_exhausted = False
        elif action.kind == "apply":
            self.skipped[self.target] = now + 360

    def step(self, scene, now):
        state = scene.kind
        self.skipped = {key: expiry for key, expiry in self.skipped.items() if expiry > now}
        if self.pending is not None:
            pending = self.pending
            action = pending.kind
            elapsed = now - self.sent_at
            confirmed_in_list = state == "list" and self.target in scene.applied
            if action == "apply":
                if state == "applied" or confirmed_in_list:
                    self.count += 1
                elif elapsed < 10 or state == "unknown":
                    return None, "等待确认参与结果。"
            elif action == "select":
                if confirmed_in_list or state == "applied":
                    if pending.invite.can_submit:
                        self.count += 1
                    self.skipped[self.target] = now + 360
                elif state not in DETAILS:
                    if elapsed < 10 or state == "unknown":
                        return None, "等待选中场次的详情或申请结果。"
                    self.skipped[self.target] = now + (360 if pending.invite.can_submit else 15)
                    self.target = None
            elif action == "scroll_list":
                if elapsed < 1.3 or state == "unknown":
                    return None, "等待总攻列表滚动完成。"
                if state == "list" and scene.viewport == pending.viewport:
                    self.list_exhausted = not self.scanning_up
                    self.scanning_up = False
            elif state not in NAVIGATION_DESTINATIONS[action]:
                if elapsed < 4 or state == "unknown":
                    return None, "等待界面切换。"
                if action == "inspect":
                    self.skipped[self.target] = now + 8
                    self.target = None
            elif action == "close_list":
                self.list_origin = None
                self.scanning_up = True
                self.list_exhausted = False
            self.pending = None

        if state == "home":
            return Action("open_gold", state, (216, 914)), "打开营地底部的夺金入口。"
        if state == "map":
            self.target = None
            return Action("open_chat", state, (403, 788)), "打开势力聊天。"
        if state == "chat":
            self.target = None
            for invite in scene.invites:
                if invite.key not in self.skipped:
                    return Action("inspect", state, invite.point, invite), "打开最新可参与总攻。"
            return None, "等待势力聊天里的新总攻。"
        if state == "list":
            self.target = None
            for invite in scene.invites:
                if invite.key not in self.skipped:
                    return Action("select", state, invite.point, invite), "处理列表里的可参与场次。"
            if self.list_exhausted:
                if self.list_origin is not None:
                    self.skipped[self.list_origin] = now + 15
                return Action("close_list", state, scene.close), "关闭总攻列表，继续监听。"
            upper, lower = (216, 405), (216, 806)
            start, end = (upper, lower) if self.scanning_up else (lower, upper)
            return Action("scroll_list", state, start, swipe_to=end, viewport=scene.viewport), "查找列表里的其他场次。"
        if state in DETAILS:
            if state == "eligible" and self.target is not None and self.target not in self.skipped:
                return Action("apply", state, (247, 913)), "申请参与总攻。"
            if self.target is not None and self.target not in self.skipped:
                if state == "detail" and now - self.sent_at < 7:
                    return None, "重新核对详情页的参与条件。"
                self.skipped[self.target] = now + (360 if state == "applied" else 15)
            return Action("back", state, (33, 915)), "返回，继续寻找总攻。"
        return None, "重新识别画面。请保持在夺金地图或势力聊天。"
