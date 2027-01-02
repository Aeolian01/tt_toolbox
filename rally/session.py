# SPDX-License-Identifier: GPL-3.0-only
"""Track submitted applications separately from navigating between screens."""
from dataclasses import dataclass, replace

from toolbox.recognition import RecognitionWait
from .diagnostics import no_log
from .vision import DETAILS, RESULT_TARGETS, DetailKey, Invite, Scene

NAVIGATION_DESTINATIONS = {
    "open_gold": {"map", "chat", "chat_channels"}, "open_chat": {"chat", "chat_channels"},
    "close_chat": {"map", "home"}, "expand_channels": {"chat", "chat_channels"},
    "switch_faction": {"chat"}, "inspect": DETAILS | {"list"},
    "back": {"map", "chat", "chat_channels", "list"},
    "close_list": {"map", "chat", "chat_channels"},
}
MAX_EMPTY_SCROLLS = 4
LIST_RECHECKS = 2
MAX_CHANNEL_SCROLLS = 8
RESULT_RETRY_DELAY = 5
FAILURE_RETRY_DELAY = 2


@dataclass(frozen=True)
class Action:
    kind: str
    source: str
    point: tuple[int, int]
    invite: Invite | None = None
    swipe_to: tuple[int, int] | None = None
    viewport: tuple[tuple[str, int], ...] | None = None
    list_buttons: tuple[tuple[Invite, ...], frozenset[str]] | None = None
    detail_key: DetailKey | None = None
    retry: bool = False
    invite_key: str | None = None
    day_heading: str = ""
    group_progress: tuple[int, int] | None = None

    @property
    def submits(self):
        return self.kind == "apply" or (
            self.kind == "select" and self.invite is not None and self.invite.can_submit)

    def valid_for(self, scene: Scene):
        return (scene.kind == self.source and (self.invite is None or self.invite in scene.invites)
                and (self.viewport is None or self.kind == "scroll_channels"
                     or self.viewport == (scene.faction_row if self.kind == "switch_faction" else scene.viewport))
                and (self.list_buttons is None or self.list_buttons == (scene.invites, scene.uncertain))
                and (self.kind != "apply" or scene.allows_detail(self.detail_key, retry=self.retry)
                     and scene.confirms_participate_at(self.point))
                and (self.kind not in {"open_gold", "open_chat", "open_all", "open_group"}
                     or self.point == scene.action_point and self.group_progress == scene.group_progress)
                and (self.kind != "confirm_group" or self.point == scene.close)
                and (self.kind != "switch_faction" or self.point == scene.faction_channel)
                and (self.kind not in {"close_chat", "expand_channels", "scroll_channels"}
                     or scene.faction_channel is None)
                and (self.kind != "close_chat" or self.point == scene.close)
                and (self.kind != "expand_channels" or self.point == scene.action_point)
                and (self.kind != "scroll_channels" or scene.action_point is None)
                and (self.kind not in {"back", "close_list", "uncover_result"} or self.point == scene.close)
                and (self.kind != "dismiss_result" or self.day_heading == scene.day_heading
                     and scene.confirms_result_at(self.point)))


class Session:
    def __init__(self):
        self.target = None
        self.target_detail_key = None
        self.pending = None
        self.sent_at = 0.0
        self.wait_logged = False
        self.skipped = {}
        self.count = 0
        self.list_origin = None
        self.reset_result()
        self.reset_list_scan()
        self.reset_channel_scan()

    def reset_list_scan(self):
        self.scanning_up = True
        self.list_exhausted = False
        self.empty_scrolls = 0
        self.list_recheck = None
        self.list_reads = 0

    def reset_channel_scan(self):
        self.tried_map_chat = False
        self.channel_toward_top = True
        self.channel_scrolls = 0
        self.channel_retry_at = None

    @property
    def last_group(self):
        return self.group_progress is not None and self.group_progress[1] - self.group_progress[0] <= 5

    def finish_result(self, state, now, log):
        if (self.result_back_at is not None and self.pending is not None
                and self.pending.kind == "inspect" and state in {"map", "chat", "chat_channels"}):
            # We deliberately closed the squad. Recheck the invitation without a failed-open cooldown.
            self.pending = None
            self.target = None
            self.target_detail_key = None
            self.list_origin = None
        elif self.pending is not None:
            self.sent_at += now - self.result_since
        if self.result_sent_at is not None:
            log("结算弹窗", 状态="已关闭，恢复监听", 页面=state)
        self.reset_result()

    def reset_result(self):
        self.result_since = None
        self.result_source = None
        self.result_sent_at = None
        self.result_back_at = None
        self.rewards_opened = False
        self.group_progress = None

    def waiting_for_result_close(self, now):
        if self.result_sent_at is None:
            return False
        # Several rallies on the same tile can give identical failure prompts in succession.
        delay = FAILURE_RETRY_DELAY if self.result_source[0] == "rally_failure" else RESULT_RETRY_DELAY
        return now - self.result_sent_at < delay

    def game_exited(self, now, log=no_log, *, reason="游戏退出"):
        if self.pending and self.pending.submits:
            log("申请", 场次=self.target, 结果="未确认", 原因=reason,
                页面=self.pending.source)
        if self.pending and self.pending.kind == "select" and self.pending.invite.can_submit:
            self.skipped[self.target] = now + 360
        self.pending = None
        self.target = None
        self.target_detail_key = None
        self.list_origin = None
        self.reset_result()
        self.reset_list_scan()
        self.reset_channel_scan()

    def record(self, action, now):
        if action.kind == "open_group":
            self.group_progress = action.group_progress
            return
        if action.kind in {"open_all", "confirm_group"}:
            self.rewards_opened = True
            self.group_progress = None
            return
        if action.kind == "dismiss_result":
            self.result_source = (action.source, action.day_heading)
            self.result_sent_at = now
            return
        if action.kind == "uncover_result":
            self.result_back_at = now
            return
        self.pending = action
        self.sent_at = now
        self.wait_logged = False
        if action.kind in ("inspect", "select"):
            self.target = action.invite.key
            self.target_detail_key = None
            if action.kind == "inspect":
                self.list_origin = self.target
                self.reset_list_scan()
            else:
                self.empty_scrolls = 0
        elif action.kind == "apply":
            self.skipped[self.target] = now + 360
        elif action.kind == "scroll_list":
            self.empty_scrolls += 1
            self.list_recheck = None
            self.list_reads = 0
        elif action.kind in {"close_chat", "open_chat"}:
            self.tried_map_chat = True
        elif action.kind in {"scroll_channels", "expand_channels"}:
            self.channel_scrolls += 1

    def retry_submission(self, pending, scene):
        if pending.retry:
            return None
        if pending.kind == "apply":
            if pending.invite_key != self.target:
                return None
            if scene.action_point is not None:
                retry = replace(pending, point=scene.action_point, retry=True)
                if retry.valid_for(scene):
                    return retry
        if scene.kind == "list" and self.target not in scene.applied and self.target not in scene.uncertain:
            for invite in scene.invites:
                if invite.key == self.target and invite.can_submit:
                    return Action("select", "list", invite.point, invite, retry=True)
        return None

    def observe_detail(self, scene, log=no_log):
        current = scene.detail_key
        if self.target is None or current is None:
            return
        previous = self.target_detail_key
        if previous is None:
            self.target_detail_key = current
        elif previous.conflicts_with(current):
            log("场次变化", 场次=self.target, 原因="小队信息已变化，返回重新匹配邀请")
            self.target = None
            self.target_detail_key = None
            self.pending = None
        elif previous.member_name is None or previous.level is None:
            # Keep the first readable value even when a later frame hides it.
            self.target_detail_key = DetailKey(previous.member_name or current.member_name,
                                               current.level if previous.level is None else previous.level)

    def step(self, scene, now, log=no_log):
        self.observe_detail(scene, log)
        state = scene.kind
        if state in RESULT_TARGETS or state in {
            "grouped_rewards", "result_wait", "result_covered", "rally_failure_wait",
        }:
            if self.result_since is None:
                self.result_since = now
            if state == "grouped_rewards":
                if self.rewards_opened:
                    return None, "等待扭蛋奖励弹窗关闭。"
                if scene.close and self.last_group:
                    return Action("confirm_group", state, scene.close), "确认最后一组扭蛋奖励。"
                if scene.action_point is None:
                    return None, RecognitionWait("正在核对扭蛋奖励按钮。")
                if scene.group_progress:
                    opened, total = scene.group_progress
                    if self.group_progress and (total != self.group_progress[1] or opened <= self.group_progress[0]):
                        return None, RecognitionWait("等待扭蛋开启进度更新。")
                    action = Action("open_group", state, scene.action_point, group_progress=scene.group_progress)
                    return action, f"扭蛋已开 {opened}/{total}，再开一组。"
                return Action("open_all", state, scene.action_point), "开启全部扭蛋奖励。"
            if state == "result_covered":
                if scene.close is not None and (
                    self.result_back_at is None or now - self.result_back_at >= RESULT_RETRY_DELAY
                ):
                    return Action("uncover_result", state, scene.close), "关闭遮挡结算的总攻详情。"
                return None, "等待总攻详情关闭。"
            if state in RESULT_TARGETS:
                target = RESULT_TARGETS[state]
                if scene.close is None:
                    return None, RecognitionWait(f"正在核对{target}。")
                self.rewards_opened = False
                self.group_progress = None
                retry = self.result_source == (state, scene.day_heading)
                if retry and self.waiting_for_result_close(now):
                    return None, f"等待弹窗关闭，已点{target}。"
                return Action("dismiss_result", state, scene.close, retry=retry,
                              day_heading=scene.day_heading), f"点击{target}。"
            if self.result_sent_at is not None:
                return None, "已点确定，等待总攻结果关闭。"
            return None, RecognitionWait("正在复核总攻结果和确定按钮。")
        if self.result_since is not None:
            if state == "unknown":
                return None, "等待总攻结果关闭后的画面。"
            self.finish_result(state, now, log)
        self.skipped = {key: expiry for key, expiry in self.skipped.items() if expiry > now}
        if self.pending is not None:
            pending = self.pending
            action = pending.kind
            elapsed = now - self.sent_at
            if pending.submits and elapsed >= 10 and state == "unknown" and not self.wait_logged:
                log("申请", 场次=self.target, 结果="仍待确认", 页面=state,
                    原因="暂时无法核实游戏画面")
                self.wait_logged = True
            confirmed_in_list = state == "list" and self.target in scene.applied
            if action == "apply":
                if state == "applied" or confirmed_in_list:
                    self.count += 1
                    log("申请", 场次=self.target, 结果="已确认", 页面=state, 累计=self.count)
                elif elapsed < 10 or state == "unknown":
                    return None, "等待确认参与结果。"
                else:
                    if retry := self.retry_submission(pending, scene):
                        return retry, "申请回显超时，重新核对同一场总攻。"
                    log("申请", 场次=self.target, 结果="未确认", 页面=state,
                        原因="等待游戏回显超时")
            elif action == "select":
                if confirmed_in_list or state == "applied":
                    if pending.invite.can_submit:
                        self.count += 1
                        log("申请", 场次=self.target, 结果="已确认", 页面=state, 累计=self.count)
                    else:
                        log("跳过", 场次=self.target, 页面=state, 原因="已申请或已参与")
                    self.skipped[self.target] = now + 360
                elif state not in DETAILS:
                    if elapsed < 10 or state == "unknown":
                        return None, "等待选中场次的详情或申请结果。"
                    if pending.submits:
                        if retry := self.retry_submission(pending, scene):
                            return retry, "申请回显超时，重新核对同一场总攻。"
                        log("申请", 场次=self.target, 结果="未确认", 页面=state,
                            原因="等待游戏回显超时")
                    else:
                        log("跳过", 场次=self.target, 页面=state, 原因="未打开场次详情")
                    self.skipped[self.target] = now + (360 if pending.invite.can_submit else 15)
                    self.target = None
            elif action == "scroll_list":
                if elapsed < 1.3 or state == "unknown":
                    return None, "等待总攻列表滚动完成。"
                if state == "list" and scene.viewport == pending.viewport:
                    self.list_exhausted = not self.scanning_up
                    self.scanning_up = False
            elif action == "expand_channels":
                if state == "unknown" or state == "chat_channels" and elapsed < 1.3:
                    return None, "等待频道列表展开。"
            elif action == "scroll_channels":
                if elapsed < 1.3 or state == "unknown":
                    return None, "等待左侧频道列表滚动完成。"
                if state == "chat_channels" and scene.viewport == pending.viewport:
                    if not self.channel_toward_top:
                        self.channel_scrolls = MAX_CHANNEL_SCROLLS
                    self.channel_toward_top = False
            elif state not in NAVIGATION_DESTINATIONS[action]:
                if elapsed < 4 or state == "unknown":
                    return None, "等待界面切换。"
                if action == "inspect":
                    log("跳过", 场次=self.target, 页面=state, 原因="未打开场次或总攻列表")
                    self.skipped[self.target] = now + 8
                    self.target = None
            elif action == "close_list":
                self.list_origin = None
                self.reset_list_scan()
            self.pending = None

        if state == "home" and scene.action_point is not None:
            return Action("open_gold", state, scene.action_point), "打开营地底部的夺金入口。"
        if state == "map" and scene.action_point is not None:
            self.target = None
            return Action("open_chat", state, scene.action_point), "打开夺金聊天。"
        if state == "chat_channels":
            if scene.faction_channel is not None:
                return (Action("switch_faction", state, scene.faction_channel, viewport=scene.faction_row),
                        "切换到势力频道。")
            # Opening chat from the map normally selects our faction. Try it only once
            # before searching the sidebar, even if the map restores the previous tab.
            if scene.close is not None and not self.tried_map_chat:
                return Action("close_chat", state, scene.close), "关闭当前聊天，从夺金地图重新进入。"
            if self.channel_scrolls >= MAX_CHANNEL_SCROLLS:
                if self.channel_retry_at is None:
                    self.channel_retry_at = now + 12
                if now < self.channel_retry_at:
                    return None, RecognitionWait("左侧未找到势力频道，稍后重试。")
                self.reset_channel_scan()
            if scene.action_point is not None:
                return Action("expand_channels", state, scene.action_point), "展开左侧频道列表。"
            upper, lower = (47, 206), (47, 565)
            start, end = (upper, lower) if self.channel_toward_top else (lower, upper)
            return (Action("scroll_channels", state, start, swipe_to=end, viewport=scene.viewport),
                    "滑动左侧列表，查找势力频道。")
        if state == "chat":
            self.reset_channel_scan()
            self.target = None
            for invite in scene.invites:
                if invite.key not in self.skipped:
                    return Action("inspect", state, invite.point, invite), "打开最新可参与总攻。"
                log("跳过", 场次=invite.key, 页面=state, 原因="重复或冷却中")
            return None, "等待势力聊天里的新总攻。"
        if state == "list":
            self.target = None
            for invite in scene.invites:
                if invite.key not in self.skipped:
                    return Action("select", state, invite.point, invite), "处理列表里的可参与场次。"
                log("跳过", 场次=invite.key, 页面=state, 原因="重复或冷却中")
            if scene.uncertain:
                fingerprint = (scene.viewport, scene.uncertain)
                if fingerprint != self.list_recheck:
                    self.list_recheck, self.list_reads = fingerprint, 0
                if self.list_reads < LIST_RECHECKS:
                    self.list_reads += 1
                    return None, RecognitionWait("正在重新识别绿色参与按钮。")
            if self.list_exhausted or self.empty_scrolls >= MAX_EMPTY_SCROLLS:
                if scene.close is None:
                    return None, RecognitionWait("等待确认总攻列表的关闭按钮。")
                if self.list_origin is not None:
                    reason = "到达列表边界" if self.list_exhausted else "连续滑动未找到可参与场次"
                    log("跳过", 场次=self.list_origin, 页面=state, 原因=reason,
                        滑动次数=self.empty_scrolls)
                    self.skipped[self.list_origin] = now + 15
                return Action("close_list", state, scene.close, viewport=scene.viewport,
                              list_buttons=(scene.invites, scene.uncertain)), "关闭总攻列表，继续监听。"
            upper, lower = (216, 405), (216, 806)
            start, end = (upper, lower) if self.scanning_up else (lower, upper)
            return Action("scroll_list", state, start, swipe_to=end, viewport=scene.viewport,
                          list_buttons=(scene.invites, scene.uncertain)), "查找列表里的其他场次。"
        if state in DETAILS:
            if state == "eligible" and self.target is not None and self.target not in self.skipped:
                if scene.action_point is None:
                    return None, RecognitionWait("等待确认参与按钮的位置。")
                if not scene.allows_detail(self.target_detail_key):
                    return None, RecognitionWait("等待确认当前总攻场次。")
                return Action("apply", state, scene.action_point, detail_key=self.target_detail_key,
                              invite_key=self.target), "申请参与总攻。"
            if self.target is not None and self.target not in self.skipped:
                if state == "detail" and now - self.sent_at < 7:
                    return None, "重新核对详情页的参与条件。"
                reason = ("已申请或已参与" if state == "applied"
                          else scene.detail_reason or "参与条件未核实")
                log("跳过", 场次=self.target, 页面=state, 原因=reason)
                self.skipped[self.target] = now + (360 if state == "applied" else 15)
            if scene.close is not None:
                return Action("back", state, scene.close), "返回，继续寻找总攻。"
            return None, RecognitionWait("等待确认返回按钮的位置。")
        return None, "重新识别画面。请保持在夺金地图或势力聊天。"
