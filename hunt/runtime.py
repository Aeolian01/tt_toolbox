# SPDX-License-Identifier: GPL-3.0-only
"""One verified input at a time, with the reservation saved before ADB."""
from dataclasses import replace
from math import dist
from time import time

from toolbox.recognition import RecognitionWait
from . import HUNT_MULTIPLIERS
from .session import ACTION_TIMEOUT, BALANCE_WAIT, ENTRY_ACTIONS, LOW_BALANCE_BLOCK, RAGE_INTERVAL


class Controller:
    def __init__(self, ledger, session, diagnostics=None):
        self.ledger = ledger
        self.session = session
        self.diagnostics = diagnostics
        self.previous = None
        self.stable = None
        self.latest_balance_at = None
        self.balance_review = None
        self.checked_low_balance = None

    def disconnected(self):
        self.previous = None
        self.stable = None
        self.balance_review = None
        self.checked_low_balance = None

    def update(self, reading):
        stable = reading.stable_with(self.previous)
        self.previous = reading
        scene = stable.scene
        sampled_at = stable.balance_captured_at
        if (sampled_at is not None
                and (scene.screen == "lobby" or scene.hunt_arena
                     or scene.screen == "reward" and scene.multiplier in HUNT_MULTIPLIERS)
                and (scene.coins is not None or scene.coins_quantized is not None)):
            if self.latest_balance_at is not None and sampled_at < self.latest_balance_at:
                # The video can confirm the current target using an older screenshot's balance.
                stable = replace(stable, scene=replace(scene, coins=None, coins_quantized=None,
                                                       coins_abbreviated=None))
            else:
                self.latest_balance_at = sampled_at
        self.stable = stable
        if stable.scene.screen != "arena" or stable.scene.coins != self.checked_low_balance:
            self.checked_low_balance = None
        return stable

    def reconcile(self, reading, now=None):
        session = self.session
        scene = reading.scene
        sampled_at = reading.balance_captured_at
        previous_balance = None
        if self.balance_review is not None:
            previous_value, previous_at = self.balance_review
            if previous_at is not None and sampled_at is not None:
                if scene.screen == "lobby" and sampled_at <= previous_at:
                    return
                if sampled_at > previous_at:
                    previous_balance = previous_value
        before_target = session.target_started_at
        unconfirmed = session.reconcile(scene, now, previous_balance=previous_balance)
        if self.diagnostics and session.target_started_at is not None and session.target_started_at != before_target:
            self.diagnostics.record("准星已确认切换萨满，重新计时", session, scene, 准星=scene.reticle_point)
        self.balance_review = (unconfirmed, sampled_at) if unconfirmed is not None else None

    def step(self, refresh, tap, allowed, action_block=None, *, holding_aim=False, refresh_exit=None,
             refresh_balance=None):
        stable = self.stable
        session = self.session
        if not allowed():
            return "已暂停，等待开始或继续"
        now = time()
        self.reconcile(stable, now)
        sample = session.balance_sample(stable.scene)
        conflicting = (stable.exit_from_video and session.auto_balance is not None and sample is not None
                       and sample != session.auto_balance)
        if (self.balance_review is not None or conflicting) and stable.scene.screen == "arena":
            # Recheck the HUD before an isolated bad balance can trigger an exit.
            stable = self.update((refresh_balance or refresh)())
            now = time()
            self.reconcile(stable, now)
        portrait_prechecked = stable.lock_from_video
        action, reason = session.decision(stable.scene, now,
                                          rage_available={"rage", "sweep"} <= stable.controls.keys())
        self.ledger.save(session)
        # A short reading can block the very first lock, before there is a debit baseline.
        exit_prechecked = False
        low = (reason == LOW_BALANCE_BLOCK and stable.scene.coins is not None
               and stable.scene.coins != self.checked_low_balance)
        if reason == BALANCE_WAIT or low:
            latest = (refresh_balance or refresh)()
            if (latest.exit_from_video or latest.lock_from_video or stable.balance_captured_at is not None
                    and (latest.balance_captured_at is None or latest.balance_captured_at <= stable.balance_captured_at)):
                return RecognitionWait(BALANCE_WAIT, frame=latest.image)
            stable = self.update(latest)
            if not session.in_hunt_room(stable.scene):
                return "画面已变化，正在重新识别"
            now = time()
            self.reconcile(stable, now)
            self.ledger.save(session)
            if stable.scene.coins is None and stable.scene.coins_quantized is None:
                if self.diagnostics:
                    self.diagnostics.record_balance_failure(session, stable)
                if low and session.budget is None:
                    return LOW_BALANCE_BLOCK
            action, reason = session.decision(stable.scene, now, balance_rechecked=True)
            exit_prechecked = action == "exit"
            if reason == LOW_BALANCE_BLOCK:
                self.checked_low_balance = stable.scene.coins
            # This native frame also rechecked the lock button and target.
            portrait_prechecked = True
        if stable.scene.screen == "lobby" and session.auto_balance is not None:
            if self.balance_review is not None:
                return RecognitionWait("大厅余额显示大额扣费，正在重新截图核对")
            return reason
        original = session.pending
        if action is None and original:
            action = session.retry_action(stable.scene, now)
            if action == "exit" and original.action == "lock":
                reason = "开锁回显超时，保护退场"
            elif action or original.sent_at is not None and now - original.sent_at >= ACTION_TIMEOUT:
                reason = RecognitionWait(f"操作回显未确认，正在重新核对。{reason}")
        if action is None:
            return reason
        if action_block is not None and (blocked := action_block(action, stable.scene)):
            return blocked
        aimed = stable.scene.multiplier == 1 and action in {"sweep", "rage"}
        if aimed and "sweep" not in stable.controls:
            return "等待识别场内臭臭目标"
        point = stable.controls.get(action)
        if point is None:
            return RecognitionWait(f"{reason}，等待复核当前按钮")
        auto_exit = (action == "exit" and (session.auto_firing or session.lock_end_balance is not None)
                     and stable.scene.hunt_arena)
        switching = action == "retarget"
        # Budget protection may use the verified video button immediately. A
        # target-based exit must check for a new Shaman even on the video path.
        urgent_exit = (auto_exit and stable.exit_from_video and session.firing_block(stable.scene, now) is not None)
        if (exit_prechecked or action == "sweep" and holding_aim
                or urgent_exit
                or action == "lock" and portrait_prechecked and stable.scene.shaman_lock_ready):
            latest = confirmed = stable
        else:
            latest = refresh_exit() if (auto_exit or switching) and refresh_exit is not None else refresh()
            confirmed = self.update(latest)
            if action in ENTRY_ACTIONS and latest.scene.room_locked(ENTRY_ACTIONS[action]):
                return "画面已变化，正在重新识别"
        same_scene = (confirmed.scene.hunt_arena and confirmed.scene.multiplier == stable.scene.multiplier
                      if auto_exit or switching else confirmed.scene == stable.scene)
        if switching and same_scene:
            # The second frame can contain both a moving body and another debit.
            now = time()
            self.reconcile(confirmed, now)
            self.ledger.save(session)
            next_action, reason = session.decision(confirmed.scene, now)
            if next_action == "exit" and session.firing_block(confirmed.scene, now):
                action, point = "exit", stable.controls.get("exit")
            elif (latest is stable or next_action != "retarget"
                  or dist(stable.scene.shaman_body, confirmed.scene.shaman_body) > 40):
                return "切换前目标已变化，正在重新核对萨满"
            else:
                point = confirmed.controls.get(action)
            if point is None:
                return "切换前未确认目标或退场按钮，正在重新识别"
        if aimed:
            scene = latest.scene
            same_scene = ((confirmed.scene.screen, confirmed.scene.multiplier) == ("arena", 1)
                          and scene.locks is not None and scene.locks < session.stock_goal and scene.coins != 0)
            if "sweep" not in confirmed.controls:
                return "臭臭目标已移开，正在重新瞄准"
            if action == "rage" and same_scene and confirmed.controls.get(action) != point:
                action, reason = session.decision(scene, now)
            if action == "sweep":
                point = confirmed.controls[action]
        if not same_scene or confirmed.controls.get(action) != point:
            reason = "画面已变化，正在重新识别"
            if latest.scene.screen == stable.scene.screen and action not in latest.controls:
                return RecognitionWait(reason + "，未找到当前按钮", frame=latest.image)
            return reason
        if auto_exit and not (urgent_exit or exit_prechecked):
            confirmed_at = time()
            self.reconcile(confirmed, confirmed_at)
            self.ledger.save(session)
            # A new Shaman can enter after the first decision to leave.
            confirmed_action, confirmed_reason = session.decision(confirmed.scene, confirmed_at)
            still_exiting = (confirmed_action == "exit" or session.retry_action(confirmed.scene, confirmed_at) == "exit")
            if not still_exiting:
                return "退场前画面已变化，正在重新核对围猎场"
            if confirmed_action == "exit":
                reason = confirmed_reason
        if not allowed():
            return "已暂停，等待开始或继续"
        before = replace(session)
        room_exit = action == "exit" and confirmed.scene.hunt_arena

        def undo_reservation():
            # reserve() replaces Pending and resets the per-lock tracking state.
            # Preserve the same session object and all debits confirmed above.
            vars(session).update(vars(before))

        session.reserve(action, confirmed.scene, time())
        if room_exit and session.room_exit_reason is None:
            session.room_exit_reason = reason
        if action == "rage":
            session.pending.sent_at = time()
        elif action not in {"lock", "retarget"}:
            session.pending.sent_at = now
        try:
            self.ledger.save(session)
        except OSError:
            undo_reservation()
            raise
        if allowed() and tap(point):
            sent_at = session.pending.sent_at = time()
            if action == "lock":
                # The reservation also carries a fallback time if ADB loses its reply.
                session.auto_started_at = sent_at
            elif action == "rage":
                session.reconcile(confirmed.scene, sent_at)
            self.ledger.save(session)
            if self.diagnostics:
                if room_exit:
                    self.diagnostics.record_exit(session, confirmed)
                elif action == "lock":
                    self.diagnostics.record("开锁指令已发送", session, confirmed.scene, 原因=reason)
                elif action == "retarget":
                    self.diagnostics.record("已点击萨满本体，等待准星确认", session, confirmed.scene,
                                            本体=confirmed.scene.shaman_body, 原准星=confirmed.scene.reticle_point)
                elif action == "rage":
                    self.diagnostics.record("狂暴尝试点击已发送", session, confirmed.scene)
            if action == "rage":
                return f"已尝试点击狂暴，{RAGE_INTERVAL} 秒后可再次尝试"
            # Aim updates stay on the same screen. Buttons still need two new observations.
            if action != "sweep":
                self.disconnected()
            return session.decision(confirmed.scene)[1]
        undo_reservation()
        self.ledger.save(session)
        return "操作取消，正在重新核对画面"
