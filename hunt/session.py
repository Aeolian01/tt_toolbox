# SPDX-License-Identifier: GPL-3.0-only
"""The hunt rules and durable ledger. No device or GUI dependencies."""
from dataclasses import asdict, dataclass, field, replace
import json
import math
from pathlib import Path
from time import time

from toolbox.local import DEFAULT_HUNT_EXIT_SECONDS, parse_exit_seconds, write_json
from toolbox.recognition import RecognitionWait
from . import DEFAULT_HUNT_MULTIPLIER, HUNT_MULTIPLIERS
from .coins import BALANCE_STEP


LARGE_DEBIT = 5000
DEFAULT_BUDGET = 20000
DEFAULT_STOCK = 5
TOTAL_BUDGET_BLOCK = "剩余总预算不足以开启自动开火"
LOW_BALANCE_BLOCK = "金猎币余额不足以开启自动开火"
BALANCE_WAIT = "金猎币余额待确认，正在重新截图"
LOBBY_SETTLEMENT = "等待大厅结算"
ACTION_TIMEOUT = 10
# Existing 200x calibrations still work without a 500x room.
LOBBY_ROUTE = (1, 2, 5, 10, 20, 50, 100, 200)
LOBBY_MULTIPLIERS = (*LOBBY_ROUTE, 500)
ARENA_MULTIPLIERS = (1, *HUNT_MULTIPLIERS)
ENTRY_ACTIONS = {f"enter_{m}": m for m in ARENA_MULTIPLIERS}
CAROUSEL_ACTIONS = frozenset(("select_lower", "select_higher"))
FARM_ACTIONS = frozenset(("sweep", "rage"))
SHAMAN_SCORE = 300000
SCORE_POPUP_WINDOW = 2.5
RETICLE_SWITCH_WINDOW = 3.2
# The edge icon can blink out for 1.6 s before the same mask becomes visible again.
OTHER_SHAMAN_GRACE = 1.8
RETARGET_DISTANCE = 90
RETARGET_TIMEOUT = 1.6
RETARGET_INTERVAL = 2.0
POWER_DURATION = 30
RAGE_INTERVAL = 20


@dataclass(frozen=True)
class Scene:
    screen: str = "unknown"
    multiplier: int | None = None
    coins: int | None = None
    locks: int | None = None
    cost: int | None = None
    room_200_locked: bool = False
    shaman: bool | None = False
    shaman_outcome: str | None = None
    lock_active: bool | None = None
    lock_on_shaman: bool = False
    lock_target_readable: bool = False
    reward: str | None = None
    coins_abbreviated: str | None = None
    shaman_lock_ready: bool = False
    auto_stop_margin: int | None = None
    shaman_kill_by: str | None = None
    shaman_score_edge: bool = False
    player_score: int | None = None
    coins_quantized: int | None = None
    auto_spend_rate: int | None = None
    reticle_mode: bool = False
    reticle_point: tuple[int, int] | None = None
    reticle_stable: bool = False
    other_shaman: bool | None = None
    auto_total_margin: int | None = None
    # Native framebuffer coordinates. Small movements must not invalidate a
    # button recheck. The target itself is revalidated on the new frame.
    shaman_portrait: tuple[int, int] | None = field(default=None, compare=False)
    reticle_away_from_opening: bool = False
    # Body and reticle share the 432-pixel-wide video coordinate system.
    shaman_body: tuple[int, int] | None = field(default=None, compare=False)
    room_500_locked: bool = False

    @property
    def hunt_arena(self):
        return self.screen == "arena" and self.multiplier in HUNT_MULTIPLIERS

    def room_locked(self, multiplier):
        return (multiplier == 200 and self.room_200_locked or multiplier == 500 and self.room_500_locked)


@dataclass
class Pending:
    action: str
    opening_coins: int | None = None
    reserved: int = 0
    opening_locks: int | None = None
    reward: str | None = None
    sent_at: float | None = None
    opening_multiplier: int | None = None
    body: tuple[int, int] | None = None


@dataclass
class Session:
    device: str
    budget: int | None = DEFAULT_BUDGET
    stock_goal: int = DEFAULT_STOCK
    spent: int = 0
    room: int | None = None
    lobby_seen: bool = False
    target: int = 1
    shaman_seen: bool = False
    rotate: bool = False
    pending: Pending | None = None
    auto_balance: int | None = None
    rage_until: float = 0
    lock_until: float = 0
    last_sweep_at: float | None = None
    player_score: int | None = None
    shaman_kill_by: str | None = None
    shaman_score_jump_at: float | None = None
    shaman_locked_at: float | None = None
    auto_balance_step: int = 1
    auto_started_at: float | None = None
    auto_start_spent: int = 0
    shaman_reticle: tuple[int, int] | None = None
    reticle_candidate: tuple[int, int, float] | None = None
    room_exit_reason: str | None = None
    lock_end_balance: int | None = None
    spend_incomplete: bool = False
    exit_seconds: float = DEFAULT_HUNT_EXIT_SECONDS
    opening_portrait: tuple[int, int] | None = None
    opening_body: tuple[int, int] | None = None
    other_shaman_at: float | None = None
    target_started_at: float | None = None
    last_retarget_at: float | None = None
    hunt_multiplier: int = DEFAULT_HUNT_MULTIPLIER

    def in_hunt_room(self, scene):
        return scene.hunt_arena and self.room == scene.multiplier

    def select_multiplier(self, multiplier):
        """Change the destination only. Outstanding debits still belong to self.room."""
        if multiplier == self.hunt_multiplier:
            return
        self.hunt_multiplier = multiplier
        if self.target == 1:
            return
        self.target = multiplier
        if self.pending and (self.pending.action in CAROUSEL_ACTIONS or self.pending.action in ENTRY_ACTIONS):
            self.pending = None

    @property
    def remaining_budget(self):
        return None if self.budget is None else self.budget - self.spent

    @property
    def auto_firing(self):
        started = self.auto_balance is not None or self.auto_started_at is not None
        return started and self.room in HUNT_MULTIPLIERS and not self.lobby_seen and self.lock_end_balance is None

    def lock_time_elapsed(self, now):
        # Switching the target never restarts the estimate of unbilled shots.
        start = self.target_started_at if self.target_started_at is not None else self.auto_started_at
        return start is not None and now - start >= self.exit_seconds

    def can_retarget(self, scene, now):
        return (self.pending is None and scene.lock_active is True and scene.reticle_mode
                and scene.shaman is True and scene.other_shaman is True and scene.shaman_body is not None
                and scene.reticle_stable and scene.reticle_point is not None
                and math.dist(scene.reticle_point, scene.shaman_body) >= RETARGET_DISTANCE
                and (not scene.lock_on_shaman or self.lock_time_elapsed(now))
                and (self.last_retarget_at is None or now - self.last_retarget_at >= RETARGET_INTERVAL))

    def reconcile_retarget(self, scene, now):
        pending = self.pending
        candidate, self.reticle_candidate = self.reticle_candidate, None
        if (scene.screen == "lobby" or scene.lock_active is False or pending.sent_at is None
                or now - pending.sent_at >= RETARGET_TIMEOUT):
            self.pending = None
            return
        point = scene.reticle_point
        if (now <= pending.sent_at or not self.in_hunt_room(scene)
                or scene.lock_active is not True or not scene.reticle_mode or point is None
                or math.dist(point, pending.body) > 55):
            return
        # Both sightings must be near the body we tapped. A stable pair can
        # otherwise include a point from the previous target or a passing mob.
        if (not scene.reticle_stable or candidate is None or not pending.sent_at < candidate[2] < now
                or math.dist(point, candidate[:2]) > 50):
            self.reticle_candidate = (*point, now)
            return
        self.target_started_at = self.shaman_locked_at = now
        self.shaman_reticle = point
        self.rotate = False
        self.shaman_kill_by = self.shaman_score_jump_at = None
        self.opening_portrait = self.opening_body = self.other_shaman_at = None
        self.pending = None

    def final_debit_confirmed(self, scene):
        return (self.lock_end_balance is not None and self.auto_balance < self.lock_end_balance
                and self.in_hunt_room(scene) and scene.lock_active is False
                and self.balance_sample(scene) == self.auto_balance)

    def recent_shaman_reticle(self, now):
        return self.shaman_locked_at is not None and 0 <= now - self.shaman_locked_at <= RETICLE_SWITCH_WINDOW

    def another_shaman(self, scene, now):
        if scene.other_shaman is not None:
            return scene.other_shaman
        if self.rotate and scene.shaman is True:
            return True
        # Briefly bridge occlusion or a switch from video to a native frame.
        # A remembered portrait can defer exit but cannot authorize a new lock.
        return self.other_shaman_at is not None and 0 <= now - self.other_shaman_at <= OTHER_SHAMAN_GRACE

    def observe_reticle(self, scene, now):
        point = scene.reticle_point
        if (not self.auto_firing or scene.lock_active is False or point is None
                or scene.shaman_outcome == "left"):
            self.reticle_candidate = None
            if scene.shaman_outcome == "left":
                self.shaman_reticle = self.shaman_locked_at = None
            return
        # A stable, separated reticle after the original Shaman disappeared
        # confirms the turn even if the worker only consumed the second video frame.
        switch_distance = 80 if scene.reticle_stable and scene.shaman is False else 105
        switched = (self.shaman_reticle is not None and self.recent_shaman_reticle(now)
                    and math.dist(point, self.shaman_reticle) >= switch_distance)
        # The edge portrait can cover the entire original reticle. Only use
        # that portrait as a reference immediately after it disappeared.
        departed = (self.shaman_reticle is None and scene.reticle_away_from_opening
                    and scene.reticle_stable and scene.shaman is False and not scene.lock_on_shaman
                    and (self.pending is None or scene.lock_active is True))
        if switched or departed:
            candidate = self.reticle_candidate
            if scene.reticle_stable or candidate and now > candidate[2] and math.dist(point, candidate[:2]) <= 50:
                self.rotate = True
                self.shaman_kill_by = "reticle"
                self.shaman_reticle = self.shaman_locked_at = self.reticle_candidate = None
                if scene.lock_on_shaman:
                    self.shaman_reticle, self.shaman_locked_at = point, now
            else:
                self.reticle_candidate = (*point, now)
            return
        self.reticle_candidate = None
        if (self.opening_body is not None and self.auto_started_at is not None and scene.reticle_stable
                and 0 <= now - self.auto_started_at <= 2.5 and math.dist(point, self.opening_body) <= 65):
            self.opening_portrait = self.opening_body = None
            self.shaman_reticle, self.shaman_locked_at = point, now
        if scene.lock_active is True and scene.lock_on_shaman:
            self.shaman_reticle, self.shaman_locked_at = point, now

    def observe_shaman(self, scene, now):
        self.shaman_seen |= scene.shaman is True
        if scene.other_shaman is not None and self.auto_started_at is not None:
            self.other_shaman_at = now if scene.other_shaman else None
        if scene.reticle_mode:
            # A requested switch has its own two-frame check below.
            if self.pending is None or self.pending.action != "retarget":
                self.observe_reticle(scene, now)
            return
        if self.auto_firing and scene.lock_active is True and scene.lock_on_shaman:
            self.shaman_locked_at = now
        score_jump = (self.room == 200 and self.shaman_seen
                      and self.player_score is not None and scene.player_score is not None
                      and abs(scene.player_score - self.player_score - SHAMAN_SCORE) < 100)
        if score_jump:
            self.shaman_score_jump_at = now
        # The score banner can change a frame before the clipped gold “+30…” is visible.
        edge_kill = (scene.shaman_score_edge and self.shaman_score_jump_at is not None
                     and 0 <= now - self.shaman_score_jump_at <= SCORE_POPUP_WINDOW)
        recent_lock = self.shaman_locked_at is not None and 0 <= now - self.shaman_locked_at <= SCORE_POPUP_WINDOW
        own_kill = edge_kill or (score_jump and self.auto_firing and recent_lock)
        if own_kill or (scene.shaman_outcome == "kill" and (self.shaman_seen or scene.shaman_kill_by)):
            self.rotate = True
            self.shaman_kill_by = "self" if own_kill else scene.shaman_kill_by
            self.shaman_score_jump_at = None
        if scene.player_score is not None:
            self.player_score = scene.player_score

    def shaman_exit_reason(self):
        if self.shaman_kill_by == "reticle":
            return f"准星已切换目标，场内无其他萨满，退出 {self.room} 倍场"
        actor = {"self": "己方", "other": "其他玩家"}.get(self.shaman_kill_by, "")
        return f"已确认{actor}击杀萨满且场内无其他萨满，退出 {self.room} 倍场"

    def balance_sample(self, scene):
        if self.auto_balance_step != BALANCE_STEP:
            return scene.coins
        if scene.coins is None or self.auto_balance is None:
            return scene.coins_quantized
        # A 万 display is within 99 coins of the exact balance. Of its two
        # neighboring hundreds, only one can differ by whole shots at the room rate.
        lower = scene.coins // BALANCE_STEP * BALANCE_STEP
        if lower != scene.coins and (self.auto_balance - lower) % self.room:
            return lower + BALANCE_STEP
        return lower

    def outstanding_timed_spend(self, scene, now):
        if not self.auto_firing or scene.auto_spend_rate is None or self.auto_started_at is None:
            return None
        elapsed = max(0, now - self.auto_started_at)
        measured = self.spent - self.auto_start_spent
        return max(0, math.ceil(elapsed * scene.auto_spend_rate) - measured)

    def lobby_debit_wait(self, scene):
        observed = self.balance_sample(scene)
        if observed is None:
            return RecognitionWait(f"{LOBBY_SETTLEMENT} · 等待可核对的大厅余额")
        debit = self.auto_balance - observed
        if debit < 0 or debit % self.room:
            problem = "余额上升" if debit < 0 else f"差额 {debit:,} 不是每发 {self.room} 的整数倍"
            return RecognitionWait(f"{LOBBY_SETTLEMENT} · 上次记录 {self.auto_balance:,}，大厅 {observed:,}，{problem}")
        return RecognitionWait(f"{LOBBY_SETTLEMENT} · 正在复核末笔扣费")

    def reconcile_auto_debit(self, scene, previous_balance=None):
        observed = self.balance_sample(scene)
        if self.auto_balance is None or observed is None:
            return
        if scene.screen != "lobby" and not (scene.screen in {"arena", "reward"} and scene.multiplier == self.room):
            return
        # Lobby selection can change before the last debit arrives. Use the arena we left.
        debit = self.auto_balance - observed
        if debit >= 0 and debit % self.room == 0:
            # A large debit in one sample needs a second capture.
            if debit >= LARGE_DEBIT and observed != previous_balance:
                return observed
            self.spent += debit
            self.auto_balance = None if scene.screen == "lobby" else observed
            if scene.screen == "lobby":
                self.lock_end_balance = None

    def reconcile(self, scene, now=None, *, previous_balance=None):
        """Reconcile game evidence and return any balance needing a new capture."""
        now = time() if now is None else now
        if (self.auto_firing and self.auto_balance is None and self.budget is None
                and self.in_hunt_room(scene)):
            # A first readable balance after opening covers only subsequent shots.
            self.auto_balance_step = 1 if scene.coins is not None else BALANCE_STEP
            self.auto_balance = scene.coins if scene.coins is not None else scene.coins_quantized
        unconfirmed_balance = self.reconcile_auto_debit(scene, previous_balance)
        if (scene.screen == "lobby" and self.budget is None and self.auto_balance is not None
                and (unconfirmed_balance is None or previous_balance is not None)):
            # An unlimited run can leave the room even when the final debit cannot be verified.
            self.spend_incomplete = True
            self.auto_balance = self.lock_end_balance = None
            unconfirmed_balance = None
        if (not self.lobby_seen and scene.screen in {"arena", "reward"}
                and self.room in HUNT_MULTIPLIERS and self.room == scene.multiplier):
            # The carousel has no stock counter. Keep the last confirmed count's
            # destination even if the fast exit check skips OCR.
            if (scene.screen == "arena" and scene.locks is not None
                    and (self.auto_started_at is not None or self.auto_balance is not None)):
                self.target = 1 if scene.locks == 0 else self.hunt_multiplier
            self.observe_shaman(scene, now)
        pending = self.pending
        if pending:
            action = pending.action
            if action == "shot":
                if (scene.screen in {"arena", "reward"} and scene.multiplier == self.room
                        and scene.coins == pending.opening_coins - pending.reserved):
                    self.spent += pending.reserved
                    self.pending = None
            elif action == "lock":
                active = scene.screen == "arena" and scene.multiplier == self.room and scene.lock_active is True
                lobby = scene.screen == "lobby" and self.auto_balance is None
                # A pickup can refill inventory before the next stock reading.
                # Confirmed shots plus the active icon also prove the lock opened.
                depleted = scene.locks is None or scene.locks < pending.opening_locks
                debited = (pending.opening_coins is not None and self.auto_balance is not None
                           and self.auto_balance < pending.opening_coins)
                if active and (depleted or debited) or lobby:
                    if active:
                        self.lock_until = (pending.sent_at if pending.sent_at is not None else now) + POWER_DURATION
                    self.pending = None
            elif action == "retarget":
                self.reconcile_retarget(scene, now)
            elif action == "sweep":
                confirmed = scene.screen == "arena" and scene.multiplier == 1 and scene.locks is not None
                if confirmed:
                    self.last_sweep_at = pending.sent_at
                expired = pending.sent_at is not None and now - pending.sent_at >= ACTION_TIMEOUT
                if confirmed or expired or scene.screen == "lobby":
                    self.pending = None
            elif action == "rage":
                # A surviving reservation may already have sent the tap.
                if pending.sent_at is not None:
                    self.rage_until = max(self.rage_until, pending.sent_at + RAGE_INTERVAL)
                self.pending = None
            elif action == "exit":
                in_lobby = scene.screen == "lobby" and self.auto_balance is None
                retry_exit = (self.in_hunt_room(scene) and pending.sent_at is not None
                              and now - pending.sent_at >= ACTION_TIMEOUT)
                if in_lobby or retry_exit:
                    self.pending = None
            elif ((action in ENTRY_ACTIONS or action in CAROUSEL_ACTIONS)
                  and scene.screen == "arena" and scene.multiplier in ARENA_MULTIPLIERS):
                # Once inside, use the confirmed room. A delayed entry can land
                # in the old room after the user changed the destination.
                self.pending = None
            elif (action in CAROUSEL_ACTIONS and scene.screen == "lobby"
                  and scene.multiplier in LOBBY_MULTIPLIERS
                  and scene.multiplier != pending.opening_multiplier):
                self.pending = None
            elif action == "reward":
                same_reward = scene.screen == "reward" and scene.reward == pending.reward
                if scene.screen in {"arena", "lobby", "reward"} and not same_reward:
                    self.pending = None
        if self.pending:
            return unconfirmed_balance
        if self.auto_balance is not None:
            # The inactive icon may arrive before the final debit.
            if self.in_hunt_room(scene):
                if scene.lock_active is True:
                    self.lock_end_balance = None
                elif (self.lock_end_balance is None and scene.lock_active is False and not scene.lock_on_shaman
                      and self.balance_sample(scene) == self.auto_balance):
                    self.lock_end_balance = self.auto_balance
            return unconfirmed_balance
        if scene.screen == "lobby":
            self.room_exit_reason = None
            self.auto_started_at = None
            self.auto_start_spent = 0
            self.target_started_at = self.last_retarget_at = None
            self.opening_portrait = self.opening_body = self.other_shaman_at = None
            self.lobby_seen = True
        elif scene.screen == "arena" and scene.multiplier in ARENA_MULTIPLIERS:
            if self.lobby_seen or self.room is None:
                self.room = scene.multiplier
                self.shaman_seen = False
                self.rotate = False
                self.lock_until = 0
                self.last_sweep_at = None
                self.player_score = self.shaman_kill_by = None
                self.shaman_score_jump_at = None
                self.shaman_locked_at = None
                self.shaman_reticle = self.reticle_candidate = None
                self.auto_started_at = None
                self.target_started_at = self.last_retarget_at = None
                self.opening_portrait = self.opening_body = self.other_shaman_at = None
                self.room_exit_reason = None
                self.lobby_seen = False
                if self.room in HUNT_MULTIPLIERS:
                    self.observe_shaman(scene, now)

    def firing_block(self, scene, now):
        """Wallet and cumulative budget protection apply even when another target is present."""
        if self.auto_balance is None:
            return None
        balance = self.balance_sample(scene)
        outstanding = self.outstanding_timed_spend(scene, now)
        if ((balance is None and outstanding is None and self.budget is not None)
                or (balance is not None and balance != self.auto_balance)):
            return f"扣费无法确认，退出 {self.room} 倍场"
        margin = scene.auto_total_margin or scene.auto_stop_margin
        if margin is None:
            return "缺少自动开火的退场预留，保护退场"
        balance_left = self.auto_balance - (self.auto_balance_step - 1)
        required = margin + (outstanding or 0)
        if self.budget is not None and self.remaining_budget <= min(balance_left, required):
            return "总预算剩余达到退场预留"
        if balance_left <= required:
            return "游戏余额达到退场预留"

    def after_lock(self, scene, now, balance_rechecked):
        """The button became available again. Keep the last debit baseline until the next reservation."""
        if not self.another_shaman(scene, now):
            return "exit", f"已确认锁定效果结束，退出 {self.room} 倍场"
        if scene.lock_active is not False or scene.lock_on_shaman:
            return None, "等待确认上次锁定已结束"
        if scene.locks == 0:
            self.target = 1
            return "exit", "锁定已耗尽且效果结束，回 1 倍场补充"
        block = self.lock_block(scene)
        if block == BALANCE_WAIT:
            if balance_rechecked:
                return "exit", "换锁前余额复读未确认，保护退场"
            return None, block
        if block:
            return "exit", block
        if self.auto_balance is not None and self.balance_sample(scene) != self.auto_balance:
            return "exit", "换锁前扣费无法确认，保护退场"
        if scene.locks is None:
            return None, RecognitionWait("等待读取锁定库存")
        fresh_target = (scene.other_shaman is True or not scene.reticle_mode and self.rotate
                        and scene.other_shaman is not False)
        if not (scene.shaman and scene.shaman_lock_ready and scene.lock_target_readable and fresh_target):
            return None, "留场复核另一只萨满的头像和锁定按钮"
        return "lock", "重新锁定另一只萨满，重新计时"

    def decision(self, scene, now=None, *, rage_available=False, balance_rechecked=False):
        """Return the next action and the reason shown in the desktop app."""
        now = time() if now is None else now
        if scene.screen == "reward":
            return None, "已识别围猎奖励页，等待手动关闭"
        another = self.another_shaman(scene, now)
        no_shaman = scene.shaman is False and not scene.lock_on_shaman and not another
        budget_left = self.remaining_budget
        if self.auto_balance is not None and scene.screen == "lobby":
            return None, self.lobby_debit_wait(scene)
        if (scene.hunt_arena and scene.multiplier != self.hunt_multiplier
                and (self.pending is None or self.pending.action in {"lock", "retarget"})):
            return "exit", f"已选 {self.hunt_multiplier} 倍，先退出 {scene.multiplier} 倍场"
        if self.lock_end_balance is not None and not self.pending and self.in_hunt_room(scene):
            return self.after_lock(scene, now, balance_rechecked)
        if self.auto_firing:
            if (self.in_hunt_room(scene)
                    and (self.pending is None or self.pending.action in {"lock", "retarget"})):
                if block := self.firing_block(scene, now):
                    return "exit", block
                if self.pending and self.pending.action == "retarget":
                    return None, "等待准星确认切换到萨满"
                if self.can_retarget(scene, now):
                    return "retarget", "点击萨满本体切换锁定"
                if self.lock_time_elapsed(now) and not another:
                    event = "本次开锁" if self.target_started_at is None else "切换目标后"
                    return "exit", f"{event}已满 {self.exit_seconds} 秒，退出 {self.room} 倍场"
                if self.rotate and no_shaman:
                    return "exit", self.shaman_exit_reason()
                if self.pending is None and scene.lock_active is False and not scene.lock_on_shaman:
                    return self.after_lock(scene, now, balance_rechecked)
                if another and (self.lock_time_elapsed(now) or not scene.lock_on_shaman):
                    return None, "场上还有萨满，留场复核本体和准星"
                firing_seen = (self.pending is None or scene.lock_active is True
                               or self.pending.opening_coins is not None
                               and self.auto_balance < self.pending.opening_coins)
                if firing_seen and not scene.lock_on_shaman:
                    # Locking can hide an edge portrait before the first readable reticle.
                    opening_lock = (self.auto_started_at is not None
                                    and 0 <= now - self.auto_started_at <= RETICLE_SWITCH_WINDOW)
                    if scene.reticle_mode and (self.recent_shaman_reticle(now) or opening_lock
                                               or scene.shaman is True or not scene.reticle_stable):
                        return None, "正在复核萨满准星"
                    if scene.shaman is None:
                        return None, "正在复核场上是否还有萨满和锁定目标"
                    if scene.reticle_mode:
                        return "exit", "连续读到准星但未确认锁中萨满，保护退场"
                    return "exit", f"锁定目标无法确认为萨满，退出 {self.room} 倍场"
                if self.auto_balance is None:
                    return None, "余额未读清，按设定时间退场"
                return None, "正在核对锁定自动开火的扣费"
        if self.pending:
            if self.pending.action in ENTRY_ACTIONS:
                return None, f"等待确认已进入 {ENTRY_ACTIONS[self.pending.action]} 倍场"
            if self.pending.action == "shot":
                expected = self.pending.opening_coins - self.pending.reserved
                current = "待读取" if scene.coins is None else f"{scene.coins:,}"
                return None, f"等待上一发扣费确认。预期余额 {expected:,}，当前 {current}。"
            return None, {
                "lock": "等待游戏确认锁定已使用",
                "retarget": "等待准星确认切换到萨满",
                "exit": "等待确认已退回围猎大厅",
                "reward": "等待关闭奖励页",
                "select_lower": "等待确认倍率向左切换",
                "select_higher": "等待确认倍率向右切换",
                "sweep": "按住射击 · 正在核对锁定库存",
                "rage": "正在恢复上次狂暴点击记录",
            }[self.pending.action]
        if scene.screen == "lobby":
            if scene.locks == 0:
                self.target = 1
            elif scene.locks is not None and scene.locks >= self.stock_goal:
                self.target = self.hunt_multiplier
            if budget_left is not None and budget_left <= 0:
                return None, "本轮总预算已用完"
            if scene.room_locked(self.target):
                return None, f"锁定库存已达目标，等待 {self.target} 倍场解锁"
            if scene.multiplier in LOBBY_MULTIPLIERS and scene.multiplier != self.target:
                action = "select_lower" if scene.multiplier > self.target else "select_higher"
                return action, f"切换围猎大厅到 {self.target} 倍"
            if self.target == 500 and scene.multiplier != 500:
                return None, RecognitionWait("等待确认 500 倍大厅")
            return f"enter_{self.target}", f"进入 {self.target} 倍场"
        if scene.screen != "arena" or scene.multiplier not in ARENA_MULTIPLIERS:
            return None, RecognitionWait("等待确认围猎页面和倍率")
        if self.room != scene.multiplier:
            return None, RecognitionWait("房间倍率变了，请先回围猎大厅核对房间")
        if scene.hunt_arena and no_shaman and self.rotate:
            if scene.locks == 0 and scene.lock_active is False:
                self.target = 1
            reason = self.shaman_exit_reason()
            return "exit", reason
        if scene.hunt_arena and budget_left is not None and budget_left <= 0:
            return None, "本轮总预算已用完"
        if scene.locks is None:
            return None, RecognitionWait("等待读取锁定库存")
        if self.room == 1:
            if scene.locks >= self.stock_goal:
                self.target = self.hunt_multiplier
                return "exit", "锁定库存已达目标，退出 1 倍场"
            self.target = 1
            if scene.coins == 0:
                return None, "金猎币余额不足"
            if rage_available and now >= self.rage_until and self.last_sweep_at is not None:
                return "rage", "尝试开启狂暴"
            return "sweep", "1 倍场瞄准并按住射击"
        else:
            if self.rotate and not no_shaman and scene.locks == 0:
                return None, "锁定已耗尽，留房复核是否还有萨满"
            if (self.target == 1 and scene.lock_active is False
                    and scene.locks < self.stock_goal):
                return "exit", "先回 1 倍场攒到目标锁定库存"
            self.target = self.hunt_multiplier
            if scene.locks == 0 and scene.lock_active is False:
                self.target = 1
                return "exit", "锁定已耗尽且效果结束，回 1 倍场补充"
            opening_block = self.lock_block(scene)
            if (budget_left is not None and opening_block == BALANCE_WAIT
                    and scene.lock_active is False and self.auto_started_at is None):
                if balance_rechecked:
                    return "exit", "余额复读未确认，本场不开锁，换房重试"
                return None, opening_block
            if not scene.shaman:
                if scene.shaman is None:
                    return None, RecognitionWait("等待识别萨满状态", save_sample=False)
                return None, "等待确认萨满出现"
            if scene.lock_active is not False:
                reason = "等待核对现有锁定状态"
                return None, RecognitionWait(reason) if scene.lock_active is None else reason
            if now < self.lock_until:
                return None, "等待 30 秒锁定效果结束"
            if not scene.lock_target_readable or not scene.shaman_lock_ready:
                return None, "等待确认开启锁定会瞄准萨满"
            if opening_block:
                if self.budget is None and balance_rechecked and opening_block == BALANCE_WAIT:
                    return "lock", "余额复读未确认，按无上限设置开锁计时"
                return None, opening_block
            return "lock", "开启锁定，由游戏自动开火"

    def lock_block(self, scene):
        balance = scene.coins if scene.coins is not None else scene.coins_quantized
        if scene.auto_stop_margin is None:
            return RecognitionWait("等待核验自动开火退场余量")
        total_margin = scene.auto_total_margin or scene.auto_stop_margin
        budget_left = self.remaining_budget
        if budget_left is not None and budget_left <= total_margin:
            return TOTAL_BUDGET_BLOCK
        if balance is None:
            return RecognitionWait(BALANCE_WAIT)
        lower = balance if scene.coins is not None else balance - (BALANCE_STEP - 1)
        if lower <= total_margin:
            return LOW_BALANCE_BLOCK
        return None

    def retry_action(self, scene, now):
        pending = self.pending
        if pending is None:
            return None
        if pending.action == "lock":
            if (self.auto_firing and self.in_hunt_room(scene)
                    and (pending.sent_at is None or now - pending.sent_at >= ACTION_TIMEOUT)):
                return "exit"
            return None
        if pending.sent_at is None or now - pending.sent_at < ACTION_TIMEOUT:
            return None
        if pending.action in FARM_ACTIONS or pending.action in {"shot", "retarget"}:
            return None
        if pending.action in CAROUSEL_ACTIONS and scene.multiplier != pending.opening_multiplier:
            return None
        # Run the current room, target, and budget rules before reusing a reservation.
        action, _ = replace(self, pending=None).decision(scene, now)
        return action if action == pending.action else None

    def reserve(self, action, scene, now=None):
        self.pending = Pending(action)
        if action == "lock":
            self.lock_end_balance = None
            self.target_started_at = self.last_retarget_at = None
            self.opening_portrait = scene.shaman_portrait
            self.opening_body = scene.shaman_body
            self.other_shaman_at = None
            self.rotate = False
            self.shaman_kill_by = self.shaman_score_jump_at = None
            self.lock_until = 0
            self.pending.opening_locks = scene.locks
            self.auto_balance_step = 1 if scene.coins is not None else BALANCE_STEP
            self.auto_balance = self.balance_sample(scene)
            if self.auto_balance is None:
                self.spend_incomplete = True
            self.pending.opening_coins = self.auto_balance
            self.shaman_locked_at = None
            self.shaman_reticle = self.reticle_candidate = None
            self.auto_started_at = time() if now is None else now
            self.auto_start_spent = self.spent
        elif action == "retarget":
            self.reticle_candidate = None
            self.pending.body = scene.shaman_body
            self.last_retarget_at = self.pending.sent_at = time() if now is None else now
        elif action in CAROUSEL_ACTIONS:
            self.pending.opening_multiplier = scene.multiplier


class Ledger:
    def __init__(self, path):
        self.path = Path(path)
        self.saved = None

    def load(self):
        if not self.path.exists():
            return None
        data = json.loads(self.path.read_text(encoding="utf-8"))
        data.pop("shaman_lock_verified", None)
        data.pop("rage_used", None)
        old_fields = ("room_cap", "room_spent", "last_room_debit", "last_exit_reason")
        migrate = any(key in data for key in old_fields)
        for obsolete in old_fields:
            data.pop(obsolete, None)
        for field, size in (("shaman_reticle", 2), ("reticle_candidate", 3),
                            ("opening_portrait", 2), ("opening_body", 2)):
            point = data.get(field)
            if point is not None:
                if (not isinstance(point, list) or len(point) != size
                        or field in {"opening_portrait", "opening_body"} and any(type(n) is not int for n in point)
                        or any(type(n) not in (int, float) or not math.isfinite(n) or n < 0 for n in point)):
                    raise ValueError("准星记录无效")
                data[field] = tuple(point)
        if data["pending"] is not None:
            data["pending"].pop("opening_rage", None)
            if data["pending"].get("action") == "retarget":
                body = data["pending"].get("body")
                if (not isinstance(body, list) or len(body) != 2 or any(type(n) is not int or n < 0 for n in body)
                        or body[0] >= 432 or data.get("room") not in HUNT_MULTIPLIERS):
                    raise ValueError("切换萨满坐标无效")
                data["pending"]["body"] = tuple(body)
            data["pending"] = Pending(**data["pending"])
        session = Session(**data)
        session.exit_seconds = parse_exit_seconds(session.exit_seconds)
        if (not isinstance(session.device, str) or not session.device
                or session.budget is not None and (type(session.budget) is not int or session.budget < 0)
                or any(type(value) is not int or value < 0 for value in
                       (session.stock_goal, session.spent, session.auto_start_spent))
                or type(session.hunt_multiplier) is not int or session.hunt_multiplier not in HUNT_MULTIPLIERS
                or session.room is not None and (type(session.room) is not int or session.room not in ARENA_MULTIPLIERS)
                or type(session.target) is not int or session.target not in (1, session.hunt_multiplier)
                or type(session.spend_incomplete) is not bool
                or session.auto_balance is not None and
                (type(session.auto_balance) is not int or session.auto_balance < 0 or session.room not in HUNT_MULTIPLIERS)
                or session.lock_end_balance is not None and
                (type(session.lock_end_balance) is not int or session.auto_balance is None
                 or session.lock_end_balance < session.auto_balance
                 or (session.lock_end_balance - session.auto_balance) % session.room != 0)
                or type(session.auto_balance_step) is not int or session.auto_balance_step not in {1, BALANCE_STEP}
                or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
                       for value in (session.rage_until, session.lock_until, session.last_sweep_at,
                                     session.shaman_score_jump_at, session.shaman_locked_at,
                                     session.auto_started_at, session.other_shaman_at, session.target_started_at,
                                     session.last_retarget_at) if value is not None)
                or (session.player_score is not None and
                    (type(session.player_score) is not int or session.player_score < 0))
                or session.shaman_kill_by not in (None, "self", "other", "reticle")
                or session.room_exit_reason is not None and not isinstance(session.room_exit_reason, str)):
            raise ValueError("预算或房间记录无效")
        pending = session.pending
        if pending and (pending.action not in
                        {"shot", "lock", "retarget", "exit", "reward", *ENTRY_ACTIONS}
                        | CAROUSEL_ACTIONS | FARM_ACTIONS
                        or pending.sent_at is not None and
                        (type(pending.sent_at) not in (int, float) or not math.isfinite(pending.sent_at)
                         or pending.sent_at < 0)
                        or pending.action == "shot" and
                        (type(pending.reserved) is not int or pending.reserved <= 0
                         or type(pending.opening_coins) is not int
                         or pending.opening_coins < pending.reserved)
                        or pending.action == "lock" and
                        (type(pending.opening_locks) is not int or pending.opening_locks < 1)
                        or pending.action in CAROUSEL_ACTIONS and
                        pending.opening_multiplier not in LOBBY_MULTIPLIERS):
            raise ValueError("待确认操作无效")
        if session.auto_balance is not None and "auto_started_at" not in data:
            if pending and pending.action == "lock" and pending.sent_at is not None:
                session.auto_started_at = pending.sent_at
            else:
                session.auto_started_at = max(0, session.lock_until - POWER_DURATION)
            migrate = True
        self.saved = None if migrate else asdict(session)
        return session

    def save(self, session):
        data = asdict(session)
        if data != self.saved:
            write_json(self.path, data)
            self.saved = data
