# SPDX-License-Identifier: GPL-3.0-only
"""The hunt rules and durable ledger. No device or GUI dependencies."""
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path

from toolbox.local import write_json


ROOM_CAP = 5000
DEFAULT_BUDGET = 20000
DEFAULT_STOCK = 5
ACTION_TIMEOUT = 10


@dataclass(frozen=True)
class Scene:
    screen: str = "unknown"
    multiplier: int | None = None
    coins: int | None = None
    locks: int | None = None
    cost: int | None = None
    room_200_locked: bool = False
    shaman: bool = False
    shaman_outcome: str | None = None
    lock_active: bool | None = None
    lock_on_shaman: bool = False
    lock_target_readable: bool = False
    reward: str | None = None


@dataclass
class Pending:
    action: str
    opening_coins: int | None = None
    reserved: int = 0
    opening_locks: int | None = None
    reward: str | None = None
    sent_at: float | None = None


@dataclass
class Session:
    device: str
    budget: int = DEFAULT_BUDGET
    stock_goal: int = DEFAULT_STOCK
    spent: int = 0
    room_spent: int = 0
    room: int | None = None
    lobby_seen: bool = False
    target: int = 1
    shaman_seen: bool = False
    rotate: bool = False
    pending: Pending | None = None

    def reconcile(self, scene):
        """Accept only a game transition or a calibrated, exact coin deduction."""
        if (not self.lobby_seen and scene.screen in {"arena", "reward"}
                and self.room == scene.multiplier == 200):
            self.shaman_seen |= scene.shaman
            self.rotate |= self.shaman_seen and scene.shaman_outcome in {"kill", "left"}
        pending = self.pending
        if pending:
            action = pending.action
            if action == "shot":
                if (scene.screen in {"arena", "reward"} and scene.multiplier == self.room
                        and scene.coins == pending.opening_coins - pending.reserved):
                    self.spent += pending.reserved
                    self.room_spent += pending.reserved
                    self.pending = None
            elif action == "lock":
                if (scene.screen == "arena" and scene.multiplier == self.room
                        and (scene.locks == pending.opening_locks - 1 or scene.lock_active is True)):
                    self.pending = None
            elif action == "exit" and scene.screen == "lobby":
                self.pending = None
            elif action in {"enter_1", "enter_200"} and scene.screen == "arena":
                expected = 1 if action == "enter_1" else 200
                if scene.multiplier == expected:
                    self.pending = None
            elif action == "reward":
                same_reward = scene.screen == "reward" and scene.reward == pending.reward
                if scene.screen in {"arena", "lobby", "reward"} and not same_reward:
                    self.pending = None
        if self.pending:
            return
        if scene.screen == "lobby":
            self.lobby_seen = True
        elif scene.screen == "arena" and scene.multiplier in {1, 200}:
            if self.lobby_seen or self.room is None:
                self.room = scene.multiplier
                self.room_spent = 0
                self.shaman_seen = False
                self.rotate = False
                self.lobby_seen = False
            if self.room == scene.multiplier == 200:
                self.shaman_seen |= scene.shaman
                self.rotate |= self.shaman_seen and scene.shaman_outcome in {"kill", "left"}

    def decision(self, scene):
        """Return the next action and the reason shown in the desktop app."""
        if self.pending:
            if self.pending.action == "shot":
                expected = self.pending.opening_coins - self.pending.reserved
                current = "待读取" if scene.coins is None else f"{scene.coins:,}"
                return None, f"等待上一发扣费确认。预期余额 {expected:,}，当前 {current}。"
            return None, {
                "lock": "等待游戏确认锁定已使用",
                "exit": "等待确认已退回围猎大厅",
                "enter_1": "等待确认已进入 1 倍场",
                "enter_200": "等待确认已进入 200 倍场",
                "reward": "等待领奖画面切换",
            }[self.pending.action]
        if scene.screen == "reward":
            if scene.reward:
                return "reward", "领取已确认的围猎奖励"
            return None, "等待识别奖励按钮"
        if scene.screen == "lobby":
            if self.spent >= self.budget:
                return None, "本轮总预算已用完"
            if scene.locks == 0:
                self.target = 1
            elif scene.locks is not None and scene.locks >= self.stock_goal:
                self.target = 200
            if self.target == 200 and scene.room_200_locked:
                return None, "锁定库存已达目标，等待 200 倍场解锁"
            return f"enter_{self.target}", f"进入 {self.target} 倍场"
        if scene.screen != "arena" or scene.multiplier not in {1, 200}:
            return None, "等待确认围猎页面和倍率"
        if self.room != scene.multiplier:
            return None, "房间倍率变了，请先回围猎大厅核对房间"
        if self.room == 200 and (self.rotate or self.room_spent == ROOM_CAP):
            if scene.locks == 0 and scene.lock_active is False:
                self.target = 1
            return "exit", "确认萨满击杀、离场或本房达到上限，准备换房"
        if self.spent >= self.budget:
            return None, "本轮总预算已用完"
        if scene.locks is None:
            return None, "等待读取锁定库存"
        if self.room == 1:
            if scene.locks >= self.stock_goal:
                self.target = 200
                return "exit", "锁定库存已达目标，退出 1 倍场"
            self.target = 1
        else:
            if (self.target == 1 and scene.lock_active is False
                    and scene.locks < self.stock_goal):
                return "exit", "先回 1 倍场攒到目标锁定库存"
            self.target = 200
            if scene.locks == 0 and scene.lock_active is False:
                self.target = 1
                return "exit", "锁定已耗尽且效果结束，回 1 倍场补充"
            if not scene.shaman:
                return None, "等待确认萨满出现或离场"
            if not scene.lock_target_readable and not scene.lock_on_shaman:
                return None, "当前画面无法验证锁定对象是萨满"
            if not scene.lock_on_shaman or scene.lock_active is not True:
                if scene.lock_active is False and scene.locks > 0:
                    if reason := self.shot_block(scene):
                        return None, reason
                    return "lock", "已确认萨满，使用锁定道具"
                return None, "等待确认锁定对象是萨满"
        if reason := self.shot_block(scene):
            return None, reason
        return "shot", "单发射击，等待核对扣费"

    def shot_block(self, scene):
        if scene.coins is None or not scene.cost:
            return "等待复核金猎币余额和单发费用"
        if self.spent + scene.cost > self.budget:
            return "下一发会超出总预算"
        if self.room == 200 and self.room_spent + scene.cost > ROOM_CAP:
            return "下一发会超出本房预算"
        if scene.coins < scene.cost:
            return "金猎币余额不足下一发"
        return None

    def retry_action(self, scene, now):
        pending = self.pending
        if pending is None or pending.sent_at is None or now - pending.sent_at < ACTION_TIMEOUT:
            return None
        if pending.action == "shot" and (scene.coins != pending.opening_coins or scene.cost != pending.reserved):
            return None
        if pending.action == "lock" and scene.locks != pending.opening_locks:
            return None
        if pending.action == "reward" and scene.reward != pending.reward:
            return None
        # Run the current room, target, and budget rules before reusing a reservation.
        action, _ = replace(self, pending=None).decision(scene)
        return action if action == pending.action else None

    def reserve(self, action, scene):
        self.pending = Pending(action)
        if action == "shot":
            self.pending.opening_coins = scene.coins
            self.pending.reserved = scene.cost
        elif action == "lock":
            self.pending.opening_locks = scene.locks
        elif action == "reward":
            self.pending.reward = scene.reward


class Ledger:
    def __init__(self, path):
        self.path = Path(path)
        self.saved = None

    def load(self):
        if not self.path.exists():
            return None
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if data["pending"] is not None:
            data["pending"] = Pending(**data["pending"])
        session = Session(**data)
        if (not isinstance(session.device, str) or not session.device
                or any(type(value) is not int or value < 0 for value in
                       (session.budget, session.stock_goal, session.spent, session.room_spent))
                or session.room not in {None, 1, 200} or session.target not in {1, 200}
                or session.room == 200 and session.room_spent > ROOM_CAP):
            raise ValueError("预算或房间记录无效")
        pending = session.pending
        if pending and (pending.action not in {"shot", "lock", "exit", "enter_1", "enter_200", "reward"}
                        or pending.sent_at is not None and
                        (type(pending.sent_at) not in (int, float) or not math.isfinite(pending.sent_at)
                         or pending.sent_at < 0)
                        or pending.action == "shot" and
                        (type(pending.reserved) is not int or pending.reserved <= 0
                         or type(pending.opening_coins) is not int
                         or pending.opening_coins < pending.reserved)
                        or pending.action == "lock" and
                        (type(pending.opening_locks) is not int or pending.opening_locks < 1)):
            raise ValueError("待确认操作无效")
        self.saved = asdict(session)
        return session

    def save(self, session):
        data = asdict(session)
        if data != self.saved:
            write_json(self.path, data)
            self.saved = data
