# SPDX-License-Identifier: GPL-3.0-only
"""Identify the Stink Wave screens and run one match per scheduled slot."""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np

from .local import read_json, write_json
from .navigation import ASSETS, SIZE, home_gold, locate
from .recognition import RecognitionWait


BEIJING = timezone(timedelta(hours=8))
HOURS = (1, 5, 9, 13, 17, 21)
ACTIVITY_DURATION = timedelta(hours=3)
WINDOW = timedelta(minutes=5)
SCHEDULE_TEXT = "、".join(f"{hour:02d}:00" for hour in HOURS)
MATCH_SETTLE_SECONDS = 12
LABELS = {
    "unknown": "等待画面", "camp": "营地", "candy": "糖果机", "lobby": "臭潮地图",
    "prepare": "臭潮准备", "difficulty": "选择难度", "ready": "难度 1",
    "no_attempts": "本场臭潮次数已用完", "reward": "臭潮奖励",
    "queue": "正在匹配", "found": "找到同伴", "battle": "臭潮战斗", "result": "臭潮结算",
}


def beijing_now():
    return datetime.now(BEIJING)


def current_slot(now):
    now = now.astimezone(BEIJING)
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    start = next((midnight + timedelta(hours=hour) for hour in reversed(HOURS) if hour <= now.hour),
                 midnight - timedelta(days=1) + timedelta(hours=HOURS[-1]))
    return start if now < start + ACTIVITY_DURATION else None


def slot_at(now):
    start = current_slot(now)
    return start if start is not None and now < start + WINDOW else None


def next_slot(now):
    now = now.astimezone(BEIJING)
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    return next((midnight + timedelta(hours=hour) for hour in HOURS if hour > now.hour),
                midnight + timedelta(days=1, hours=HOURS[0]))


@dataclass(frozen=True)
class Scene:
    kind: str = "unknown"
    point: tuple[int, int] | None = None
    back: tuple[int, int] | None = None


class Detector:
    def __init__(self):
        paths = {path.stem: path for path in (ASSETS / "wave").glob("*.png")}
        paths.update({"play": ASSETS / "rally/home-play.png", "gold": ASSETS / "rally/home-gold.png",
                      "candy-tab": ASSETS / "home/candy.png",
                      "receipt": ASSETS / "mvp/gift-receipt-native.png"})
        self.templates = {name: cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
                          for name, path in paths.items()}
        # The same 恭喜获得 title is larger on the 432-wide wave canvas.
        self.templates["receipt"] = cv2.resize(self.templates["receipt"], (214, 62))

    def first_difficulty(self, gray):
        # The left column grows upward as more difficulties become available.
        option = self.templates["first-option"]
        point = locate(gray, option, (65, 390, 205, 530), .88, lit=True)
        if point is None:
            return None
        # Other rows share the two large 难度 glyphs. Verify the trailing 1 separately.
        height, width = option.shape
        left, top = point[0] - width // 2, point[1] - height // 2
        label = gray[top:top + height, left:left + width]
        score = cv2.matchTemplate(label[:, -15:], option[:, -15:], cv2.TM_CCOEFF_NORMED)[0, 0]
        return point if score >= .88 else None

    def read(self, frame, rally_kind=None):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        def find(name, bounds, threshold=.88):
            template = self.templates.get(name)
            return locate(gray, template, bounds, threshold) if template is not None else None

        if (find("result-title", (40, 115, 392, 330))
                or (find("result-difficulty", (185, 310, 272, 363))
                    and find("result-stats", (4, 878, 65, 938)))):
            return Scene("result", find("result-exit", (65, 730, 367, 960)))
        if find("battle-hud", (0, 0, 432, 180)):
            return Scene("battle")
        if find("found", (145, 331, 288, 394)):
            return Scene("found", find("confirm-match", (172, 571, 263, 649)))
        if find("queue", (133, 331, 301, 394)):
            return Scene("queue")

        title = locate(gray, self.templates["receipt"], (70, 50, 362, 210), .9, lit=True)
        if title:
            # Task rewards have no confirm button. Stay above the item and off the dimmed task controls.
            x, y = title
            blank = gray[y+55:y+72, x-12:x+13]
            items = gray[315:630, 40:392]
            if (abs(x - 216) <= 12 and blank.max() < 55 and blank.std() < 5
                    and np.mean(items < 95) > .7 and np.mean(items > 160) > .01):
                return Scene("reward", (x, y + 63))

        if rally_kind in {"chat", "chat_channels"}:
            return Scene("rally-chat", back=find("rally-chat-close", (191, 901, 241, 958)))
        if rally_kind == "map":
            return Scene("rally-map", back=find("rally-map-close", (190, 905, 242, 957)))

        if find("title", (145, 2, 288, 43)):
            if back := find("prepare-back", (7, 885, 62, 944)):
                if (find("zero-attempts", (308, 870, 369, 898), .94)
                        and find("wait-next-wave", (254, 889, 422, 940), .91)):
                    return Scene("no_attempts", back=back)
                if find("difficulty-up", (259, 681, 302, 723)):
                    return Scene("difficulty", self.first_difficulty(gray), back)
                dropdown = find("difficulty-down", (259, 681, 302, 723))
                if dropdown and find("first-selected", (163, 684, 251, 719)):
                    match = find("match", (266, 891, 420, 935))
                    if match:
                        blue, green, red = frame[904, 276].astype(int)
                        if red > 200 and green > 135 and red - blue > 100:
                            return Scene("ready", match, back)
                    return Scene("prepare", back=back)
                return Scene("prepare", dropdown, back)
            if back := find("lobby-close", (193, 919, 239, 960)):
                return Scene("lobby", find("lobby-battle", (143, 748, 284, 866), .84), back)

        if home_gold(gray, self.templates["play"], self.templates["gold"]):
            if banner := find("camp-banner", (8, 25, 228, 110), .91):
                return Scene("camp", banner)
            entrance_area = (2, 89, 76, 155)
            if entrance := (find("camp-entrance", entrance_area, .83)
                            or find("camp-entrance-glow", entrance_area, .83)):
                return Scene("camp", entrance)
            if camp := find("camp-tab", (329, 858, 432, 960)):
                return Scene("candy", camp)
            if find("candy-tab", (329, 858, 432, 960)):
                return Scene("camp")
        return Scene()


@dataclass(frozen=True)
class Action:
    kind: str
    point: tuple[int, int]
    scene: Scene
    slot: datetime | None = None
    manual: bool = False


class Run:
    def __init__(self, path: Path, device, log):
        self.path, self.device, self.log = path, device, log
        self.records = read_json(path) if path.is_file() else {}
        self.entry = self.records.get(device)
        if self.entry is not None:
            if (not isinstance(self.entry, dict)
                    or self.entry.get("state") not in {"submitted", "returning", "closed", "complete",
                                                       "depleted", "skipped"}):
                raise ValueError("臭潮场次记录格式异常。")
            key = self.entry.get("slot")
            try:
                stamp = datetime.fromisoformat(key)
                if (stamp.utcoffset() != BEIJING.utcoffset(None) or slot_at(stamp) != stamp
                        or stamp.isoformat() != key):
                    raise ValueError
            except (TypeError, ValueError):
                raise ValueError("臭潮场次时间格式异常。") from None
        self.visit = False
        self.submitted_at = None

    @property
    def pending(self):
        return self.entry is not None and self.entry["state"] in {"submitted", "returning", "depleted"}

    @property
    def exhausted(self):
        return self.entry is not None and self.entry["state"] in {"depleted", "skipped"}

    def can_submit(self, slot):
        return slot is not None and (self.entry is None or slot.isoformat() > self.entry["slot"])

    def store(self, entry):
        records = dict(self.records)
        if entry is None:
            records.pop(self.device, None)
        else:
            records[self.device] = entry
        write_json(self.path, records)
        self.records, self.entry = records, entry

    def returned(self):
        if self.exhausted:
            state, message = "skipped", "臭潮次数已用完，已回到营地"
        elif self.entry["state"] == "returning":
            state, message = "complete", "已回到营地"
        else:
            state, message = "closed", "已回营地，未确认结算"
        self.store({**self.entry, "state": state})
        self.log(message, 场次=self.entry["slot"])

    def step(self, scene, wall, tick, *, start=True, manual_slot=None):
        manual = manual_slot is not None and current_slot(wall) == manual_slot
        slot = manual_slot if manual else slot_at(wall) if start else None
        kind = scene.kind
        if kind == "reward" and (self.pending or self.visit or self.can_submit(slot)):
            return Action("reward", scene.point, scene), "点击「恭喜获得」下方空白处，继续臭潮流程。"
        if kind == "no_attempts" and not self.pending and self.can_submit(slot):
            self.store({"slot": slot.isoformat(), "state": "depleted"})
            self.log("臭潮次数已用完，跳过匹配", 场次=self.entry["slot"])
        if self.pending:
            if not self.exhausted:
                if self.submitted_at is None:
                    self.submitted_at = tick
                if kind == "result":
                    if scene.point is not None:
                        return Action("result", scene.point, scene), "确认臭潮结算。"
                    return None, RecognitionWait("等待识别臭潮结算按钮。")
                if kind == "battle":
                    return None, "臭潮战斗中，等待结算。"
                if kind == "queue":
                    return None, "等待自动匹配入场。"
                if kind == "found":
                    if scene.point is not None:
                        return Action("confirm", scene.point, scene), "已找到同伴，确认入场。"
                    return None, "等待匹配确认。"
                if self.entry["state"] != "returning" and tick - self.submitted_at < MATCH_SETTLE_SECONDS:
                    return None, "已提交匹配，等待游戏回显。"
            leaving = "本场臭潮次数已用完，返回营地。" if self.exhausted else "退出臭潮并返回营地。"
            if kind == "camp":
                self.returned()
                self.visit = False
            elif kind == "candy":
                return Action("camp", scene.point, scene), leaving
            elif scene.back:
                return Action("back", scene.back, scene), leaving
            else:
                waiting = leaving if self.exhausted else "等待匹配、战斗或结算画面。"
                return None, RecognitionWait(waiting)
        if not self.can_submit(slot):
            if self.visit and scene.back:
                return Action("back", scene.back, scene), "匹配窗口已结束，返回营地。"
            if self.visit and kind == "candy":
                return Action("camp", scene.point, scene), "匹配窗口已结束，返回营地。"
            if kind == "camp":
                self.visit = False
            next_at = next_slot(wall)
            return None, f"等待下一场 · 北京时间 {next_at:%m-%d %H:%M}。"
        if kind in {"candy", "camp", "lobby", "prepare", "difficulty", "ready"}:
            if scene.point is None:
                return None, RecognitionWait("等待识别臭潮入口、难度 1 或可用的自动匹配按钮。")
            self.visit = True
            if kind == "ready":
                return Action("match", scene.point, scene, slot, manual), "以难度 1 提交自动匹配。"
            return Action(kind, scene.point, scene, slot, manual), "前往臭潮并选择难度 1。"
        return None, RecognitionWait("等待营地或臭潮准备画面。")
