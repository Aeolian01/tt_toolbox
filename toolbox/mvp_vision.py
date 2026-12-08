# SPDX-License-Identifier: GPL-3.0-only
"""Recognize UID search, the visitor's gift UI, and settlement popups."""
from dataclasses import dataclass
import re

import cv2
import numpy as np

from rally.vision import Detector as RallyDetector
from .navigation import ASSETS, home_gold, locate
from .ocr import read_texts


ZH = "zh-Hans-CN"
SIZE = (432, 960)
CLOSE_ZONE = (184, 900, 247, 958)
NOTICE_LABELS = {
    "daily_report": "昨日战报", "day_card": "夺金日期提示", "battle_result": "总攻结算",
    "rally_failure": "总攻未完成", "rally_failure_wait": "总攻未完成",
    "result_wait": "总攻结算", "result_covered": "待关闭的总攻详情",
}
GIFT_RESULTS = {
    "已领取": "already", "你已领取": "already", "你已经领取过了": "already",
    "已抢完": "empty", "已领完": "empty", "礼盒已领完": "empty", "红包已被领完": "empty",
    "已过期": "expired", "礼盒已过期": "expired",
}


@dataclass(frozen=True)
class Scene:
    kind: str = "unknown"
    point: tuple[int, int] | None = None
    back: tuple[int, int] | None = None
    uid: str | None = None
    notice: str = ""
    search_button: tuple[int, int] | None = None


def normalize(text):
    return re.sub(r"\s+", "", text.upper().replace("：", ":"))


class Detector:
    def __init__(self, ocr):
        self.ocr = ocr
        self.rally_notices = None
        paths = {path.stem: path for path in (ASSETS / "mvp").glob("*.png")}
        paths.update({"close": ASSETS / "wave/rally-map-close.png",
                      "chat-close": ASSETS / "wave/rally-chat-close.png",
                      "map-chat": ASSETS / "rally/map-chat.png",
                      "map-battle": ASSETS / "rally/map-battle.png",
                      "chat-emoji": ASSETS / "rally/chat-emoji.png",
                      "play": ASSETS / "rally/home-play.png", "gold": ASSETS / "rally/home-gold.png"})
        self.templates = {
            name: cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
            for name, path in paths.items()
        }
        if any(template is None for template in self.templates.values()):
            raise ValueError("夺金 MVP 红包识别模板无法读取。")
        # Some visitor camps show the thumbs-up icon without its label.
        self.templates["visitor-like"] = self.templates["visitor-like"][:45]
        self.gift_templates = {}
        for name in ("banquet-marker", "gift-blessing", "gift-choose", "gift-ok", "gift-receipt"):
            widths = (1., .88, 1.12, 1.22) if name == "gift-receipt" else (1., .88, 1.12)
            self.gift_templates[name] = tuple(cv2.resize(self.templates[name], None, fx=x, fy=y)
                                              for x in widths for y in (1., .78, .62))

    def find(self, gray, name, bounds, threshold=.88, *, lit=False):
        template = self.templates[name]
        if lit and not (template >= 212).any():
            return locate(gray, template, bounds, threshold)
        return locate(gray, template, bounds, threshold, lit=lit)

    def gift_anchor(self, gray, name, bounds, threshold=.84):
        return next((point for version in self.gift_templates[name]
                     if (point := locate(gray, version, bounds, threshold))), None)

    def texts(self, frame, *areas, language=ZH):
        return tuple(normalize(text) for text in read_texts(
            self.ocr, [(language, frame[y:b, x:r]) for x, y, r, b in areas]))

    def read(self, frame, *, looking_for_gift=False, gift_open=False, handle_notices=False):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        close = self.find(gray, "close", CLOSE_ZONE, lit=True)
        if (self.find(gray, "mvp-reward", (55, 277, 183, 337), lit=True)
                and self.find(gray, "team-reward", (158, 354, 272, 399), lit=True)):
            return Scene("settlement", back=close)
        if (self.find(gray, "map-chat", (369, 747, 432, 820), .83, lit=True)
                and self.find(gray, "map-battle", (76, 809, 173, 893), .83, lit=True)):
            return Scene("map", back=close)
        if (chat_close := self.find(gray, "chat-close", CLOSE_ZONE, lit=True)) and self.find(
                gray, "chat-emoji", (289, 743, 333, 789), .86, lit=True):
            return Scene("chat", back=chat_close)
        if self.find(gray, "friend-tab", (20, 277, 150, 329), lit=True):
            scene = self.find_player(gray, close)
            if scene is not None:
                return scene
        if home_gold(gray, self.templates["play"], self.templates["gold"]):
            friends = self.find(gray, "friend-icon", (365, 744, 432, 829), .84, lit=True)
            return Scene("home", friends)
        if close and self.find(gray, "visitor-like", (353, 790, 432, 913), .84, lit=True):
            marker = self.find_hall_marker(frame, gray) if looking_for_gift else None
            return Scene("visitor", marker, close)
        if looking_for_gift and (gift := self.gift(frame, gray, close, gift_open=gift_open)):
            return gift
        if handle_notices:
            if self.rally_notices is None:
                self.rally_notices = RallyDetector(self.ocr)
            notice = (self.rally_notices.daily_report(gray) or self.rally_notices.day_card(frame, gray)
                      or self.rally_notices.rally_failure(frame, gray) or self.rally_notices.battle_result(frame, gray))
            if notice:
                return Scene("notice", back=notice.close, notice=notice.day_heading or NOTICE_LABELS[notice.kind])
        return Scene()

    def find_hall_marker(self, frame, gray):
        marker = self.gift_anchor(gray, "banquet-marker", (2, 125, 430, 814), .83)
        if marker:
            x, y = marker
            crop = frame[y-9:y+10, x-9:x+10]
            if crop.size:
                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                yellow = cv2.inRange(hsv, (15, 105, 130), (44, 255, 255))
                purple = cv2.inRange(hsv, (125, 90, 90), (177, 255, 255))
                if np.count_nonzero(yellow) >= 10 and np.count_nonzero(purple) >= 6:
                    return marker
        return None

    def find_player(self, gray, close):
        search = self.find(gray, "magnifier", (369, 370, 415, 422), .85, lit=True)
        if not search:
            return None
        if visit := self.find(gray, "visit", (17, 780, 114, 865), .87, lit=True):
            return Scene("profile", visit, close)
        empty = self.find(gray, "empty-uid", (21, 374, 174, 415), .94)
        digits = self.texts(gray, (28, 380, 355, 415), language="en-US")[0] if not empty else ""
        if digits and not re.fullmatch(r"[0-9]+", digits):
            return Scene()
        if not close:
            if confirm := self.find(gray, "editor-confirm", (374, 906, 432, 960), .85):
                return Scene("editor", confirm, uid=digits)
            # Android software keyboards can move the native editor above their keys.
            if confirm := self.find(gray, "editor-confirm", (374, 640, 432, 909), .9):
                return Scene("editor", confirm, uid=digits)
            return Scene()
        if self.find(gray, "search-results", (154, 414, 278, 450), lit=True):
            level = self.find(gray, "result-level", (104, 478, 154, 534), .9)
            return Scene("results", (71, 493) if level else None, close, digits, search_button=search)
        return Scene("friends", back=close, uid=digits, search_button=search)

    def gift(self, frame, gray, close, *, gift_open):
        if self.gift_anchor(gray, "gift-receipt", (96, 62, 336, 233), .87):
            blank = None
            # Use the dark gap between the cards behind the receipt.
            for y in (764, 364):
                patch = gray[y-9:y+10, 207:226]
                if patch.max() <= 45 and patch.std() <= 4:
                    blank = (216, y)
                    break
            reward = frame[395:638, 145:287]
            hsv = cv2.cvtColor(reward, cv2.COLOR_BGR2HSV)
            purple = cv2.inRange(hsv, (117, 60, 120), (170, 255, 255))
            if np.count_nonzero(purple) >= 130:
                return Scene("claimed", blank, close)
            if gift_open:
                return Scene("receipt", blank, close)
        blessing = self.gift_anchor(gray, "gift-blessing", (141, 588, 293, 721), .87)
        ok = self.gift_anchor(gray, "gift-ok", (159, 791, 272, 920)) if gift_open else None
        if ok or blessing:
            green = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), (29, 95, 100), (95, 255, 255))
            if ok and green[ok[1], ok[0] - 24]:
                return Scene("confirm_gift", ok, close)
            if blessing:
                for bounds in ((74, 790, 212, 916), (220, 790, 362, 916)):
                    choose = self.gift_anchor(gray, "gift-choose", bounds, .87)
                    if choose and green[choose[1], choose[0] - 22]:
                        return Scene("claim", choose, close)
        if gift_open:
            for line in self.texts(frame, (110, 407, 324, 620), (107, 620, 324, 758), (115, 750, 324, 872)):
                if line in GIFT_RESULTS:
                    return Scene(GIFT_RESULTS[line], back=close)
        if close and "荣誉墙" in self.texts(frame, (95, 0, 337, 115))[0]:
            return Scene("hall", back=close)
        if blessing or (gift_open and close):
            return Scene("gift", back=close)
        return None
