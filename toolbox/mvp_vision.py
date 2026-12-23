# SPDX-License-Identifier: GPL-3.0-only
"""Recognize UID search, the visitor's gift UI, and settlement popups."""
from dataclasses import dataclass
import re

import cv2
import numpy as np

from rally.vision import Detector as RallyDetector
from rally.vision import chat_layout
from .navigation import ASSETS, home_gold, locate
from .ocr import read_texts


ZH = "zh-Hans-CN"
SIZE = (432, 960)
CLOSE_ZONE = (184, 900, 247, 958)
HALL_MARKER_ZONE = (2, 125, 430, 814)
HALL_MARKER_THRESHOLD = .83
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
    uid_empty: bool = False
    notice: str = ""
    search_button: tuple[int, int] | None = None
    marker_scale: float | None = None


def normalize(text):
    return re.sub(r"\s+", "", text.upper().replace("：", ":"))


def scaled_templates(source):
    for step in range(10, 41):
        scale = step / 20
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        scaled = cv2.resize(source, None, fx=scale, fy=scale, interpolation=interpolation)
        yield scale, cv2.GaussianBlur(scaled, (3, 3), .7)


def hall_marker_templates(source):
    # The source contains only the gift and the yellow interior of its bubble.
    height, width = source.shape
    for scale, scaled in scaled_templates(source):
        # Remove one pixel per edge so the 3x3 blur also stays inside the icon on screen.
        center = (round((width // 2) * scale) - 1, round((height // 2) * scale) - 1)
        yield scale, scaled[1:-1, 1:-1].copy(), center


def has_gift_colors(frame, x, y, scale):
    radius = round(9 * scale)
    hsv = cv2.cvtColor(frame[y-radius:y+radius+1, x-radius:x+radius+1], cv2.COLOR_BGR2HSV)
    yellow = cv2.countNonZero(cv2.inRange(hsv, (15, 105, 130), (44, 255, 255)))
    purple = cv2.countNonZero(cv2.inRange(hsv, (125, 90, 90), (177, 255, 255)))
    area = hsv.shape[0] * hsv.shape[1]
    # Yellow-centred pink flowers also match the small grayscale template.
    # The gift has a blue ribbon down its middle, even at half scale.
    band = max(1, radius // 3)
    ribbon = cv2.inRange(hsv[:, radius-band:radius+band+1], (75, 32, 105), (130, 255, 255))
    return yellow * 100 >= 5 * area and purple * 100 >= 8 * area and cv2.countNonZero(ribbon) * 100 >= 4 * area


def component_boxes(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.boundingRect(contour) for contour in contours]


def word_regions(ink):
    # Join neighbouring strokes into lines and include the outline of the text.
    joined = cv2.dilate(ink, np.ones((3, 21), np.uint8))
    regions = []
    for x, y, w, h in component_boxes(joined):
        if w >= 21 and h >= 4 and w >= 2*h:
            pad = max(4, round(.6*h))
            left, top = max(0, x-pad), max(0, y-pad)
            regions.append((left, top, min(ink.shape[1], x+w+pad)-left,
                            min(ink.shape[0], y+h+pad)-top))
    return regions


def settled_marbles(below, bright, title, kernel):
    # After the flash, two front marbles and one behind them remain in a
    # purple glow. Measure their highlights relative to the glow, not the screen.
    violet = cv2.inRange(below, (125, 95, 108), (169, 255, 255))
    halo = cv2.morphologyEx(violet, cv2.MORPH_CLOSE, kernel)
    for x, y, w, h in component_boxes(halo):
        if not (.4*title[2] <= w <= title[2] and 1.3*title[3] <= h <= 3*title[3]):
            continue
        if cv2.countNonZero(violet[y:y+h, x:x+w]) < .25*w*h:
            continue
        patch = bright[y:y+h, x:x+w]
        amount = patch[round(.7*h):, w//5:4*w//5]
        if not .04*amount.size <= cv2.countNonZero(amount) <= .45*amount.size:
            continue
        highlights = [((a+dx/2)/w, (b+dy/2)/h) for a, b, dx, dy in component_boxes(patch)
                      if .16*w <= dx <= .4*w and .08*h <= dy <= .42*h]
        if all(any(abs(cx-u) <= .10 and abs(cy-v) <= .10 for cx, cy in highlights)
               for u, v in ((.35, .51), (.65, .51), (.54, .29))):
            return x, y+title[1]+title[3], w, h
    return None


def receipt_orb(hsv, title):
    # The white glow and purple marbles form a bright group below the heading.
    _, top, _, title_h = title
    start = top + title_h
    below = hsv[start:]
    if not below.size:
        return None
    bright = cv2.inRange(below, (0, 0, 215), (179, 88, 255))
    width = max(3, round(title_h * .16)) | 1
    kernel = np.ones((width, width), np.uint8)
    joined = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel)
    best, best_area = None, 0
    for x, y, w, h in component_boxes(joined):
        if min(w, h) < title_h * .42 or not .4 <= w / h <= 2.2:
            continue
        area = w * h
        if area <= best_area or cv2.countNonZero(bright[y:y+h, x:x+w]) < .12 * area:
            continue
        colors = below[y:y+h, x:x+w]
        purple = cv2.inRange(colors, (117, 60, 120), (170, 255, 255))
        gold = cv2.inRange(colors, (10, 80, 160), (43, 255, 255))
        if cv2.countNonZero(purple) >= .012 * area and cv2.countNonZero(gold) >= .012 * area:
            best, best_area = (x, y+start, w, h), area
    return best or settled_marbles(below, bright, title, kernel)


def receipt_blank(gray, title, orb):
    x, y, w, h = orb or title
    radius = max(2, round(title[3] * .13))
    # Sample below the actual reward first, then the gap above it.
    for direction in ((1, -1) if orb else (1,)):
        edge = y+h if direction == 1 else y
        for offset in (0., -.2, .2, -.4, .4):
            cx = x + round((.5+offset)*w)
            if cx-radius < 0 or cx+radius >= gray.shape[1]:
                continue
            for step in (.35, .55, .75, 1., 1.4, 2.):
                cy = edge + direction * max(radius+1, round(step*h))
                if cy-radius <= title[1]+title[3] or cy+radius >= gray.shape[0]:
                    continue
                patch = gray[cy-radius:cy+radius+1, cx-radius:cx+radius+1]
                if patch.max() <= 45 and patch.std() <= 4:
                    return cx, cy
    return None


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
        self.hall_templates = tuple(hall_marker_templates(self.templates["banquet-marker"]))
        # Keep the original recording and the older portrait replay as distinct references.
        self.gift_templates = {
            name: [template for reference in (name + "-native", name)
                   for _, template in scaled_templates(self.templates[reference])]
            for name in ("gift-blessing", "gift-choose", "gift-ok", "gift-receipt")
        }
        # The recording's progress bar obscures the bottom of 好的. Include the full game label.
        self.gift_templates["gift-ok"].extend(
            template for _, template in scaled_templates(self.templates["gift-ok-clean"]))

    def find(self, gray, name, bounds, threshold=.88, *, lit=False):
        template = self.templates[name]
        if lit and not (template >= 212).any():
            return locate(gray, template, bounds, threshold)
        return locate(gray, template, bounds, threshold, lit=lit)

    def gift_word(self, gray, name, regions, threshold=.87):
        best = None
        for x, y, w, h in regions:
            view = gray[y:y+h, x:x+w]
            for template in self.gift_templates[name]:
                th, tw = template.shape
                if tw > w or th > h:
                    continue
                _, score, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(view, template, cv2.TM_CCOEFF_NORMED))
                if score >= threshold:
                    best, threshold = (x+dx, y+dy, tw, th), score
        return best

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
        if (chat_close := self.find(gray, "chat-close", CLOSE_ZONE, lit=True)) and chat_layout(
                gray, self.templates["chat-emoji"]):
            return Scene("chat", back=chat_close)
        if self.find(gray, "friend-tab", (20, 277, 150, 329), lit=True):
            scene = self.find_player(gray, close)
            if scene is not None:
                return scene
        if home_gold(gray, self.templates["play"], self.templates["gold"]):
            friends = self.find(gray, "friend-icon", (365, 744, 432, 870), .84, lit=True)
            return Scene("home", friends)
        if close and self.find(gray, "visitor-like", (353, 790, 432, 913), .84, lit=True):
            if looking_for_gift and (marker := self.find_hall_marker(frame, gray)):
                point, scale = marker
                return Scene("visitor", point, close, marker_scale=scale)
            return Scene("visitor", back=close)
        if looking_for_gift and (gift := self.gift(frame, gray, close, gift_open=gift_open)):
            return gift
        if handle_notices:
            if self.rally_notices is None:
                self.rally_notices = RallyDetector(self.ocr)
            notice = (self.rally_notices.daily_report(gray) or self.rally_notices.day_card(frame, gray)
                      or self.rally_notices.rally_failure(frame, gray) or self.rally_notices.battle_result(frame, gray))
            if notice and (label := notice.day_heading or NOTICE_LABELS.get(notice.kind)):
                return Scene("notice", back=notice.close, notice=label)
        return Scene()

    def find_hall_marker(self, frame, gray):
        left, top, right, bottom = HALL_MARKER_ZONE
        # Smooth pixel-level differences from JPEG compression and emulator sampling.
        view = cv2.GaussianBlur(gray[top:bottom, left:right], (3, 3), .7)
        best = None
        best_score = -1.
        for scale, template, (center_x, center_y) in self.hall_templates:
            scores = cv2.matchTemplate(view, template, cv2.TM_CCOEFF_NORMED)
            rows, cols = np.nonzero(scores >= max(HALL_MARKER_THRESHOLD, best_score))
            for row, col in zip(rows.tolist(), cols.tolist()):
                score = float(scores[row, col])
                x = left + col + center_x
                y = top + row + center_y
                if score > best_score and has_gift_colors(frame, x, y, scale):
                    best, best_score = ((x, y), scale), score
        return best

    def find_player(self, gray, close):
        search = self.find(gray, "magnifier", (369, 370, 415, 422), .85, lit=True)
        if not search:
            return None
        if visit := self.find(gray, "visit", (17, 780, 114, 865), .87, lit=True):
            return Scene("profile", visit, close)
        if not close:
            # The tap animation covers the middle of the grey placeholder.
            # A filled field starts with a white digit to the left of that flash.
            empty = (self.find(gray, "empty-uid", (21, 374, 174, 415), .94) is not None
                     or not np.any(gray[386:405, 31:43] > 200))
            if confirm := self.find(gray, "editor-confirm", (374, 906, 432, 960), .85):
                return Scene("editor", confirm, uid_empty=empty)
            # Android software keyboards can move the native editor above their keys.
            if confirm := self.find(gray, "editor-confirm", (374, 640, 432, 909), .9):
                return Scene("editor", confirm, uid_empty=empty)
            return Scene()
        if self.find(gray, "search-results", (154, 414, 278, 450), lit=True):
            level = self.find(gray, "result-level", (104, 478, 154, 534), .9)
            return Scene("results", (71, 493) if level else None, close, search_button=search)
        return Scene("friends", back=close, search_button=search)

    def gift(self, frame, gray, close, *, gift_open):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        smooth = cv2.GaussianBlur(gray, (3, 3), .7)
        if gift_open:
            gold = cv2.inRange(hsv, (10, 65, 165), (43, 255, 255))
            title = self.gift_word(smooth, "gift-receipt", word_regions(gold), .84)
            if title:
                orb = receipt_orb(hsv, title)
                return Scene("claimed" if orb else "receipt", receipt_blank(gray, title, orb), close)

        green = cv2.inRange(hsv, (29, 95, 100), (95, 255, 255))
        buttons = sorted((x, y, w, h) for x, y, w, h in component_boxes(green)
                         if w > 1.25*h and cv2.countNonZero(green[y:y+h, x:x+w]) >= .4*w*h)
        red = cv2.inRange(hsv, (0, 100, 30), (12, 255, 225))
        white = cv2.inRange(hsv, (0, 0, 140), (179, 100, 255))
        label_ink = white & cv2.dilate(red, np.ones((9, 9), np.uint8))
        blessing = self.gift_word(smooth, "gift-blessing", word_regions(label_ink))
        for x, y, w, h in buttons:
            region = [(x, y, w, h)]
            center = (x+w//2, y+h//2)
            if gift_open and self.gift_word(smooth, "gift-ok", region, .84):
                return Scene("confirm_gift", center, close)
            if blessing and center[1] > blessing[1]+blessing[3] and self.gift_word(smooth, "gift-choose", region, .84):
                return Scene("claim", center, close)
        if gift_open:
            for line, _ in self.ocr.read_lines([(ZH, gray)])[0]:
                if result := GIFT_RESULTS.get(normalize(line)):
                    return Scene(result, back=close)
        if close and "荣誉墙" in self.texts(frame, (95, 0, 337, 115))[0]:
            return Scene("hall", back=close)
        if blessing or (gift_open and close):
            return Scene("gift", back=close)
        return None
