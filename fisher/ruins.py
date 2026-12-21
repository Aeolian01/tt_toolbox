# SPDX-License-Identifier: GPL-3.0-only
"""Ruins screen recognition and a budget-limited expedition controller."""
from dataclasses import dataclass, replace
from itertools import chain
from pathlib import Path
import re
import unicodedata

import cv2
import numpy as np

from toolbox.ocr import crop_consensus, line_options, read_texts, text_options
from toolbox.recognition import RecognitionWait
from toolbox.rewards import (REWARD_BUTTON_REGION, balance_crops, crop, group_progress, grouped_reward_target,
                             has_gacha_results, normalized, reward_button_boxes, reward_button_crops,
                             reward_button_point, reward_label_point, reward_row)
from .ruins_bag import GRADE_HUES, read_backpack
from .ruins_odds import GLYPH_ASSET, SYMBOLS, OddsGlyphs, color_ink

ROOT = Path(__file__).resolve().parents[1]
SCREEN_SIZE = (432, 960)
TEMPLATE_DIR = ROOT / "assets/ruins"
MULTIPLIERS = (1, 2, 5, 10, 20, 50, 100)
TEMPLATE_REGIONS = {
    "entrance": (156, 63, 275, 94),
    "enter": (210, 829, 289, 862),
    "flying_coin": (327, 360, 358, 393),
    "floor": (151, 7, 232, 38),
    "advance": (196, 842, 236, 867),
    "advance_ring": (149, 773, 184, 840),
    "arrival": (99, 352, 252, 393),
    "fight": (273, 717, 352, 799),
    "retreat": (68, 715, 159, 799),
    "reward": (145, 893, 250, 913),
    "treasure_value": (183, 543, 211, 570),
    "triple_bonus": (120, 483, 312, 506),
    "golden_touch": (126, 482, 306, 506),
    "treasure_title": (104, 204, 328, 255),
    "rare_treasure_title": (99, 202, 335, 254),
    "backpack": (14, 535, 74, 596),
    "backpack_tip": (32, 789, 59, 815),
    "reward_accept": (164, 884, 268, 914),
    "reward_floor": (151, 7, 232, 38),
    "settlement": (112, 82, 320, 133),
    "settlement_total": (138, 830, 242, 856),
    "collect": (182, 884, 250, 918),
    "inside-1x": (192, 48, 241, 69),
}
TEMPLATE_REGIONS.update({f"entry-{value}x": (294, 778, 345, 803) for value in MULTIPLIERS})
TEMPLATE_REGIONS.update({f"inside-{value}x": (185, 47, 247, 68) for value in MULTIPLIERS if value != 1})
HEADER_REGION = (38, 0, 394, 236)
CONTROL_REGION = (12, 620, 420, 950)
COMBAT_REGION = (12, 590, 420, 888)
ADVANCE_RING_TO_CENTER = (67, 40)
ANYWHERE_REWARD_POINT = (216, 650)
BALANCE_ROWS = {"entrance": (29, 67, 130, 93), "advance": (166, 871, 274, 894)}
TORCH_NOTICE = re.compile(r"火把(?:数量|余额|道具)?(?:不足|不够)|(?:缺少|没有足够的)火把")
TORCH_STOP_REASON = "游戏提示火把不足，已暂停。"
BACKPACK_TIMEOUT = 60
RETRYABLE_CLICKS = frozenset(("enter", "advance", "battle", "retreat", "dismiss", "collect", "open_all",
                              "open_bag", "close_bag", "open_group"))
REWARD_STATES = frozenset(("reward", "reward_accept", "reward_popup", "reward_lobby", "reward_gacha",
                           "reward_group", "reward_confirm", "reward_ok"))
LABELS = {
    "unknown": "未识别画面", "entrance": "遗迹入口", "advance": "可以前进",
    "encounter": "遇到臭臭", "reward": "探险奖励", "reward_accept": "可领取奖励",
    "reward_popup": "恭喜获得", "reward_lobby": "恭喜获得", "reward_gacha": "扭蛋奖励",
    "reward_confirm": "确认扭蛋结果", "reward_ok": "奖励确认", "reward_group": "逐组开启扭蛋",
    "backpack": "核对探险背包",
    "settlement": "探险结束", "arrival": "正在切换遗迹区域", "wait": "等待画面", "torch_empty": "火把不足",
}
ACTION_LABELS = {
    "enter": "入场", "advance": "前进", "battle": "战斗", "retreat": "撤退",
    "dismiss": "领取奖励", "collect": "收下结算", "open_all": "开启全部扭蛋", "open_group": "再开一组",
    "open_bag": "打开探险背包", "close_bag": "收起探险背包",
}


def native_crop(frame, bounds):
    height, width = frame.shape[:2]
    left, top, right, bottom = bounds
    base_width, base_height = SCREEN_SIZE
    return frame[round(top * height / base_height):round(bottom * height / base_height),
                 round(left * width / base_width):round(right * width / base_width)]


def shifted(bounds, offset):
    left, top, right, bottom = bounds
    x, y = offset
    width, height = SCREEN_SIZE
    return max(0, left+x), max(0, top+y), min(width, right+x), min(height, bottom+y)


def anchor_offset(name, location):
    left, top, _, _ = TEMPLATE_REGIONS[name]
    return location[0] - left, location[1] - top


def nearby(a, b, tolerance=8):
    if a is None or b is None:
        return a == b
    return all(abs(x - y) <= tolerance for x, y in zip(a, b))


def number(text, pattern, low, high):
    match = re.fullmatch(pattern, normalized(text))
    if match:
        value = int(match[1])
        if low <= value <= high:
            return value
    return None


def _odds_text(text):
    line = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))
    # Keep all digits and signs, even in incomplete readings.
    line = re.sub(r"^[^\d%+-]+|[^\d%+-]+$", "", line)
    match = re.fullmatch(r"(\d{1,3})%(?:[+·∙・,.]?(5|8|10)%)?", line)
    if match and int(match[1]) <= 100:
        return int(match[1]), int(match[2] or 0)
    return None


def probability(*texts):
    return verified_probability(texts, None)


def verified_probability(groups, template_text):
    """A friend bonus can only complete a reading with the same base percentage."""
    template = _odds_text(template_text or "")
    if template and template[1]:
        return template
    readings = []
    for group in groups:
        texts = (group,) if isinstance(group, str) else group
        readings.append([value for text in texts if (value := _odds_text(text)) is not None])
    base = template[0] if template else crop_consensus([b for b, _ in group] for group in readings)
    if base is None:
        return None, 0
    bonuses = [[bonus for b, bonus in group if b == base and bonus] for group in readings]
    if not any(bonuses):
        return base, 0
    bonus = crop_consensus(bonuses)
    return (base, bonus) if bonus else (None, 0)


@dataclass(frozen=True)
class Scene:
    state: str
    floor: int | None = None
    multiplier: int | None = None
    balance: int | None = None
    base_chance: int | None = None
    bonus: int = 0
    reward_button: tuple[int, int] | None = None
    reward_at_entrance: bool = False
    action_points: tuple[tuple[str, tuple[int, int]], ...] = ()
    s_treasure: bool = False
    inventory_s: bool | None = None
    group_progress: tuple[int, int] | None = None

    @property
    def chance(self):
        return None if self.base_chance is None else min(100, self.base_chance + self.bonus)

    @property
    def ready(self):
        if self.state in ("entrance", "advance"):
            return self.multiplier is not None
        if self.state == "encounter":
            return self.chance is not None
        if self.state == "backpack":
            return self.inventory_s is not None
        if self.state == "reward_group":
            return self.reward_button is not None and self.group_progress is not None
        if self.state in ("reward_gacha", "reward_confirm", "reward_ok"):
            return self.reward_button is not None
        return self.state in REWARD_STATES or self.state == "settlement"

    def same_action(self, other):
        if self.group_progress != other.group_progress:
            return False
        if ((self.state, self.multiplier, self.base_chance, self.bonus, self.reward_at_entrance, self.inventory_s)
                != (other.state, other.multiplier, other.base_chance, other.bonus, other.reward_at_entrance,
                    other.inventory_s)):
            return False
        return nearby(self.reward_button, other.reward_button) and self.controls_match(other.action_points)

    def controls_match(self, points, tolerance=8):
        return len(self.action_points) == len(points) and all(
            name == other_name and nearby(point, other_point, tolerance)
            for (name, point), (other_name, other_point) in zip(self.action_points, points)
        )

    def stable_with(self, previous):
        if previous is None or not self.same_action(previous):
            return None
        return replace(self, s_treasure=self.s_treasure or previous.s_treasure,
                       floor=self.floor if self.floor == previous.floor else None,
                       balance=self.balance if self.balance == previous.balance else None)

    def rechecks(self, other):
        return (self.same_action(other)
                and (self.floor is None or other.floor is None or self.floor == other.floor)
                and (self.balance is None or other.balance is None or self.balance == other.balance))


class RuinsDetector:
    def __init__(self, ocr, template_dir=TEMPLATE_DIR):
        self.ocr = ocr
        self.templates = {}
        template_dir = Path(template_dir)
        for name in TEMPLATE_REGIONS:
            path = template_dir / f"{name}.png"
            template = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if template is None:
                raise ValueError(f"遗迹识别资源无法读取：{name}")
            self.templates[name] = template
        self.blurred_entrance = cv2.GaussianBlur(self.templates["entrance"], (17, 17), 0)
        # During the badge animation the gold fill can vanish behind the same outlined text.
        badge = self.templates["inside-1x"]
        self.one_times_ink = ((badge < 110) | (badge >= 245)).astype(np.uint8)
        self.odds_glyphs = OddsGlyphs(template_dir / GLYPH_ASSET)

    def canvas(self, raw):
        return cv2.resize(raw, SCREEN_SIZE, interpolation=cv2.INTER_AREA)

    def locate(self, gray, name, region, threshold=.84, *, template=None):
        left, top, _, _ = region
        search = crop(gray, region)
        template = self.templates[name] if template is None else template
        if any(actual < needed for actual, needed in zip(search.shape, template.shape)):
            return None
        _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED))
        return (left+x, top+y) if score >= threshold else None

    def center(self, name, location):
        height, width = self.templates[name].shape
        return location[0] + width//2, location[1] + height//2

    def floor_header(self, gray):
        return self.locate(gray, "floor", HEADER_REGION, .82)

    def arrival_banner(self, gray):
        return self.locate(gray, "arrival", (40, 245, 390, 492), .75) is not None

    def collecting_proceeds(self, gray):
        # Exclude the fixed currency icons in the lobby header.
        return self.locate(gray, "flying_coin", (55, 200, 394, 800), .84) is not None

    def advance_point(self, gray):
        # Match the lit lower arc, which excludes the animated torch and the floor artwork.
        trim = 30
        arc = self.templates["advance_ring"][trim:]
        scores = cv2.matchTemplate(crop(gray, CONTROL_REGION), arc, cv2.TM_SQDIFF_NORMED)
        error, _, (x, y), _ = cv2.minMaxLoc(scores)
        if error > .04:
            return None
        ring = CONTROL_REGION[0] + x, CONTROL_REGION[1] + y - trim
        offset = anchor_offset("advance_ring", ring)
        # The top six rows of the label template also contain the tip of the torch handle.
        text = self.templates["advance"][6:]
        if self.locate(gray, "advance", shifted((192, 844, 240, 871), offset), .76, template=text) is None:
            return None
        return ring[0] + ADVANCE_RING_TO_CENTER[0], ring[1] + ADVANCE_RING_TO_CENTER[1]

    def backpack_button(self, gray):
        if location := self.locate(gray, "backpack", (0, 485, 105, 905), .84):
            return self.center("backpack", location)
        return None

    def backpack_open(self, gray, button):
        if button is None:
            return False
        x, y = button
        return self.locate(gray, "backpack_tip", (x-20, y-70, x+23, y-32), .78) is not None

    def action_points(self, gray, state):
        if state == "backpack":
            button = self.backpack_button(gray)
            return (("close_bag", button),) if self.backpack_open(gray, button) else ()
        if state == "entrance":
            enter = self.locate(gray, "enter", CONTROL_REGION)
            if (enter is not None and self.locate(gray, "entrance", HEADER_REGION) is not None
                    and not self.collecting_proceeds(gray)):
                return (("enter", self.center("enter", enter)),)
        if state == "advance":
            # The button stays lit through the arrival animation, but ignores taps.
            if (point := self.advance_point(gray)) and not self.arrival_banner(gray):
                return (("advance", point),)
        if state == "encounter" and self.floor_header(gray) is not None:
            fight = self.locate(gray, "fight", COMBAT_REGION)
            retreat = self.locate(gray, "retreat", COMBAT_REGION)
            if (fight is not None and retreat is not None
                    and 158 <= fight[0] - retreat[0] <= 255 and abs(fight[1] - retreat[1]) <= 18):
                combat = (("battle", self.center("fight", fight)), ("retreat", self.center("retreat", retreat)))
                button = self.backpack_button(gray)
                return (*combat, ("open_bag", button)) if button else combat
        return ()

    def identify(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Confetti can cover the title. The total above the button also identifies settlement.
        if (self.settlement_button(gray) is not None
                and (self.locate(gray, "settlement", HEADER_REGION) is not None
                     or self.locate(gray, "settlement_total", (60, 740, 345, 881), .91) is not None)):
            return "settlement"
        lobby_reward = self.locate(gray, "entrance", HEADER_REGION, .80, template=self.blurred_entrance)
        behind_reward = not lobby_reward and self.locate(gray, "reward_floor", HEADER_REGION, .76)
        if (self.locate(gray, "reward_accept", REWARD_BUTTON_REGION, .86) is not None
                and (behind_reward or any(self.locate(gray, name, (65, 370, 368, 555), .9) is not None
                                          for name in ("triple_bonus", "golden_touch")))):
            return "reward_accept"
        # The floor header can be partly sharp and partly blurred during a drop.
        if (not lobby_reward and self.locate(gray, "reward", REWARD_BUTTON_REGION, .85) is not None
                and (behind_reward or self.locate(gray, "treasure_value", (130, 515, 260, 587), .91)
                     or any(self.locate(gray, title, (48, 100, 384, 340)) is not None
                            for title in ("treasure_title", "rare_treasure_title"))
                     or self.has_s_treasure(frame))):
            return "reward"
        if self.ocr is not None and (behind_reward or lobby_reward) and self.has_reward_title(frame):
            return "reward_lobby" if lobby_reward else "reward_popup"
        for state in ("entrance", "encounter", "advance"):
            if points := self.action_points(gray, state):
                if state in ("encounter", "advance"):
                    button = dict(points).get("open_bag") if state == "encounter" else self.backpack_button(gray)
                    if self.backpack_open(gray, button):
                        return "backpack"
                return state
        # A banner does not prove that a paid press was accepted.
        if self.arrival_banner(gray):
            return "arrival"
        if self.locate(gray, "entrance", HEADER_REGION) is not None and self.collecting_proceeds(gray):
            return "wait"
        return "wait" if self.floor_header(gray) is not None else "unknown"

    def settlement_button(self, gray):
        if location := self.locate(gray, "collect", REWARD_BUTTON_REGION):
            return self.center("collect", location)
        return None

    def has_reward_title(self, frame):
        title = crop(frame, (64, 72, 368, 273))
        hsv = cv2.cvtColor(title, cv2.COLOR_BGR2HSV)
        gold = cv2.inRange(hsv, (13, 38, 135), (46, 255, 255))
        readings = self.ocr.read_lines([("zh-Hans-CN", title), ("zh-Hans-CN", 255 - gold)])
        return any(normalized(text).rstrip("!") == "恭喜获得"
                   for lines in readings for text, _ in lines)

    has_gacha_results = staticmethod(has_gacha_results)

    def read_reward_buttons(self, frame, *, state="unknown"):
        left, top, _, _ = REWARD_BUTTON_REGION
        row, hsv, green = reward_row(frame)
        if cv2.countNonZero(green) < .01 * green.size:
            return None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        at_entrance = self.locate(gray, "entrance", HEADER_REGION, .80,
                                  template=self.blurred_entrance) is not None
        if not at_entrance and self.locate(gray, "reward_floor", HEADER_REGION, .76) is None:
            return None
        green_buttons = reward_button_boxes(green)
        grouped, point = grouped_reward_target(self.ocr, row, hsv, green, green_buttons)
        if grouped:
            if point is None:
                return Scene("wait")
            return Scene("reward_gacha", reward_button=point, reward_at_entrance=at_entrance)
        if len(green_buttons) == 1:
            box, = green_buttons
            color, contrast = line_options(self.ocr, reward_button_crops(row, hsv, box))
            mask = crop(green, box)
            offset = (left + box[0], top + box[1])
            if any(normalized(text) == "再开一组" for text, _ in chain.from_iterable((*color, *contrast))):
                if (mask.shape[1] < .7 * row.shape[1] or not self.has_gacha_results(frame)
                        or not reward_label_point(color, contrast, "再开一组", mask, offset)):
                    return Scene("wait")
                if progress := group_progress(self.ocr, row, box):
                    point = (left + (box[0]+box[2])//2, top + (box[1]+box[3])//2)
                    return Scene("reward_group", reward_button=point, reward_at_entrance=at_entrance,
                                 group_progress=progress)
                return Scene("wait")
            claim = reward_label_point(color, contrast, "开心收下", mask, offset)
            if claim:
                return Scene("reward_accept", reward_button=claim, reward_at_entrance=at_entrance)
            if point := reward_label_point(color, contrast, "好的", mask, offset):
                return Scene("reward_ok", reward_button=point, reward_at_entrance=at_entrance)
            for label in ("确定", "确认"):
                if point := reward_label_point(color, contrast, label, mask, offset):
                    if mask.shape[1] >= .7 * row.shape[1] and self.has_gacha_results(frame):
                        return Scene("reward_confirm", reward_button=point, reward_at_entrance=at_entrance)
                    return Scene("wait")
        if cv2.countNonZero(green) >= .04 * green.size:
            full_options, = line_options(self.ocr, [("zh-Hans-CN", row)])
            for lines in full_options:
                if claim := reward_button_point(lines, "开心收下", green, (left, top)):
                    return Scene("reward_accept", reward_button=claim, reward_at_entrance=at_entrance)
        # A result sheet with a visible control must not fall through to a blank-area dismissal.
        if state in ("reward_lobby", "reward_popup") and green_buttons and self.has_gacha_results(frame):
            return Scene("wait")
        return None

    @staticmethod
    def reward_button_unchanged(reference, latest, point):
        x, y = point
        height, width = reference.shape[:2]
        left, right = max(5, x-55), min(width-5, x+55)
        top, bottom = max(5, y-14), min(height-5, y+14)
        label = cv2.cvtColor(reference[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
        search = cv2.cvtColor(latest[top-5:bottom+5, left-5:right+5], cv2.COLOR_BGR2GRAY)
        return float(cv2.matchTemplate(search, label, cv2.TM_CCOEFF_NORMED).max()) >= .85

    def torch_shortage(self, frame):
        # Read game notices separately from the balance and the action buttons.
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        crops = []
        for left, top, right, bottom in ((26, 254, 406, 681), (80, 620, 352, 844)):
            panel = crop(gray, (left, top, right, bottom))
            scaled = cv2.resize(panel, None, fx=.75, fy=.75, interpolation=cv2.INTER_AREA)
            crops.append(("zh-Hans-CN", scaled))
            center = crop(gray, (80, top, 352, bottom))
            ink = cv2.threshold(center, 185, 255, cv2.THRESH_BINARY_INV)[1]
            crops.append(("zh-Hans-CN", ink))
        crops.append(("zh-Hans-CN", crop(gray, (72, 690, 360, 810))))
        texts = read_texts(self.ocr, crops)
        return any(TORCH_NOTICE.search(normalized(text)) for text in texts)

    def entry_multiplier(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        badge = crop(gray, (215, 640, 420, 925))
        # Small shifts from resampling can weaken the original badge match.
        for smooth, minimum, margin in ((False, .89, .025), (True, .88, .08)):
            search = cv2.GaussianBlur(badge, (3, 3), 0) if smooth else badge
            scores = []
            for value in MULTIPLIERS:
                template = self.templates[f"entry-{value}x"]
                if smooth:
                    template = cv2.GaussianBlur(template, (3, 3), 0)
                score = float(cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED).max())
                scores.append((score, value))
            scores.sort()
            score, value = scores[-1]
            if score >= minimum and score - scores[-2][0] >= margin:
                return value
        return None

    @staticmethod
    def has_s_treasure(frame):
        lo, hi = GRADE_HUES["S"]
        # Look for rose ink immediately before the white item name on either layout.
        for top, bottom, size in ((270, 321, 32), (501, 538, 22)):
            row = cv2.cvtColor(frame[top:bottom, :285], cv2.COLOR_BGR2HSV)
            rose = cv2.inRange(row, (lo, 130, 125), (hi, 255, 255))
            white = cv2.inRange(row, (0, 0, 184), (179, 68, 255))
            _, _, stats, _ = cv2.connectedComponentsWithStats(rose)
            for x, y, w, h, area in stats[1:]:
                if not (10 <= x < 210 and .4*size <= w <= 1.25*size and .65*size <= h <= 1.25*size
                        and area >= .27*size*size):
                    continue
                name = white[y:y+h, x+w+1:x+w+1+size]
                if cv2.countNonZero(name) >= .14 * name.size:
                    return True
        return False

    def read(self, frame, state, *, raw=None, read_counters=True):
        zh = "zh-Hans-CN"
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if state == "settlement":
            return Scene(state, reward_button=self.settlement_button(gray))
        if state == "reward":
            return Scene(state, s_treasure=self.has_s_treasure(frame))
        if self.ocr is not None and state in {"unknown", "wait", "reward_accept", "reward_popup", "reward_lobby"}:
            if reward := self.read_reward_buttons(frame, state=state):
                return reward
        if state == "reward_accept":
            if location := self.locate(gray, "reward_accept", REWARD_BUTTON_REGION, .86):
                return Scene(state, reward_button=self.center("reward_accept", location))
        points = self.action_points(gray, state)
        if state == "backpack":
            holding = read_backpack(frame, points[0][1]) if points else None
            return Scene(state, inventory_s=holding, action_points=points)
        if state == "entrance":
            balance = None
            if read_counters:
                title = self.locate(gray, "entrance", HEADER_REGION)
                offset = (0, anchor_offset("entrance", title)[1]) if title is not None else (0, 0)
                crops, glyphs = balance_crops(frame, shifted(BALANCE_ROWS[state], offset))
                balances = read_texts(self.ocr, crops) if crops else ()
                balance = self.read_balance(balances, glyphs)
            return Scene(state, multiplier=self.entry_multiplier(frame), balance=balance, action_points=points)
        if state not in ("advance", "encounter"):
            return Scene(state)
        heading = self.floor_header(gray)
        offset = anchor_offset("floor", heading) if heading is not None else (0, 0)
        floor_bounds = shifted((122, 2, 309, 40), offset)
        if state == "advance":
            # The floor title grows with the floor number. Allow its badge to shift horizontally.
            badge_region = shifted((163, 38, 271, 79), offset)
            multiplier = next((value for value in MULTIPLIERS
                               if self.locate(gray, f"inside-{value}x", badge_region, .96) is not None), None)
            if multiplier is None:
                badge = crop(gray, badge_region)
                template = self.templates["inside-1x"]
                if all(actual >= needed for actual, needed in zip(badge.shape, template.shape)):
                    errors = cv2.matchTemplate(badge, template, cv2.TM_SQDIFF_NORMED, mask=self.one_times_ink)
                    if cv2.minMaxLoc(errors)[0] <= .035:
                        multiplier = 1
            floor = balance = None
            if read_counters:
                offset_from_ring = (0, 0)
                if points:
                    ring = tuple(value - distance for value, distance in zip(points[0][1], ADVANCE_RING_TO_CENTER))
                    offset_from_ring = anchor_offset("advance_ring", ring)
                bounds = shifted(BALANCE_ROWS[state], offset_from_ring)
                crops, glyphs = balance_crops(frame, bounds)
                balance = self.native_balance(raw, bounds, len(glyphs))
                if balance is not None:
                    crops = ()
                fields = [*crops, (zh, crop(frame, floor_bounds))]
                *balances, floor_text = text_options(self.ocr, fields)
                floor = self.floor(*floor_text)
                if balance is None:
                    balance = self.read_balance(list(chain.from_iterable(balances)), glyphs)
            if multiplier is None and self.ocr is not None:
                badge = crop(frame, shifted((173, 40, 259, 73), offset))
                multiplier = self.multiplier(*read_texts(self.ocr, [(zh, badge)]))
            return Scene(state, floor=floor, multiplier=multiplier, balance=balance, action_points=points)
        return self.read_encounter(frame, frame if raw is None else raw, floor_bounds if read_counters else None, points)

    def fight_offset(self, points):
        if not points:
            return 0, 0
        x, y = dict(points)["battle"]
        origin_x, origin_y = self.center("fight", TEMPLATE_REGIONS["fight"][:2])
        return x - origin_x, y - origin_y

    def encounter_odds_unchanged(self, reference, latest, points):
        offset = self.fight_offset(points)
        digits = crop(reference, shifted((280, 846, 393, 870), offset))
        search = crop(latest, shifted((275, 841, 398, 875), offset))
        if digits.shape[:2] != (24, 113) or search.shape[:2] != (34, 123):
            return False
        digits = cv2.cvtColor(digits, cv2.COLOR_BGR2GRAY)
        search = cv2.cvtColor(search, cv2.COLOR_BGR2GRAY)
        _, _, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(search, digits, cv2.TM_CCOEFF_NORMED))
        difference = cv2.absdiff(digits, search[y:y+24, x:x+113])
        # A single changed digit matters even if the rest of the row looks identical.
        return cv2.blur(difference, (8, 10)).max() < 30

    def read_encounter(self, frame, raw, floor_bounds, points):
        zh = "zh-Hans-CN"
        # The vertical card border can be recognized as a digit after the percentage.
        offset = self.fight_offset(points)
        chance = crop(frame, shifted((231, 837, 393, 886), offset))
        if chance.shape[:2] != (49, 162):
            return Scene("encounter", action_points=points)
        hsv = cv2.cvtColor(chance, cv2.COLOR_BGR2HSV)
        bright = 255 - cv2.inRange(hsv, (0, 45, 150), (179, 255, 255))
        bright = cv2.copyMakeBorder(bright, 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=255)
        row = cv2.cvtColor(crop(frame, shifted((235, 842, 393, 876), offset)), cv2.COLOR_BGR2GRAY)
        row = cv2.copyMakeBorder(row, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=4)

        native_chance = native_crop(raw, shifted((230, 839, 393, 884), offset))
        native_ink = color_ink(native_chance)
        if native_ink.shape[1] > 440:
            scale = 440 / native_ink.shape[1]
            native_ink = cv2.resize(native_ink, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        native_mask = cv2.copyMakeBorder(255 - native_ink, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
        floor_crop = [(zh, crop(frame, floor_bounds))] if floor_bounds is not None else []
        texts = text_options(self.ocr, [*floor_crop, ("en-US", native_mask), (zh, chance), (zh, bright), (zh, row)])
        floor = self.floor(*texts[0]) if floor_crop else None
        glyphs = self.odds_glyphs.read_color(native_crop(raw, shifted((280, 846, 393, 870), offset)))
        base, bonus = verified_probability(texts[len(floor_crop):], glyphs)
        return Scene("encounter", floor=floor, base_chance=base, bonus=bonus, action_points=points)

    def native_balance(self, raw, bounds, count):
        # A small 7 can look like 1 to OCR. Skip both balance OCR crops only
        # when segmentation agrees at both sizes and every full-size digit matches.
        if not count or raw is None or raw.shape[1] <= SCREEN_SIZE[0]:
            return None
        row = native_crop(raw, bounds)
        _, glyphs = balance_crops(row, (0, 0, row.shape[1], row.shape[0]))
        if len(glyphs) != count:
            return None
        digits = [self.odds_glyphs.match(glyph, digits_only=True, min_score=.83) for glyph in glyphs]
        return int("".join(digits)) if all(digits) else None

    def read_balance(self, texts, glyphs):
        if not glyphs:
            return None
        symbols = [self.odds_glyphs.match(glyph) for glyph in glyphs]
        template = "".join(symbols) if all(symbol and symbol.isdigit() for symbol in symbols) else ""
        if len(glyphs) == 1 and not template and not any(re.fullmatch(r"\d", normalized(text)) for text in texts):
            return self.read_single_balance(glyphs[0])
        return self.balance(*texts, template, glyph_count=len(glyphs))

    def read_single_balance(self, glyph):
        # Windows OCR often ignores an isolated digit. Add known digits as context.
        contexts = (("27", "83"), ("37", "61"))
        height = glyph.shape[0]
        gap = np.zeros((height, 2), np.uint8)
        crops = []
        for prefix, suffix in contexts:
            row = []
            for symbol in f"{prefix}?{suffix}":
                if symbol == "?":
                    row.extend((glyph, gap))
                    continue
                sample = self.odds_glyphs.glyphs[0, SYMBOLS.index(symbol)].astype(np.uint8) * 255
                x, y, w, h = cv2.boundingRect(sample)
                resized = cv2.resize(sample[y:y+h, x:x+w], (max(2, round(w * height / h)), height),
                                     interpolation=cv2.INTER_AREA)
                row.extend((cv2.threshold(resized, 104, 255, cv2.THRESH_BINARY)[1], gap))
            line = 255 - np.hstack(row[:-1])
            crops.append(("en-US", cv2.copyMakeBorder(line, 7, 7, 4, 4, cv2.BORDER_CONSTANT, value=255)))
        for (prefix, suffix), group in zip(contexts, text_options(self.ocr, crops)):
            for text in group:
                match = re.fullmatch(rf"{prefix}(\d){suffix}", normalized(text))
                if match:
                    return int(match[1])
        return None

    @staticmethod
    def balance(*texts, glyph_count=None):
        pattern = r"(\d{1,8})" if glyph_count is None else rf"(\d{{{glyph_count}}})"
        return next((value for text in texts
                     if (value := number(text, pattern, 0, 99_999_999)) is not None), None)

    @staticmethod
    def floor(*texts):
        return next((value for text in texts
                     if (value := number(text, r"探[险險]第(\d{1,3})[层層]", 1, 999)) is not None), None)

    @staticmethod
    def multiplier(*texts):
        # These are alternative OCR passes over one badge. Never join digits separated by punctuation.
        values = set()
        for text in texts:
            line = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))
            match = re.fullmatch(r"([1-9][0-9]{0,2})倍[,、]?[场場]", line)
            if match and int(match[1]) in MULTIPLIERS:
                values.add(int(match[1]))
        return values.pop() if len(values) == 1 else None


@dataclass(frozen=True)
class Move:
    action: str
    cost: int = 0


@dataclass(frozen=True)
class Pending:
    move: Move
    source: Scene
    sent_at: float
    saw_wait: bool = False
    unchanged_since: float | None = None

    @property
    def timeout(self):
        if self.move.action == "dismiss" and self.source.state == "reward":
            return 2.5
        return 16 if self.move.action == "battle" else 10

    def same_advance(self, scene):
        return (self.move.action == "advance" and scene.state == "advance" and scene.ready
                and scene.floor is not None and scene.floor == self.source.floor
                and scene.balance is not None and scene.balance == self.source.balance
                and scene.multiplier == self.source.multiplier)

    def retry_due(self, scene, now):
        if now - self.sent_at >= self.timeout:
            return True
        if self.move.action == "enter":
            return now - self.sent_at >= 3 and scene.state == "entrance" and scene.rechecks(self.source)
        # A missed press leaves both counters and the button unchanged. Give
        # slow transitions time to start, and require sustained positive reads.
        return (not self.saw_wait and now - self.sent_at >= 5
                and self.unchanged_since is not None and now - self.unchanged_since >= 2
                and self.same_advance(scene) and self.source.same_action(scene))

    def accepted_by(self, scene, now):
        action, state = self.move.action, scene.state
        if state == "entrance":
            return action != "enter"
        if (state == "reward_lobby" or scene.reward_at_entrance) and action in ("enter", "collect"):
            return True
        if action == "collect":
            return False
        if action == "open_group" and state == "reward_group":
            previous, current = self.source.group_progress, scene.group_progress
            return bool(previous and current and current[1] == previous[1] and current[0] > previous[0])
        if action == "open_bag":
            return state == "backpack"
        if action == "close_bag":
            return state in ("encounter", "advance", "settlement")
        if action == "retreat":
            return state == "settlement"
        if action == "enter":
            return state == "advance"
        if action == "advance":
            if state in REWARD_STATES or state in ("encounter", "settlement"):
                return True
            if state != "advance" or not scene.ready or scene.multiplier != self.source.multiplier:
                return False
            if self.saw_wait or (scene.floor is not None and self.source.floor is not None
                                 and scene.floor > self.source.floor):
                return now - self.sent_at >= 3.5
            # With an unreadable counter, retain the old reservation and budget the next press separately.
            return now - self.sent_at >= self.timeout and not self.same_advance(scene)
        if action == "battle":
            return (state in REWARD_STATES or state == "settlement"
                    or (now - self.sent_at >= self.timeout and state == "advance"
                        and scene.ready and (scene.floor is None or self.source.floor is None
                                             or scene.floor >= self.source.floor)))
        return (state in ("advance", "encounter", "settlement")
                or (state in REWARD_STATES and state != self.source.state))


class Expedition:
    def __init__(self, budget, retreat_below=30, s_retreat_below=60):
        self.s_retreat_below = s_retreat_below
        self.set_retreat_threshold(retreat_below)
        self.reset(budget)

    def set_retreat_threshold(self, value, s_value=None):
        if s_value is None:
            s_value = self.s_retreat_below
        if any(type(v) is not int or not 0 <= v <= 100 for v in (value, s_value)):
            raise ValueError("撤退阈值须为 0～100 的整数。")
        self.retreat_below = value
        self.s_retreat_below = s_value

    def track_treasure(self, scene, now):
        if scene.state == "backpack" and scene.inventory_s is None:
            if self.bag_unread_since is None:
                self.bag_unread_since = now
        elif scene.state not in ("unknown", "wait"):
            self.bag_unread_since = None
        if scene.state not in ("backpack", "encounter", "wait", "unknown"):
            self.checked_backpack = False
        if scene.state in ("entrance", "settlement", "reward_lobby") or scene.reward_at_entrance:
            self.has_s_treasure = False
        elif scene.state == "backpack":
            if scene.inventory_s is not None or self.has_s_treasure is not True:
                self.has_s_treasure = scene.inventory_s
            self.checked_backpack = scene.inventory_s is not None
        elif scene.state == "reward" and scene.s_treasure:
            self.has_s_treasure = True
        elif scene.state in REWARD_STATES and not self.has_s_treasure:
            self.has_s_treasure = None

    def encounter_move(self, scene):
        bag_present = "open_bag" in dict(scene.action_points)
        needs_check = not self.checked_backpack and (self.has_s_treasure is None
                                                     or bag_present and not self.has_s_treasure)
        if needs_check and (scene.chance < self.retreat_below) != (scene.chance < self.s_retreat_below):
            return Move("open_bag")
        threshold = self.s_retreat_below if self.has_s_treasure else self.retreat_below
        return Move("retreat" if scene.chance < threshold else "battle")

    def reset(self, budget):
        if budget is not None and (type(budget) is not int or not 1 <= budget <= 99_999_999):
            raise ValueError("火把预算须为 1～99999999 的整数。")
        self.budget = budget
        self.spent = self.rounds = 0
        self.pending = None
        self.ready_at = 0.0
        self.entered_multiplier = None
        self.expect_arrival = False
        self.reset_backpack_check()

    def reset_backpack_check(self):
        self.has_s_treasure = None
        self.checked_backpack = False
        self.bag_unread_since = None

    def backpack_timed_out(self, now):
        return self.bag_unread_since is not None and now - self.bag_unread_since >= BACKPACK_TIMEOUT

    def record(self, move, scene, now):
        if move.action == "dismiss" and scene.s_treasure:
            self.track_treasure(scene, now)
        retry = self.pending and self.pending.move == move and self.pending.same_advance(scene)
        if not retry:
            self.spent += move.cost
        if move.action == "enter":
            self.entered_multiplier = scene.multiplier
        self.pending = Pending(move, scene, now)
        # Pending still blocks repeated clicks until a confirmed transition or a guarded retry.
        delay = .55 if move.action in ("dismiss", "open_all", "open_group") else .35
        if move.action == "advance":
            self.expect_arrival = scene.floor in (5, 10)
        elif move.action == "dismiss" and self.expect_arrival:
            # On floors 6 and 11 the banner appears about 1.2 s after dismissal.
            # Let it appear first. The detector handles its actual duration.
            delay = 1.8
            self.expect_arrival = False
        elif move.action in ("enter", "collect"):
            self.expect_arrival = False
        self.ready_at = now + delay

    def acknowledge(self, scene, now):
        if self.pending and self.pending.move.action == "advance":
            if scene.state == "torch_empty":
                self.spent -= self.pending.move.cost
                self.pending = None
            elif scene.state == "wait" and not self.pending.saw_wait:
                self.pending = replace(self.pending, saw_wait=True)
        if self.pending and self.pending.accepted_by(scene, now):
            if self.pending.move.action == "collect":
                self.rounds += 1
                self.entered_multiplier = None
            elif self.pending.move.action == "battle":
                self.has_s_treasure = None
            elif (self.pending.move.action == "close_bag" and scene.state == "encounter"
                  and self.backpack_timed_out(now)):
                # This encounter may proceed without asserting that the bag contained no S.
                self.checked_backpack = True
            self.pending = None
        self.track_treasure(scene, now)

    def step(self, scene, now):
        """Return an eligible move, or the reason it is blocked."""
        self.acknowledge(scene, now)
        bag_can_close = scene.state == "backpack" and (
            scene.ready or self.has_s_treasure is True or self.backpack_timed_out(now))
        if scene.state == "torch_empty":
            return None, TORCH_STOP_REASON
        if self.pending:
            pending = self.pending
            if pending.move.action == "advance" and not pending.saw_wait:
                unchanged = pending.same_advance(scene) and pending.source.same_action(scene)
                if unchanged != (pending.unchanged_since is not None):
                    pending = self.pending = replace(pending, unchanged_since=now if unchanged else None)
            if pending.retry_due(scene, now):
                if pending.move.action == "close_bag" and bag_can_close:
                    return pending.move, ""
                same = (pending.same_advance(scene) if pending.move.action == "advance"
                        else scene.rechecks(pending.source))
                if pending.move.action in RETRYABLE_CLICKS and scene.ready and same:
                    if pending.move.action in ("battle", "retreat", "open_bag") and scene.state == "encounter":
                        return self.encounter_move(scene), ""
                    return pending.move, ""
                return None, f"上次「{ACTION_LABELS[pending.move.action]}」尚未确认，正在重新识别结果。"
            return None, ""
        if now < self.ready_at:
            return None, ""
        if scene.state == "backpack":
            if not bag_can_close:
                return None, "背包品级尚未读全，正在重新核对。"
            return Move("close_bag"), ""
        if scene.state == "encounter":
            if not scene.ready:
                return None, "无法确认我方胜率，正在重新识别。"
            return self.encounter_move(scene), ""
        if scene.state in ("entrance", "advance"):
            if not scene.ready:
                return None, "无法确认倍率，正在重新识别。"
            if scene.state == "advance" and self.entered_multiplier not in (None, scene.multiplier):
                return None, RecognitionWait("当前倍率与入场时不同，已暂停。")
            if self.budget is not None and scene.multiplier > self.budget - self.spent:
                return None, "下一步会超出本次火把预算，已暂停。"
            if scene.state == "entrance":
                return Move("enter"), ""
            return Move("advance", scene.multiplier), ""
        if scene.state in REWARD_STATES and scene.ready:
            action = {"reward_gacha": "open_all", "reward_group": "open_group"}.get(scene.state, "dismiss")
            return Move(action), ""
        if scene.state == "settlement":
            return Move("collect"), ""
        return None, ""
