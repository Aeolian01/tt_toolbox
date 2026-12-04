# SPDX-License-Identifier: GPL-3.0-only
"""Ruins screen recognition and a budget-limited expedition controller."""
from dataclasses import dataclass, replace
from itertools import chain
from pathlib import Path
import re
import unicodedata

import cv2
import numpy as np

from toolbox.ocr import line_options, read_texts, text_options
from toolbox.recognition import RecognitionWait
from .ruins_bag import GRADE_HUES, read_backpack
from .ruins_odds import GLYPH_ASSET, SYMBOLS, OddsGlyphs, color_ink

ROOT = Path(__file__).resolve().parents[1]
SCREEN_SIZE = (432, 960)
TEMPLATE_DIR = ROOT / "assets/ruins"
MULTIPLIERS = (1, 2, 5, 10, 20, 50, 100)
TEMPLATE_REGIONS = {
    "entrance": (156, 63, 275, 94),
    "enter": (210, 829, 289, 862),
    "floor": (151, 7, 232, 38),
    "advance": (196, 842, 236, 867),
    "advance_ring": (149, 773, 184, 840),
    "fight": (273, 717, 352, 799),
    "retreat": (68, 715, 159, 799),
    "reward": (145, 893, 250, 913),
    "treasure_title": (104, 204, 328, 255),
    "rare_treasure_title": (99, 202, 335, 254),
    "backpack": (14, 535, 74, 596),
    "backpack_tip": (32, 789, 59, 815),
    "reward_accept": (164, 884, 268, 914),
    "reward_floor": (151, 7, 232, 38),
    "settlement": (112, 82, 320, 133),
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
REWARD_BUTTON_REGION = (12, 700, 420, 948)
BALANCE_ROWS = {"entrance": (29, 67, 130, 93), "advance": (166, 871, 274, 894)}
TORCH_NOTICE = re.compile(r"火把(?:数量|余额|道具)?(?:不足|不够)|(?:缺少|没有足够的)火把")
TORCH_STOP_REASON = "游戏提示火把不足，已暂停。"
BACKPACK_TIMEOUT = 60
RETRYABLE_CLICKS = frozenset(("enter", "advance", "battle", "retreat", "dismiss", "collect", "open_all",
                              "open_bag", "close_bag", "open_group"))
REWARD_STATES = frozenset(("reward", "reward_accept", "reward_popup", "reward_lobby", "reward_gacha",
                           "reward_group", "reward_confirm"))
LABELS = {
    "unknown": "未识别画面", "entrance": "遗迹入口", "advance": "可以前进",
    "encounter": "遇到臭臭", "reward": "探险奖励", "reward_accept": "可领取奖励",
    "reward_popup": "恭喜获得", "reward_lobby": "恭喜获得", "reward_gacha": "扭蛋奖励",
    "reward_confirm": "确认扭蛋结果", "reward_group": "逐组开启扭蛋",
    "backpack": "核对探险背包",
    "settlement": "探险结束", "wait": "等待画面", "torch_empty": "火把不足",
}
ACTION_LABELS = {
    "enter": "入场", "advance": "前进", "battle": "战斗", "retreat": "撤退",
    "dismiss": "领取奖励", "collect": "收下结算", "open_all": "开启全部扭蛋", "open_group": "再开一组",
    "open_bag": "打开探险背包", "close_bag": "收起探险背包",
}


def crop(frame, bounds):
    left, top, right, bottom = bounds
    return frame[top:bottom, left:right]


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


def normalized(text):
    return re.sub(r"[\s。，·]+", "", unicodedata.normalize("NFKC", text))


def number(text, pattern, low, high):
    match = re.fullmatch(pattern, normalized(text))
    if match:
        value = int(match[1])
        if low <= value <= high:
            return value
    return None


def balance_crops(frame, bounds):
    row = crop(frame, bounds)
    if row.size == 0:
        return [], []
    hsv = cv2.cvtColor(row, cv2.COLOR_BGR2HSV)
    ink = cv2.inRange(hsv, (0, 0, 165), (179, 90, 255))
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    glyphs = sorted((x, y, x + w, y + h) for x, y, w, h, area in stats[1:]
                    if h >= 7 and 2 <= w <= h + 3 and area >= 12)
    if not 1 <= len(glyphs) <= 8:
        return [], []
    left, right = glyphs[0][0], max(box[2] for box in glyphs)
    top, bottom = min(box[1] for box in glyphs), max(box[3] for box in glyphs)
    if (left == 0 or right == row.shape[1] or top == 0 or bottom == row.shape[0]
            or any(next_box[0] - box[2] > 7 for box, next_box in zip(glyphs, glyphs[1:]))
            or bottom - min(box[3] for box in glyphs) > 3):
        return [], []
    digits = crop(row, (left, max(0, top - 3), right, bottom + 3))
    background = tuple(float(value) for value in np.median(digits[0], axis=0))
    digits = cv2.copyMakeBorder(digits, 0, 0, 3, 3, cv2.BORDER_CONSTANT, value=background)
    mask = 255 - crop(ink, (left, top, right, bottom))
    crops = [("en-US", digits), ("en-US", cv2.copyMakeBorder(
        mask, 7, 7, 4, 4, cv2.BORDER_CONSTANT, value=255,
    ))]
    return crops, [crop(ink, box) for box in glyphs]


def probability(*texts):
    """Read the base percentage and its separately displayed friend bonus."""
    base_only = None
    for text in texts:
        line = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))
        # The crop is the combat odds row. Keep all digits and signs, even in incomplete readings.
        line = re.sub(r"^[^\d%+-]+|[^\d%+-]+$", "", line)
        match = re.fullmatch(r"(\d{1,3})%(?:[+·∙・,.]?(5|8|10)%)?", line)
        if match and int(match[1]) <= 100:
            if match[2]:
                return int(match[1]), int(match[2])
            if base_only is None:
                base_only = int(match[1])
    return base_only, 0


def verified_probability(texts, template_text):
    return probability(template_text or "", *texts)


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
        if self.state in ("reward_gacha", "reward_confirm"):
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
            if enter is not None and self.locate(gray, "entrance", HEADER_REGION) is not None:
                return (("enter", self.center("enter", enter)),)
        if state == "advance":
            if point := self.advance_point(gray):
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

        if (self.locate(gray, "settlement", HEADER_REGION) is not None
                and self.settlement_button(gray) is not None):
            return "settlement"
        lobby_reward = self.locate(gray, "entrance", HEADER_REGION, .80, template=self.blurred_entrance)
        behind_reward = not lobby_reward and self.locate(gray, "reward_floor", HEADER_REGION, .76)
        if behind_reward and self.locate(gray, "reward_accept", REWARD_BUTTON_REGION, .86) is not None:
            return "reward_accept"
        # Confetti on the treasure screen can cover the floor header above the reward.
        if (not lobby_reward and self.locate(gray, "reward", REWARD_BUTTON_REGION, .85) is not None
                and (behind_reward or any(self.locate(gray, title, (48, 100, 384, 340)) is not None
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

    @staticmethod
    def reward_button_point(lines, label, mask, offset):
        points = set()
        height, width = mask.shape
        for text, (left, top, right, bottom) in lines:
            if normalized(text) != label or not (0 <= left < right <= width and 0 <= top < bottom <= height):
                continue
            around = mask[max(0, top-5):bottom+5, max(0, left-12):right+12]
            if cv2.countNonZero(around) >= .25 * around.size:
                points.add((offset[0] + (left+right)//2, offset[1] + (top+bottom)//2))
        return next(iter(points)) if len(points) == 1 else None

    @staticmethod
    def reward_button_boxes(mask):
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        _, _, stats, _ = cv2.connectedComponentsWithStats(closed)
        return [(x, y, x+w, y+h) for x, y, w, h, area in stats[1:].tolist()
                if h >= 16 and w >= max(2*h, .18*mask.shape[1]) and area >= .55*w*h]

    @staticmethod
    def reward_button_crops(row, hsv, box):
        ink = cv2.inRange(crop(hsv, box), (0, 0, 160), (179, 108, 255))
        contrast = cv2.copyMakeBorder(255 - ink, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=255)
        return [("zh-Hans-CN", crop(row, box)), ("zh-Hans-CN", contrast)]

    @staticmethod
    def has_gacha_results(frame):
        # Revealed characters glow in several rows over the dim ruins screen.
        icons = cv2.cvtColor(crop(frame, (12, 100, 420, 700)), cv2.COLOR_BGR2GRAY)
        _, _, stats, _ = cv2.connectedComponentsWithStats(cv2.inRange(icons, 110, 255))
        rows = [y + h // 2 for _, y, w, h, area in stats[1:].tolist()
                if 55 <= w <= 145 and 55 <= h <= 145 and area >= .35 * w * h]
        return len(rows) >= 3 and max(rows) - min(rows) >= 100

    def reward_label_point(self, color, contrast, label, mask, offset):
        for options, padding in ((color, 0), (contrast, 3)):
            for lines in options:
                adjusted = [(text, tuple(v - padding for v in box)) for text, box in lines]
                if point := self.reward_button_point(adjusted, label, mask, offset):
                    return point
        return None

    def read_grouped_reward(self, row, hsv, green, green_buttons, at_entrance):
        yellow = cv2.inRange(hsv, (12, 110, 135), (33, 255, 255))
        yellow_buttons = self.reward_button_boxes(yellow)
        pairs = [
            (a, b) for a in green_buttons for b in yellow_buttons
            if 0 < b[0] - a[2] <= (a[2] - a[0]) // 2
            and abs(a[1] - b[1]) <= 14 and abs(a[3] - b[3]) <= 14
        ]
        if not pairs:
            return None
        if len(pairs) != 1:
            return Scene("wait")

        group_box, all_box = pairs[0]
        crops = self.reward_button_crops(row, hsv, group_box) + self.reward_button_crops(row, hsv, all_box)
        group, group_contrast, all_groups, all_contrast = line_options(self.ocr, crops)
        for box, mask, expected, other, color, contrast in (
            (group_box, green, "再开一组", "开启全部", group, group_contrast),
            (all_box, yellow, "开启全部", "再开一组", all_groups, all_contrast),
        ):
            if any(normalized(text) == other for text, _ in chain.from_iterable((*color, *contrast))):
                return Scene("wait")
            if not self.reward_label_point(color, contrast, expected, crop(mask, box), (0, 0)):
                return Scene("wait")
        left, top, _, _ = REWARD_BUTTON_REGION
        x1, y1, x2, y2 = all_box
        return Scene("reward_gacha", reward_button=(left + (x1+x2)//2, top + (y1+y2)//2),
                     reward_at_entrance=at_entrance)

    def read_reward_buttons(self, frame, *, state="unknown"):
        left, top, _, _ = REWARD_BUTTON_REGION
        row = crop(frame, REWARD_BUTTON_REGION)
        hsv = cv2.cvtColor(row, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, (34, 100, 120), (86, 255, 255))
        if cv2.countNonZero(green) < .01 * green.size:
            return None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        at_entrance = self.locate(gray, "entrance", HEADER_REGION, .80,
                                  template=self.blurred_entrance) is not None
        if not at_entrance and self.locate(gray, "reward_floor", HEADER_REGION, .76) is None:
            return None
        green_buttons = self.reward_button_boxes(green)
        if grouped := self.read_grouped_reward(row, hsv, green, green_buttons, at_entrance):
            return grouped
        if len(green_buttons) == 1:
            box, = green_buttons
            color, contrast = line_options(self.ocr, self.reward_button_crops(row, hsv, box))
            mask = crop(green, box)
            offset = (left + box[0], top + box[1])
            if any(normalized(text) == "再开一组" for text, _ in chain.from_iterable((*color, *contrast))):
                if (mask.shape[1] < .7 * row.shape[1] or not self.has_gacha_results(frame)
                        or not self.reward_label_point(color, contrast, "再开一组", mask, offset)):
                    return Scene("wait")
                x = (box[0] + box[2]) // 2
                y = box[1]
                badge_crops, _ = balance_crops(row, (x-44, max(0, y-23), x+44, y+12))
                for text in (read_texts(self.ocr, badge_crops) if badge_crops else ()):
                    match = re.fullmatch(r"(\d+)/(\d+)", normalized(text))
                    if match:
                        opened, total = map(int, match.groups())
                        if 0 < opened < total:
                            return Scene("reward_group", reward_button=(left+x, top+(y+box[3])//2),
                                         reward_at_entrance=at_entrance, group_progress=(opened, total))
                return Scene("wait")
            claim = self.reward_label_point(color, contrast, "开心收下", mask, offset)
            if claim:
                return Scene("reward_accept", reward_button=claim, reward_at_entrance=at_entrance)
            for label in ("确定", "确认", "好的"):
                if point := self.reward_label_point(color, contrast, label, mask, offset):
                    # The compact “好的” control is centered beneath the character grid.
                    compact_ok = label == "好的" and abs((box[0] + box[2]) // 2 - row.shape[1] // 2) <= mask.shape[1] // 6
                    if (compact_ok or mask.shape[1] >= .7 * row.shape[1]) and self.has_gacha_results(frame):
                        return Scene("reward_confirm", reward_button=point, reward_at_entrance=at_entrance)
                    return Scene("wait")
        if cv2.countNonZero(green) >= .04 * green.size:
            full_options, = line_options(self.ocr, [("zh-Hans-CN", row)])
            for lines in full_options:
                if claim := self.reward_button_point(lines, "开心收下", green, (left, top)):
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
            floor = balance = None
            if read_counters:
                offset_from_ring = (0, 0)
                if points:
                    ring = tuple(value - distance for value, distance in zip(points[0][1], ADVANCE_RING_TO_CENTER))
                    offset_from_ring = anchor_offset("advance_ring", ring)
                crops, glyphs = balance_crops(frame, shifted(BALANCE_ROWS[state], offset_from_ring))
                fields = [*crops, (zh, crop(frame, floor_bounds))]
                *balances, floor_text = text_options(self.ocr, fields)
                floor = self.floor(*floor_text)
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
        base, bonus = verified_probability(chain.from_iterable(texts[len(floor_crop):]), glyphs)
        return Scene("encounter", floor=floor, base_chance=base, bonus=bonus, action_points=points)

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
        return next((value for text in texts
                     if (value := number(text, r"(\d{1,3})倍[,、]?[场場]", 1, 999)) in MULTIPLIERS), None)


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

    @property
    def timeout(self):
        return 16 if self.move.action == "battle" else 10

    def same_advance(self, scene):
        return (self.move.action == "advance" and scene.state == "advance" and scene.ready
                and scene.floor is not None and scene.floor == self.source.floor
                and scene.balance is not None and scene.balance == self.source.balance
                and scene.multiplier == self.source.multiplier)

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
        # A reward can leave its button visible during dismissal. Wait for the new screen to settle.
        self.ready_at = now + (1.35 if move.action in ("dismiss", "open_all", "open_group") else .8)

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
            if now - pending.sent_at >= pending.timeout:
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
