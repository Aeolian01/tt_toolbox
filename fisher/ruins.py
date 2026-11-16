# SPDX-License-Identifier: GPL-3.0-only
"""Ruins screen recognition and a budget-limited expedition controller."""
from dataclasses import dataclass, replace
from pathlib import Path
import re
import unicodedata

import cv2
import numpy as np

from .ruins_odds import GLYPH_ASSET, SYMBOLS, OddsGlyphs, color_ink

ROOT = Path(__file__).resolve().parents[1]
SCREEN_SIZE = (432, 960)
TEMPLATE_DIR = ROOT / "assets/ruins"
MULTIPLIERS = (1, 2, 5, 10, 20)
TEMPLATE_REGIONS = {
    "entrance": (156, 63, 275, 94),
    "enter": (210, 829, 289, 862),
    "floor": (151, 7, 232, 38),
    "advance": (196, 842, 236, 867),
    "advance_ring": (149, 773, 184, 840),
    "fight": (273, 717, 352, 799),
    "retreat": (68, 715, 159, 799),
    "reward": (145, 893, 250, 913),
    "reward_accept": (164, 884, 268, 914),
    "reward_floor": (151, 7, 232, 38),
    "settlement": (112, 82, 320, 133),
    "collect": (182, 884, 250, 918),
    "inside-1x": (192, 48, 241, 69),
}
TEMPLATE_REGIONS.update({f"entry-{value}x": (294, 778, 345, 803) for value in MULTIPLIERS})
POINTS = {
    "enter": (253, 847), "advance": (216, 813), "battle": (315, 758),
    "retreat": (108, 758), "dismiss": (216, 903),
}
ANYWHERE_REWARD_POINT = (216, 650)
REWARD_BUTTON_REGION = (12, 700, 420, 948)
BALANCE_ROWS = {"entrance": (29, 67, 130, 93), "advance": (166, 871, 274, 894)}
TORCH_NOTICE = re.compile(r"火把(?:数量|余额|道具)?(?:不足|不够)|(?:缺少|没有足够的)火把")
TORCH_STOP_REASON = "游戏提示火把不足，已暂停。"
RETRYABLE_CLICKS = frozenset(("enter", "advance", "battle", "retreat", "dismiss", "collect", "open_all"))
REWARD_STATES = frozenset(("reward", "reward_accept", "reward_popup", "reward_lobby", "reward_gacha"))
LABELS = {
    "unknown": "未识别画面", "entrance": "遗迹入口", "advance": "可以前进",
    "encounter": "遇到臭臭", "reward": "探险奖励", "reward_accept": "可领取奖励",
    "reward_popup": "恭喜获得", "reward_lobby": "恭喜获得", "reward_gacha": "扭蛋奖励",
    "settlement": "探险结束", "wait": "等待画面", "torch_empty": "火把不足",
}
ACTION_LABELS = {
    "enter": "入场", "advance": "前进", "battle": "战斗", "retreat": "撤退",
    "dismiss": "领取奖励", "collect": "收下结算", "open_all": "开启全部扭蛋",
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
    values = set()
    saw_bonus = False
    for text in texts:
        line = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))
        # The crop is the combat odds row. Keep all digits and signs, even in incomplete readings.
        line = re.sub(r"^[^\d%+-]+|[^\d%+-]+$", "", line)
        saw_bonus |= bool(re.search(r"%[+·∙・,\d-]|%.*%", line))
        match = re.fullmatch(r"(\d{1,3})%(?:[+·∙・,.]?(5|8|10)%)?", line)
        if match and int(match[1]) <= 100:
            values.add((int(match[1]), int(match[2] or 0)))
    if len(values) == 1:
        base, bonus = values.pop()
        if bonus or not saw_bonus:
            return base, bonus
    return None, 0


def verified_probability(texts, template_text):
    reading = probability(*texts)
    template = probability(template_text) if template_text else (None, 0)
    if template[0] is None or reading == template:
        return reading
    # A visible bonus can resolve an OCR disagreement if a complete OCR reading backs it.
    if template[1] and any(probability(text) == template for text in texts):
        return template
    return None, 0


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

    @property
    def chance(self):
        return None if self.base_chance is None else min(100, self.base_chance + self.bonus)

    @property
    def ready(self):
        if self.state in ("entrance", "advance"):
            return self.multiplier is not None
        if self.state == "encounter":
            return self.chance is not None
        if self.state == "reward_gacha":
            return self.reward_button is not None
        return self.state in REWARD_STATES or self.state == "settlement"

    def same_action(self, other):
        if ((self.state, self.multiplier, self.base_chance, self.bonus, self.reward_at_entrance)
                != (other.state, other.multiplier, other.base_chance, other.bonus, other.reward_at_entrance)):
            return False
        if self.reward_button is None or other.reward_button is None:
            return self.reward_button == other.reward_button
        return all(abs(a - b) <= 8 for a, b in zip(self.reward_button, other.reward_button))

    def stable_with(self, previous):
        if previous is None or not self.same_action(previous):
            return None
        return replace(self, floor=self.floor if self.floor == previous.floor else None,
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

    def matches(self, gray, name, threshold=.84, pad_x=4, pad_y=4, *, template=None):
        left, top, right, bottom = TEMPLATE_REGIONS[name]
        search = gray[max(0, top-pad_y):bottom+pad_y, max(0, left-pad_x):right+pad_x]
        scores = cv2.matchTemplate(search, self.templates[name] if template is None else template,
                                   cv2.TM_CCOEFF_NORMED)
        return float(scores.max()) >= threshold

    def identify(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if (self.matches(gray, "settlement", pad_x=72, pad_y=100)
                and self.settlement_button(gray) is not None):
            return "settlement"
        behind_reward = self.matches(gray, "reward_floor", .76, 25, 12)
        if behind_reward:
            if self.matches(gray, "reward_accept", .86, 4, 8):
                return "reward_accept"
            # The shared “点击任意位置” text can be followed by “继续” or “领取”.
            if self.matches(gray, "reward", .85, 28, 24):
                return "reward"
        if self.ocr is not None and (
            behind_reward or self.matches(gray, "entrance", .80, 20, 20, template=self.blurred_entrance)
        ) and self.has_reward_title(frame):
            return "reward_popup" if behind_reward else "reward_lobby"
        if self.matches(gray, "enter") and self.matches(gray, "entrance", pad_x=72, pad_y=100):
            return "entrance"
        has_floor_header = self.matches(gray, "floor", .82, 25)
        if has_floor_header:
            if self.matches(gray, "fight") and self.matches(gray, "retreat"):
                return "encounter"
        if self.matches(gray, "advance", .76) and self.matches(gray, "advance_ring", .92):
            return "advance"
        return "wait" if has_floor_header else "unknown"

    def settlement_button(self, gray):
        template = self.templates["collect"]
        left, top, _, _ = REWARD_BUTTON_REGION
        scores = cv2.matchTemplate(crop(gray, REWARD_BUTTON_REGION), template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        if score >= .84:
            height, width = template.shape
            return (left + x + width//2, top + y + height//2)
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

    def read_reward_buttons(self, frame):
        left, top, _, _ = REWARD_BUTTON_REGION
        row = crop(frame, REWARD_BUTTON_REGION)
        hsv = cv2.cvtColor(row, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, (34, 100, 120), (86, 255, 255))
        if cv2.countNonZero(green) < .04 * green.size:
            return None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        at_entrance = self.matches(gray, "entrance", .80, 20, 24, template=self.blurred_entrance)
        if not at_entrance and not self.matches(gray, "reward_floor", .76, 25, 12):
            return None
        middle = row.shape[1] // 2
        yellow = cv2.inRange(hsv[:, middle:], (12, 110, 135), (33, 255, 255))
        if cv2.countNonZero(yellow) >= .035 * yellow.size:
            left_lines, right_lines = self.ocr.read_lines(
                [("zh-Hans-CN", image) for image in (row[:, :middle], row[:, middle:])])
            group = self.reward_button_point(left_lines, "再开一组", green[:, :middle], (left, top))
            all_groups = self.reward_button_point(right_lines, "开启全部", yellow, (left+middle, top))
            if group and all_groups and abs(group[1] - all_groups[1]) <= 14:
                return Scene("reward_gacha", reward_button=all_groups, reward_at_entrance=at_entrance)
            if group or all_groups:
                return Scene("wait")
        full_lines, = self.ocr.read_lines([("zh-Hans-CN", row)])
        claim = self.reward_button_point(full_lines, "开心收下", green, (left, top))
        if claim:
            return Scene("reward_accept", reward_button=claim, reward_at_entrance=at_entrance)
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
        texts = self.ocr.read(crops)
        return any(TORCH_NOTICE.search(normalized(text)) for text in texts)

    def entry_multiplier(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Small shifts from resampling can weaken the original badge match.
        for smooth, minimum, margin in ((False, .89, .025), (True, .88, .08)):
            scores = sorted((self.badge_score(gray, f"entry-{value}x", smooth=smooth), value)
                            for value in MULTIPLIERS)
            score, value = scores[-1]
            if score >= minimum and score - scores[-2][0] >= margin:
                return value
        return None

    def badge_score(self, gray, name, *, smooth=False):
        left, top, right, bottom = TEMPLATE_REGIONS[name]
        nearby = gray[top-2:bottom+2, left-2:right+2]
        template = self.templates[name]
        if smooth:
            nearby = cv2.GaussianBlur(nearby, (3, 3), 0)
            template = cv2.GaussianBlur(template, (3, 3), 0)
        return float(cv2.matchTemplate(nearby, template, cv2.TM_CCOEFF_NORMED).max())

    def read(self, frame, state, *, raw=None):
        zh = "zh-Hans-CN"
        if state == "settlement":
            return Scene(state, reward_button=self.settlement_button(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))
        if self.ocr is not None and state in {"unknown", "wait", "reward_accept", "reward_popup", "reward_lobby"}:
            if reward := self.read_reward_buttons(frame):
                return reward
        if state == "entrance":
            crops, glyphs = balance_crops(frame, BALANCE_ROWS[state])
            balances = self.ocr.read(crops) if crops else ()
            return Scene(state, multiplier=self.entry_multiplier(frame), balance=self.read_balance(balances, glyphs))
        if state == "advance":
            crops, glyphs = balance_crops(frame, BALANCE_ROWS[state])
            *balances, floor, badge = self.ocr.read([
                *crops,
                (zh, crop(frame, (122, 2, 309, 40))),
                (zh, crop(frame, (177, 43, 256, 73))),
            ])
            multiplier = self.multiplier(badge)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if multiplier is None and self.badge_score(gray, "inside-1x") >= .96:
                multiplier = 1
            return Scene(state, floor=self.floor(floor), multiplier=multiplier,
                         balance=self.read_balance(balances, glyphs))
        if state == "encounter":
            return self.read_encounter(frame, frame if raw is None else raw)
        return Scene(state)

    def read_encounter(self, frame, raw):
        zh = "zh-Hans-CN"
        # The vertical card border can be recognized as a digit after the percentage.
        right = 393
        chance = crop(frame, (231, 837, right, 886))
        hsv = cv2.cvtColor(chance, cv2.COLOR_BGR2HSV)
        bright = 255 - cv2.inRange(hsv, (0, 45, 150), (179, 255, 255))
        bright = cv2.copyMakeBorder(bright, 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=255)
        row = cv2.cvtColor(crop(frame, (235, 842, right, 876)), cv2.COLOR_BGR2GRAY)
        row = cv2.copyMakeBorder(row, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=4)

        native_chance = native_crop(raw, (230, 839, right, 884))
        native_ink = color_ink(native_chance)
        if native_ink.shape[1] > 440:
            scale = 440 / native_ink.shape[1]
            native_ink = cv2.resize(native_ink, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        native_mask = cv2.copyMakeBorder(255 - native_ink, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
        floor, *odds = self.ocr.read([
            (zh, crop(frame, (122, 2, 309, 40))),
            ("en-US", native_mask), (zh, chance), (zh, bright), (zh, row),
        ])
        glyphs = self.odds_glyphs.read_color(native_crop(raw, (280, 846, right, 870)))
        base, bonus = verified_probability(odds, glyphs)
        return Scene("encounter", floor=self.floor(floor), base_chance=base, bonus=bonus)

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
        readings = []
        for (prefix, suffix), text in zip(contexts, self.ocr.read(crops)):
            match = re.fullmatch(rf"{prefix}(\d){suffix}", normalized(text))
            if match:
                readings.append(match[1])
        return self.balance(*readings, glyph_count=1)

    @staticmethod
    def balance(*texts, glyph_count=None):
        pattern = r"(\d{1,8})" if glyph_count is None else rf"(\d{{{glyph_count}}})"
        values = {value for text in texts
                  if (value := number(text, pattern, 0, 99_999_999)) is not None}
        return values.pop() if len(values) == 1 else None

    @staticmethod
    def floor(text):
        return number(text, r"探[险險]第(\d{1,3})[层層]", 1, 999)

    @staticmethod
    def multiplier(*texts):
        values = {value for text in texts
                  if (value := number(text, r"(\d{1,3})倍[,、]?[场場]", 1, 999)) is not None}
        value = values.pop() if len(values) == 1 else None
        return value if value in MULTIPLIERS else None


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
                and scene.floor is not None and scene.balance is not None and scene == self.source)

    def accepted_by(self, scene, now):
        action, state = self.move.action, scene.state
        if state == "entrance":
            return action != "enter"
        if (state == "reward_lobby" or scene.reward_at_entrance) and action in ("enter", "collect"):
            return True
        if action == "collect":
            return False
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
    def __init__(self, budget, retreat_below=30):
        self.set_retreat_threshold(retreat_below)
        self.reset(budget)

    def set_retreat_threshold(self, value):
        if type(value) is not int or not 0 <= value <= 100:
            raise ValueError("撤退阈值须为 0～100 的整数。")
        self.retreat_below = value

    def reset(self, budget):
        if budget is not None and (type(budget) is not int or not 1 <= budget <= 99_999_999):
            raise ValueError("火把预算须为 1～99999999 的整数。")
        self.budget = budget
        self.spent = self.rounds = 0
        self.pending = None
        self.ready_at = 0.0
        self.entered_multiplier = None

    def record(self, move, scene, now):
        retry = self.pending and self.pending.move == move and self.pending.same_advance(scene)
        if not retry:
            self.spent += move.cost
        if move.action == "enter":
            self.entered_multiplier = scene.multiplier
        self.pending = Pending(move, scene, now)
        # A reward can leave its button visible during dismissal. Wait for the new screen to settle.
        self.ready_at = now + (1.35 if move.action in ("dismiss", "open_all") else .8)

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
            self.pending = None

    def step(self, scene, now):
        """Return an eligible move, or the reason it is blocked."""
        self.acknowledge(scene, now)
        if scene.state == "torch_empty":
            return None, TORCH_STOP_REASON
        if self.pending:
            pending = self.pending
            if now - pending.sent_at >= pending.timeout:
                same = (pending.same_advance(scene) if pending.move.action == "advance"
                        else scene.rechecks(pending.source))
                if pending.move.action in RETRYABLE_CLICKS and scene.ready and same:
                    if scene.state == "encounter":
                        return Move("retreat" if scene.chance < self.retreat_below else "battle"), ""
                    return pending.move, ""
                return None, f"上次「{ACTION_LABELS[pending.move.action]}」尚未确认，正在重新识别结果。"
            return None, ""
        if now < self.ready_at:
            return None, ""
        if scene.state == "encounter":
            if not scene.ready:
                return None, "无法确认我方胜率，正在重新识别。"
            return Move("retreat" if scene.chance < self.retreat_below else "battle"), ""
        if scene.state in ("entrance", "advance"):
            if not scene.ready:
                return None, "无法确认倍率，正在重新识别。"
            if scene.state == "advance" and self.entered_multiplier not in (None, scene.multiplier):
                return None, "当前倍率与入场时不同，已暂停。"
            if self.budget is not None and scene.multiplier > self.budget - self.spent:
                return None, "下一步会超出本次火把预算，已暂停。"
            if scene.state == "entrance":
                return Move("enter"), ""
            return Move("advance", scene.multiplier), ""
        if scene.state in REWARD_STATES and scene.ready:
            return Move("open_all" if scene.state == "reward_gacha" else "dismiss"), ""
        if scene.state == "settlement":
            return Move("collect"), ""
        return None, ""
