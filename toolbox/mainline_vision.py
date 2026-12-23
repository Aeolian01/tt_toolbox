# SPDX-License-Identifier: GPL-3.0-only
"""Recognize the main-stage screens and their controls in the 9:20 layout."""
from dataclasses import dataclass, field
import re

import cv2
import numpy as np

from .navigation import ASSETS, SIZE, locate


# Windows OCR can read the same separator as a hyphen, dash or minus across crops.
STAGE = re.compile(r"([1-9]\d{0,2})[-\u2010-\u2015−﹣－]([1-9]\d{0,2})")
BOARD_COLUMNS = (102, 158, 214, 270, 326)
BOARD_ROWS = (368, 424, 480, 536, 592)
BOARD_POINTS = tuple((x, y - 13) for y in BOARD_ROWS for x in BOARD_COLUMNS)


def digit_boxes(ink):
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    return sorted((x, y, w, h) for x, y, w, h, _ in stats[1:].tolist()
                  if 7 <= y <= 9 and 11 <= h <= 13 and 4 <= w <= 10)


def match_stage(data, boxes, atlas):
    """Match the two groups by spacing. Each atlas row contains 0..9 at 9x12."""
    if atlas is None or atlas.shape != (24, 90) or not 2 <= len(boxes) <= 5:
        return None, ()
    gaps = [b[0] - a[0] - a[2] for a, b in zip(boxes, boxes[1:])]
    split = gaps.index(max(gaps)) + 1
    if not (1 <= split <= 3 and 1 <= len(boxes) - split <= 2
            and 6 <= max(gaps) <= 13 and sum(gap > 4 for gap in gaps) == 1):
        return None, ()
    references = atlas.astype(np.float32).reshape(2, 12, 10, 9)
    digits = ""
    scores = []
    for x, y, w, h in boxes:
        patch = cv2.resize(data[y:y+h, x:x+w], (9, 12))
        errors = np.abs(references - patch[:, None, :]).mean(axis=(1, 3)).min(axis=0)
        first, second = errors.argsort()[:2]
        digits += str(first)
        scores.append((int(first), round(float(1 - errors[first] / 255), 3),
                       round(float((errors[second] - errors[first]) / 255), 3)))
    # Both closeness and separation from the runner-up matter for 0, 6, 8 and 9.
    if digits[0] == "0" or digits[split] == "0" or any(s < .84 or gap < .045 for _, s, gap in scores):
        return None, tuple(scores)
    return (int(digits[:split]), int(digits[split:])), tuple(scores)


def check_stage_strokes(ink, boxes, stage):
    """Disambiguate 1 and 7 in the fixed-size stage badge after the OCR vote."""
    chapter, number = map(str, stage)
    digits = list(chapter + number)
    if "1" not in digits and "7" not in digits:
        return stage
    # Match every digit and the wider gap at the dash before indexing glyphs.
    if len(boxes) != len(digits):
        return stage
    split = len(chapter)
    for i, (left, right) in enumerate(zip(boxes, boxes[1:]), 1):
        gap = right[0] - left[0] - left[2]
        if (gap >= 6) != (i == split):
            return stage
    for i, (x, y, w, h) in enumerate(boxes):
        if digits[i] not in "17":
            continue
        glyph = ink[y:y + h, x:x + w]
        widths = np.count_nonzero(glyph, axis=1)
        if min(widths[:2]) < w - 1 or min(widths[3:]) < 2 or max(widths[3:]) > 4:
            continue
        # Below the top bar, 7 slopes left and 1 stays vertical.
        shift = np.nonzero(glyph[3:5])[1].mean() - np.nonzero(glyph[-3:-1])[1].mean()
        if 7 <= w <= 9 and shift >= 2:
            digits[i] = "7"
        elif w <= 6 and abs(shift) < 1:
            digits[i] = "1"
    return int("".join(digits[:split])), int("".join(digits[split:]))


def report_columns(image):
    hsv = cv2.cvtColor(image[308:613], cv2.COLOR_BGR2HSV)
    hue, saturation, brightness = cv2.split(hsv)
    red = ((hue <= 13) | (hue >= 170)) & (saturation >= 100) & (brightness >= 120)
    # The red background extends down both sides of the portraits.
    return tuple(column for column, x in enumerate((77, 146, 215, 284, 353))
                 if min(red[:, x - 29:x - 23].mean(), red[:, x + 23:x + 29].mean()) >= .60)


@dataclass(frozen=True)
class StageReading:
    template: tuple[int, int] | None
    ocr: tuple[int, int] | None
    texts: tuple[str, ...]
    scores: tuple[tuple[int, float, float], ...]

    @property
    def conflict(self):
        return self.template is not None and self.ocr is not None and self.template != self.ocr

    @property
    def stage(self):
        candidate = self.template or self.ocr
        return candidate if candidate and candidate[1] <= 80 and not self.conflict else None


@dataclass(frozen=True)
class Scene:
    kind: str = "unknown"
    stage: tuple[int, int] | None = None
    point: tuple[int, int] | None = None
    full: bool = False
    count: int | None = None
    map_retry: bool = False
    boss: bool = False
    report_point: tuple[int, int] | None = None
    failed_columns: tuple[int, ...] = ()
    reading: StageReading | None = field(default=None, compare=False, repr=False)

    @property
    def stage_confirmed(self):
        return (self.stage is not None and self.reading is not None
                and self.reading.template == self.reading.ocr == self.stage)

    @property
    def label(self):
        return "-".join(map(str, self.stage)) if self.stage else ""


class Detector:
    def __init__(self, ocr):
        self.ocr = ocr
        self.templates = {}
        paths = [*(ASSETS / "mainline").glob("*.png"), ASSETS / "rally" / "home-play.png"]
        for path in paths:
            image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"主线识别模板无法读取 · {path.name}")
            self.templates[path.stem] = image
        # The scenery behind the world-map icon changes, but its caption stays fixed.
        if "map" in self.templates:
            self.templates["map-label"] = self.templates["map"][52:70, 7:65]

    def find(self, gray, name, bounds, threshold=.89, *, lit=True):
        template = self.templates.get(name)
        return locate(gray, template, bounds, threshold, lit=lit) if template is not None else None

    def stage(self, gray, *, fight=False):
        return self.read_stage(gray, fight=fight).stage

    def read_stage(self, gray, *, fight=False):
        left = 165 if fight else 151
        data = gray[9:37, left:left + 76]
        ink = cv2.inRange(data, 150, 255)
        padded = gray[7:39, left - 2:left + 78]
        boxes = digit_boxes(ink)
        template, scores = match_stage(data, boxes, self.templates.get("stage-digits"))
        texts = tuple(self.ocr.read([("en-US", crop) for crop in (data, 255 - ink, padded)]))
        vote = self.stage_vote(texts)
        # The two layouts have different text centres. A lost outer digit can fool
        # both methods into agreeing on a shorter number, e.g. 49-5 becomes 9-5.
        if len(boxes) >= 2:
            centre = (boxes[0][0] + boxes[-1][0] + boxes[-1][2]) / 2
            if abs(centre - (34 if fight else 36)) > 2:
                return StageReading(None, None, texts, scores)
        if vote:
            vote = check_stage_strokes(ink, boxes, vote)
        return StageReading(template, vote, texts, scores)

    @staticmethod
    def stage_vote(texts):
        seen = set()
        unmatched = []
        for text in texts:
            parts = text.split()
            match = STAGE.fullmatch("".join(parts))
            if match:
                stage = int(match[1]), int(match[2])
                if stage in seen:
                    return stage
                seen.add(stage)
            else:
                # On 49-5 in battle, two crops read "49_5". Treat this like a missing dash.
                unmatched.append([part.strip() for part in text.split("_")] if "_" in text else parts)
        # Require a real dash in one crop and matching digits in both other crops.
        if len(seen) == 1:
            stage = seen.pop()
            if unmatched.count(list(map(str, stage))) == 2:
                return stage
        return None

    def formation_count(self, gray):
        crops = []
        for right in (161, 151):
            digits = cv2.inRange(gray[639:657, 116:right], 175, 255)
            data = cv2.copyMakeBorder(255 - digits, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
            crops.append(("en-US", data))
        counts = set()
        for text in self.ocr.read(crops):
            match = re.fullmatch(r"(0|[1-9]|1[0-5])/15", "".join(text.split()))
            if match:
                counts.add(int(match[1]))
        return counts.pop() if len(counts) == 1 else None

    def milestone(self, image, close):
        # Locate the whole yellow button so its pulsing size does not affect the text crop.
        hsv = cv2.cvtColor(image[30:891, 80:420], cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (17, 130, 215), (39, 255, 255))
        _, _, boxes, _ = cv2.connectedComponentsWithStats(mask)
        buttons = [(80 + x + width // 2, 30 + y + height) for x, y, width, height, area in boxes[1:].tolist()
                   if 115 <= width <= 159 and 76 <= height <= 105 and area > 4150]
        if not buttons:
            return Scene("milestone", point=close)
        confirmed = []
        for centre, bottom in buttons:
            texts = self.ocr.read([("zh-Hans-CN", image[bottom - 49:bottom - 3, centre - 49:centre + 49]),
                                   ("zh-Hans-CN", image[bottom - 43:bottom, centre - 40:centre + 40])])
            if any("".join(text.split()).rstrip("!！") == "解锁" for text in texts):
                confirmed.append((159 if centre < 216 else 331, round((bottom - 26) / 8) * 8))
        return Scene("unlock", point=confirmed[0]) if len(confirmed) == 1 else Scene()

    def read(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if point := self.find(gray, "short-lineup-confirm", (239, 507, 400, 577), .94):
            text = self.ocr.read([("zh-Hans-CN", image[431:492, 111:326])])[0]
            if "".join(text.split()).rstrip("？?") == "还可以上阵1只塔塔是否仍要继续":
                return Scene("confirm-short", point=point)
        close = self.find(gray, "milestone-close", (190, 908, 242, 955), .94)
        if close:
            if (self.find(gray, "defeat-report-title", (105, 183, 326, 262), .92, lit=False)
                    and all((gray[302:615, x:x + 5] > 215).mean() > .75 for x in (34, 391))):
                return Scene("defeat-report", point=close, failed_columns=report_columns(image))
            if self.find(gray, "milestone-star", (3, 60, 78, 899), .93):
                return self.milestone(image, close)
        if (self.find(gray, "defeat", (121, 224, 313, 331))
                and (point := self.find(gray, "retry", (91, 835, 244, 882)))):
            return Scene("defeat", point=point)
        # The deployed count and formation button distinguish the board from battle and results.
        if self.find(gray, "formation", (25, 630, 128, 666)):
            start_row = (275, 892, 409, 939)
            boss_button = self.find(gray, "boss", start_row)
            point = boss_button or self.find(gray, "auto", start_row)
            if point:
                reading = self.read_stage(gray)
                if not reading.stage:
                    return Scene(reading=reading)
                count = self.formation_count(gray)
                report = self.find(gray, "formation-report-button", (8, 548, 74, 626), .92)
                return Scene("formation", reading.stage, point, count == 15, count, boss=boss_button is not None,
                             report_point=report, reading=reading)
        if (self.find(gray, "map", (330, 737, 430, 830))
                or (close and self.find(gray, "map-chapter-reward", (148, 40, 286, 78), .94))
                or (close and self.find(gray, "map-label", (340, 790, 420, 830), .96))):
            button_row = (141, 839, 290, 895)
            if point := self.find(gray, "map-retry", button_row, .92):
                return Scene("map", point=point, map_retry=True)
            point = self.find(gray, "map-boss", button_row) or self.find(gray, "map-fight", button_row)
            return Scene("map", point=point)
        if (self.find(gray, "battle", (139, 844, 310, 895))
                or (self.find(gray, "battle-badge", (236, 3, 287, 41))
                    and self.find(gray, "clock", (349, 6, 390, 39)))):
            reading = self.read_stage(gray, fight=True)
            return Scene("battle", reading.stage, reading=reading)
        if ((point := self.find(gray, "home-fight", (0, 872, 88, 960), .93))
                and self.find(gray, "home-play", (76, 863, 184, 960))):
            return Scene("home", point=point)
        return Scene()

    def victory(self, image):
        # A title and a dedicated progression button must both be visible on the result.
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if (self.find(gray, "boss-victory", (129, 272, 305, 368), .91)
                and (point := self.find(gray, "boss-continue", (297, 879, 381, 934), .93))):
            return Scene("victory", point=point)
        title, controls = self.ocr.read_lines([("zh-Hans-CN", image[160:352, 93:339]),
                                               ("zh-Hans-CN", image[795:938, 51:381])])
        if not any("".join(text.split()) in {"胜利", "战斗胜利", "挑战成功"} for text, _ in title):
            return Scene()
        buttons = {(51 + x + w // 2, 795 + y + h // 2) for text, (x, y, w, h) in controls
                   if "".join(text.split()) in {"下一关", "继续挑战", "继续推关"}}
        return Scene("victory", point=buttons.pop()) if len(buttons) == 1 else Scene()
