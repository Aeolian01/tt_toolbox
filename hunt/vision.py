# SPDX-License-Identifier: GPL-3.0-only
"""Match calibrated controls and OCR crops in original framebuffer coordinates."""
from dataclasses import dataclass, field, replace
import json
from itertools import chain
from math import dist
from pathlib import Path
import re
import unicodedata

import cv2
import numpy as np

from toolbox.ocr import read_texts, text_options
from .coins import (BALANCE_STEP, balance_crops, calibrated_balance, coin_label_gray, enlarged_balance_crops,
                    integer_digit_count, read_balance, read_lobby_balance, read_wan_digits, wan_shape)
from .session import CAROUSEL_ACTIONS, LOBBY_MULTIPLIERS, SHOT_200, Scene
from .density import SweepFloor
from .score import ScoreBadge, read_player_score


FIELDS = {"coins", "locks", "cost", "multiplier"}
ACTIONS = {"enter_1", "enter_200", "exit", "lock", "shot", "reward", "rage"} | CAROUSEL_ACTIONS
SCORE_SIGNALS = {"shaman_score_self", "shaman_score_other", "shaman_score_edge"}
SIGNALS = {"room_200_locked", "shaman", "shaman_edge", "shaman_killed", "shaman_left",
           "lock_active", "lock_inactive", "lock_on_shaman", "shaman_lock_ready"}
SHAMAN_EDGES = {"shaman_edge", "shaman_edge_left"}
SHAMAN_IMAGES = {"shaman", "shaman_body", "shaman_hit", "shaman_locked"} | SHAMAN_EDGES
SCALED_SIGNALS = SCORE_SIGNALS | (SHAMAN_IMAGES - {"shaman"})
SIGNALS |= SCORE_SIGNALS | (SHAMAN_IMAGES - {"shaman"})
STOCK_CONTEXTS = (("Stock:", "coins"), ("Lock:", "available"))
PAID_SHOT_FIELDS = {"coins", "locks", "cost", "multiplier"}


def read_number(text):
    text = text.strip().replace("\u00a0", " ")
    if not re.fullmatch(r"[0-9]{1,9}|[0-9]{1,3}(?:[,， ][0-9]{3}){1,2}", text):
        return None
    return int(re.sub(r"[,， ]", "", text))


def read_field(text, field):
    text = unicodedata.normalize("NFKC", text).strip()
    if field == "multiplier":
        match = re.fullmatch(r"([1-9][0-9]{0,2})(?:倍[场場])?", "".join(text.split()))
        return int(match[1]) if match else None
    if field == "locks":
        text = re.sub(r"^[×xX]\s*", "", text)
    if field == "coins":
        if re.fullmatch(r"[0-9]{1,4}(?:\s*[.·]\s*[0-9]{1,2})?\s*万", text):
            return "".join(text.split()).replace("·", ".")
    return read_number(text)


def login_interrupted(image, ocr):
    """Check a red notice on a pale dialog only when no hunt screen matched."""
    if ocr is None:
        return False
    height, width = image.shape[:2]
    panel = image[round(height*411/960):round(height*528/960), round(width*20/432):round(width*412/432)]
    if not panel.size:
        return False
    panel = cv2.resize(panel, (392, 117), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
    pale = cv2.inRange(hsv, (0, 0, 207), (179, 63, 255))
    red = cv2.inRange(hsv, (0, 75, 165), (10, 255, 255))
    if cv2.countNonZero(pale) < pale.size * .8 or cv2.countNonZero(red) < red.size * .005:
        return False
    return any("另一台设备登录" in "".join(text.split()) for text in read_texts(ocr, [("zh-Hans-CN", panel)]))


def arena_coins(groups, digits, quantized, shape):
    if quantized:
        return calibrated_balance(groups, digits, shape)
    # Legacy profiles also support grouped integers and uncalibrated 万 labels.
    for text in chain.from_iterable(groups):
        if digits and (complete := read_balance((text,), integer_digits=digits)):
            return complete
        value = read_field(text, "coins")
        if isinstance(value, int) and (len(str(value)) == digits or not digits and value >= 10000):
            return value, 1
        if isinstance(value, str) and not digits:
            return value, None
    return None


def stock_crops(image):
    # Windows OCR often skips a short "x1" label. Read it in two known contexts.
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    ink = cv2.inRange(hsv, (0, 0, 170), (179, 70, 255))
    x, y, w, h = cv2.boundingRect(ink)
    if min(w, h) < 6:
        return []
    count = 255 - ink[y:y+h, x:x+w]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = h / 22
    crops = []
    for prefix, suffix in STOCK_CONTEXTS:
        prefix_width = cv2.getTextSize(prefix, font, scale, 2)[0][0]
        suffix_width = cv2.getTextSize(suffix, font, scale, 2)[0][0]
        row = np.full((h+20, prefix_width+w+suffix_width+20), 255, np.uint8)
        cv2.putText(row, prefix, (4, h+7), font, scale, 0, 2, cv2.LINE_AA)
        row[7:h+7, prefix_width+9:prefix_width+9+w] = count
        cv2.putText(row, suffix, (prefix_width+w+13, h+7), font, scale, 0, 2, cv2.LINE_AA)
        crops.append(("en-US", row))
    return crops


def stock_read(text, context):
    prefix, suffix = context
    # Windows OCR can read the narrow stock digits as I, for example x11 as XII.
    match = re.fullmatch(rf"{re.escape(prefix)}\s*[×x]\s*([0-9i]{{1,3}}|o)\s*{suffix}", text.strip(), re.I)
    if match:
        count = match[1].lower()
        return 0 if count == "o" else read_number(count.replace("i", "1"))
    return None


@dataclass(frozen=True)
class Reading:
    scene: Scene
    controls: dict
    screen_name: str = ""
    exit_from_video: bool = False
    balance_captured_at: float | None = field(default=None, compare=False)
    exit_image: np.ndarray | None = field(default=None, compare=False, repr=False)
    balance_crop: np.ndarray | None = field(default=None, compare=False, repr=False)
    balance_texts: tuple = field(default=(), compare=False, repr=False)
    image: np.ndarray | None = field(default=None, compare=False, repr=False)

    def stable_with(self, previous):
        if self.exit_from_video:
            return self
        scene = self.scene
        if (previous is None or previous.screen_name != self.screen_name
                or previous.scene.multiplier != scene.multiplier):
            return Reading(Scene(), {})
        changes = {}
        visible_portrait = (scene.reticle_mode and scene.screen == "arena" and scene.multiplier == 200
                            and scene.shaman_lock_ready and scene.shaman is True)
        for label, value in vars(scene).items():
            # Auto-fire can change the 200x balance between two valid screenshots.
            if label in {"coins", "coins_quantized"} and scene.multiplier == 200 and scene.screen in {"arena", "reward"}:
                continue
            if label in {"player_score", "shaman_score_edge", "shaman_kill_by",
                         "reticle_point", "reticle_stable"}:
                continue
            # The controller checks the portrait again in a newly captured frame before locking.
            if visible_portrait and label in {"shaman", "shaman_lock_ready"}:
                continue
            if label == "lock_on_shaman" and scene.reticle_mode and scene.lock_on_shaman:
                continue
            if label == "shaman_outcome" and scene.shaman_kill_by is not None:
                continue
            if value != getattr(previous.scene, label):
                changes[label] = None if label == "shaman" else getattr(Scene(), label)
        # A changing lock overlay is unknown. It cannot be treated as inactive.
        controls = {name: point for name, point in self.controls.items()
                    if name == "sweep" or previous.controls.get(name) == point}
        if scene.reticle_mode:
            current, prior = scene.reticle_point, previous.scene.reticle_point
            changes["reticle_stable"] = current is not None and prior is not None and dist(current, prior) <= 50
        return replace(self, scene=replace(scene, **changes), controls=controls)


@dataclass(frozen=True)
class Template:
    region: tuple
    pixels: np.ndarray
    threshold: float

    def match(self, image):
        x, y, w, h = self.region
        scores = cv2.matchTemplate(image[y:y+h, x:x+w], self.pixels, cv2.TM_CCOEFF_NORMED)
        _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
        if score >= self.threshold:
            height, width = self.pixels.shape[:2]
            return (x + dx + width // 2, y + dy + height // 2)
        return None


class ScaledTemplate:
    def __init__(self, template, *, mirror=False, edge_bottom=None):
        self.region = template.region
        self.threshold = template.threshold
        self.edge_bottom = edge_bottom
        images = (template.pixels, cv2.flip(template.pixels, 1)) if mirror else (template.pixels,)
        # Both the edge portrait and floating point labels change size during animation.
        self.variants = []
        for pixels in images:
            for scale in (.34, .38, .44, .46, .5, .56, .62):
                scaled = cv2.resize(pixels, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                self.variants.append((scaled, cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)))
        self.clipped = {True: [], False: []}
        if edge_bottom is not None:
            for pixels, _ in self.variants:
                width = pixels.shape[1]
                for fraction in (.12, .28, .38):
                    cut = round(width * fraction)
                    if not cut:
                        continue
                    for left, part in ((True, pixels[:, cut:]), (False, pixels[:, :width - cut])):
                        if min(part.shape[:2]) >= 2:
                            gray = cv2.cvtColor(part, cv2.COLOR_BGR2GRAY)
                            small = cv2.resize(gray, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
                            self.clipped[left].append((part, small, width, cut))

    def visible(self, image):
        return self.position(image) is not None

    def edge_regions(self, frame_width):
        x, y, width, height = self.region
        if self.edge_bottom is not None:
            height = max(height, self.edge_bottom - y)
        margin = round(frame_width * .22)
        strips = ((0, margin), (frame_width - margin, frame_width))
        regions = []
        for left, right in strips:
            start, end = max(x, left), min(x + width, right)
            if start < end:
                regions.append((start, y, end - start, height))
        return regions or (self.region,)

    def position(self, image, *, region=None, exclude=None):
        if region is None and self.edge_bottom is not None:
            return next((point for strip in self.edge_regions(image.shape[1])
                         if (point := self.position(image, region=strip, exclude=exclude)) is not None), None)
        x, y, w, h = self.region if region is None else region
        crop = cv2.resize(image[y:y+h, x:x+w], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        for pixels, pattern in self.variants:
            height, width = pattern.shape
            if height > gray.shape[0] or width > gray.shape[1]:
                continue
            scores = cv2.matchTemplate(gray, pattern, cv2.TM_CCOEFF_NORMED)
            if exclude is not None:
                cx, cy, radius = exclude
                x0 = max(0, (cx - x - width - radius) // 2)
                y0 = max(0, (cy - y - height - radius) // 2)
                x1 = max(0, (cx - x - width + radius) // 2 + 1)
                y1 = max(0, (cy - y - height + radius) // 2 + 1)
                scores[y0:y1, x0:x1] = -1
            # Gray finds candidates cheaply. The original color threshold still confirms each one.
            for _ in range(2):
                _, strength, _, (left, top) = cv2.minMaxLoc(scores)
                if strength < self.threshold - .08:
                    break
                start_y, start_x = max(0, top-1), max(0, left-1)
                area = crop[start_y:top+height+2, start_x:left+width+2]
                color = cv2.matchTemplate(area, pixels, cv2.TM_CCOEFF_NORMED)
                _, matched, _, (dx, dy) = cv2.minMaxLoc(color)
                if matched >= self.threshold:
                    return x + 2 * (start_x + dx) + width, y + 2 * (start_y + dy) + height
                scores[max(0, top-2):top+3, max(0, left-2):left+3] = -1
        if self.edge_bottom is not None and (x == 0 or x + w == image.shape[1]):
            return self.clipped_edge(crop, x, y, left=x == 0, exclude=exclude)
        return None

    def clipped_edge(self, crop, x, y, *, left, exclude):
        # Match the visible face and ring at the screen boundary. Restrict the
        # search to the edge so an incomplete template cannot match a mob inside.
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        best, point = self.threshold, None
        for part, small, width, cut in self.clipped[left]:
            height, visible = part.shape[:2]
            sh, sw = small.shape
            if height > crop.shape[0] or visible > crop.shape[1] or sh > gray.shape[0] or sw > gray.shape[1]:
                continue
            region = gray[:, :sw + 3] if left else gray[:, -sw - 3:]
            candidates = cv2.matchTemplate(region, small, cv2.TM_CCOEFF_NORMED)
            for _ in range(2):
                _, strength, _, (_, sy) = cv2.minMaxLoc(candidates)
                if strength < self.threshold - .22:
                    break
                candidates[max(0, sy-3):sy+4] = -1
                top_row = max(0, 2 * sy - 3)
                rows = crop[top_row:2 * sy + height + 4]
                start = 0 if left else max(0, crop.shape[1] - visible - 5)
                edge = rows[:, :visible + 5] if left else rows[:, start:]
                scores = cv2.matchTemplate(edge, part, cv2.TM_CCOEFF_NORMED)
                center_x = x + 2 * (start - cut if left else start) + width
                center_y = y + 2 * top_row + height
                if exclude is not None:
                    cx, cy, radius = exclude
                    left_col = max(0, (cx - radius - center_x + 1) // 2)
                    right_col = (cx + radius - center_x) // 2 + 1
                    top = max(0, (cy - radius - center_y + 1) // 2)
                    bottom = (cy + radius - center_y) // 2 + 1
                    scores[top:max(0, bottom), left_col:max(0, right_col)] = -1
                _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
                if score >= best:
                    best = score
                    point = max(0, center_x + 2 * dx), center_y + 2 * dy
        return point


class Reticle:
    def __init__(self, template, frame_width):
        self.scale = 432 / frame_width
        self.region = template.region
        self.patterns = []
        for factor in (.82, .9, .95, 1., 1.05, 1.1, 1.18):
            scale = self.scale * factor
            pattern = self.ink(cv2.resize(template.pixels, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
            if pattern.min() != pattern.max():
                self.patterns.append(pattern)
        if not self.patterns:
            raise ValueError("准星模板缺少可辨识的亮色轮廓")
        self.lower_arcs = []
        for pattern in self.patterns:
            height, width = pattern.shape
            for fraction in (.71, .76):
                top = round(height * fraction)
                for clipping in (0, .15, .24, .31, .38):
                    right = round(width * clipping)
                    part = pattern[top:, :width - right]
                    if np.count_nonzero(part) >= 30:
                        self.lower_arcs.append((part, width / 2, height / 2 - top, right > 0))

    @staticmethod
    def ink(image):
        return cv2.inRange(image, (150, 175, 216), (255, 255, 255))

    def position(self, image):
        x, y, width, height = self.region
        src = image[y:y+height, x:x+width]
        field = self.ink(cv2.resize(src, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA))
        best = .58
        point = None
        for pattern in self.patterns:
            h, w = pattern.shape
            if h > field.shape[0] or w > field.shape[1]:
                continue
            _, strength, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(field, pattern, cv2.TM_CCOEFF_NORMED))
            if strength >= best:
                best = strength
                point = round(x*self.scale + dx + w/2), round(y*self.scale + dy + h/2)
        return point

    def near_position(self, image, expected):
        """Recover a partially clipped reticle near an already identified Shaman."""
        ex, ey = expected
        left, top = max(0, round((ex - 78) / self.scale)), max(0, round((ey - 78) / self.scale))
        right, bottom = round((ex + 78) / self.scale), round((ey + 78) / self.scale)
        crop = image[top:bottom, left:right]
        if not crop.size:
            return None
        field = self.ink(cv2.resize(crop, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA))
        best, found = .56, None
        for pattern in self.patterns:
            h, w = pattern.shape
            cut = round(w * .24)
            offsets = [(0, 0)]
            if ex < 75:
                offsets.append((cut, 0))
                if left == 0 and ex < 45:
                    offsets.extend((round(w * fraction), 0) for fraction in (.37, .47))
            elif ex > 357:
                offsets.append((0, cut))
                if right >= image.shape[1] and ex > 387:
                    offsets.extend((0, round(w * fraction)) for fraction in (.37, .47))
            for a, b in offsets:
                part = pattern[:, a:w-b]
                if part.shape[0] > field.shape[0] or part.shape[1] > field.shape[1]:
                    continue
                scores = cv2.matchTemplate(field, part, cv2.TM_CCOEFF_NORMED)
                # A heavily clipped pattern must touch the same screen edge.
                right_offset = max(0, scores.shape[1] - 5) if b > cut else 0
                if a > cut:
                    scores = scores[:, :5]
                elif b > cut:
                    scores = scores[:, right_offset:]
                _, score, _, (x, y) = cv2.minMaxLoc(scores)
                candidate = (round(left * self.scale + x + right_offset + w / 2 - a),
                             round(top * self.scale + y + h / 2))
                if score >= best and dist(candidate, expected) <= 67:
                    best, found = score, candidate
        return found

    def covered_position(self, image, portrait, *, after_portrait=False):
        """Locate the exposed lower arc and tab along the right edge."""
        ex, ey = portrait
        if ex < 357:
            return None
        # At the lower edge the portrait covers the upper part of the reticle.
        # Above the upper portrait the arena edge can cover the same part.
        upper = ey < image.shape[0] * self.scale / 2
        low, high = (ey - 110, ey - 38) if upper else (ey + 7, ey + 52)
        left = round((ex - 56) / self.scale)
        top = max(0, round((low - 8) / self.scale))
        bottom = round((high + 46) / self.scale)
        crop = image[top:bottom, left:]
        if not crop.size:
            return None
        field = self.ink(cv2.resize(crop, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA))
        best, found = (.79 if after_portrait else .71), None
        for part, cx, cy, clipped in self.lower_arcs:
            height, width = part.shape
            if height > field.shape[0] or width > field.shape[1]:
                continue
            x0 = round(left * self.scale + cx)
            y0 = round(top * self.scale + cy)
            scores = cv2.matchTemplate(field, part, cv2.TM_CCOEFF_NORMED)
            x1 = max(0, ex - 16 - x0, scores.shape[1] - 4 if clipped else 0)
            x2 = min(scores.shape[1], ex + 30 - x0)
            y1 = max(0, low - y0)
            y2 = min(scores.shape[0], high + 1 - y0)
            if x1 >= x2 or y1 >= y2:
                continue
            _, score, _, (dx, dy) = cv2.minMaxLoc(scores[y1:y2, x1:x2])
            if score >= best:
                best = score
                found = x0 + x1 + dx, y0 + y1 + dy
        return found


class GrayEdgeKill:
    """Match a cut-off gray score only after a Shaman is seen taking hits in the same area."""
    def __init__(self, avatar, hit, popup, size):
        scale = 432 / size[0]
        self.size = (432, round(size[1]*scale))
        self.avatar, self.hit = (
            Template(tuple(round(v*scale) for v in t.region),
                     cv2.resize(t.pixels, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
                     t.threshold)
            for t in (avatar, hit)
        )
        self.popup = ScoreBadge(popup, size[0], other=True, glyphs=4)
        self.seen_avatar = None
        self.seen_hit = None

    def observe(self, image, seen_at):
        image = cv2.resize(image, self.size, interpolation=cv2.INTER_AREA)
        avatar = self.avatar.match(image)
        if avatar:
            self.seen_avatar = seen_at, avatar
        if self.seen_avatar and 0 <= seen_at - self.seen_avatar[0] <= 4.5:
            if (point := self.hit.match(image)) and dist(point, self.seen_avatar[1]) <= 95:
                self.seen_hit = seen_at, point
                return False
        if not self.seen_hit or not 0 <= seen_at - self.seen_hit[0] <= 1.4:
            return False
        if avatar and dist(avatar, self.seen_hit[1]) <= 95:
            return False
        point = self.popup.position(image)
        if point is None or dist(point, self.seen_hit[1]) > 86:
            return False
        x, y = point
        effect = image[max(0, y-54):y+54, max(0, x-62):x+62]
        hsv = cv2.cvtColor(effect, cv2.COLOR_BGR2HSV)
        smoke = cv2.inRange(hsv, (120, 65, 75), (164, 255, 255))
        if cv2.countNonZero(smoke) < 120:
            return False
        self.seen_avatar = self.seen_hit = None
        return True


class Profile:
    def __init__(self, path):
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        self.size = tuple(data["size"])
        if (len(self.size) != 2 or any(type(n) is not int or n < 1 for n in self.size)):
            raise ValueError("校准分辨率无效")
        self.templates = {}
        for name, spec in data["templates"].items():
            region = self.rect(spec["region"])
            file = (path.parent / spec["file"]).resolve()
            if not file.is_relative_to(path.parent.resolve()):
                raise ValueError("模板文件须位于校准目录下")
            pixels = cv2.imdecode(np.frombuffer(file.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            threshold = spec.get("threshold", .93)
            if (pixels is None or pixels.shape[0] > region[3] or pixels.shape[1] > region[2]
                    or min(pixels.shape[:2]) < 8 or np.max(pixels.std(axis=(0, 1))) < 3
                    or not .85 <= threshold <= 1):
                raise ValueError(f"模板尺寸、对比度或阈值无效 {name}")
            self.templates[name] = Template(region, pixels, threshold)
        self.screens = data["screens"]
        self.verified = data.get("verified") is True
        self.verified_1x = data.get("verified_1x") is True
        self.sweep_targets = set()
        self.sweep_floors = {}
        self.scaled_signals = {}
        self.reticles = {}
        layout_templates = set()
        for name, spec in self.screens.items():
            spec.get("fields", {}).pop("rage_count", None)  # Older local calibrations include a rage OCR crop.
            layout_templates.update(self.validate_screen(name, spec))
            if target := spec.get("target_reticle"):
                self.reticles[name] = Reticle(self.templates[target], self.size[0])
            lock_button = spec.get("controls", {}).get("lock")
            edge_bottom = self.templates[lock_button].region[1] if lock_button else self.size[1]
            self.scaled_signals[name] = {
                signal: (ScoreBadge(self.templates[anchor], self.size[0], other=signal == "shaman_score_other")
                         if signal in {"shaman_score_self", "shaman_score_other"}
                         else ScaledTemplate(self.templates[anchor], mirror=signal in SHAMAN_IMAGES,
                                             edge_bottom=edge_bottom if signal in SHAMAN_EDGES else None))
                for signal, anchor in spec.get("signals", {}).items() if signal in SCALED_SIGNALS
            }
            if filename := spec.get("sweep", {}).get("floor"):
                file = (path.parent / filename).resolve()
                if not file.is_relative_to(path.parent.resolve()) or file.suffix.lower() != ".png":
                    raise ValueError("场地模板须为校准目录下的 PNG")
                reference = cv2.imdecode(np.frombuffer(file.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
                floor = SweepFloor(reference)
                width, height = floor.size
                if width * self.size[1] != height * self.size[0]:
                    raise ValueError("场地模板和原始截图的宽高比须一致")
                self.sweep_floors[name] = floor
        if layout_templates & self.sweep_targets:
            raise ValueError("臭臭模板不能兼作页面、按钮或数字锚点")
        self.aim_scale = 2 if self.size[0] >= 720 else 1
        self.aim_templates = {}
        for name in self.sweep_targets:
            template = self.templates[name]
            scaled = tuple(value // self.aim_scale for value in template.region)
            height, width = template.pixels.shape[:2]
            pixels = cv2.resize(template.pixels, (width // self.aim_scale, height // self.aim_scale),
                                interpolation=cv2.INTER_AREA)
            self.aim_templates[name] = (Template(scaled, pixels, template.threshold),
                                        Template(scaled, cv2.flip(pixels, 1), template.threshold))
        if self.verified:
            self.validate_for_input()
        if self.verified_1x and not any("sweep" in spec for spec in self.screens.values()):
            raise ValueError("1 倍场缺少已核验的扫射区域")

    def rect(self, rect):
        x, y, w, h = rect
        if (any(type(n) is not int for n in rect) or min(x, y) < 0 or min(w, h) < 1
                or x + w > self.size[0] or y + h > self.size[1]):
            raise ValueError(f"校准区域超出原始截图 {rect}")
        return x, y, w, h

    def validate_screen(self, name, spec):
        kind = spec["screen"]
        anchors = spec["anchors"]
        blocked = spec.get("blocked_by", [])
        controls = spec.get("controls", {})
        signals = spec.get("signals", {})
        fields = spec.get("fields", {})
        if (kind not in {"arena", "lobby", "reward"} or not isinstance(anchors, list) or not isinstance(blocked, list)
                or len(set(anchors)) < 2 or fields.keys() - FIELDS
                or controls.keys() - ACTIONS or signals.keys() - SIGNALS):
            raise ValueError(f"画面或控件配置无效 {name}")
        if kind == "arena" and spec.get("multiplier") not in {1, 200}:
            raise ValueError(f"缺少倍率模板对应的倍率 {name}")
        if (SHAMAN_IMAGES - {"shaman"}) & signals.keys() and (kind != "arena" or spec.get("multiplier") != 200):
            raise ValueError(f"萨满画面模板须用于 200 倍场 {name}")
        if SCORE_SIGNALS & signals.keys() or "player_score_region" in spec:
            if kind != "arena" or spec.get("multiplier") != 200:
                raise ValueError(f"萨满飘分须用于 200 倍场 {name}")
            if "player_score_region" in spec:
                self.rect(spec["player_score_region"])
            if "shaman_score_edge" in signals and "player_score_region" not in spec:
                raise ValueError(f"截断飘分须有己方积分区域复核 {name}")
        gray_edge = spec.get("gray_edge_kill")
        if gray_edge is not None and (kind != "arena" or spec.get("multiplier") != 200
                                      or set(gray_edge) != {"avatar", "hit", "popup"}):
            raise ValueError(f"灰色截断飘分须有萨满头像、受击和飘分模板 {name}")
        if kind == "lobby" and spec.get("multiplier") not in (None, *LOBBY_MULTIPLIERS):
            raise ValueError(f"围猎大厅倍率无效 {name}")
        allowed = {"arena": {"shot", "lock", "exit", "rage"}, "lobby": {"enter_1", "enter_200"} | CAROUSEL_ACTIONS,
                   "reward": {"reward"}}
        is_1x = kind == "arena" and spec["multiplier"] == 1
        if controls.keys() - allowed[kind] or ("rage" in controls and not is_1x):
            raise ValueError(f"画面包含无关控件 {name}")
        if "auto_stop_margin" in spec:
            margin = spec["auto_stop_margin"]
            if kind != "arena" or spec["multiplier"] != 200 or type(margin) is not int or margin < SHOT_200:
                raise ValueError(f"200 倍自动开火退场余量无效 {name}")
        if "auto_total_margin" in spec:
            margin = spec["auto_total_margin"]
            if "auto_stop_margin" not in spec or type(margin) is not int or margin < SHOT_200:
                raise ValueError(f"200 倍总预算退场余量无效 {name}")
        if "auto_spend_rate" in spec:
            rate = spec["auto_spend_rate"]
            if (kind != "arena" or spec.get("multiplier") != 200 or type(rate) is not int
                    or rate <= 0 or "auto_stop_margin" not in spec):
                raise ValueError(f"200 倍场定时退场须校准消耗速度和退场余量 {name}")
        for name_field, field in fields.items():
            self.rect(field["region"])
            if "anchor_reference" in field:
                reference = field["anchor_reference"]
                if (name_field != "coins" or not isinstance(reference, list) or len(reference) != 2
                        or any(type(v) is not int or not 0 <= v < limit for v, limit in zip(reference, self.size))):
                    raise ValueError(f"余额裁图的参考图标位置无效 {name}")
            if "display_step" in field and (name_field != "coins" or field["display_step"] != BALANCE_STEP
                                             or (kind != "lobby" and spec.get("multiplier") != 200)):
                raise ValueError(f"只校准了围猎大厅和 200 倍场的百位余额显示 {name}")
            if field["region"][2] > 1000 or field["region"][3] > 1000:
                raise ValueError(f"OCR 区域过大 {name}")
        if "multiplier" in fields and fields["multiplier"].get("expected") != spec.get("multiplier"):
            raise ValueError(f"倍率 OCR 的预期数值与画面倍率不符 {name}")
        used = set(anchors) | set(blocked) | set(controls.values()) | set(signals.values())
        if "target_reticle" in spec:
            if (kind != "arena" or spec.get("multiplier") != 200
                    or not {"lock_on_shaman", "shaman_locked"} & signals.keys()):
                raise ValueError(f"准星判定须校准 200 倍场锁中萨满的画面 {name}")
            used.add(spec["target_reticle"])
        if gray_edge:
            used.update(gray_edge.values())
        used |= {field["anchor"] for field in fields.values()}
        targets = []
        if "sweep" in spec:
            sweep = spec["sweep"]
            targets = sweep.get("targets", [])
            if not is_1x or "locks" not in fields or "exit" not in controls or not isinstance(targets, list):
                raise ValueError(f"扫射须使用已核验的 1 倍场、锁定库存和退场按钮 {name}")
            if not targets and not sweep.get("floor"):
                raise ValueError(f"扫射缺少空场或臭臭模板 {name}")
            self.sweep_targets.update(targets)
            used.add(sweep["anchor"])
        missing = used.union(targets) - self.templates.keys()
        if missing:
            raise ValueError(f"缺少画面引用的模板 {name} {sorted(missing)}")
        if "shot" in controls:
            expected = fields.get("cost", {}).get("expected")
            if type(expected) is not int or expected < 1:
                raise ValueError(f"开火画面须配置经实测确认的单发费用 {name}")
        return used

    def validate_for_input(self):
        required = {"arena1", "arena200", "lobby"}
        found = set()
        carousel = set()
        directions = {
            1: {"enter_1", "select_higher"},
            200: {"select_lower"},
        }
        for spec in self.screens.values():
            kind = spec["screen"]
            controls = spec.get("controls", {})
            signals = spec.get("signals", {})
            fields = spec.get("fields", {})
            if (kind == "lobby" and {"enter_1", "enter_200"} <= controls.keys()
                    and "room_200_locked" in signals):
                found.add("lobby")
            if kind == "lobby":
                multiplier = spec.get("multiplier")
                if (multiplier in LOBBY_MULTIPLIERS
                        and directions.get(multiplier, CAROUSEL_ACTIONS) <= controls.keys()
                        and (multiplier != 200 or "enter_200" in controls or "room_200_locked" in signals)):
                    carousel.add(multiplier)
            if kind != "arena":
                continue
            paid_shot_layout = {"exit", "shot"} <= controls.keys() and PAID_SHOT_FIELDS <= fields.keys()
            kill_signals = ("target_reticle" in spec
                            or {"shaman_score_other", "shaman_score_self"} <= signals.keys()
                            or {"shaman_score_other", "shaman_score_edge"} <= signals.keys()
                            or "shaman_killed" in signals)
            if spec["multiplier"] == 1:
                if "sweep" in spec or paid_shot_layout:
                    found.add("arena1")
            elif ({"exit", "lock"} <= controls.keys() and {"coins", "locks"} <= fields.keys()
                  and {"shaman", "shaman_body"} & signals.keys()
                  and {"lock_active", "lock_inactive"} <= signals.keys() and kill_signals
                  and len(set(signals.values())) == len(signals)):
                found.add("arena200")
        if carousel == set(LOBBY_MULTIPLIERS):
            found.add("lobby")
        if found != required:
            raise ValueError("校准缺少两种倍率、围猎大厅或萨满/锁定/离场的控件模板")

    def video_shaman(self, image, name):
        """Read Shaman presence and the moving reticle after the arena HUD is verified."""
        markers = self.scaled_signals[name]
        reticle = self.reticles[name]
        locked = markers.get("shaman_locked")
        position = locked.position(image) if locked else None
        if position is not None:
            point = tuple(round(coord * reticle.scale) for coord in position)
            return True, True, point, None
        portrait = next((point for label in markers if label in SHAMAN_EDGES
                         for region in markers[label].edge_regions(self.size[0])
                         if (point := markers[label].position(image, region=region)) is not None), None)
        still_present = portrait is not None or any(markers[label].visible(image)
                                                   for label in ("shaman_body", "shaman_hit") if label in markers)
        signals = self.screens[name].get("signals", {})
        if "shaman" in signals:
            still_present |= self.templates[signals["shaman"]].match(image) is not None
        return still_present, False, reticle.position(image), portrait

    def video_other_shaman(self, image, name, opening, *, tracked=False):
        """Distinguish an opening portrait that is still visible from another Shaman."""
        markers = self.scaled_signals[name]
        x, y = opening
        portrait_radius = round(self.size[0] * .12)
        original = tracked
        other = False
        for label in SHAMAN_EDGES & markers.keys():
            template = markers[label]
            for region in template.edge_regions(self.size[0]):
                if point := template.position(image, region=region):
                    if abs(point[0] - x) > portrait_radius or abs(point[1] - y) > portrait_radius:
                        other = True
                    else:
                        original = True
                        other |= template.position(image, region=region, exclude=(x, y, portrait_radius)) is not None
        if not original:
            return False, True if other else None
        if other:
            return True, True
        body_radius = round(self.size[0] * .21)
        for label in ("shaman_body", "shaman_hit", "shaman_locked"):
            if label in markers and markers[label].position(image, exclude=(x, y, body_radius)) is not None:
                return True, True
        anchor = self.screens[name].get("signals", {}).get("shaman")
        if anchor and (point := self.templates[anchor].match(image)) is not None:
            if abs(point[0] - x) > body_radius or abs(point[1] - y) > body_radius:
                return True, True
        return True, False

    def read(self, image, ocr, *, exit_only=False, seek_portrait=False, prepare_lock=False, prepare_exit=False,
             recheck_exit=False, sweep_track=None, sweep_at=None, read_farm_coins=True, read_lobby_coins=True,
             recheck_balance=False):
        if image.shape[:2][::-1] != self.size:
            return Reading(Scene(), {})
        matches = {}

        def match(anchor):
            if anchor not in matches:
                matches[anchor] = self.templates[anchor].match(image)
            return matches[anchor]

        screens = [(name, spec) for name, spec in self.screens.items()
                   if all(match(anchor) is not None for anchor in spec["anchors"])
                   and not any(match(anchor) is not None for anchor in spec.get("blocked_by", []))]
        if len(screens) != 1:
            return Reading(Scene(), {})
        name, spec = screens[0]
        if exit_only and not prepare_exit and (spec["screen"], spec.get("multiplier")) != ("arena", 200):
            return Reading(Scene(), {})
        reticle = self.reticles.get(name)
        reticle_point = None
        controls = {action: point for action, anchor in spec.get("controls", {}).items()
                    if (not exit_only or action == "exit") and action not in {"reward", "shot"}
                    and (point := match(anchor)) is not None}
        if "sweep" in spec:
            sweep = spec["sweep"]
            if match(sweep["anchor"]):
                floor = self.sweep_floors.get(name)
                trajectory = floor.aim(image, sweep_track, sweep_at) if floor is not None else None
                if trajectory is None and sweep.get("targets"):
                    trajectory = self.targeted_sweep(image, sweep["targets"])
                if trajectory:
                    controls["sweep"] = trajectory
        signals = {signal for signal, anchor in spec.get("signals", {}).items()
                   if signal not in SCALED_SIGNALS and match(anchor) is not None}
        portrait_only = (seek_portrait and not exit_only and reticle is not None
                         and "lock_inactive" in signals and "lock_active" not in signals)
        for signal, template in self.scaled_signals[name].items():
            if (prepare_exit or (exit_only or reticle) and signal in SCORE_SIGNALS
                    or portrait_only and (prepare_lock or signal not in SHAMAN_EDGES)):
                continue
            if signal == "shaman_locked" and reticle:
                if position := template.position(image):
                    signals.add(signal)
                    reticle_point = tuple(round(coord * reticle.scale) for coord in position)
            elif template.visible(image):
                signals.add(signal)
        if reticle and not prepare_exit and reticle_point is None and "lock_inactive" not in signals:
            reticle_point = reticle.position(image)
        active = "lock_active" in signals
        inactive = "lock_inactive" in signals
        killed = "shaman_killed" in signals
        left = "shaman_left" in signals
        own_score = "shaman_score_self" in signals
        other_score = "shaman_score_other" in signals
        kill_by = ("self" if own_score else "other") if own_score != other_score else None
        shaman = bool(SHAMAN_IMAGES & signals)
        if not shaman and (prepare_exit or portrait_only or (
                spec["screen"] == "arena" and spec.get("multiplier") == 200
                and not {"shaman", "shaman_body"} & spec.get("signals", {}).keys())):
            shaman = None
        scene = Scene(
            screen=spec["screen"], multiplier=spec.get("multiplier"),
            room_200_locked="room_200_locked" in signals, shaman=shaman,
            shaman_outcome="kill" if own_score or other_score or (killed and not left)
                           else "left" if left and not killed else None,
            lock_active=active if active != inactive else None,
            lock_on_shaman=bool({"lock_on_shaman", "shaman_locked"} & signals),
            lock_target_readable=bool({"lock_on_shaman", "shaman_locked"} & spec.get("signals", {}).keys()),
            shaman_lock_ready=bool(({"shaman_lock_ready"} | SHAMAN_EDGES) & signals),
            auto_stop_margin=spec.get("auto_stop_margin"),
            auto_total_margin=spec.get("auto_total_margin"),
            auto_spend_rate=spec.get("auto_spend_rate"),
            reticle_mode=reticle is not None, reticle_point=reticle_point,
            reward=name if spec["screen"] == "reward" else None,
            shaman_kill_by=kill_by, shaman_score_edge="shaman_score_edge" in signals,
            player_score=read_player_score(image, spec["player_score_region"], ocr)
                         if not exit_only and not reticle and "player_score_region" in spec else None,
        )
        fields = {}
        crops = []
        balance_crop = None
        balance_texts = ()
        balance_region = None
        high_room = (scene.screen, scene.multiplier) == ("arena", 200)
        for field, config in spec.get("fields", {}).items():
            if field == "coins" and (scene.screen == "lobby" and not read_lobby_coins
                                     or (scene.screen, scene.multiplier) == ("arena", 1) and not read_farm_coins):
                continue
            if recheck_exit and field != "multiplier":
                continue
            if exit_only and field not in {"coins", "locks", "multiplier"}:
                continue
            quantized = field == "coins" and config.get("display_step") == BALANCE_STEP
            # The lobby and multiplier anchors already confirm a fixed balance crop.
            fixed_lobby_balance = quantized and scene.screen == "lobby" and "anchor_reference" not in config
            anchor = None if fixed_lobby_balance else match(config["anchor"])
            x, y, w, h = config["region"]
            if anchor is None and not fixed_lobby_balance:
                if recheck_balance and high_room and field == "coins":
                    # Keep the reference region for diagnostics if the icon itself is missing.
                    balance_crop = image[y:y+h, x:x+w+h]
                continue
            if "anchor_reference" in config:
                ref_x, ref_y = config["anchor_reference"]
                x, y = x + anchor[0] - ref_x, y + anchor[1] - ref_y
                if x < 0 or y < 0 or x + w > self.size[0] or y + h > self.size[1]:
                    continue
            original = image[y:y+h, x:x+w]
            if field == "coins" and high_room:
                # Inspect past the calibrated right edge even on the first read.
                balance_crop = image[y:y+h, x:x+w+h]
                if recheck_balance:
                    original = balance_crop
            with_stock_context = field == "locks" and config.get("prefixed_count") is True
            if quantized:
                pair = balance_crops(original, self.size[0])
                balance_region = x, y, w, h
            elif with_stock_context:
                pair = stock_crops(original)
                if not pair:
                    continue
            else:
                gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
                language = "zh-Hans-CN" if field == "coins" else "en-US"
                pair = [(language, original), (language, cv2.equalizeHist(gray))]
            fields[field] = config.get("expected"), with_stock_context, quantized, len(crops), len(pair)
            crops.extend(pair)
        values = {}
        if crops:
            texts = text_options(ocr, crops)
            for field, (expected, with_stock_context, quantized, start, count) in fields.items():
                groups = texts[start:start + count]
                if quantized or field == "coins" and high_room:
                    if scene.screen == "lobby":
                        balance = read_lobby_balance(image, balance_region, groups, ocr)
                    elif high_room:
                        gray = coin_label_gray(balance_crop)
                        shape = wan_shape(gray) if quantized else None
                        digits = 0 if shape else integer_digit_count(gray)
                        balance = arena_coins(groups, digits, quantized, shape)
                        if balance is None and (not portrait_only or prepare_lock or scene.shaman_lock_ready):
                            extra = text_options(ocr, enlarged_balance_crops(balance_crop, self.size[0]))
                            groups = [*groups, *extra]
                            balance = arena_coins(groups, digits, quantized, shape)
                            if balance is None and quantized:
                                balance = read_wan_digits(gray)
                        if balance is None:
                            balance_texts = tuple(tuple(group) for group in groups)
                    else:
                        pair = list(chain.from_iterable(groups))
                        balance = read_balance(pair)
                        if balance is None:
                            x, y, w, h = balance_region
                            enlarged = enlarged_balance_crops(image[y:y+h, x:x+w], self.size[0])
                            balance = read_balance([*pair, *read_texts(ocr, enlarged)])
                    if balance is not None:
                        amount, step = balance
                        if step == BALANCE_STEP:
                            values["coins_quantized"] = amount
                            values["coins_abbreviated"] = f"{amount / 10000:.2f}".rstrip("0").rstrip(".") + "万"
                        elif step == 1:
                            values["coins"] = amount
                        else:
                            values["coins_abbreviated"] = amount
                    continue
                if with_stock_context:
                    readings = (stock_read(text, context) for group, context in zip(groups, STOCK_CONTEXTS, strict=True)
                                for text in group)
                else:
                    readings = (read_field(text, field) for text in chain.from_iterable(groups))
                if field == "multiplier":
                    supported = (1, 200) if scene.screen == "arena" else LOBBY_MULTIPLIERS
                    if set(readings).intersection(supported) != {expected}:
                        return Reading(Scene(), {})
                    values[field] = expected
                    continue
                for value in readings:
                    if value is not None and expected in {None, value}:
                        key = "coins_abbreviated" if field == "coins" and isinstance(value, str) else field
                        values[key] = value
                        break
        if "multiplier" in spec.get("fields", {}) and values.get("multiplier") != scene.multiplier:
            return Reading(Scene(), {})
        missing_coins = not {"coins", "coins_quantized", "coins_abbreviated"} & values.keys()
        return Reading(replace(scene, **values), controls, name, balance_texts=balance_texts,
                       balance_crop=balance_crop.copy() if missing_coins and balance_crop is not None else None)

    def gray_edge_detector(self, name):
        if config := self.screens[name].get("gray_edge_kill"):
            return GrayEdgeKill(*(self.templates[config[key]] for key in ("avatar", "hit", "popup")), self.size)
        return None

    def targeted_sweep(self, image, targets):
        if not targets:
            return None
        width, height = self.size
        scale = self.aim_scale
        canvas = cv2.resize(image, None, fx=1/scale, fy=1/scale, interpolation=cv2.INTER_AREA)
        found = []
        for name in targets:
            for template in self.aim_templates[name]:
                if point := template.match(canvas):
                    x, y = (coordinate * scale for coordinate in point)
                    # Face templates stay compact. Sweep the body below the face.
                    y += template.pixels.shape[0] * scale // 2
                    # The side launchers share the playfield's middle band.
                    inset = .14 if .43*height <= y <= .56*height else .07
                    left, right = round(inset*width), round((1-inset)*width)
                    own_launcher = y > .64*height and .31*width <= x <= .69*width
                    if left <= x <= right and .30*height <= y <= .675*height and not own_launcher:
                        radius = template.pixels.shape[1] * scale // 2
                        path = ((max(left, x-radius), y), (min(right, x+radius), y))
                        found.append((y, -abs(x-width//2), path))
        if not found:
            return None
        return max(found)[2]
