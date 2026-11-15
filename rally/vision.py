# SPDX-License-Identifier: GPL-3.0-only
"""Recognize the conquest map, faction chat and a rally's application controls."""
from dataclasses import dataclass
from hashlib import blake2s
from pathlib import Path
import re
import unicodedata

import cv2
import numpy as np


SCREEN_SIZE = (432, 960)
CHAT_LIST_TOP = 222
ASSETS = Path(__file__).resolve().parents[1] / "assets" / "rally"
DETAILS = frozenset(("detail", "eligible", "applied"))
APPLIED_LABELS = frozenset(("申请中", "已申请", "已加入", "已参加", "已参与", "已确认"))
LIST_APPLY_LABELS = frozenset(("参与", "申请", "申请参与"))
LIST_LABELS = LIST_APPLY_LABELS | {"查看", "查看详情", "详情"}
LIST_ANCHORS = {"list-title": (52, 185, 161, 375), "list-close": (172, 886, 260, 960)}
ANCHORS = {
    "home-gold": (180, 905, 253, 960),
    "home-play": (96, 906, 167, 960),
    "map-battle": (91, 833, 157, 895),
    "map-chat": (379, 773, 425, 808),
    "faction-notice": (81, 184, 185, 219),
    "chat-emoji": (289, 743, 333, 789),
    "detail-roster": (4, 579, 151, 617),
    "detail-back": (8, 888, 59, 943),
    "detail-applied": (200, 893, 296, 936),
    "detail-participate": (185, 889, 319, 938),
}


@dataclass(frozen=True)
class Invite:
    key: str
    point: tuple[int, int]
    can_submit: bool = False


@dataclass(frozen=True)
class Scene:
    kind: str
    invites: tuple[Invite, ...] = ()
    applied: frozenset[str] = frozenset()
    close: tuple[int, int] | None = None
    viewport: tuple[tuple[str, int], ...] = ()


def crop(frame, box):
    x1, y1, x2, y2 = box
    return frame[y1:y2, x1:x2]


def green_mask(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (32, 85, 125), (91, 255, 255))


def green_button(image):
    mask = green_mask(image)
    return cv2.countNonZero(mask) >= .48 * mask.size


def button_labels(readings):
    return [re.sub(r"\s+", "", unicodedata.normalize("NFKC", value)).strip("。.!！|丨")
            for value in readings]


def button_status(readings, template_match, eligible_labels=("参与",)):
    texts = button_labels(readings)
    if any(re.search(r"\d|饮料|消耗|付费|购买", value) for value in texts):
        return "detail"
    if any(value in APPLIED_LABELS for value in texts):
        return "applied"
    count = sum(value in eligible_labels for value in texts)
    if count and (template_match or count == len(texts)):
        return "eligible"
    return "detail"


def button_ocr_crops(button):
    hsv = cv2.cvtColor(button, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 165), (179, 105, 255))
    mask = cv2.copyMakeBorder(255 - white, 5, 5, 6, 6, cv2.BORDER_CONSTANT, value=255)
    return [("zh-Hans-CN", button), ("zh-Hans-CN", mask)]


class Detector:
    def __init__(self, ocr):
        self.ocr = ocr
        names = (*ANCHORS, *LIST_ANCHORS, "chat-rally")
        self.templates = {
            name: cv2.imdecode(np.frombuffer((ASSETS / f"{name}.png").read_bytes(), np.uint8),
                               cv2.IMREAD_GRAYSCALE)
            for name in names
        }
        if any(template is None for template in self.templates.values()):
            raise ValueError("总攻识别模板无法读取。")
        self.list_templates = {
            name: [cv2.resize(self.templates[name], None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_LINEAR) for scale in (.9, 1, 1.1)]
            for name in LIST_ANCHORS
        }

    def score(self, gray, name):
        search = crop(gray, ANCHORS[name])
        return float(cv2.matchTemplate(search, self.templates[name], cv2.TM_CCOEFF_NORMED).max())

    def read(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        close = self.list_anchor(gray, "list-close")
        if close and (title := self.list_anchor(gray, "list-title")):
            return self.rally_list(frame, gray, title[1] + 16, close)
        if self.score(gray, "detail-roster") >= .86 and self.score(gray, "detail-back") >= .86:
            return self.detail(frame, gray)
        if self.score(gray, "faction-notice") >= .86 and self.score(gray, "chat-emoji") >= .86:
            return Scene("chat", self.invites(frame, gray))
        if self.score(gray, "map-battle") >= .83 and self.score(gray, "map-chat") >= .83:
            return Scene("map")
        if self.score(gray, "home-gold") >= .86 and self.score(gray, "home-play") >= .86:
            return Scene("home")
        return Scene("unknown")

    def list_anchor(self, gray, name):
        left, top, right, bottom = LIST_ANCHORS[name]
        search = gray[top:bottom, left:right]
        best_score, point = .82, None
        for template in self.list_templates[name]:
            _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED))
            if score >= best_score:
                best_score = score
                height, width = template.shape
                point = (left + x + width // 2, top + y + height // 2)
        return point

    def rally_list(self, frame, gray, top, close):
        # The pale strip down the left edge of each card follows the list as it scrolls.
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        end = close[1] - 22
        pale = cv2.inRange(crop(hsv, (29, top, 43, end)), (0, 0, 185), (179, 70, 255))
        solid = (np.count_nonzero(pale, axis=1) >= 9).astype(np.int8)
        bands = np.flatnonzero(np.diff(solid, prepend=0, append=0)).reshape(-1, 2) + top
        viewport, buttons, candidates = [], [], []
        for start, bottom in bands:
            if not 104 <= bottom - start <= 155:
                continue
            name = cv2.inRange(crop(hsv, (130, start + 9, 345, start + 35)),
                               (0, 0, 242), (179, 50, 255))
            tile = crop(gray, (30, bottom - 58, 109, bottom - 20))
            key = blake2s(name.tobytes() + (tile < 105).tobytes(), digest_size=8).hexdigest()
            key = f"list:{key}"
            viewport.append((key, int(bottom)))
            box = (283, bottom - 52, 389, bottom - 18)
            button = crop(frame, box)
            green = green_button(button)
            neutral = cv2.inRange(crop(hsv, box), (0, 0, 90), (179, 35, 205))
            if green or cv2.countNonZero(neutral) > .48 * neutral.size:
                candidates.append((key, (336, int(bottom) - 35), green))
                buttons.extend(button_ocr_crops(button))

        invites, applied = [], set()
        texts = self.ocr.read(buttons) if buttons else []
        for index, (key, point, green) in enumerate(candidates):
            readings = texts[2 * index:2 * index + 2]
            status = button_status(readings, False, LIST_LABELS)
            if status == "eligible" and green:
                invites.append(Invite(key, point, set(button_labels(readings)) <= LIST_APPLY_LABELS))
            elif status == "applied" and not green:
                applied.add(key)
        return Scene("list", tuple(invites), frozenset(applied), close, tuple(viewport))

    def detail(self, frame, gray):
        button = crop(frame, (84, 894, 410, 933))
        if not green_button(button) and self.score(gray, "detail-applied") >= .85:
            return Scene("applied")
        texts = self.ocr.read(button_ocr_crops(button))
        status = button_status(texts, self.score(gray, "detail-participate") >= .67)
        return Scene(status if status != "eligible" or green_button(button) else "detail")

    def invites(self, frame, gray):
        search = crop(gray, (220, 225, 356, 639))
        template = self.templates["chat-rally"]
        scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
        rows = []
        while True:
            _, score, _, (_, top) = cv2.minMaxLoc(scores)
            if score < .78:
                break
            scores[max(0, top - 25):top + 26, :] = -1
            y = top + 225
            if y + 105 > 724 or not green_button(crop(frame, (165, y + 82, 357, y + 101))):
                continue
            rows.append(y)

        # Some rally tiers use different titles with the same chat-card layout.
        green = green_mask(crop(frame, (165, 303, 357, 724)))
        solid = (np.count_nonzero(green, axis=1) > .72 * green.shape[1]).astype(np.int8)
        bands = np.flatnonzero(np.diff(solid, prepend=0, append=0)).reshape(-1, 2)
        other_rows = [int(top + 303 - 77) for top, bottom in bands if 15 <= bottom - top <= 38]
        other_rows = [y for y in other_rows if 229 <= y <= 619 and all(abs(y - known) > 14 for known in rows)]
        if other_rows:
            titles = self.ocr.read([("zh-Hans-CN", crop(frame, (220, y - 6, 354, y + 23))) for y in other_rows])
            rows.extend(y for y, title in zip(other_rows, titles, strict=True)
                        if re.search(r"发起.{0,5}(?:总攻|特攻团)", re.sub(r"\s+", "", title)))

        invites = []
        for y in rows:
            key = blake2s(digest_size=8)
            # The card background animates. Hash the static chat labels above it.
            labels = (
                ((144, y - 34, 333, y - 12), 145),  # Sender
                ((221, y - 58, 282, y - 40), 211),  # Time, printed in light gray
            )
            has_label = False
            for box, threshold in labels:
                if box[1] >= CHAT_LIST_TOP:
                    shape = cv2.threshold(crop(gray, box), threshold, 255, cv2.THRESH_BINARY)[1]
                    if 0 < cv2.countNonZero(shape) < shape.size:
                        key.update(shape.tobytes())
                        has_label = True
            if not has_label:
                tile = crop(gray, (225, y + 22, 348, y + 42))
                key.update(cv2.threshold(tile, 145, 255, cv2.THRESH_BINARY)[1].tobytes())
            invites.append(Invite(key.hexdigest(), (274, y + 32)))
        return tuple(sorted(invites, key=lambda invite: invite.point[1], reverse=True))
