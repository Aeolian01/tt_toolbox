# SPDX-License-Identifier: GPL-3.0-only
"""Recognize controls on capsule rewards shared by ruins and rally results."""
from itertools import chain
import re
import unicodedata

import cv2
import numpy as np

from .ocr import line_options


REWARD_BUTTON_REGION = (12, 700, 420, 948)


def crop(frame, bounds):
    left, top, right, bottom = bounds
    return frame[top:bottom, left:right]


def normalized(text):
    return re.sub(r"[\s。，·]+", "", unicodedata.normalize("NFKC", text))


def reward_row(frame):
    row = crop(frame, REWARD_BUTTON_REGION)
    hsv = cv2.cvtColor(row, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (34, 100, 120), (86, 255, 255))
    return row, hsv, green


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


def reward_button_boxes(mask):
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(closed)
    return [(x, y, x+w, y+h) for x, y, w, h, area in stats[1:].tolist()
            if h >= 16 and w >= max(2*h, .18*mask.shape[1]) and area >= .55*w*h]


def reward_button_crops(row, hsv, box):
    ink = cv2.inRange(crop(hsv, box), (0, 0, 160), (179, 108, 255))
    contrast = cv2.copyMakeBorder(255 - ink, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=255)
    return [("zh-Hans-CN", crop(row, box)), ("zh-Hans-CN", contrast)]


def has_gacha_results(frame):
    # Revealed characters glow in several rows over the dimmed game screen.
    icons = cv2.cvtColor(crop(frame, (12, 100, 420, 700)), cv2.COLOR_BGR2GRAY)
    _, _, stats, _ = cv2.connectedComponentsWithStats(cv2.inRange(icons, 110, 255))
    rows = [y + h // 2 for _, y, w, h, area in stats[1:].tolist()
            if 55 <= w <= 145 and 55 <= h <= 145 and area >= .35 * w * h]
    return len(rows) >= 3 and max(rows) - min(rows) >= 100


def reward_label_point(color, contrast, label, mask, offset):
    for options, padding in ((color, 0), (contrast, 3)):
        for lines in options:
            adjusted = [(text, tuple(v - padding for v in box)) for text, box in lines]
            if point := reward_button_point(adjusted, label, mask, offset):
                return point
    return None


def grouped_reward_target(ocr, row, hsv, green, green_buttons):
    """Return whether a button pair is visible and its verified open-all target."""
    yellow = cv2.inRange(hsv, (12, 110, 135), (33, 255, 255))
    yellow_buttons = reward_button_boxes(yellow)
    pairs = [
        (a, b) for a in green_buttons for b in yellow_buttons
        if 0 < b[0] - a[2] <= (a[2] - a[0]) // 2
        and abs(a[1] - b[1]) <= 14 and abs(a[3] - b[3]) <= 14
    ]
    if not pairs:
        return False, None
    if len(pairs) != 1:
        return True, None

    group_box, all_box = pairs[0]
    crops = reward_button_crops(row, hsv, group_box) + reward_button_crops(row, hsv, all_box)
    group, group_contrast, all_groups, all_contrast = line_options(ocr, crops)
    for box, mask, expected, other, color, contrast in (
        (group_box, green, "再开一组", "开启全部", group, group_contrast),
        (all_box, yellow, "开启全部", "再开一组", all_groups, all_contrast),
    ):
        if any(normalized(text) == other for text, _ in chain.from_iterable((*color, *contrast))):
            return True, None
        if not reward_label_point(color, contrast, expected, crop(mask, box), (0, 0)):
            return True, None
    left, top, _, _ = REWARD_BUTTON_REGION
    x1, y1, x2, y2 = all_box
    return True, (left + (x1+x2)//2, top + (y1+y2)//2)
