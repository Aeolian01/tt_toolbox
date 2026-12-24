# SPDX-License-Identifier: GPL-3.0-only
"""Read integer and two-decimal 万 balances for the selected hunt room."""
from functools import cache
from pathlib import Path
import re
import unicodedata

import cv2

from fisher.ruins_odds import GLYPH_ASSET, OddsGlyphs
from toolbox.ocr import crop_consensus, text_options


BALANCE_STEP = 100


def balance_crops(image, frame_width):
    scale = 432 / frame_width
    crop = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    crops = [("zh-Hans-CN", crop)]
    for cut in (159, 184):
        mask = 255 - cv2.inRange(gray, cut, 255)
        mask = cv2.copyMakeBorder(mask, 4, 4, 5, 5, cv2.BORDER_CONSTANT, value=255)
        crops.append(("zh-Hans-CN", mask))
    return crops


def enlarged_balance_crops(image, frame_width):
    scale = 432 / frame_width
    crops = []
    for enlargement, threshold in ((1.25, None), (1.25, 188), (1.5, 202), (2, None),
                                   (1.15, 202), (1.5, None)):
        crop = cv2.resize(image, None, fx=scale * enlargement, fy=scale * enlargement,
                          interpolation=cv2.INTER_AREA)
        if threshold is not None:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            crop = 255 - cv2.inRange(gray, threshold, 255)
            crop = cv2.copyMakeBorder(crop, 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=255)
        crops.append(("zh-Hans-CN", crop))
    return crops


def coin_label_gray(crop):
    """Keep the white balance text, even when the gold icon enters the label region."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    return cv2.bitwise_and(hsv[:, :, 2], cv2.inRange(hsv, (0, 0, 0), (179, 70, 255)))


def integer_digit_count(gray):
    """Count complete white digits on the coin label, independent of the OCR text."""
    height, width = gray.shape
    mask = cv2.inRange(gray, 180, 255)
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    glyphs = sorted((x, y, w, h) for x, y, w, h, _ in stats.tolist() if h >= max(5, height * .28))
    if not glyphs or len(glyphs) > 4:
        return 0
    first_x, top, _, size = glyphs[0]
    if first_x > height * .65:
        return 0
    right = first_x
    for x, y, w, h in glyphs:
        # A clipped stroke, a wide 万 suffix, or a mark from another row
        # cannot establish the length of an integer.
        if (x <= 0 or x + w >= width or y <= 0 or y + h >= height or not .18 * h <= w <= .92 * h
                or abs(y - top) > size * .23 or abs(y + h - top - size) > size * .23 or x - right > size * .5):
            return 0
        right = x + w
    if any(first_x < x < right and .12 * size <= h <= .40 * size
           and abs(y + h - top - size) <= .16 * size for x, y, _, h, _ in stats.tolist()):
        return 0
    return len(glyphs)


def _decimal_layout(ink, *, allow_whole=False):
    """Locate the digits around the dot in a 万 label."""
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    parts = sorted(stats[1:, :4].tolist())
    height = max((h for _, _, _, h in parts), default=0)
    if height < 8:
        return None
    glyphs = [part for part in parts if part[3] >= height * .58]
    if not 2 <= len(glyphs) <= 6:
        return None
    if allow_whole and len(parts) == len(glyphs) <= 4:
        *digits, (x, _, w, h) = glyphs
        if (0 < digits[0][0] <= ink.shape[0] * .65 and x+w < ink.shape[1]
                and all(0 < top < top+height < ink.shape[0] for _, top, _, height in glyphs)
                and w >= 1.13 * max(g[2] for g in digits)
                and h >= .92 * max(g[3] for g in digits)):
            return (len(digits), 0), glyphs
    # The last tall glyph is the 万 suffix. The dot sits on the digit baseline.
    baseline = max(y + h for _, y, _, h in glyphs[:-1])
    shapes = set()
    for x, y, w, h in parts:
        if not height * .12 <= min(w, h) <= max(w, h) <= height * .40:
            continue
        if abs(y + h - baseline) > height * .16:
            continue
        left = sum(col + width <= x for col, _, width, _ in glyphs)
        right = sum(col >= x + w for col, _, _, _ in glyphs) - 1
        if 1 <= left <= 3 and 1 <= right <= 2 and left + right + 1 == len(glyphs):
            shapes.add((left, right))
    if len(shapes) == 1:
        return shapes.pop(), glyphs
    return None


def wan_shape(gray):
    whole = None
    for threshold in (170, 145):
        layout = _decimal_layout(cv2.inRange(gray, threshold, 255), allow_whole=True)
        if layout is not None:
            if layout[0][1]:
                return layout[0]
            whole = layout[0]
    return whole


@cache
def _digit_templates():
    assets = Path(__file__).resolve().parents[1] / "assets"
    return OddsGlyphs(assets / "ruins" / GLYPH_ASSET)


def read_wan_digits(gray):
    """Read the first mask with a complete number, decimal point and suffix."""
    for threshold in (139, 145, 155, 170):
        mask = cv2.inRange(gray, threshold, 255)
        layout = _decimal_layout(mask)
        if layout is None:
            continue
        (whole, _), glyphs = layout
        *digits, (x, _, suffix_width, suffix_height) = glyphs
        if (not 0 < digits[0][0] <= gray.shape[0] * .65
                or any(top <= 0 or top + h >= gray.shape[0] for _, top, _, h in glyphs)
                or x + suffix_width >= gray.shape[1]
                or suffix_width < 1.13 * max(w for _, _, w, _ in digits)
                or suffix_height < .92 * max(h for _, _, _, h in digits)):
            continue
        matcher = _digit_templates()
        numbers = [matcher.match(mask[y:y+h, x:x+w], digits_only=True, min_score=.74)
                   for x, y, w, h in digits]
        if all(number is not None for number in numbers):
            text = "".join(numbers)
            amount = int(text[:whole]) * 10000 + int(text[whole:].ljust(2, "0")) * BALANCE_STEP
            return amount, BALANCE_STEP
    return None


def calibrated_balance(groups, digits, shape):
    """Require agreement across the readable crops of the same anchored label."""
    def parse(text):
        if digits or shape:
            # The white rim of the coin can produce a vertical stroke before the digits.
            text = text.lstrip().removeprefix("|").lstrip()
        return read_balance((text,), decimal_shape=shape, integer_digits=digits, verify_whole_wan=True)

    return crop_consensus(map(parse, group) for group in groups)


def read_lobby_balance(image, region, groups, ocr):
    """Reframe the coin label if the first OCR crops cannot confirm all digits."""
    x, y, w, h = region
    pad = max(1, round(h * .22))
    top = max(0, y - max(1, round(h * .13)))
    expanded = image[top:y+h, max(0, x-pad):x+w+pad]
    gray = coin_label_gray(expanded)
    shape = wan_shape(gray)
    digits = 0 if shape else integer_digit_count(gray)
    groups = [(group,) if isinstance(group, str) else group for group in groups]
    balance = calibrated_balance(groups, digits, shape)
    if balance is not None:
        return balance

    scale = 1080 / image.shape[1]
    small = cv2.resize(expanded, None, fx=.25 * scale, fy=.25 * scale, interpolation=cv2.INTER_AREA)
    crops = [("zh-Hans-CN", small)]
    for threshold in (145, 183):
        mask = cv2.inRange(gray, threshold, 255)
        left, top, width, height = cv2.boundingRect(mask)
        if min(width, height) < 4:
            continue
        tight = mask[top:top+height, left:left+width]
        tight = cv2.resize(tight, None, fx=.68 * scale, fy=.57 * scale, interpolation=cv2.INTER_AREA)
        padded = cv2.copyMakeBorder(255 - tight, 6, 6, 7, 7, cv2.BORDER_CONSTANT, value=255)
        crops.append(("zh-Hans-CN", padded))
    groups.extend(text_options(ocr, crops))
    balance = calibrated_balance(groups, digits, shape)
    if balance is not None:
        return balance
    groups.extend(text_options(ocr, enlarged_balance_crops(expanded, image.shape[1])))
    balance = calibrated_balance(groups, digits, shape)
    return balance if balance is not None else read_wan_digits(gray)


def read_balance(texts, *, decimal_shape=None, integer_digits=None, verify_whole_wan=False):
    """Prefer a complete 万 label to digits that may have lost that suffix."""
    integers = []
    for text in texts:
        text = unicodedata.normalize("NFKC", text).strip()
        if integer_digits:
            # OCR sometimes splits a complete row of digits or includes the rim of the coin icon.
            text = re.sub(r"^[)」》《}]+", "", text)
            text = "".join(text.split())
        if re.fullmatch(r"[0-9]{1,4}", text):
            if decimal_shape is None and (integer_digits is None or len(text) == integer_digits):
                integers.append(text)
            continue
        if integer_digits:
            continue
        split = re.fullmatch(r"[)」》《]*(\d{1,3})\s+(\d{1,2})\s*万", text, re.ASCII)
        if split:
            value = int(split[1]) * 10000 + int(split[2].ljust(2, "0")) * BALANCE_STEP
            if decimal_shape == (len(split[1]), len(split[2])):
                return value, BALANCE_STEP
            continue
        text = "".join(text.split()).replace("·", ".")
        text = re.sub(r"(?<=[0-9])[,、。](?=[0-9])", ".", text)
        match = re.fullmatch(r"[)」》《]*(\d{1,3})(?:\.(\d{1,2}))?万", text, re.ASCII)
        if match and verify_whole_wan and match[2] is None and decimal_shape is None:
            continue
        if match and (decimal_shape is None or decimal_shape == (len(match[1]), len(match[2] or ""))):
            units = int(match[1]) * 10000
            fraction = int((match[2] or "").ljust(2, "0")) * BALANCE_STEP
            return units + fraction, BALANCE_STEP
    if integers and all(len(text) == len(integers[0]) for text in integers):
        return int(integers[0]), 1
    return None
