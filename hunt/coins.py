# SPDX-License-Identifier: GPL-3.0-only
"""Read integer and two-decimal 万 balances used for 200-coin debits."""
from collections import Counter
from functools import cache
from pathlib import Path
import re
import unicodedata

import cv2

from fisher.ruins_odds import GLYPH_ASSET, OddsGlyphs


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


def _decimal_layout(ink):
    """Locate the digits and decimal dot in the lobby's abbreviated label."""
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    parts = sorted(stats[1:, :4].tolist())
    height = max((h for _, _, _, h in parts), default=0)
    if height < 8:
        return None
    glyphs = [part for part in parts if part[3] >= height * .58]
    if not 3 <= len(glyphs) <= 6:
        return None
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


@cache
def _digit_templates():
    assets = Path(__file__).resolve().parents[1] / "assets"
    return OddsGlyphs(assets / "ruins" / GLYPH_ASSET)


def read_lobby_digits(gray):
    """Confirm the complete number with matching digit shapes in two masks."""
    amounts = []
    for threshold in (139, 145, 155, 170):
        mask = cv2.inRange(gray, threshold, 255)
        layout = _decimal_layout(mask)
        if layout is None:
            continue
        (whole, _), glyphs = layout
        *digits, (x, _, suffix_width, suffix_height) = glyphs
        if (x + suffix_width >= gray.shape[1]
                or suffix_width < 1.13 * max(w for _, _, w, _ in digits)
                or suffix_height < .92 * max(h for _, _, _, h in digits)):
            continue
        matcher = _digit_templates()
        numbers = [matcher.match(mask[y:y+h, x:x+w], digits_only=True, min_score=.74)
                   for x, y, w, h in digits]
        if all(number is not None for number in numbers):
            text = "".join(numbers)
            amounts.append(int(text[:whole]) * 10000 + int(text[whole:].ljust(2, "0")) * BALANCE_STEP)
    if len(amounts) >= 2 and len(set(amounts)) == 1:
        return amounts[0], BALANCE_STEP
    return None


def read_lobby_balance(image, region, texts, ocr):
    """Reframe the coin label if the first OCR crops cannot confirm all digits."""
    x, y, w, h = region
    pad = max(1, round(h * .22))
    top = max(0, y - max(1, round(h * .13)))
    expanded = image[top:y+h, max(0, x-pad):x+w+pad]
    gray = cv2.cvtColor(expanded, cv2.COLOR_BGR2GRAY)
    layout = _decimal_layout(cv2.inRange(gray, 170, 255))
    shape = layout[0] if layout is not None else None
    balance = read_balance(texts, decimal_shape=shape)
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
    reframed = [*texts, *ocr.read(crops)]
    balance = read_balance(reframed, decimal_shape=shape)
    if balance is not None:
        return balance
    balance = read_balance([*reframed, *ocr.read(enlarged_balance_crops(expanded, image.shape[1]))],
                           decimal_shape=shape)
    return balance if balance is not None else read_lobby_digits(gray)


def read_balance(texts, *, decimal_shape=None):
    """Return the agreed balance and its display step."""
    values = Counter()
    missing_decimals = Counter()
    for text in texts:
        text = unicodedata.normalize("NFKC", text).strip()
        if re.fullmatch(r"[0-9]{1,4}", text):
            if decimal_shape is None:
                values[int(text), 1] += 1
            continue
        split = re.fullmatch(r"[)」》《]*(\d{1,3})\s+(\d{1,2})\s*万", text, re.ASCII)
        if split:
            value = int(split[1]) * 10000 + int(split[2].ljust(2, "0")) * BALANCE_STEP
            if decimal_shape == (len(split[1]), len(split[2])):
                values[value, BALANCE_STEP] += 1
            elif decimal_shape is None:
                missing_decimals[value, BALANCE_STEP] += 1
            continue
        text = "".join(text.split()).replace("·", ".")
        text = re.sub(r"(?<=[0-9])[,、。](?=[0-9])", ".", text)
        match = re.fullmatch(r"[)」》《]*(\d{1,3})(?:\.(\d{1,2}))?万", text, re.ASCII)
        if match and (decimal_shape is None or decimal_shape == (len(match[1]), len(match[2] or ""))):
            units = int(match[1]) * 10000
            fraction = int((match[2] or "").ljust(2, "0")) * BALANCE_STEP
            values[units + fraction, BALANCE_STEP] += 1
    ranked = values.most_common(2)
    if ranked:
        value, count = ranked[0]
        runner_up = ranked[1][1] if len(ranked) == 2 else 0
        # Windows OCR sometimes drops the decimal point but keeps its gap.
        if count >= 2 and count > runner_up or not runner_up and missing_decimals[value] >= 2:
            return value
    return None
