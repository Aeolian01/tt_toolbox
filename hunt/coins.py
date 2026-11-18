# SPDX-License-Identifier: GPL-3.0-only
"""Read integer and two-decimal 万 balances used for 200-coin debits."""
from collections import Counter
import re
import unicodedata

import cv2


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


def read_balance(texts):
    """Return the agreed balance and its display step."""
    values = Counter()
    missing_decimals = Counter()
    for text in texts:
        text = unicodedata.normalize("NFKC", text).strip()
        if re.fullmatch(r"[0-9]{1,4}", text):
            values[int(text), 1] += 1
            continue
        split = re.fullmatch(r"[)」》《]*(\d{1,3})\s+(\d{1,2})\s*万", text, re.ASCII)
        if split:
            value = int(split[1]) * 10000 + int(split[2].ljust(2, "0")) * BALANCE_STEP
            missing_decimals[value, BALANCE_STEP] += 1
            continue
        text = "".join(text.split()).replace("·", ".")
        text = re.sub(r"(?<=[0-9])[,、。](?=[0-9])", ".", text)
        match = re.fullmatch(r"[)」》《]*(\d{1,3})(?:\.(\d{1,2}))?万", text, re.ASCII)
        if match:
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
