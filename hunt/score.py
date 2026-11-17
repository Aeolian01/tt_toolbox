# SPDX-License-Identifier: GPL-3.0-only
"""Read the player's score from the arena banner, separate from floating scores."""
from decimal import Decimal
import re
import unicodedata

import cv2
import numpy as np


def score_edges(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_32F, ksize=3)


class ScoreBadge:
    """Confirm the entire +300000, including the leading digit and its color."""
    def __init__(self, template, frame_width, *, other, glyphs=7):
        self.region = template.region
        self.frame_width = frame_width
        scale = 432 / frame_width
        self.other = other
        self.glyphs = glyphs
        self.variants = []
        scales = (.68, .78, .85, .9, .94, .97, 1., 1.03, 1.07, 1.13, 1.2, 1.29)
        for factor in scales:
            pixels = cv2.resize(template.pixels, None, fx=scale*factor, fy=scale*factor,
                                interpolation=cv2.INTER_AREA)
            mask = self.color_mask(pixels)
            if mask.any():
                self.variants.append((score_edges(pixels), mask))

    def color_mask(self, pixels):
        blue, _, red = np.moveaxis(pixels.astype(np.int16), 2, 0)
        if self.other:
            return (blue >= 145) & (blue >= red - 15)
        return (red >= 180) & (red - blue >= 60)

    def visible(self, image):
        return self.position(image) is not None

    def position(self, image):
        x, y, w, h = self.region
        current = image.shape[1] / self.frame_width
        cropped = image[round(y*current):round((y+h)*current), round(x*current):round((x+w)*current)]
        scale = 432 / self.frame_width
        crop = cv2.resize(cropped, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
        edges = score_edges(crop)
        for expected, mask in self.variants:
            height, width = expected.shape
            if height > crop.shape[0] or width > crop.shape[1]:
                continue
            scores = cv2.matchTemplate(edges, expected, cv2.TM_CCOEFF_NORMED)
            _, score, _, (left, top) = cv2.minMaxLoc(scores)
            if score < .52:
                continue
            full_width = width * 7 / self.glyphs
            if self.glyphs < 7 and round(x*scale) + left + full_width <= 432:
                continue
            actual = edges[top:top+height, left:left+width]
            if self.digits_match(actual, expected, self.glyphs):
                color = self.color_mask(crop[top:top+height, left:left+width])
                if np.mean(color[mask]) >= .72:
                    return round(x*scale + left + full_width/2), round(y*scale + top + height/2)
        return None

    @staticmethod
    def digits_match(actual, expected, glyphs=7):
        width = expected.shape[1]
        # Check the plus and each digit so a wrong first digit or missing zero cannot pass.
        for index in range(glyphs):
            left = round(width * ((index + .08) / glyphs))
            right = round(width * ((index + .92) / glyphs))
            if right <= left:
                return False
            scores = cv2.matchTemplate(actual[:, left:right], expected[:, left:right], cv2.TM_CCOEFF_NORMED)
            if scores[0, 0] < (.60 if index == 1 else .50):
                return False
        return True


def read_player_score(image, region, ocr):
    x, y, w, h = region
    scale = 432 / image.shape[1]
    frame = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    crop = frame[round(y * scale):round((y+h) * scale), round(x * scale):round((x+w) * scale)]
    bright = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 2], 175, 255)
    bright = cv2.copyMakeBorder(255 - bright, 4, 4, 5, 5, cv2.BORDER_CONSTANT, value=255)
    chinese, english, enhanced = ocr.read([("zh-Hans-CN", crop), ("en-US", crop), ("zh-Hans-CN", bright)])
    return parse_player_score(chinese, english, enhanced)


def parse_player_score(chinese, english, enhanced):
    def clean(text):
        return "".join(unicodedata.normalize("NFKC", text).split()).replace("·", ".")

    number = r"[0-9]{1,7}(?:\.[0-9]{1,2})?"
    first = re.search(rf"({number})(万?)分$", clean(chinese))
    second = re.match(number, clean(english))
    if not first or not second or first[1].replace(".", "") != second[0].replace(".", ""):
        return None
    value, compact = second[0], first[2] == "万"
    if not compact:
        return int(value) if "." not in value else None
    if "." not in value:
        third = re.search(rf"({number})万分$", clean(enhanced))
        if third and "." in third[1] and third[1].replace(".", "") == value:
            value = third[1]
        elif len(value) >= 4:
            return None
    if "." in first[1] and first[1] != value:
        return None
    return int(Decimal(value) * 10000)
