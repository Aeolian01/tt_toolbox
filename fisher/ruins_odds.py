# SPDX-License-Identifier: GPL-3.0-only
"""Independently read the colored percentage glyphs on the combat card."""
import cv2
import numpy as np


SYMBOLS = "0123456789+%"
GLYPH_HEIGHT = 32
GLYPH_WIDTH = 48
GLYPH_ASSET = "odds-glyphs.png"


def color_ink(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (0, 65, 145), (179, 255, 255))


def green_ink(image):
    if image.shape[0] < GLYPH_HEIGHT:
        image = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (25, 38, 120), (90, 255, 255))


def glyph_columns(mask):
    """Split the foreground at empty columns and trim each glyph's vertical bounds."""
    ink_columns = np.any(mask, axis=0).astype(np.int8)
    edges = np.flatnonzero(np.diff(ink_columns, prepend=0, append=0))
    for left, right in edges.reshape(-1, 2):
        band = mask[:, left:right]
        _, top, width, height = cv2.boundingRect(band)
        if min(height, width) >= .10 * mask.shape[0]:
            yield band[top:top + height]


def glyph_shape(ink):
    height, width = ink.shape
    width = min(GLYPH_WIDTH, max(1, round(width * GLYPH_HEIGHT / height)))
    glyph = cv2.resize(ink, (width, GLYPH_HEIGHT), interpolation=cv2.INTER_AREA) >= 128
    centered = np.zeros((GLYPH_HEIGHT, GLYPH_WIDTH), dtype=bool)
    offset = (GLYPH_WIDTH - width) // 2
    centered[:, offset:offset + width] = glyph
    return centered


class OddsGlyphs:
    def __init__(self, path):
        atlas = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if atlas is None or atlas.shape[1] != GLYPH_WIDTH * len(SYMBOLS) or atlas.shape[0] % GLYPH_HEIGHT:
            raise ValueError("遗迹胜率数字模板无法读取。")
        variants = np.vsplit(atlas, atlas.shape[0] // GLYPH_HEIGHT)
        self.glyphs = np.asarray([np.hsplit(row, len(SYMBOLS)) for row in variants]) != 0
        if not self.glyphs.any(axis=(0, 2, 3)).all():
            raise ValueError("遗迹胜率数字模板不完整。")

    def match(self, ink, *, digits_only=False, min_score=.78):
        glyph = glyph_shape(ink)
        symbols = SYMBOLS[:10] if digits_only else SYMBOLS
        samples = self.glyphs[:, :len(symbols)]
        overlap = np.count_nonzero(samples & glyph, axis=(2, 3))
        union = np.count_nonzero(samples | glyph, axis=(2, 3))
        scores = (overlap / union).max(axis=0)
        second, best = np.argsort(scores)[-2:]
        if scores[best] >= min_score and scores[best] - scores[second] >= .075:
            return symbols[best]
        return None

    def read(self, mask):
        glyphs = list(glyph_columns(mask))
        if not glyphs or self.match(glyphs[-1]) != "%":
            return None
        percent_height = glyphs[-1].shape[0]
        symbols = ["%"]
        for glyph in reversed(glyphs[:-1]):
            height = glyph.shape[0] / percent_height
            if .58 <= height < .86 and glyph.shape[1] >= .65 * percent_height:
                # The game's Chinese label is smaller and wider than the digit strokes.
                break
            symbol = self.match(glyph)
            if .27 <= height <= .57 and symbol == "+":
                symbols.append(symbol)
            elif .86 <= height <= 1.18 and symbol is not None and symbol != "+":
                symbols.append(symbol)
            else:
                return None
        return "".join(reversed(symbols)) if len(symbols) >= 2 else None

    def read_color(self, image):
        return self.read(color_ink(image)) or self.read(green_ink(image))
