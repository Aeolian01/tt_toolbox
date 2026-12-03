# SPDX-License-Identifier: GPL-3.0-only
"""Find a standalone × in the usual game dialog close-button positions."""
import cv2
import numpy as np


def _cross(thickness):
    mask = np.zeros((31, 31), np.uint8)
    inset = thickness // 2
    end = 30 - inset
    cv2.line(mask, (inset, inset), (end, end), 1, thickness)
    cv2.line(mask, (inset, end), (end, inset), 1, thickness)
    return mask.astype(bool)


_CROSSES = tuple(_cross(width) for width in (3, 5, 7, 9, 11))


def find_close_mark(image, size):
    """Return the unique close mark in device pixels, or None when uncertain."""
    if image is None:
        return None
    height, width = image.shape[:2]
    canvas_height = round(432 * height / width)
    if not 720 <= canvas_height <= 1080:
        return None
    canvas = cv2.resize(image, (432, canvas_height), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    points = []
    for light in (True, False):
        ink = (cv2.inRange(canvas, (185, 185, 185), (255, 255, 255)) if light
               else cv2.inRange(canvas, (0, 0, 0), (65, 65, 65)))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
        for label, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
            if not (12 <= w <= 40 and 12 <= h <= 40 and .84 <= w / h <= 1.19):
                continue
            cx, cy = x + w // 2, y + h // 2
            if not (cx >= 265 and cy < canvas_height * .72
                    or abs(cx - 216) <= 65 and cy > canvas_height * .48):
                continue
            if not .16 <= area / (w * h) <= .76:
                continue
            # The ruins exit sits on a full-width dark footer, even with the bag open.
            if cy >= canvas_height * .94:
                row = gray[cy, ::8]
                background = np.median(row)
                if background < 75 and np.mean(abs(row - background) < 12) > .82:
                    continue
            component = labels[y:y+h, x:x+w] == label
            glyph = cv2.resize(component.astype(np.float32), (31, 31), interpolation=cv2.INTER_LINEAR) > .5
            if not any(np.count_nonzero(glyph & cross) >= .78 * np.count_nonzero(glyph | cross)
                       for cross in _CROSSES):
                continue
            # A dark × must stand out on a lit surface, not join the dimmed background.
            if not light and np.median(gray[y:y+h, x:x+w][~component]) < 135:
                continue
            # Counts such as ×10 have a neighboring glyph on the same text line.
            left, top, widths, heights, _ = stats[1:].T
            adjacent = ((abs(left - (x+w)) <= w*.6) | (abs(left+widths - x) <= w*.6))
            if np.any(adjacent & (abs(top + heights/2 - cy) < h*.35)
                      & (heights >= h*.55) & (heights <= h*1.6)):
                continue
            points.append((round(cx * size[0] / 432), round(cy * size[1] / canvas_height)))
    return points[0] if len(points) == 1 else None
