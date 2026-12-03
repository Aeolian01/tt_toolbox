# SPDX-License-Identifier: GPL-3.0-only
"""Read the grade on each item in the expedition backpack popover."""
import cv2
import numpy as np


GRADE_HUES = {"S": (158, 177), "A": (12, 38), "B": (134, 157), "C": (86, 122), "D": (39, 80)}


def bag_grade(frame, x, y):
    # Every tile prints its grade at the same offset on a dark outline.
    patch = cv2.cvtColor(frame[y+5:y+17, x+6:x+18], cv2.COLOR_BGR2HSV)
    if np.count_nonzero(patch[:, :, 2] < 75) < 8:
        return None
    scores = sorted((cv2.countNonZero(cv2.inRange(patch, (lo, 92, 135), (hi, 255, 255))), grade)
                    for grade, (lo, hi) in GRADE_HUES.items())
    pixels, grade = scores[-1]
    return grade if pixels >= 46 and pixels-scores[-2][0] >= 22 else None


def backpack_panel(edges, button):
    # The pointer anchors the bottom edge. Check each straight side separately because
    # the translucent outline can blend into scenery behind the panel.
    bx, by = button
    left, bottom = bx - 33, by - 59
    if left < 2 or bottom < 75:
        return None

    def stroke(strip, axis):
        return strip.mean(axis=axis).max()

    panels = []
    for rows, top in enumerate(range(by - 133, 1, -64), 1):
        if stroke(edges[top-3:top+6, left+10:left+37], 1) < .65:
            continue
        if stroke(edges[top+10:bottom-9, left-2:left+6], 0) < .60:
            continue
        for columns, right in enumerate(range(left+77, edges.shape[1]-5, 63), 1):
            if stroke(edges[top+10:bottom-9, right-6:right+4], 0) < .40:
                continue
            if stroke(edges[top-3:top+6, left+10:right-8], 1) < .55:
                continue
            bottom_edge = np.concatenate((edges[bottom-5:bottom+3, left+8:bx-13],
                                          edges[bottom-5:bottom+3, bx+14:right-8]), axis=1)
            if stroke(bottom_edge, 1) < .59:
                continue
            # A tile divider inside the popover cannot mark its right edge.
            if right + 20 < edges.shape[1]:
                extended_top = stroke(edges[top-3:top+6, right+7:right+21], 1)
                extended_bottom = stroke(edges[bottom-5:bottom+3, right+7:right+21], 1)
                if min(extended_top, extended_bottom) > .75:
                    continue
            panels.append((rows, columns))
    return max(panels, key=lambda shape: shape[0]*shape[1], default=None)


def tile_reading(frame, ink, x, y):
    # Locate the straight sections of the four rounded tile edges independently.
    horizontal = ink[:, x+11:x+46]
    vertical = ink[y+12:y+46]
    top = horizontal[y-2:y+4].mean(axis=1)
    left = vertical[:, x-2:x+4].mean(axis=0)
    bottom = horizontal[y+54:y+61].mean(axis=1)
    right = vertical[:, x+54:x+61].mean(axis=0)
    sides = [side.max() for side in (top, left, bottom, right)]
    if min(sides) >= .83:
        return bag_grade(frame, x-2+int(left.argmax()), y-2+int(top.argmax()))
    return "empty" if sum(side > .68 for side in sides) < 2 else None


def read_backpack(frame, button):
    bx, by = button
    gray = cv2.cvtColor(frame[:by], cv2.COLOR_BGR2GRAY)
    shape = backpack_panel(cv2.Canny(gray, 40, 110) > 0, button)
    if shape is None:
        return None
    rows, columns = shape
    ink = cv2.inRange(frame[:by], (0, 0, 0), (50, 50, 50)) > 0
    complete = True
    for row in range(rows):
        y = by - 124 - 64*(rows-1-row)
        empty = False
        for col in range(columns):
            x = bx - 24 + round(63.5*col)
            grade = tile_reading(frame, ink, x, y)
            if grade == "S":
                return True
            if grade == "empty":
                if row < rows-1 or col == 0 or rows == 1:
                    complete = False
                empty = True
            else:
                if grade is None or empty:
                    complete = False
    # Reject an apparent panel edge that would exclude a visible item on the same grid.
    x, top = bx - 24, by - 124 - 64*(rows-1)
    next_x = x + round(63.5*columns)
    if top >= 66 and tile_reading(frame, ink, x, top-64) in GRADE_HUES:
        return None
    if next_x+61 <= ink.shape[1] and tile_reading(frame, ink, next_x, top) in GRADE_HUES:
        return None
    return False if complete else None
