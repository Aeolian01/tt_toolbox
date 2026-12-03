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


def tile_reading(frame, ink, x, y):
    # Find the four straight sections of a rounded item border near its expected position.
    horizontal = ink[:, x+11:x+46]
    vertical = ink[y+12:y+46]
    top = horizontal[y-2:y+4].mean(axis=1)
    left = vertical[:, x-2:x+4].mean(axis=0)
    bottom = horizontal[y+54:y+61].mean(axis=1)
    right = vertical[:, x+54:x+61].mean(axis=0)
    longest, second, third, shortest = sorted((top.max(), left.max(), bottom.max(), right.max()), reverse=True)
    if longest < .83 or (second < .83 and third < .45):
        return "empty"
    grade = bag_grade(frame, x-2+int(left.argmax()), y-2+int(top.argmax()))
    # An item has artwork inside the dark border. Blank dark scenery can otherwise
    # supply four long edges in an empty slot.
    has_art = ink[y+9:y+42, x+6:x+52].mean() < .8
    if shortest >= .83 and has_art:
        return grade
    # A clipped tile can retain its grade or its white value on a dark strip.
    # Keep it unresolved so that a damaged last item cannot shorten the row.
    value = frame[y+43:y+55, x+24:x+51]
    digits = cv2.countNonZero(cv2.inRange(value, (165, 165, 165), (255, 255, 255)))
    # Item values use a navy strip. White highlights on a monster's dark outline
    # can otherwise look like digits in a clipped slot above the backpack.
    navy = cv2.inRange(cv2.cvtColor(value, cv2.COLOR_BGR2HSV), (111, 80, 43), (134, 230, 108))
    has_value = digits >= 14 and cv2.countNonZero(navy) >= 18 and ink[y+43:y+55, x+24:x+51].mean() > .10
    has_label = min(top.max(), left.max()) >= .83 and has_art and grade is not None
    return None if has_label or has_value else "empty"


def read_backpack(frame, button):
    # The button anchors the bottom-left item even when the popover outline blends into scenery.
    left, bottom = button[0]-24, button[1]-124
    if left < 2 or bottom < 2:
        return None
    ink = cv2.inRange(frame[:button[1]], (0, 0, 0), (50, 50, 50)) > 0
    widths = []
    complete = True
    for row, y in enumerate(range(bottom, 1, -64)):
        count = 0
        for col in range(int((frame.shape[1]-left-61) // 63.5)+1):
            x = left + round(63.5*col)
            grade = tile_reading(frame, ink, x, y)
            if grade == "S":
                return True
            if grade == "empty":
                continue
            if grade is None or col != count:
                complete = False
            count += 1
        if count:
            if row != len(widths):
                complete = False
            widths.append(count)
    # Items fill rows from the top left. Only the bottom row may be short.
    if complete and widths and widths[0] <= widths[-1] and all(w == widths[-1] for w in widths[1:]):
        return False
    return None
