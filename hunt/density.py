# SPDX-License-Identifier: GPL-3.0-only
"""Locate clusters in the calibrated 1x playfield."""
import cv2
import numpy as np


_OUTLINE_KERNEL = np.ones((3, 3), np.uint8)
_SCORE_KERNEL = np.ones((7, 7), np.uint8)


class SweepFloor:
    def __init__(self, reference):
        if reference is None or reference.ndim != 3 or reference.shape[2] != 4:
            raise ValueError("1 倍场地模板须包含可扫射区域的透明遮罩")
        self.image = reference[:, :, :3].copy()
        self.playfield = reference[:, :, 3] > 0
        if not self.playfield.any():
            raise ValueError("1 倍场地模板的可扫射区域为空")
        self.size = self.image.shape[1::-1]
        self.area = np.count_nonzero(self.playfield)

    def aim(self, image):
        board = cv2.resize(image, self.size, interpolation=cv2.INTER_AREA)
        delta = cv2.absdiff(board, self.image).max(axis=2)
        hue, saturation, value = cv2.split(cv2.cvtColor(board, cv2.COLOR_BGR2HSV))
        smoke = (hue >= 126) & (hue <= 164) & (saturation >= 70)
        score_fill = (hue >= 93) & (hue <= 116) & (saturation >= 18) & (value >= 150) & (delta >= 24)
        score_outline = cv2.dilate(score_fill.astype(np.uint8), _SCORE_KERNEL) != 0
        # Visible sprites have dark outlines. Bright effects and the marked-out
        # launchers do not contribute to the enemy density.
        dark = self.playfield & (delta >= 38) & (value <= 145) & ~smoke & ~score_outline
        if np.count_nonzero(dark) > .22 * self.area:
            return None
        shape = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_CLOSE, _OUTLINE_KERNEL)
        _, _, stats, centers = cv2.connectedComponentsWithStats(shape)
        targets = [(int(cx), int(cy), w) for (_, _, w, h, area), (cx, cy) in zip(stats[1:], centers[1:])
                   if 4 <= w <= 70 and 5 <= h <= 65 and area >= 13
                   and self.playfield[int(cy), int(cx)]]
        if not targets:
            return None
        density = cv2.boxFilter(dark.astype(np.float32), -1, (55, 39), normalize=False)
        x, y, width = max(targets, key=lambda target: density[target[1], target[0]])
        row = self.playfield[y]
        nearby = [cx for cx, cy, _ in targets if abs(cx - x) <= 26 and abs(cy - y) <= 12]
        radius = max(5, min(width // 2, 14))
        left = max(0, min(nearby) - radius)
        right = min(self.size[0] - 1, max(nearby) + radius)
        if not row[left:right + 1].all():
            left, right = x - radius, x + radius
            if left < 0 or right >= self.size[0] or not row[left:right + 1].all():
                return None
        sx, sy = image.shape[1] / self.size[0], image.shape[0] / self.size[1]
        return ((round(left * sx), round(y * sy)), (round(right * sx), round(y * sy)))
