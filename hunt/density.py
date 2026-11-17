# SPDX-License-Identifier: GPL-3.0-only
"""Choose a firing direction through targets in the calibrated 1x playfield."""
from dataclasses import dataclass

import cv2
import numpy as np


_OUTLINE_KERNEL = np.ones((3, 3), np.uint8)
_SCORE_KERNEL = np.ones((7, 7), np.uint8)


@dataclass
class SweepTrack:
    centers: np.ndarray | None = None
    captured_at: float | None = None
    aim: np.ndarray | None = None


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
        self.origin = np.array((self.size[0] / 2, np.flatnonzero(self.playfield.any(axis=1))[-1]), dtype=np.float32)

    def aim(self, image, track=None, captured_at=None):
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
        targets = [(cx, cy, w, h) for (_, _, w, h, area), (cx, cy) in zip(stats[1:], centers[1:])
                   if 4 <= w <= 70 and 5 <= h <= 65 and area >= 13
                   and self.playfield[round(cy), round(cx)]]
        if not targets:
            return None
        targets = np.asarray(targets, dtype=np.float32)
        points = targets[:, :2]
        if track is not None and captured_at is not None:
            points = self.predict(points, track, captured_at)
            track.centers, track.captured_at = targets[:, :2], captured_at

        candidates = points
        if track is not None and track.aim is not None:
            candidates = np.vstack((points, track.aim))
        directions = candidates - self.origin
        directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1)
        offsets = points - self.origin
        across = np.abs(offsets[:, :1] * directions[:, 1] - offsets[:, 1:] * directions[:, 0])
        radius = np.clip(np.sqrt(targets[:, 2] * targets[:, 3]) * .32, 4, 12)[:, None]
        in_path = (offsets @ directions.T > 0) & (across <= radius)
        # Count separate targets. A large outline alone does not outweigh a group.
        scores = np.where(in_path, 1 + .2 * (1 - across / radius), 0).sum(axis=0)
        best = int(scores[:len(points)].argmax())
        if len(candidates) > len(points) and scores[-1] > 0 and scores[best] <= scores[-1] * 1.35:
            best = len(candidates) - 1
        point = candidates[best]
        if track is not None:
            track.aim = point
        sx, sy = image.shape[1] / self.size[0], image.shape[0] / self.size[1]
        position = round(point[0] * sx), round(point[1] * sy)
        return position, position

    def predict(self, centers, track, captured_at):
        if track.centers is None or not .035 <= (dt := captured_at - track.captured_at) <= .3:
            return centers
        delta = centers[:, None] - track.centers
        distance = np.sum(delta**2, axis=2)
        previous = distance.argmin(axis=1)
        rows = np.arange(len(centers))
        limit = self.size[0] * .045
        matched = (distance.argmin(axis=0)[previous] == rows) & (distance[rows, previous] <= limit**2)
        advance = delta[rows, previous] * min(2., .12 / dt)
        predicted = centers + np.where(matched[:, None], np.clip(advance, -limit, limit), 0)
        x, y = np.rint(predicted).astype(int).T
        w, h = self.size
        playable = (0 <= x) & (x < w) & (0 <= y) & (y < h)
        playable &= self.playfield[np.clip(y, 0, h-1), np.clip(x, 0, w-1)]
        return np.where(playable[:, None], predicted, centers)
