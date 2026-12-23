# SPDX-License-Identifier: GPL-3.0-only
"""Choose a firing direction through targets in the calibrated 1x playfield."""
from dataclasses import dataclass

import cv2
import numpy as np


_SCORE_KERNEL = np.ones((7, 7), np.uint8)
_PEAK_KERNEL = np.ones((25, 25), np.uint8)
# Measured in a 432 x 960 arena preview. The launch point is below the
# tappable mask, and an unobstructed shot travels about 710 pixels/s.
_LAUNCH_Y = 676 / 960
_SPEED = 710 / 432


@dataclass
class SweepTrack:
    centers: np.ndarray | None = None
    captured_at: float | None = None
    aim: np.ndarray | None = None
    velocity: np.ndarray | None = None
    gray: np.ndarray | None = None

    def reset(self):
        self.centers = self.captured_at = self.aim = self.velocity = self.gray = None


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
        self.bounds = cv2.boundingRect(self.playfield.astype(np.uint8))
        bottom = self.bounds[1] + self.bounds[3] - 1
        self.origin = np.array((self.size[0] / 2, max(bottom, self.size[1] * _LAUNCH_Y)), dtype=np.float32)

    def targets(self, board):
        """Find targets in a frame already scaled to the calibration floor."""
        left, top, width, height = self.bounds
        area = np.s_[top:top+height, left:left+width]
        board = board[area]
        b, g, r = cv2.split(cv2.absdiff(board, self.image[area]))
        delta = cv2.max(cv2.max(b, g), r)
        hue, saturation, value = cv2.split(cv2.cvtColor(board, cv2.COLOR_BGR2HSV))
        smoke = (hue >= 126) & (hue <= 164) & (saturation >= 70)
        # Score labels have a pale, continuous blue fill. Saturated armor and
        # isolated highlights on small blue enemies must survive this filter.
        score_fill = ((hue >= 93) & (hue <= 116) & (saturation >= 18) & (saturation <= 75)
                      & (value >= 185) & (delta >= 24))
        solid = cv2.boxFilter(score_fill.astype(np.uint8), -1, (3, 3), normalize=False) >= 4
        score_outline = cv2.dilate(solid.astype(np.uint8), _SCORE_KERNEL) != 0
        # Visible sprites have dark outlines. Bright effects and the marked-out
        # launchers do not contribute to the enemy density.
        dark = self.playfield[area] & (delta >= 38) & (value <= 145) & ~smoke & ~score_outline
        if np.count_nonzero(dark) > .22 * self.area:
            return None
        # Thin score outlines and sparks can have many separate contours.
        # Find dense cores instead. Touching sprites can share an outline but
        # still have several good points along different firing directions.
        ink = dark.astype(np.uint8)
        core = cv2.boxFilter(ink, cv2.CV_16U, (11, 11), normalize=False, borderType=cv2.BORDER_CONSTANT) >= 74
        if not core.any():
            return None
        mass = cv2.boxFilter(ink, cv2.CV_16U, (23, 23), normalize=False, borderType=cv2.BORDER_CONSTANT)
        mass[~core | ~self.playfield[area]] = 0
        peaks = (mass > 0) & (mass == cv2.dilate(mass, _PEAK_KERNEL))
        # Flat peaks split by compression noise should count only once.
        merged = cv2.dilate(peaks.astype(np.uint8), _SCORE_KERNEL)
        _, _, _, centers = cv2.connectedComponentsWithStats(merged)
        points = centers[1:].astype(np.float32)
        x, y = np.rint(points).astype(int).T
        weight = mass[y, x].astype(np.float32)
        # A hit or falling animation flashes solid red. Prefer a live group
        # over pouring more shots into that flash.
        red = ((hue <= 7) | (hue >= 173)) & (saturation >= 175) & (value < 165)
        flashing = cv2.boxFilter(red.astype(np.uint8), cv2.CV_16U, (23, 23), normalize=False,
                                 borderType=cv2.BORDER_CONSTANT)
        weight[flashing[y, x] > 260] *= .16
        valid = weight > 0
        if valid.any():
            # A dense core surrounded by other dark outlines is less likely
            # to be a single projectile or the last fragment of a dying enemy.
            group = cv2.boxFilter((value <= 120).astype(np.float32), -1, (43, 43))
            points += (left, top)
            return points[valid], weight[valid], group[y[valid], x[valid]]

    def aim(self, image, track=None, captured_at=None):
        board = cv2.resize(image, self.size, interpolation=cv2.INTER_AREA)
        targets = self.targets(board)
        if targets is None:
            if track is not None:
                track.reset()
            return None
        points, mass, group = targets
        if track is not None and captured_at is not None:
            points = self.predict(points, track, captured_at, cv2.cvtColor(board, cv2.COLOR_BGR2GRAY))
        offsets = points - self.origin
        distance = np.linalg.norm(offsets, axis=1)
        directions = offsets / np.maximum(distance[:, None], 1)
        across = np.abs(offsets[:, :1] * directions[:, 1] - offsets[:, 1:] * directions[:, 0])
        radius = np.clip(np.sqrt(mass) * .75, 5, 17)[:, None]
        in_path = (offsets @ directions.T > 0) & (across <= radius)
        # Keep a small preference for short flights without letting a single
        # nearby sprite outweigh a line through a more distant group.
        weight = np.sqrt(mass * np.maximum(group, .07)) / (1 + distance / (3 * self.size[0]))
        scores = np.where(in_path, weight[:, None] * (1 - .55 * across / radius), 0).sum(axis=0)
        # A steep sideways shot leaves the board quickly if the first target
        # disappears. Keep side targets available when there is no better lane.
        scores *= 1 - .7 * directions[:, 0] ** 4
        if track is not None and track.aim is not None:
            # Favor a similar direction, but only among current targets.
            last = track.aim - self.origin
            alignment = directions @ last / max(np.linalg.norm(last), 1)
            scores[alignment > .99] *= 1.55
        point = points[scores.argmax()]
        if track is not None:
            if track.aim is not None and np.linalg.norm(point - track.aim) <= 2.5:
                point = track.aim
            track.aim = point
        sx, sy = image.shape[1] / self.size[0], image.shape[0] / self.size[1]
        position = round(point[0] * sx), round(point[1] * sy)
        return position, position

    def predict(self, centers, track, captured_at, gray=None):
        prior, timestamp, previous_gray = track.centers, track.captured_at, track.gray
        track.centers, track.captured_at, track.gray = centers, captured_at, gray
        if prior is None or timestamp is None or not .02 <= (dt := captured_at - timestamp) <= .3:
            track.aim = track.velocity = None
            return centers
        delta = centers[:, None] - prior
        distance = np.sum(delta**2, axis=2)
        previous = distance.argmin(axis=1)
        rows = np.arange(len(centers))
        limit = self.size[0] * .045
        matched = (distance.argmin(axis=0)[previous] == rows) & (distance[rows, previous] <= limit**2)
        velocity = delta[rows, previous] / dt
        travel = .08 + np.linalg.norm(centers - self.origin, axis=1) / (self.size[0] * _SPEED)
        # In a crowd the densest spot can jump between adjacent sprites.
        # Trace each current patch back one frame to measure its own motion.
        reliable = np.zeros(len(centers), dtype=bool)
        if gray is not None and previous_gray is not None:
            past, status, error = cv2.calcOpticalFlowPyrLK(gray, previous_gray, centers, None,
                                                         winSize=(21, 21), maxLevel=2)
            motion = (centers - past) / dt
            reliable = ((status[:, 0] != 0) & (error[:, 0] < 24)
                        & (np.linalg.norm(motion, axis=1) < self.size[0] / 3))
            velocity[reliable] = motion[reliable]
        if track.velocity is not None:
            last = track.velocity[previous]
            consistent = (np.sum(last * velocity, axis=1) > 0) & (np.linalg.norm(velocity - last, axis=1) < 50)
            velocity[consistent] = .6 * last[consistent] + .4 * velocity[consistent]
            uncertain = ~(consistent | reliable)
            travel[uncertain] = np.minimum(travel[uncertain], 1.5 * dt)
        else:
            travel = np.minimum(travel, 1.5 * dt)
        track.velocity = np.where((matched | reliable)[:, None], velocity, 0)
        advance = track.velocity * travel[:, None]
        limit = self.size[0] * .065
        predicted = centers + advance / np.maximum(np.linalg.norm(advance, axis=1, keepdims=True) / limit, 1)
        x, y = np.rint(predicted).astype(int).T
        w, h = self.size
        playable = (0 <= x) & (x < w) & (0 <= y) & (y < h)
        playable &= self.playfield[np.clip(y, 0, h-1), np.clip(x, 0, w-1)]
        return np.where(playable[:, None], predicted, centers)
