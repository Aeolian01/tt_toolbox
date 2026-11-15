# SPDX-License-Identifier: GPL-3.0-only
"""Fishing scene recognition for the Android frame."""
from dataclasses import dataclass

import cv2
import numpy as np

from .vision import Detector, Observation


@dataclass
class Scene:
    observation: Observation
    canonical: np.ndarray
    offset: float
    full_height: int

    def tap_point(self, action, native_size):
        # Fishing controls are bottom anchored. Claim dialogs use their detected view.
        x, y = (166, 490)
        offset = self.full_height-598
        if action == "CLOSE":
            y = 527 if self.observation.variant == "claim" else 518
            if self.observation.variant == "claim":
                offset = self.offset
        width, height = native_size
        return round(x*width/336), min(height-1, round((y+offset)*height/self.full_height))


class AndroidDetector:
    """Keep the original control scale; support bottom/center anchored tall layouts."""
    def __init__(self, assets, threshold=.68):
        self.detector = Detector(assets, threshold)

    def detect(self, raw):
        h, w = raw.shape[:2]
        height = round(h*336/w)
        if not 598 <= height <= 840:
            raise ValueError("画面比例变化，请恢复竖屏并重新连接。")
        full = cv2.resize(raw, (336, height), interpolation=cv2.INTER_AREA)
        extra = height-598
        observation, canonical = self.detector.detect(full[extra:])
        bottom = Scene(observation, canonical, extra, height)
        if observation.state != "UNKNOWN":
            return bottom
        # The title and button of the full-screen claim page have different
        # vertical anchors on tall phones. Verify both independently plus color.
        matches = {}
        for name in ("claim_title", "claim_button"):
            template, (x1, y1, x2, y2), pad = self.detector.templates[name]
            top = max(0, y1-pad)
            roi = full[top:min(height, y2+extra+pad), x1-pad:x2+pad]
            scores = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, location = cv2.minMaxLoc(scores)
            matches[name] = (score, location[1]+top-y1)
        confidence = min(matches[name][0] for name in matches)
        claim_offset = max(0, min(extra, matches["claim_button"][1]))
        if confidence >= max(.72, self.detector.threshold):
            hsv = cv2.cvtColor(full, cv2.COLOR_BGR2HSV)
            button = hsv[507+claim_offset:548+claim_offset, 96:242]
            green = np.mean((button[:, :, 0] >= 32) & (button[:, :, 0] <= 85)
                            & (button[:, :, 1] > 95) & (button[:, :, 2] > 140))
            dark = np.mean(hsv[130:height-168, :65, 2] < 80)
            if green > .5 and dark > .65:
                obs = Observation("RESULT", confidence, variant="claim")
                return Scene(obs, full[claim_offset:claim_offset+598], claim_offset, height)
        # Only result dialogs may be centered/top anchored. Never derive a cast from these crops.
        offsets = [extra//2, 0]
        # Record panels are not at a fixed fraction of the extra height. Locate
        # their small weight/claim control, then re-run ALL original scene checks.
        for name in ("weight", "claim_button"):
            template, (x1, y1, x2, y2), pad = self.detector.templates[name]
            roi = full[max(0, y1-pad):min(height, y2+extra+pad), max(0, x1-pad):x2+pad]
            scores = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
            _, confidence, _, location = cv2.minMaxLoc(scores)
            if confidence >= self.detector.threshold:
                offset = round(location[1]+max(0, y1-pad)-y1)
                offsets.append(max(0, min(extra, offset)))
        for offset in dict.fromkeys(offsets):
            obs, image = self.detector.detect(full[offset:offset+598])
            if obs.state == "RESULT":
                return Scene(obs, image, offset, height)
        return bottom
