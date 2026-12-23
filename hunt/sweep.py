# SPDX-License-Identifier: GPL-3.0-only
"""Steer an existing 1x touch from fresh video while native OCR runs."""
from math import dist
import subprocess
from threading import Event, Thread
from time import perf_counter

import cv2

from toolbox.video import VideoStream
from .density import SweepTrack
from .vision import Template


FRAME_AGE = .35
TARGET_GRACE = .10
STEER_INTERVAL = .025
NATIVE_CHECK_AGE = 1.8


def _video_detail(image):
    # The compressed stream rounds the edges of badges differently from screenshots.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (5, 5), .9)


class SweepMonitor:
    def __init__(self, device, profile, screen, touch, allowed):
        self.screen = screen
        self.floor = profile.sweep_floors[screen]
        self.size = profile.size
        spec = profile.screens[screen]
        required = dict.fromkeys([*spec["anchors"], spec["sweep"]["anchor"], spec["controls"]["exit"]])
        self.anchors = [profile.templates[name] for name in required]
        self.blockers = [profile.templates[name] for name in spec.get("blocked_by", ())]
        self.touch, self.allowed = touch, allowed
        self.video = VideoStream(device, self.size)
        self.stop = Event()
        self.deadline = 0.
        self.latest = None
        self.error = None
        self.track = SweepTrack()
        self.last_target = None
        self.frame_size = None
        self.thread = Thread(target=self.run, name="hunt-sweep", daemon=True)
        self.video.start()
        self.thread.start()

    def enabled(self, now):
        return not self.stop.is_set() and now < self.deadline and self.allowed()

    def current(self, now):
        reading = self.latest
        if reading is not None and self.enabled(now) and 0 <= now - reading[0] <= FRAME_AGE:
            return reading
        return None

    def observe(self, frame):
        shape = frame.image.shape[1::-1]
        if abs(shape[0] * self.size[1] - shape[1] * self.size[0]) > self.size[0]:
            return self.invalidate(frame.received_at)
        if shape != self.frame_size:
            sx, sy = shape[0] / self.size[0], shape[1] / self.size[1]

            def scale(template):
                x, y, w, h = template.region
                left, top = round(x*sx), round(y*sy)
                width, height = round((x+w)*sx)-left, round((y+h)*sy)-top
                pw, ph = template.pixels.shape[1::-1]
                if min(width, height) < 2:
                    raise ValueError("扫射视频的画面锚点过小")
                pixels = cv2.resize(template.pixels, (min(width, max(2, round(pw*sx))),
                                                       min(height, max(2, round(ph*sy)))),
                                    interpolation=cv2.INTER_AREA)
                return Template((left, top, width, height), _video_detail(pixels),
                                max(.84, template.threshold - .05))

            self.video_anchors = [scale(template) for template in self.anchors]
            self.video_blockers = [scale(template) for template in self.blockers]
            self.frame_size = shape
            self.track = SweepTrack()
            self.last_target = None
        detail = _video_detail(frame.image)
        blocked = any(template.match(detail) for template in self.video_blockers)
        if blocked or not all(template.match(detail) for template in self.video_anchors):
            return self.invalidate(frame.received_at)

        aim = self.floor.aim(frame.image, self.track, frame.received_at)
        if aim is not None:
            sx, sy = self.size[0] / shape[0], self.size[1] / shape[1]
            aim = round(aim[0][0] * sx), round(aim[0][1] * sy)
            self.last_target = frame.received_at, aim
        elif (self.touch.holding and self.last_target
              and 0 <= frame.received_at - self.last_target[0] < TARGET_GRACE):
            aim = self.last_target[1]
        elif self.touch.holding:
            self.touch.release()
        self.latest = frame.received_at, aim
        return aim

    def invalidate(self, received_at):
        # A fresh negative must veto an older native aim, even after we release.
        self.latest = received_at, None
        self.last_target = None
        self.track = SweepTrack()
        if self.touch.holding:
            self.touch.release()

    def run(self):
        last_frame, last_move, moved_at = 0, None, 0.
        try:
            while not self.stop.is_set() and not self.video.error:
                frame = self.video.latest
                now = perf_counter()
                if (frame and frame.number != last_frame and self.enabled(now)
                        and 0 <= now - frame.received_at <= FRAME_AGE):
                    last_frame = frame.number
                    aim = self.observe(frame)
                    if aim is not None and (last_move is None or dist(aim, last_move) >= 3 or now - moved_at >= .45):
                        if self.touch.aim(aim, lambda: not self.enabled(perf_counter())
                                          or perf_counter() - frame.received_at > FRAME_AGE, move_only=True):
                            last_move, moved_at = aim, now
                elif self.last_target is not None and (now >= self.deadline or now - self.last_target[0] > FRAME_AGE):
                    # A stalled stream never gives observe() an empty frame.
                    # Release once, then let a fresh native check take over.
                    self.invalidate(now)
                    last_move = None
                self.stop.wait(STEER_INTERVAL)
        except (OSError, ValueError, subprocess.SubprocessError, cv2.error) as exc:
            self.error = str(exc)
        finally:
            if self.error or self.video.error:
                self.invalidate(perf_counter())

    def close(self):
        self.stop.set()
        self.video.close()
        self.thread.join(1)
