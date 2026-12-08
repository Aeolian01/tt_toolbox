# SPDX-License-Identifier: GPL-3.0-only
"""Recognize the camp, candy machine and the rotating activity cards."""
from math import dist
from pathlib import Path

import cv2
import numpy as np

from .recognition import RecognitionWait

SIZE = (432, 960)
ASSETS = Path(__file__).resolve().parents[1] / "assets"
EVENTS = {"fish": "钓鱼大赛", "ruins": "遗迹探险", "hunt": "围猎臭臭"}


def locate(gray, template, bounds, threshold=.86, *, lit=False):
    x, y, right, bottom = bounds
    height, width = template.shape
    if width > right - x or height > bottom - y:
        return None
    view = gray[y:bottom, x:right]
    _, score, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(view, template, cv2.TM_CCOEFF_NORMED))
    if score < threshold:
        return None
    if lit and view[dy:dy+height, dx:dx+width][template >= 212].mean() < 180:
        return None
    return x + dx + width // 2, y + dy + height // 2


def home_gold(gray, play, gold):
    row = (16, 804, 416, 960)
    play_point = locate(gray, play, row, lit=True)
    if play_point is None:
        return None
    # The top ten rows of the full template include part of the seasonal icon.
    for template in (gold, gold[10:]):
        gold_point = locate(gray, template, row, lit=True)
        if (gold_point and 40 <= gold_point[0] - play_point[0] <= 150
                and abs(play_point[1] - gold_point[1]) <= 20):
            return gold_point
    return None


class HomeNavigator:
    def __init__(self, device, mode):
        self.device, self.mode = device, mode
        paths = {name: ASSETS / "home" / f"{name}.png" for name in ("camp", "candy", "ended", "fish", "ruins", "ruins-torch", "hunt")}
        paths.update({name: ASSETS / "rally" / f"home-{name}.png" for name in ("play", "gold")})
        self.templates = {name: cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
                          for name, path in paths.items()}
        # The torch badge and multiplier can cover the right and bottom of the ruins icon.
        self.ruins_face = cv2.GaussianBlur(self.templates["ruins"], (3, 3), 0)[:18, :30]
        # The team status overlaps the lower edge of the neighboring hunt trophy.
        self.hunt_trophy = cv2.GaussianBlur(self.templates["hunt"], (3, 3), 0)[2:-3, 4:-4]
        self.reset()

    def reset(self):
        self.previous = None
        self.sent = None
        self.retry_at = 0.
        self.opening_until = 0.

    def find(self, image):
        height, width = image.shape[:2]
        if abs(width / height - SIZE[0] / SIZE[1]) > .008:
            return None
        canvas = cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        templates = self.templates
        if home_gold(gray, templates["play"], templates["gold"]) is None:
            return None
        tab = (329, 858, 432, 960)
        if candy := locate(gray, templates["candy"], tab, lit=True):
            return "candy", candy
        if locate(gray, templates["camp"], tab, lit=True) is None:
            return None

        if self.mode == "fish":
            # The rank and rod counter overlap the card, leaving the fish head visible.
            head = locate(gray, templates["fish"], (350, 94, 432, 448), .91, lit=True)
            if head:
                footer = (350, head[1] + 24, 432, head[1] + 68)
                if locate(gray, templates["ended"], footer, .84) is None:
                    return "event", head
            return "wait", None

        # The card moves within the right column as events appear and end.
        left, top = 328, 94
        panel = canvas[top:448, left:]
        rim = cv2.inRange(panel, (208, 208, 208), (255, 255, 255))
        _, _, components, _ = cv2.connectedComponentsWithStats(rim)
        smooth = cv2.GaussianBlur(gray, (3, 3), 0)
        active = []
        own_card_seen = False
        for dx, dy, width, height, area in components[1:]:
            x, y = int(left + dx), int(top + dy)
            width, height = int(width), int(height)
            if not (56 <= width <= 88 and 60 <= height <= 94 and x + width >= 412
                    and 2 * (width + height) <= area <= width * height * .22):
                continue
            body = (x, y, x + width, y + height)
            badge = (x + width - 38, y - 32, min(SIZE[0], x + width + 8), y + 22)
            event = None
            if (locate(gray, templates["ruins"], body, .84)
                    or (locate(smooth, self.ruins_face, body, .93)
                        and locate(gray, templates["ruins-torch"], badge, .9))):
                event = "ruins"
            elif locate(gray, templates["hunt"], body, .93) or locate(smooth, self.hunt_trophy, body, .93):
                event = "hunt"
            own_card_seen |= event == self.mode
            footer = (x, y + height // 2, x + width, y + height)
            if locate(gray, templates["ended"], footer, .84) is not None:
                continue
            point = x + width // 2, y + height // 2
            if event == self.mode:
                return "event", point
            if event is None:
                active.append(point)
        if self.mode == "hunt" and len(active) == 1 and not own_card_seen:
            return "event", active[0]
        return "wait", None

    @staticmethod
    def same(first, second):
        return (second is not None and first[0] == second[0] and second[1] is not None
                and dist(first[1], second[1]) <= 6)

    def step(self, image, size, now, allowed):
        current = self.find(image)
        previous, self.previous = self.previous, current
        if current is None:
            return None
        action, point = current
        label = "糖果机" if action == "candy" else EVENTS[self.mode]
        if point is None:
            return RecognitionWait(f"等待识别{label}活动入口。")
        if not allowed():
            return f"已识别{label}入口，按 F8 开始。"
        if self.sent is not None and self.same(self.sent, current) and now < self.retry_at:
            return f"等待显示{label}。"
        if not self.same(current, previous):
            return f"正在核对{label}入口。"

        changed = None

        def guard():
            nonlocal changed
            if not allowed() or not self.device.foreground():
                return False
            frame = self.device.screenshot(size)
            destination = self.find(frame)
            if not self.same(current, destination):
                if (destination is None or destination[1] is None) and self.device.foreground():
                    changed = frame
                return False
            return self.device.foreground()

        width, height = size
        native = round(point[0] * width / SIZE[0]), round(point[1] * height / SIZE[1])
        self.sent, self.retry_at = current, now + 3
        try:
            if self.device.tap(native, lambda: not allowed(), guard):
                self.opening_until = self.retry_at
                return f"已打开入口，等待确认{label}画面。"
        except OSError:
            return f"入口操作未确认，正在重新核对{label}。"
        reason = f"入口画面变化，正在重新核对{label}。"
        return RecognitionWait(reason, frame=changed) if changed is not None else reason
