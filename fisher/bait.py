# SPDX-License-Identifier: GPL-3.0-only
"""Read the fishing HUD and decide when to open, use or dismiss bait."""
from dataclasses import dataclass

import cv2
import numpy as np

from toolbox.navigation import locate
from toolbox.ocr import WindowsOcr
from toolbox.recognition import RecognitionWait
from .config import ROOT
from .controller import Decision
from .ruins_odds import GLYPH_ASSET, OddsGlyphs


@dataclass
class BaitView:
    level: int | None
    stock: int | None
    bag: tuple | None
    use: tuple | None
    menu: bool
    capped: bool
    success: bool | None = False
    empty_slot: bool = False
    bag_covered: bool = False

    def point(self, action):
        # Coordinates are in the bottom 540 rows of a 560-wide game image.
        if action == "BAIT_DISMISS" and self.menu:
            return (278, 165)  # Open water beside the panel.
        # The game removes the bag when the last bait is spent.
        if self.bag_covered or self.bag is None or self.capped:
            return None
        if action == "BAIT_OPEN" and not self.menu:
            return self.bag
        if action == "BAIT_USE" and self.menu:
            return self.use
        return None


class BaitReader:
    def __init__(self):
        folder = ROOT / "assets/fish"
        self.templates = {}
        for name in ("bait-bag", "bait-use", "bait-notify", "bait-clock", "bait-clover",
                     "fish-guide", "fish-reward"):
            content = (folder / f"{name}.png").read_bytes()
            self.templates[name] = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_GRAYSCALE)
        limit = cv2.imdecode(np.frombuffer((folder/"bait-limit.png").read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
        self.limit = cv2.cvtColor(limit[:, :, :3], cv2.COLOR_BGR2GRAY)
        self.limit_mask = limit[:, :, 3].copy()
        self.limit_pixels = cv2.countNonZero(self.limit_mask)
        self.digits = OddsGlyphs(ROOT / "assets/ruins" / GLYPH_ASSET)
        self.ocr = None
        self.next_ocr = 0.

    def number(self, mask, height_range, max_digits, min_score):
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        # Small flecks on the clover rim are much shorter than a level digit.
        parts = sorted((x, y, w, h, i) for i, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1)
                       if area >= 6 and h >= height_range[0] // 2)
        if not 1 <= len(parts) <= max_digits:
            return None
        first, last = parts[0], parts[-1]
        if abs((first[0] + last[0] + last[2]) / 2 - mask.shape[1] / 2) > 3:
            return None
        digits = ""
        for x, y, w, h, i in parts:
            if not height_range[0] <= h <= height_range[1] or x == 0 or x + w == mask.shape[1]:
                return None
            ink = np.uint8(labels[y:y+h, x:x+w] == i) * 255
            digit = self.digits.match(ink, digits_only=True, min_score=min_score)
            if digit is None:
                return None
            digits += digit
        return int(digits)

    def level(self, hsv, gray):
        clover = locate(gray, self.templates["bait-clover"], (17, 255, 103, 289))
        if clover:
            x, y = clover
            digits = (x-21, y+7)
        else:
            clock = locate(gray, self.templates["bait-clock"], (24, 317, 60, 346))
            digits = (clock[0]-5, clock[1]-52) if clock else None
        if digits:
            x, y = digits
            ink = cv2.inRange(hsv[y:y+39, x:x+45], (20, 55, 185), (42, 148, 255))
            return self.number(ink, (21, 31), 2, .70)
        # The bare slot shows water above the shoreline. The guide below fixes its location.
        area = hsv[267:319, 25:92]
        water = cv2.inRange(area, (87, 65, 135), (111, 235, 255))
        shore = cv2.inRange(area, (30, 65, 60), (83, 255, 210))
        if (np.mean(water[:22] > 0) > .90 and np.mean((water | shore) > 0) > .92
                and np.mean(hsv[321:346, 25:92, 2] < 70) < .06
                and locate(gray, self.templates["fish-guide"], (22, 357, 93, 423))):
            return 0
        return None

    def stock(self, hsv, bag):
        x, y = bag
        crop = hsv[y+25:y+48, x-28:x+28]
        readings = set()
        for cut in (140, 160, 185):
            ink = cv2.inRange(crop, (0, 0, cut), (179, 75, 255))
            number = self.number(ink, (10, 16), 4, .66)
            if number is not None:
                readings.add(number)
        return readings.pop() if len(readings) == 1 else None

    def empty_bag_slot(self, hsv, gray):
        # The reward label anchors the slot. Both the bag and its dark counter must expose scenery.
        slot = hsv[267:346, 464:536]
        water = cv2.inRange(slot, (87, 55, 125), (111, 235, 255))
        shore = cv2.inRange(slot, (30, 65, 60), (83, 255, 210))
        background = (water | shore) > 0
        return (np.mean(water[:30] > 0) > .88 and np.mean(background) > .92
                and np.mean(background[54:75, 12:60]) > .975
                and locate(gray, self.templates["fish-reward"], (466, 409, 535, 451)) is not None)

    def read(self, image, *, feedback=False, now=0.):
        h, w = image.shape[:2]
        # Preserve thin digit strokes when enlarging the 432px video stream.
        interpolation = cv2.INTER_CUBIC if w < 560 else cv2.INTER_AREA
        full = cv2.resize(image, (560, round(h*560/w)), interpolation=interpolation)
        hud = full[-540:]
        gray = cv2.cvtColor(hud, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(hud, cv2.COLOR_BGR2HSV)
        # A reward tooltip spans the water to the left of the bag and the bag itself.
        paper = cv2.inRange(hsv[253:349, 412:524], (0, 0, 216), (179, 45, 255))
        bag_covered = np.count_nonzero(np.mean(paper > 0, axis=1) > .85) >= 10
        bag = None if bag_covered else locate(gray, self.templates["bait-bag"], (464, 266, 538, 324), .80)
        stock = self.stock(hsv, bag) if bag else None
        empty_slot = not bag_covered and bag is None and self.empty_bag_slot(hsv, gray)
        use = locate(gray, self.templates["bait-use"], (400, 111, 484, 169), .83)
        notify = locate(gray, self.templates["bait-notify"], (379, 177, 501, 229), .82)
        panel = hsv[28:110, 347:539]
        menu = bool((notify or use) and np.mean((panel[:, :, 1] < 45) & (panel[:, :, 2] > 180)) > .50)
        if not menu or np.mean(cv2.inRange(hsv[122:154, 370:406], (32, 100, 140), (85, 255, 255)) > 0) < .65:
            use = None
        capped = success = False
        if menu or feedback:
            toast = full[round(len(full)*.165)-48:round(len(full)*.165)+48, 181:382]
            tone = cv2.cvtColor(toast, cv2.COLOR_BGR2GRAY)
            errors = cv2.matchTemplate(tone, self.limit, cv2.TM_SQDIFF, mask=self.limit_mask)
            capped = float(errors.min()) < self.limit_pixels * 49**2
            # A toast can confirm success or a cap even when the counter is unreadable.
            has_text = np.mean(tone[32:65, 74:125] < 60) > .09
            if feedback and has_text:
                success = None
            if feedback and not capped and has_text and now >= self.next_ocr:
                self.next_ocr = now + .4
                try:
                    if self.ocr is None:
                        self.ocr = WindowsOcr()
                    lines, = self.ocr.read_lines([("zh-Hans-CN", toast)])
                    messages = {"".join(line.split()).strip("！!") for line, _ in lines}
                    if "已达使用上限" in messages:
                        capped = True
                    elif "打窝成功" in messages:
                        success = True
                except OSError:
                    self.next_ocr = now + 5.
        return BaitView(self.level(hsv, gray), stock, bag, use, menu, capped, success, empty_slot, bag_covered)

    def close(self):
        if self.ocr is not None:
            self.ocr.close()


BAIT_ACTIONS = {"BAIT_OPEN", "BAIT_USE", "BAIT_DISMISS"}
BAIT_ANIMATION_SECONDS = 3.
BAIT_RECHECK_SECONDS = 8.
BAIT_COVERED_REASON = "等待提示气泡消失后打窝"


class BaitSession:
    def __init__(self, blocked=False):
        self.blocked = blocked
        self.initial_done = False
        self.phase = "idle"
        self.previous_level = None
        self.capped_level = None
        self.previous_empty = False
        self.before = self.ack_stock = None
        self.level_at_use = None
        self.deadline = self.last_input = self.animation_until = float("-inf")
        self.reason = ""
        self.dismissals = 0
        self.success_seen = False

    def reset_readings(self):
        self.previous_level = self.ack_stock = None
        self.previous_empty = False

    def interrupt(self):
        self.phase = "idle"
        self.reset_readings()
        self.success_seen = False

    def step(self, view, threshold, now, *, observe=False, idle_screen=True, before_first_cast=False):
        previous = self.previous_level
        level = self.previous_level = view.level if idle_screen else None
        low = None if level is None else level < threshold
        confirmed = low is not None and previous is not None and low == (previous < threshold)
        if confirmed and (low is False or self.phase != "idle"):
            self.blocked = low
        empty = idle_screen and now >= self.animation_until and view.empty_slot
        exhausted = empty and self.previous_empty
        self.previous_empty = empty
        if self.phase == "idle" and not exhausted:
            initial = before_first_cast and not self.initial_done
            # A team's capped level may itself be below the configured threshold.
            if self.blocked and low and self.capped_level is not None and level < self.capped_level:
                if previous != level:
                    return Decision(reason="正在复核幸运等级")
                self.blocked = False
            if not initial and (low is None or low == self.blocked):
                return None
            if empty:
                return Decision(reason="正在复核打窝道具栏")
            if not initial and not confirmed:
                return Decision(reason="正在复核幸运等级")
            if observe:
                if initial:
                    return Decision(reason="仅观察 · 首次抛竿前先打窝")
                return Decision(reason=f"仅观察 · 幸运等级 {view.level}，已满足打窝条件")
            if view.bag_covered:
                return Decision(reason=BAIT_COVERED_REASON)
            self.blocked = low is not False
            self.capped_level = None
            self.level_at_use = None
            self.success_seen = False
            self.phase = "ready"
            self.deadline = now + BAIT_RECHECK_SECONDS

        if self.phase == "closing":
            if not idle_screen:
                return Decision(reason=self.reason)
            if not view.menu:
                self.interrupt()
                return None
            if self.dismissals == 2 and now - self.last_input > 1.:
                self.interrupt()
                self.reason = RecognitionWait("打窝菜单仍可见，已结束本次打窝")
                return Decision(reason=self.reason)
            action = "BAIT_DISMISS" if now - self.last_input > .45 and self.dismissals < 2 else None
            return Decision(action, self.reason)

        if view.capped or exhausted:
            if view.capped:
                self.capped_level = level if level is not None else self.level_at_use
                if self.capped_level is not None:
                    self.blocked = self.capped_level < threshold
            if before_first_cast and not observe:
                self.initial_done = True
            if self.phase == "idle" and (not view.menu or observe):
                return None
            self.phase = "closing" if view.menu else "idle"
            self.reason = "已达使用上限，结束本次打窝" if view.capped else "打窝道具已用完"
            self.dismissals = 0
            self.previous_level = None
            return Decision(reason=self.reason)
        new_success = view.success and not self.success_seen
        if view.success is not None:
            self.success_seen = view.success
        if self.phase == "feedback":
            # A positive counter can confirm consumption, but it never determines availability.
            comparable = bool(self.before and view.stock)
            lower = comparable and view.stock < self.before
            consumed = lower and self.ack_stock == view.stock
            self.ack_stock = view.stock if lower else None
            retry_by_icon = (idle_screen and view.bag is not None and not view.bag_covered
                             and now >= self.animation_until and (not comparable or now >= self.deadline))
            if not consumed and not new_success and not retry_by_icon:
                if now < self.animation_until:
                    return Decision(reason="等待打窝动画")
                if now >= self.deadline:
                    return Decision(reason=RecognitionWait("打窝结果待确认，正在复核道具图标和上限提示"))
                return Decision(reason="等待打窝结果")
            self.phase = "ready"
            self.deadline = now + BAIT_RECHECK_SECONDS
        if now < self.animation_until:
            return Decision(reason="等待打窝动画")
        if not idle_screen:
            return Decision(reason="等待打窝画面恢复")
        if view.bag_covered:
            return Decision(reason=BAIT_COVERED_REASON)
        if self.phase == "opening" and not view.menu and now < self.deadline:
            return Decision(reason="等待打窝菜单")
        if now - self.last_input < .25:
            return Decision(reason="等待打窝画面稳定")
        action = "BAIT_USE" if view.menu else "BAIT_OPEN"
        if view.point(action) is None:
            if now >= self.deadline:
                return Decision(reason=RecognitionWait("正在确认打窝道具图标" if view.bag is None else "正在确认绿色打窝按钮"))
            return Decision(reason="正在核对打窝道具和按钮")
        return Decision(action, "打窝一次" if view.menu else "打开打窝道具")

    def commit(self, action, view, now):
        self.last_input = now
        self.deadline = now + BAIT_RECHECK_SECONDS
        if action == "BAIT_DISMISS":
            self.dismissals += 1
        elif action == "BAIT_OPEN":
            self.phase = "opening"
        elif action == "BAIT_USE":
            self.animation_until = now + BAIT_ANIMATION_SECONDS
            self.phase = "feedback"
            self.before = view.stock
            self.level_at_use = view.level
            self.ack_stock = None
