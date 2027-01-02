# SPDX-License-Identifier: GPL-3.0-only
"""Locate the verified dismissal target on a game popup."""
import cv2
import numpy as np

from .navigation import ASSETS, locate
from .ocr import read_texts

_WAVE_TITLE = cv2.imdecode(np.frombuffer((ASSETS / "home/wave-ranking-title.png").read_bytes(), np.uint8),
                           cv2.IMREAD_GRAYSCALE)
# The subtitle alternates between 排名奖励 and a daily-rank message.
_WAVE_HEADING = _WAVE_TITLE[:55]
_WAVE_REWARD_BACKDROP = cv2.GaussianBlur(_WAVE_TITLE, (13, 13), 0)[:55]
_WAVE_CONFIRM = cv2.imdecode(np.frombuffer((ASSETS / "home/wave-reward-confirm.png").read_bytes(), np.uint8),
                             cv2.IMREAD_GRAYSCALE)
_OKAY_TEXT = cv2.imdecode(np.frombuffer((ASSETS / "home/popup-okay.png").read_bytes(), np.uint8),
                          cv2.IMREAD_GRAYSCALE)
_OKAY_TEXT = cv2.GaussianBlur(_OKAY_TEXT, (3, 3), 0)
OKAY_BUTTON = "「好的」按钮"
WAVE_RANKING = "「臭潮来袭！」排名奖励页空白处"
WAVE_REWARDS = "臭潮奖励的「确定」按钮"


def login_interrupted(image, ocr):
    """Check for the red login notice on a pale dialog without targeting its restart button."""
    if ocr is None:
        return False
    height, width = image.shape[:2]
    panel = image[round(height*411/960):round(height*528/960), round(width*20/432):round(width*412/432)]
    if not panel.size:
        return False
    panel = cv2.resize(panel, (392, 117), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
    pale = cv2.inRange(hsv, (0, 0, 207), (179, 63, 255))
    red = cv2.inRange(hsv, (0, 75, 165), (10, 255, 255))
    if cv2.countNonZero(pale) < pale.size * .8 or cv2.countNonZero(red) < red.size * .005:
        return False
    return any("另一台设备登录" in "".join(text.split()) for text in read_texts(ocr, [("zh-Hans-CN", panel)]))


def _cross(thickness):
    mask = np.zeros((31, 31), np.uint8)
    inset = thickness // 2
    end = 30 - inset
    cv2.line(mask, (inset, inset), (end, end), 1, thickness)
    cv2.line(mask, (inset, end), (end, inset), 1, thickness)
    return mask.astype(bool)


_CROSSES = tuple(_cross(width) for width in (3, 5, 7, 9, 11))


def _canvas(image):
    if image is None:
        return None
    height, width = image.shape[:2]
    canvas_height = round(432 * height / width)
    if not 720 <= canvas_height <= 1080:
        return None
    return image if width == 432 else cv2.resize(image, (432, canvas_height), interpolation=cv2.INTER_AREA)


def _close_mark(canvas, gray, size):
    canvas_height = canvas.shape[0]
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


def find_close_mark(image, size):
    """Return the unique × in device pixels, or None when uncertain."""
    canvas = _canvas(image)
    if canvas is not None:
        return _close_mark(canvas, cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY), size)
    return None


def _okay_button(canvas, size):
    hsv = cv2.cvtColor(canvas, cv2.COLOR_BGR2HSV)
    face = cv2.inRange(hsv, (0, 90, 125), (179, 255, 255))
    _, _, stats, _ = cv2.connectedComponentsWithStats(face)
    match = None
    for x, y, w, h, area in stats[1:].tolist():
        if not (18 <= h <= 95 and w >= 1.65*h and area >= .62*w*h):
            continue
        # Compare the entire white label, so a longer phrase containing 好的 cannot match.
        inset = max(2, h // 10)
        ink = cv2.inRange(hsv[y+inset:y+h-inset, x+inset:x+w-inset], (0, 0, 180), (179, 85, 255))
        tx, ty, tw, th = cv2.boundingRect(ink)
        if not (.28*h <= th <= .76*h and 1.65*th <= tw <= 2.35*th
                and abs(inset + tx + tw/2 - w/2) <= max(4, h*.2)
                and abs(inset + ty + th/2 - h/2) <= h*.2):
            continue
        glyphs = cv2.resize(ink[ty:ty+th, tx:tx+tw], _OKAY_TEXT.shape[::-1], interpolation=cv2.INTER_AREA)
        score = cv2.matchTemplate(cv2.GaussianBlur(glyphs, (3, 3), 0), _OKAY_TEXT, cv2.TM_CCOEFF_NORMED).item()
        if score >= .86:
            if match is not None:
                return None
            match = (round((x+w/2) * size[0] / canvas.shape[1]), round((y+h/2) * size[1] / canvas.shape[0]))
    return match


def find_popup_target(image, size, *, allow_close_mark=True, after_wave_ranking=False, in_activity=False):
    canvas = _canvas(image)
    if canvas is None:
        return None
    point = _okay_button(canvas, size)
    if point is not None:
        return OKAY_BUTTON, point
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    height = canvas.shape[0]
    title_area = (65, 0, 367, height // 3)
    title = locate(gray, _WAVE_HEADING, title_area, .94, lit=True)
    # A bright rank reveal can obscure the title. A weaker match may only request a wait.
    reveal = title
    if not reveal and np.mean(gray[230:290, 185:247] > 235) > .7:
        reveal = locate(gray, _WAVE_HEADING, title_area, .85, lit=True)
    if reveal:
        x, y = reveal
        y += _WAVE_TITLE.shape[0] // 2 - _WAVE_HEADING.shape[0] // 2
        # The gold band extends on both sides of the rank; the number and rewards vary.
        band = cv2.inRange(canvas[y+118:y+140, x-145:x+145], (20, 155, 220), (145, 255, 255))
        blank_y = y + 66  # Gap between the subtitle and the rank medallion.
        if np.mean(band[:, :70] > 0) >= .82 and np.mean(band[:, -70:] > 0) >= .82:
            if np.mean(gray[y+92:y+164, x-42:x+42] > 235) > .7:
                return WAVE_RANKING, None
            if title and gray[blank_y-7:blank_y+8, x-12:x+13].max() < 105:
                return WAVE_RANKING, (round(x * size[0] / 432), round(blank_y * size[1] / height))
    confirm = locate(gray, _WAVE_CONFIRM, (145, height-165, 287, height-30), .91, lit=True)
    # The blurred ranking title also identifies rewards when the previous click was missed.
    backdrop = confirm and locate(gray, _WAVE_REWARD_BACKDROP, title_area, .94)
    if confirm and (after_wave_ranking or backdrop):
        x, y = confirm
        green = cv2.inRange(canvas[y-8:y+9, x-150:x+150], (15, 155, 75), (100, 255, 180))
        gap = gray[y-160:y-100, 70:362]
        rewards = cv2.cvtColor(canvas[height*35//100:height*55//100, 35:397], cv2.COLOR_BGR2HSV)
        glow = cv2.inRange(rewards, (106, 80, 115), (162, 255, 255))
        prizes = np.mean(gap < 95) >= .9 and np.mean(glow > 0) >= .025
        if not prizes and backdrop and abs(backdrop[0] - x) <= 12:
            # The ranking backdrop also verifies prizes with different colors and row counts.
            items = cv2.cvtColor(canvas[height*30//100:y-45, 35:397], cv2.COLOR_BGR2HSV)
            colored = cv2.inRange(items, (0, 60, 150), (179, 255, 255))
            prizes = cv2.countNonZero(colored) >= 1500 and np.mean(items[:, :, 2] < 120) > .5
        if prizes and np.mean(green[:, :65] > 0) >= .85 and np.mean(green[:, -65:] > 0) >= .85:
            return WAVE_REWARDS, (round(x * size[0] / 432), round(y * size[1] / height))
    if allow_close_mark and not in_activity:
        point = _close_mark(canvas, gray, size)
        if point is not None:
            return "弹窗关闭键 ×", point
    return None
