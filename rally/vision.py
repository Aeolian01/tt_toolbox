# SPDX-License-Identifier: GPL-3.0-only
"""Recognize conquest navigation, rally buttons and the battle result dialog."""
from dataclasses import dataclass, field
from hashlib import blake2s
from itertools import chain
from pathlib import Path
import re
import unicodedata

import cv2
import numpy as np

from toolbox.navigation import home_gold, locate
from toolbox.ocr import line_options, read_texts, text_options
from toolbox.popup import login_interrupted
from toolbox.rewards import (REWARD_BUTTON_REGION, group_progress, grouped_reward_target, has_gacha_results,
                             normalized, reward_button_boxes, reward_button_crops, reward_label_point, reward_row)


SCREEN_SIZE = (432, 960)
FACTION_HEADER = (72, 133, 209, 179)
FACTION_TITLE = re.compile(
    r"[红紅蓝藍黄黃绿綠紫橙青黑白粉灰棕]色方"
    r"|(?:困困水母|电嘟狗|小海兔|猫冰|火果蛙|电音蝠|小火柴|卡橘巴拉)[联聯]?盟"
)


@dataclass(frozen=True)
class ChatLayout:
    emoji: tuple[int, int, int, int]
    notice: tuple[int, int, int, int]
    header: tuple[int, int, int, int]
    find: tuple[int, int, int, int]
    sidebar: tuple[int, int, int, int]
    top: int
    bottom: int
    card_dx: int
    close: tuple[int, int, int, int] | None = None


# The full-screen panel has a taller message area and a narrower channel bar.
CHAT_LAYOUTS = (
    ChatLayout(emoji=(302, 841, 352, 895), notice=(69, 54, 206, 102), header=(72, 5, 209, 51),
               find=(0, 833, 68, 901), sidebar=(3, 0, 66, 830), top=99, bottom=833, card_dx=-11,
               close=(190, 905, 242, 958)),
    ChatLayout(emoji=(289, 743, 333, 789), notice=(72, 174, 221, 242), header=FACTION_HEADER,
               find=(16, 648, 77, 712), sidebar=(16, 130, 78, 646), top=222, bottom=724, card_dx=0),
)


def chat_layout(gray, emoji):
    return next((layout for layout in CHAT_LAYOUTS if locate(gray, emoji, layout.emoji, lit=True)), None)


ASSETS = Path(__file__).resolve().parents[1] / "assets" / "rally"
DETAILS = frozenset(("detail", "eligible", "applied"))
MEMBER_LABEL_WIDTH = 80
APPLIED_LABELS = frozenset(("申请中", "已申请", "已加入", "已参加", "已参与", "已确认"))
LIST_APPLY_LABELS = frozenset(("参与", "申请", "申请参与"))
LIST_LABELS = LIST_APPLY_LABELS | {"查看", "查看详情", "详情"}
COST_LABEL = re.compile(r"饮料|消耗|付费|购买")
BUTTON_COST = re.compile(rf"\d|{COST_LABEL.pattern}")
DISABLED_LABELS = {"已过期", "已失效", "已结束", "已超时", "战斗中", "已开战", "进行中",
                   "不可参与", "人数已满", "已满"}
LIST_ANCHORS = {"list-title": (52, 185, 161, 375), "list-close": (172, 886, 260, 960)}
RESULT_ANCHORS = {
    "result-title": (38, 105, 404, 330),
    "result-rank": (8, 340, 157, 607),
    "failure-title": (111, 330, 323, 456),
}
RESULT_SCALES = ((.88, .88), (.94, .94), (1, 1), (1.06, 1.06), (1.12, 1.12),
                 (1, .94), (1, 1.06))
DAY_HEADING = re.compile(r"第(?:[0-9]+|[零〇一二三四五六七八九十百千万两]+)天")
RESULT_TARGETS = {
    "battle_result": "总攻结算的确定按钮",
    "rally_failure": "总攻未完成提示的确定按钮",
    "daily_report": "昨日战报下方的空白处",
    "day_card": "夺金天数标题下方的空白处",
}
ANCHORS = {
    "map-battle": (12, 716, 262, 950),
    "map-chat": (238, 642, 432, 900),
    "detail-roster": (0, 470, 242, 737),
    "detail-back": (0, 784, 122, 960),
    "detail-applied": (68, 784, 432, 960),
    "detail-participate": (68, 784, 432, 960),
}


@dataclass(frozen=True)
class Invite:
    key: str
    point: tuple[int, int]
    can_submit: bool = False


@dataclass(frozen=True)
class DetailKey:
    member_name: bytes | None
    level: int | None = None

    def conflicts_with(self, other):
        if (self.level is not None and other.level is not None
                and (self.level ^ other.level).bit_count() > .12 * (self.level | other.level).bit_count()):
            return True
        if self.member_name is None or other.member_name is None or self.member_name == other.member_name:
            return False
        expected = np.frombuffer(self.member_name, np.uint8).reshape(-1, MEMBER_LABEL_WIDTH)
        current = np.frombuffer(other.member_name, np.uint8).reshape(-1, MEMBER_LABEL_WIDTH)
        nearby = cv2.copyMakeBorder(current, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
        return cv2.matchTemplate(nearby, expected, cv2.TM_CCORR_NORMED).max() < .94


@dataclass(frozen=True)
class Scene:
    kind: str
    invites: tuple[Invite, ...] = ()
    applied: frozenset[str] = frozenset()
    close: tuple[int, int] | None = None
    viewport: tuple[tuple[str, int], ...] = ()
    uncertain: frozenset[str] = frozenset()
    ignored: tuple[tuple[str, str], ...] = field(default=(), compare=False)
    unavailable_chat: tuple[tuple[str, int], ...] = field(default=(), compare=False)
    detail_reason: str = field(default="", compare=False)
    faction_channel: tuple[int, int] | None = None
    confirm_text: tuple[int, int, int, int] | None = field(default=None, compare=False)
    detail_key: DetailKey | None = field(default=None, compare=False)
    action_point: tuple[int, int] | None = None
    participate_box: tuple[int, int, int, int] | None = field(default=None, compare=False)
    day_heading: str = ""
    group_progress: tuple[int, int] | None = None

    def allows_detail(self, key, *, retry=False):
        current = self.detail_key
        if retry and (key is None or key.member_name is None or current is None or current.member_name is None):
            return False
        if key is None:
            return True
        if key.level is not None and (current is None or current.level is None):
            return False
        return current is None or not key.conflicts_with(current)

    def confirms_participate_at(self, point):
        return (self.kind == "eligible" and point is not None and self.participate_box is not None
                and point_in_box(point, self.participate_box))

    def stable_after(self, previous):
        if previous is None or self.day_heading != previous.day_heading:
            return False
        if self.kind == previous.kind == "eligible":
            return self.allows_detail(previous.detail_key) and self.confirms_participate_at(previous.action_point)
        if self.kind == previous.kind == "chat_channels":
            # Animated private contacts can change OCR on every frame. Only the
            # channel controls and the selected faction row authorize navigation.
            return (self.close == previous.close and self.action_point == previous.action_point
                    and self.faction_channel == previous.faction_channel
                    and self.faction_row == previous.faction_row)
        return self == previous or (previous.kind == self.kind and previous.close is not None
                                    and self.confirms_result_at(previous.close))

    @property
    def faction_row(self):
        if self.faction_channel is None:
            return ()
        return tuple(row for row in self.viewport if row[1] == self.faction_channel[1])

    def confirms_result_at(self, point):
        return self.kind in RESULT_TARGETS and (
            point_in_box(point, self.confirm_text) if self.confirm_text else self.close == point)


def crop(frame, box):
    x1, y1, x2, y2 = box
    return frame[y1:y2, x1:x2]


def point_in_box(point, box):
    x, y = point
    left, top, right, bottom = box
    return left <= x < right and top <= y < bottom


def green_mask(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (32, 85, 125), (91, 255, 255))


def green_button(image):
    mask = green_mask(image)
    return cv2.countNonZero(mask) >= .48 * mask.size


def button_labels(readings):
    return [re.sub(r"\s+", "", unicodedata.normalize("NFKC", value)).strip("。.!！|丨")
            for value in readings]


def button_status(readings, template_match, eligible_labels=("参与",)):
    texts = button_labels(readings)
    if any(BUTTON_COST.search(value) or value in DISABLED_LABELS for value in texts):
        return "detail"
    if any(value in APPLIED_LABELS for value in texts):
        return "applied"
    if any(value in eligible_labels for value in texts) or template_match:
        return "eligible"
    return "detail"


def button_skip_reason(readings):
    texts = set(button_labels(readings)) - {""}
    statuses = (
        ({"已过期", "已失效", "已结束", "已超时"}, "已过期或结束"),
        ({"战斗中", "已开战", "进行中"}, "战斗中"),
        (APPLIED_LABELS, "已申请或已参与"),
        ({"不可参与", "人数已满", "已满"}, "当前不可参与"),
    )
    reasons = [reason for labels, reason in statuses if texts & labels]
    if any(COST_LABEL.search(text) for text in texts):
        reasons.append("按钮显示费用")
    if len(reasons) > 1:
        return "按钮读数不一致"
    if reasons:
        return reasons[0]
    if any(BUTTON_COST.search(text) for text in texts):
        return "按钮疑似有费用"
    if len(texts) > 1:
        return "按钮读数不一致"
    return "按钮状态未核实"


def button_ink(button, *, brightness=165):
    hsv = cv2.cvtColor(button, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (0, 0, brightness), (179, 105, 255))


def button_ocr_crops(button, *, brightness=165):
    mask = cv2.copyMakeBorder(255 - button_ink(button, brightness=brightness), 5, 5, 6, 6,
                              cv2.BORDER_CONSTANT, value=255)
    return [("zh-Hans-CN", button), ("zh-Hans-CN", mask)]


def button_text_shape(button):
    ink = button_ink(button)
    x, y, w, h = cv2.boundingRect(ink)
    if w < 3 or h < 3:
        return None
    size = (round(w * 24 / h), 24)
    if size[0] < 3:
        return None
    return cv2.resize(ink[y:y+h, x:x+w], size, interpolation=cv2.INTER_LINEAR)


class Detector:
    def __init__(self, ocr):
        self.ocr = ocr
        names = (*ANCHORS, *LIST_ANCHORS, *RESULT_ANCHORS, "chat-rally", "chat-emoji", "chat-find",
                 "chat-channels-collapsed", "faction-notice", "home-play", "home-gold",
                 "daily-report-title", "daily-report-continue")
        self.templates = {
            name: cv2.imdecode(np.frombuffer((ASSETS / f"{name}.png").read_bytes(), np.uint8),
                               cv2.IMREAD_GRAYSCALE)
            for name in names
        }
        if any(template is None for template in self.templates.values()):
            raise ValueError("总攻识别模板无法读取。")
        self.list_templates = {
            name: [cv2.resize(self.templates[name], None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_LINEAR) for scale in (.9, 1, 1.1)]
            for name in LIST_ANCHORS
        }
        self.result_templates = {
            name: [cv2.resize(self.templates[name], None, fx=x_scale, fy=y_scale,
                              interpolation=cv2.INTER_LINEAR)
                   for x_scale, y_scale in RESULT_SCALES]
            for name in RESULT_ANCHORS
        }
        # The squad bonus badge can cover “我的” on the left of “我的排名”.
        self.rank_suffixes = [t[:, t.shape[1] // 2:] for t in self.result_templates["result-rank"]]
        participate = cv2.imdecode(np.frombuffer((ASSETS / "list-participate.png").read_bytes(),
                                                 np.uint8), cv2.IMREAD_COLOR)
        participate_text = button_text_shape(participate) if participate is not None else None
        if participate_text is None:
            raise ValueError("总攻列表参与按钮模板无法读取。")
        self.participate_text = cv2.GaussianBlur(participate_text, (5, 5), 0)

    def anchor(self, gray, name, threshold, bounds=None):
        box = self.locate(gray, bounds or ANCHORS[name], (self.templates[name],), threshold)
        return self.center(box) if box is not None else None

    def read(self, frame, *, pending_list_key=None, last_group=False, native_frame=None):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if card := self.day_card(frame, gray):
            return card
        if report := self.daily_report(gray):
            return report
        if rewards := self.grouped_rewards(frame, last_group):
            return rewards
        if failure := self.rally_failure(frame, gray):
            return failure
        anchors = self.detail_anchors(gray)
        result = self._battle_result(frame, gray, anchors)
        if result is not None:
            return result
        close = self.list_anchor(gray, "list-close")
        if close and (title := self.list_anchor(gray, "list-title")):
            return self.rally_list(frame, gray, title[1] + 16, close, pending_list_key)
        if anchors:
            return self.detail(frame, gray, *anchors)
        if layout := chat_layout(gray, self.templates["chat-emoji"]):
            if self.is_faction_chat(frame, gray, layout):
                unavailable = []
                invites = self.invites(frame, gray, layout, unavailable)
                return Scene("chat", invites, unavailable_chat=tuple(sorted(unavailable)))
            # The magnifier is unchanged, but the caption below it differs between panels.
            if locate(gray, self.templates["chat-find"][:36], layout.find, lit=True):
                return self.chat_channels(frame, gray, layout, native_frame)
        chat = self.anchor(gray, "map-chat", .83)
        if chat and (battle := self.anchor(gray, "map-battle", .83)) and battle[1] > chat[1]:
            return Scene("map", action_point=chat)
        if gold := home_gold(gray, self.templates["home-play"], self.templates["home-gold"]):
            return Scene("home", action_point=gold)
        if login_interrupted(frame, self.ocr):
            return Scene("login_interrupted")
        return Scene("unknown")

    def day_card(self, frame, gray):
        left, top = 48, 235
        heading = frame[top:415, left:384]
        gold = cv2.inRange(cv2.cvtColor(heading, cv2.COLOR_BGR2HSV), (10, 55, 140), (44, 255, 255))
        # Join neighboring glyphs to find the title line without including falling confetti in OCR.
        joined = cv2.morphologyEx(gold, cv2.MORPH_CLOSE, np.ones((1, 15), np.uint8))
        for x, y, w, h, _ in cv2.connectedComponentsWithStats(joined)[2][1:].tolist():
            cx = left + x + w // 2
            if not (85 <= w <= 275 and 32 <= h <= 60 and abs(cx - SCREEN_SIZE[0] // 2) <= 32):
                continue
            line = gold[max(0, y-3):y+h+3, max(0, x-5):x+w+5]
            readings = button_labels(read_texts(self.ocr, [("zh-Hans-CN", 255 - line)]))
            for day in readings:
                if DAY_HEADING.fullmatch(day):
                    # With two cards the first border starts just 17 px below the gold letters.
                    cy = top + y + h + 11
                    clear = gray[cy-5:cy+6, cx-6:cx+7].max() < 95
                    return Scene("day_card", close=(cx, cy) if clear else None, day_heading=day)
        return None

    def daily_report(self, gray):
        title = locate(gray, self.templates["daily-report-title"], (65, 70, 367, 275), .87, lit=True)
        if title is None:
            return None
        prompt = self.templates["daily-report-continue"]
        hint = locate(gray, prompt, (95, 815, 337, 945), .86)
        if hint is not None and abs(hint[0] - title[0]) <= 24:
            # The dark space beside the hint is outside the report and its page controls.
            x, y = hint[0] - prompt.shape[1] // 2 - 16, hint[1] + 14
            if gray[y-5:y+6, x-6:x+7].max() < 65:
                return Scene("daily_report", close=(x, y))
        return Scene("daily_report")

    def grouped_rewards(self, frame, last_group=False):
        row, hsv, green = reward_row(frame)
        buttons = reward_button_boxes(green)
        if not buttons:
            return None
        multiple = has_gacha_results(frame)
        if multiple:
            paired, point = grouped_reward_target(self.ocr, row, hsv, green, buttons)
            if paired:
                return Scene("grouped_rewards", action_point=point)
        if len(buttons) != 1 or not (multiple or last_group):
            return None
        box, = buttons
        if box[2] - box[0] < .7 * row.shape[1]:
            return None
        color, contrast = line_options(self.ocr, reward_button_crops(row, hsv, box))
        labels = {normalized(text) for text, _ in chain.from_iterable((*color, *contrast)) if text.strip()}
        left, top, _, _ = REWARD_BUTTON_REGION
        offset = left + box[0], top + box[1]
        center = left + (box[0]+box[2])//2, top + (box[1]+box[3])//2
        mask = crop(green, box)
        if multiple and labels == {"再开一组"} and reward_label_point(color, contrast, "再开一组", mask, offset):
            progress = group_progress(self.ocr, row, box)
            return Scene("grouped_rewards", action_point=center if progress else None, group_progress=progress)
        # A final partial batch can contain just one character (e.g. 11 rewards).
        if last_group and labels in ({"确定"}, {"确认"}):
            icons = cv2.cvtColor(frame[100:700, 12:420], cv2.COLOR_BGR2HSV)
            glow = cv2.inRange(icons, (106, 80, 115), (162, 255, 255))
            if cv2.countNonZero(glow) >= 1500 and np.mean(icons[:, :, 2] < 120) > .5:
                # OCR can shift one pixel between reads of the same stationary button.
                label = reward_label_point(color, contrast, labels.pop(), mask, offset)
                return Scene("grouped_rewards", close=center if label else None)
        return None

    def detail_anchors(self, gray):
        back = self.anchor(gray, "detail-back", .86)
        if back and (roster := self.anchor(gray, "detail-roster", .86)) and 195 <= back[1] - roster[1] <= 425:
            return back, roster
        return None

    def is_faction_chat(self, frame, gray, layout):
        if locate(gray, self.templates["faction-notice"], layout.notice, lit=True):
            return True
        header = crop(frame, layout.header)
        # Lab separates lightness from color so saturated titles survive preprocessing.
        lab = cv2.cvtColor(header, cv2.COLOR_BGR2LAB).astype(np.float32)
        delta = lab - np.median(lab, axis=(0, 1))
        low, high = np.percentile(delta, (3, 97), axis=(0, 1))
        channels = np.maximum(delta * np.where(high >= -low, 1, -1), 0)
        chroma = np.abs(delta[:, :, 1:]).max(axis=2)
        crops = [("zh-Hans-CN", header)]
        for contrast in (*cv2.split(channels), chroma):
            strength = np.percentile(contrast, 99.7)
            if strength < 6:
                continue
            ink = np.clip(contrast * (255 / strength), 0, 255).astype(np.uint8)
            _, shape = cv2.threshold(ink, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            x, y, w, h = cv2.boundingRect(shape)
            text = 255 - ink[y:y+h, x:x+w]
            for padding in (7, 14):
                padded = cv2.copyMakeBorder(text, padding, padding, padding, padding,
                                            cv2.BORDER_CONSTANT, value=255)
                crops.append(("zh-Hans-CN", padded))
        if len(crops) == 1:
            return False
        return any(FACTION_TITLE.fullmatch(label) for label in button_labels(read_texts(self.ocr, crops)))

    def chat_channels(self, frame, gray, layout, native_frame):
        close = None
        if layout.close:
            close = locate(gray, self.templates["list-close"], layout.close, lit=True)
            # When collapsed, the visible rows below the megaphone are private contacts.
            expand = locate(gray, self.templates["chat-channels-collapsed"], (0, 0, 69, layout.bottom),
                            lit=True)
            if expand:
                return Scene("chat_channels", close=close, action_point=expand)
        left, top, right, _ = layout.sidebar
        sidebar = crop(frame, layout.sidebar)
        ink = button_ink(sidebar)
        rows = (np.count_nonzero(ink, axis=1) >= 5).astype(np.uint8)
        rows = cv2.morphologyEx(rows[:, None], cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8))[:, 0]
        bands = np.flatnonzero(np.diff(rows.astype(np.int8), prepend=0, append=0)).reshape(-1, 2)
        crops, positions = [], []
        for start, end in bands:
            if 8 <= end - start <= 25 and start > 1 and end < len(sidebar) - 1:
                center = int((start + end) // 2)
                first = len(crops)
                crops.extend(button_ocr_crops(sidebar[max(0, start - 4):end + 4]))
                if native_frame is not None and end - start <= 14 and 8 <= center < len(sidebar) - 8:
                    # Long alliance names lose strokes on the 432-wide reference canvas.
                    sx, sy = native_frame.shape[1] / SCREEN_SIZE[0], native_frame.shape[0] / SCREEN_SIZE[1]
                    y = top + center
                    label = native_frame[round((y-8)*sy):round((y+9)*sy), int(left*sx):round(right*sx)]
                    crops.append(("zh-Hans-CN", label))
                positions.append((top + center, first, len(crops)))
        texts = text_options(self.ocr, crops) if crops else []
        viewport, faction = [], []
        for y, first, last in positions:
            labels = set(button_labels(chain.from_iterable(texts[first:last]))) - {""}
            matches = {label for label in labels if FACTION_TITLE.fullmatch(label)}
            if labels:
                key = blake2s("\0".join(sorted(matches or labels)).encode(), digest_size=8).hexdigest()
                viewport.append((key, y))
            if matches:
                faction.append(((left + right) // 2, y))
        return Scene("chat_channels", close=close, viewport=tuple(viewport),
                     faction_channel=faction[0] if len(faction) == 1 else None)

    def list_anchor(self, gray, name):
        box = self.locate(gray, LIST_ANCHORS[name], self.list_templates[name], .82)
        return self.center(box) if box is not None else None

    @staticmethod
    def center(box):
        left, top, right, bottom = box
        return (left + right) // 2, (top + bottom) // 2

    @staticmethod
    def locate(gray, bounds, templates, threshold):
        left, top, right, bottom = bounds
        search = gray[top:bottom, left:right]
        best_score, box = threshold, None
        for template in templates:
            height, width = template.shape
            if height > search.shape[0] or width > search.shape[1]:
                continue
            _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED))
            if score >= best_score:
                best_score = score
                box = left + x, top + y, left + x + width, top + y + height
        return box

    def battle_result(self, frame, gray):
        return self._battle_result(frame, gray, self.detail_anchors(gray))

    def _battle_result(self, frame, gray, anchors):
        title = self.locate(gray, RESULT_ANCHORS["result-title"],
                            self.result_templates["result-title"], .83)
        rank = self.locate(gray, RESULT_ANCHORS["result-rank"],
                           self.result_templates["result-rank"], .83)
        partial_rank = rank is None and anchors is not None
        if partial_rank:
            rank = self.locate(gray, RESULT_ANCHORS["result-rank"], self.rank_suffixes, .83)
        if rank is None:
            return Scene("result_wait") if title is not None else None
        rank_x, rank_y = self.center(rank)
        if title is None:
            if anchors:
                return Scene("result_wait")
            confirm = self.result_confirmation_text(frame, frame.shape[1] // 2, rank_y)
            return Scene("result_wait") if confirm is not None else None
        title_x, title_y = self.center(title)
        if title_x - rank_x < 80 or not 215 <= rank_y - title_y <= 350:
            return Scene("result_wait")
        # A partial rank can only authorize the squad's back button, never a confirmation.
        if partial_rank:
            return Scene("result_covered", close=anchors[0])
        confirm = self.result_confirmation_text(frame, title_x, rank_y)
        if confirm is None:
            if anchors:
                return Scene("result_covered", close=anchors[0])
            return Scene("result_wait")
        return Scene("battle_result", close=self.center(confirm), confirm_text=confirm)

    def rally_failure(self, frame, gray):
        title = self.locate(gray, RESULT_ANCHORS["failure-title"],
                            self.result_templates["failure-title"], .82)
        if title is None:
            return None
        x, y = self.center(title)
        # On the shorter dialog the white body enters the wide crop and obscures the OCR mask.
        heading = crop(frame, (x - 72, y - 20, x + 72, y + 20))
        wide = crop(frame, (x - 87, y - 26, x + 83, y + 31))
        titles = button_labels(read_texts(self.ocr, button_ocr_crops(heading) + button_ocr_crops(wide)))
        if "总攻未完成" not in titles:
            # The map controls remain visible behind the modal. Do not navigate through it.
            return Scene("unknown")
        confirm = self.confirmation_text(frame, (x - 108, y + 175, x + 108, y + 307), x, (y + 184, y + 298))
        if confirm is None:
            return Scene("rally_failure_wait")
        return Scene("rally_failure", close=self.center(confirm), confirm_text=confirm)

    def result_confirmation_text(self, frame, title_x, rank_y):
        height, width = frame.shape[:2]
        left, top = max(0, title_x - 86), rank_y + 227
        right, bottom = min(width, title_x + 87), min(height, rank_y + 409)
        return self.confirmation_text(frame, (left, top, right, bottom), title_x,
                                      (rank_y + 242, rank_y + 393))

    def confirmation_text(self, frame, bounds, center_x, y_range):
        left, top, _, _ = bounds
        region = crop(frame, bounds)
        crops = [("zh-Hans-CN", region), ("zh-Hans-CN", 255 - button_ink(region))]
        for lines in chain.from_iterable(line_options(self.ocr, crops)):
            matches = []
            for text, (x1, y1, x2, y2) in lines:
                if button_labels((text,))[0] != "确定":
                    continue
                if not (0 <= x1 < x2 <= region.shape[1] and 0 <= y1 < y2 <= region.shape[0]):
                    continue
                box = (left + x1, top + y1, left + x2, top + y2)
                x, y = self.center(box)
                if abs(x - center_x) <= 35 and y_range[0] <= y <= y_range[1]:
                    matches.append(box)
            if matches and all(point_in_box(self.center(matches[0]), box) for box in matches):
                return matches[0]
        return None

    def matches_participate(self, button):
        shape = button_text_shape(button)
        expected = self.participate_text
        # Compare the whole glyph span so a numeral or another suffix fails.
        if shape is None or abs(shape.shape[1] - expected.shape[1]) > 5:
            return False
        shape = cv2.resize(shape, expected.shape[::-1], interpolation=cv2.INTER_LINEAR)
        # Smooth the normalized strokes so a small change in pixel sampling survives.
        shape = cv2.GaussianBlur(shape, (5, 5), 0)
        score = cv2.matchTemplate(shape, expected, cv2.TM_CCOEFF_NORMED)[0, 0]
        return score >= .85

    def rally_list(self, frame, gray, top, close, pending_list_key):
        # The pale strip down the left edge of each card follows the list as it scrolls.
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        end = close[1] - 22
        pale = cv2.inRange(crop(hsv, (29, top, 43, end)), (0, 0, 185), (179, 70, 255))
        solid = (np.count_nonzero(pale, axis=1) >= 9).astype(np.int8)
        bands = np.flatnonzero(np.diff(solid, prepend=0, append=0)).reshape(-1, 2) + top
        viewport, buttons, candidates, ignored = [], [], [], []
        for start, bottom in bands:
            if not 104 <= bottom - start <= 155:
                continue
            name = cv2.inRange(crop(hsv, (130, start + 9, 345, start + 35)),
                               (0, 0, 242), (179, 50, 255))
            tile = crop(gray, (30, bottom - 58, 109, bottom - 20))
            key = blake2s(name.tobytes() + (tile < 105).tobytes(), digest_size=8).hexdigest()
            key = f"list:{key}"
            viewport.append((key, int(bottom)))
            box = (283, bottom - 52, 389, bottom - 18)
            button = crop(frame, box)
            green = green_button(button)
            neutral = cv2.inRange(crop(hsv, box), (0, 0, 90), (179, 35, 205))
            gray_button = cv2.countNonZero(neutral) > .48 * neutral.size
            if green or gray_button and key == pending_list_key:
                candidates.append((key, (336, int(bottom) - 35), green, button))
                buttons.extend(button_ocr_crops(button))
            else:
                ignored.append((key, "灰色按钮不可参与" if gray_button else "按钮不可用或被遮挡"))

        invites, applied, uncertain = [], set(), set()
        texts = text_options(self.ocr, buttons) if buttons else []
        for index, (key, point, green, button) in enumerate(candidates):
            readings = button_labels(chain.from_iterable(texts[2 * index:2 * index + 2]))
            labels = set(readings) - {""}
            if green:
                eligible = labels & LIST_LABELS
                template = not eligible and self.matches_participate(button)
                submits = template or bool(eligible) and eligible <= LIST_APPLY_LABELS
                mixed_actions = bool(eligible & LIST_APPLY_LABELS) and not submits
                shape = button_text_shape(button) if submits and eligible == {"参与"} else None
                has_suffix = shape is not None and shape.shape[1] > self.participate_text.shape[1] + 5
                if not (mixed_actions or has_suffix) and button_status(readings, template, LIST_LABELS) == "eligible":
                    invites.append(Invite(key, point, submits))
                else:
                    uncertain.add(key)
                    ignored.append((key, button_skip_reason(readings)))
            elif button_status(readings, False, LIST_LABELS) == "applied":
                applied.add(key)
                ignored.append((key, "已申请或已参与"))
            else:
                ignored.append((key, button_skip_reason(readings)))
        return Scene("list", tuple(invites), frozenset(applied), close, tuple(viewport),
                     frozenset(uncertain), ignored=tuple(ignored))

    def detail_identity(self, frame, gray, roster):
        # In the normalized squad panel the first member's name is below the
        # roster heading. Exclude the map, countdown and other members' slots.
        left = max(0, roster[0] - self.templates["detail-roster"].shape[1] // 2)
        y = roster[1]
        # Keep the name and its baseline clear of the next row's moving avatar frames.
        label = gray[y+95:y+110, left:left+MEMBER_LABEL_WIDTH]
        ink = cv2.inRange(label, 0, 105)
        readable = .045 <= cv2.countNonZero(ink) / ink.size <= .62 and np.mean(label > 185) >= .18
        name = ink.tobytes() if readable else None
        # The white level digits on the left badge are independent of the timer.
        badge = button_ink(frame[y-49:y-20, left+4:left+56])
        x, top, w, h = cv2.boundingRect(badge)
        level = None
        if 4 <= w <= 36 and 8 <= h <= 22:
            digits = cv2.resize(badge[top:top+h, x:x+w], (24, 14), interpolation=cv2.INTER_AREA)
            level = int.from_bytes(np.packbits(digits >= 100).tobytes(), "big")
        return DetailKey(name, level) if name is not None or level is not None else None

    def detail(self, frame, gray, back, roster):
        left, top = max(66, back[0] + 25), back[1] - 34
        footer = (left, top, frame.shape[1], min(frame.shape[0], back[1] + 36))
        mask = green_mask(crop(frame, footer))
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        green = [(x, y, w, h) for x, y, w, h, area in stats[1:]
                 if w >= 100 and h >= 18 and area >= .48 * w * h]
        point = box = None
        if len(green) == 1:
            x, y, w, h = green[0]
            point = (left + x + w // 2, top + y + h // 2)
            box = (left + x, top + y, left + x + w, top + y + h)
            button = crop(frame, (left, max(top, top + y - 6), footer[2], top + y + h + 6))
        else:
            if self.anchor(gray, "detail-applied", .85, footer):
                return Scene("applied", close=back, detail_key=self.detail_identity(frame, gray, roster))
            button = crop(frame, footer)
        texts = read_texts(self.ocr, button_ocr_crops(button))
        # The small detail anchor locates the label. Verify the entire span before using it on its own.
        template = ("参与" not in button_labels(texts)
                    and self.anchor(gray, "detail-participate", .67, footer) is not None
                    and self.matches_participate(button))
        status = button_status(texts, template)
        if status == "detail" and box is not None:
            # A stray mark outside the green button can look like a single digit.
            # Re-read the entire button, including any fee suffix or currency text.
            labels = set(button_labels(texts)) - {""}
            if "参与" in labels and len(labels) == 2 and any(re.fullmatch(r"\d", label) for label in labels):
                inner = crop(frame, box)
                mask = green_mask(inner)
                outlines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                outline = max(outlines, key=cv2.contourArea)
                inside = cv2.drawContours(np.zeros_like(mask), [outline], -1, 255, cv2.FILLED)
                inner = cv2.bitwise_and(inner, inner, mask=inside)
                if self.matches_participate(inner):
                    texts = read_texts(self.ocr, button_ocr_crops(inner))
                    status = button_status(texts, False)
        kind = status if status != "eligible" or point is not None else "detail"
        key = self.detail_identity(frame, gray, roster)
        if kind == "eligible":
            # Stay inside the rounded button even if its edge shifts on the fresh frame.
            left, top, right, bottom = box
            inset = (bottom - top) // 4
            box = left + inset, top + inset, right - inset, bottom - inset
        return Scene(kind, close=back, detail_reason=button_skip_reason(texts) if kind == "detail" else "",
                     detail_key=key, action_point=point if kind == "eligible" else None,
                     participate_box=box if kind == "eligible" else None)

    def chat_unavailable_reasons(self, frame, rows):
        buttons = [crop(frame, (150, y + 75, 373, y + 105)) for _, y in rows]
        # Keep the white label separate from the light gray pattern on expired cards.
        crops = [variant for button in buttons for variant in button_ocr_crops(button, brightness=205)]
        texts = text_options(self.ocr, crops) if crops else []
        return tuple((key, button_skip_reason(chain.from_iterable(texts[index * 2:index * 2 + 2])))
                     for index, (key, _) in enumerate(rows))

    @staticmethod
    def chat_key(gray, y, layout):
        key = blake2s(digest_size=8)
        dx = layout.card_dx
        # Start at the sender label. The animated avatar frame reaches x=134 in full-screen chat.
        labels = (((148 + dx, y - 34, 333 + dx, y - 12), 145),
                  ((221 + dx, y - 58, 282 + dx, y - 40), 211))
        has_label = False
        for box, threshold in labels:
            if box[1] >= layout.top:
                shape = cv2.threshold(crop(gray, box), threshold, 255, cv2.THRESH_BINARY)[1]
                if 0 < cv2.countNonZero(shape) < shape.size:
                    key.update(shape.tobytes())
                    has_label = True
        if not has_label:
            tile = crop(gray, (225 + dx, y + 22, 348 + dx, y + 42))
            key.update(cv2.threshold(tile, 145, 255, cv2.THRESH_BINARY)[1].tobytes())
        return key.hexdigest()

    def invites(self, frame, gray, layout, unavailable):
        dx = layout.card_dx
        first, last = layout.top + 3, layout.bottom - 105
        template = self.templates["chat-rally"]
        search = crop(gray, (220 + dx, first, 356 + dx, last + template.shape[0]))
        scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
        rows = []
        while True:
            _, score, _, (_, top) = cv2.minMaxLoc(scores)
            if score < .78:
                break
            scores[max(0, top - 25):top + 26, :] = -1
            y = top + first
            if green_button(crop(frame, (165 + dx, y + 82, 357 + dx, y + 101))):
                rows.append(y)
            else:
                unavailable.append((self.chat_key(gray, y, layout), y))

        # Some rally tiers use different titles with the same chat-card layout.
        green_top = first + 78
        green = green_mask(crop(frame, (165 + dx, green_top, 357 + dx, layout.bottom)))
        solid = (np.count_nonzero(green, axis=1) > .72 * green.shape[1]).astype(np.int8)
        bands = np.flatnonzero(np.diff(solid, prepend=0, append=0)).reshape(-1, 2)
        other_rows = [int(top + green_top - 77) for top, bottom in bands if 15 <= bottom - top <= 38]
        other_rows = [y for y in other_rows if first + 4 <= y <= last and all(abs(y - known) > 14 for known in rows)]
        if other_rows:
            titles = text_options(self.ocr, [("zh-Hans-CN", crop(frame, (220 + dx, y - 6, 354 + dx, y + 23)))
                                             for y in other_rows])
            rows.extend(y for y, group in zip(other_rows, titles, strict=True)
                        if any(re.search(r"发起.{0,5}(?:总攻|特攻团)", re.sub(r"\s+", "", title)) for title in group))

        return tuple(Invite(self.chat_key(gray, y, layout), (274 + dx, y + 32))
                     for y in sorted(rows, reverse=True))
