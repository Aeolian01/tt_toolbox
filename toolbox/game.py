# SPDX-License-Identifier: GPL-3.0-only
"""Recover the game process after a confirmed exit to the Android launcher."""
from math import dist

from .android import PACKAGE
from .popup import find_close_mark


EXIT_GRACE = 1.5
RECENT_GAME_FOCUS = 8
RELAUNCH_INTERVAL = 15
WAIT_FOR_GAME = "等待游戏回到前台。"


class GameRecovery:
    def __init__(self, device):
        self.device = device
        self.reset()

    def reset(self, *, check_popups=True):
        self.last_focus = None
        self.missing_since = None
        self.interrupted = False
        self.recovering = False
        self.next_launch = 0.
        self.check_popups = check_popups
        self.previous_mark = None
        self.next_close = 0.

    def connection_lost(self):
        self.previous_mark = None
        if self.last_focus is not None:
            self.interrupted = True
            self.missing_since = None

    def update(self, focus, now, allowed, game_exited):
        if not allowed():
            self.reset()
            return None if focus == PACKAGE else WAIT_FOR_GAME
        if focus == PACKAGE:
            if self.recovering or self.interrupted:
                self.check_popups = True
                self.previous_mark = None
                self.next_close = 0.
            self.last_focus = now
            self.missing_since = None
            self.recovering = self.interrupted = False
            return None
        self.previous_mark = None
        recent = self.last_focus is not None and now - self.last_focus <= RECENT_GAME_FOCUS
        if not (self.recovering or self.interrupted or recent or self.missing_since is not None):
            return WAIT_FOR_GAME
        if not focus or focus != self.device.launcher_package:
            self.missing_since = None
            if focus and focus not in {"android", "com.android.systemui"}:
                self.reset(check_popups=self.check_popups)
            return WAIT_FOR_GAME
        if self.device.game_running():
            self.missing_since = None
            return "等待游戏启动。" if self.recovering else WAIT_FOR_GAME
        if self.missing_since is None:
            self.missing_since = now
        if now - self.missing_since < EXIT_GRACE:
            return "正在核对游戏是否已退出。"
        if not allowed():
            return WAIT_FOR_GAME
        if not self.recovering:
            game_exited(now)
            self.recovering = True
            self.interrupted = False
        if now < self.next_launch:
            return "等待再次打开游戏。"
        self.next_launch = now + RELAUNCH_INTERVAL
        launched = self.device.launch_game(lambda: not allowed())
        return "游戏已退出，正在重新打开。" if launched else "正在重新核对安卓桌面。"

    def startup_popup(self, image, size, now, allowed, *, in_activity):
        if in_activity:
            self.check_popups = False
        if not self.check_popups or not allowed():
            self.previous_mark = None
            return None
        mark = find_close_mark(image, size)
        previous, self.previous_mark = self.previous_mark, mark
        if mark is None:
            return None
        tolerance = 5 * size[0] / 432
        if now < self.next_close:
            return "等待弹窗关闭。"
        if previous is None or dist(mark, previous) > tolerance:
            return "正在核对弹窗关闭键 ×。"

        def guard():
            if not allowed() or not self.device.foreground():
                return False
            fresh = find_close_mark(self.device.screenshot(size), size)
            return (fresh is not None and dist(mark, fresh) <= tolerance
                    and allowed() and self.device.foreground())

        self.previous_mark = None
        self.next_close = now + 1.5
        try:
            if self.device.tap(mark, lambda: not allowed(), guard):
                return "已点击弹窗关闭键 ×，正在重新识别画面。"
        except OSError:
            pass  # The game may already have received the tap.
        return "弹窗操作未确认，正在重新识别画面。"
