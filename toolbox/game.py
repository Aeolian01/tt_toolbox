# SPDX-License-Identifier: GPL-3.0-only
"""Recover the game process after a confirmed exit to the Android launcher."""
from .android import PACKAGE


EXIT_GRACE = 1.5
RECENT_GAME_FOCUS = 8
RELAUNCH_INTERVAL = 15
WAIT_FOR_GAME = "等待游戏回到前台。"


class GameRecovery:
    def __init__(self, device):
        self.device = device
        self.reset()

    def reset(self):
        self.last_focus = None
        self.missing_since = None
        self.interrupted = False
        self.recovering = False
        self.next_launch = 0.

    def connection_lost(self):
        if self.last_focus is not None:
            self.interrupted = True
            self.missing_since = None

    def update(self, focus, now, allowed, game_exited):
        if not allowed():
            self.reset()
            return None if focus == PACKAGE else WAIT_FOR_GAME
        if focus == PACKAGE:
            self.last_focus = now
            self.missing_since = None
            self.recovering = self.interrupted = False
            return None
        recent = self.last_focus is not None and now - self.last_focus <= RECENT_GAME_FOCUS
        if not (self.recovering or self.interrupted or recent or self.missing_since is not None):
            return WAIT_FOR_GAME
        if not focus or focus != self.device.launcher_package:
            self.missing_since = None
            if focus and focus not in {"android", "com.android.systemui"}:
                self.reset()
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
