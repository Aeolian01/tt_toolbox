# SPDX-License-Identifier: GPL-3.0-only
"""Recover the game process after a confirmed exit to the Android launcher."""
from math import dist

from .android import PACKAGE
from .popup import WAVE_RANKING, WAVE_REWARDS, find_popup_target


EXIT_GRACE = 1.5
RECENT_GAME_FOCUS = 8
RELAUNCH_INTERVAL = 15
FAST_POPUP_RETRY = .35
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
        self.framework_restarted = False
        self.next_launch = 0.
        self.check_popups = check_popups
        self.previous_target = None
        self.next_close = 0.
        self.wave_rewards_until = 0.

    def connection_lost(self):
        self.previous_target = None
        self.wave_rewards_until = 0.
        if self.last_focus is not None:
            self.interrupted = True
            self.missing_since = None

    def update(self, focus, now, allowed, game_exited):
        if not allowed():
            self.reset()
            return None if focus == PACKAGE else WAIT_FOR_GAME
        if self.framework_restarted:
            game_exited(now)
            self.framework_restarted = False
            self.recovering = True
        if focus == PACKAGE:
            if self.recovering or self.interrupted:
                self.check_popups = True
                self.previous_target = None
                self.next_close = 0.
            self.last_focus = now
            self.missing_since = None
            self.recovering = self.interrupted = False
            return None
        self.previous_target = None
        self.wave_rewards_until = 0.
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

    def startup_popup(self, image, size, now, allowed, *, in_activity, handled_by_activity=False, quick=False,
                      allow_close_mark=None):
        if in_activity:
            self.check_popups = False
        if handled_by_activity or not allowed():
            self.previous_target = None
            self.wave_rewards_until = 0.
            return None

        close_marks = self.check_popups if allow_close_mark is None else allow_close_mark

        def find_target(frame):
            return find_popup_target(frame, size, allow_close_mark=close_marks,
                                     after_wave_ranking=now < self.wave_rewards_until, in_activity=in_activity)

        target = find_target(image)
        previous, self.previous_target = self.previous_target, target
        if target is None:
            return None
        label, point = target
        if point is None:
            self.previous_target = None
            return "等待臭潮排名奖励动画结束。"
        tolerance = 5 * size[0] / 432

        def matches(other):
            return (other is not None and other[0] == label and other[1] is not None
                    and dist(point, other[1]) <= tolerance)

        if now < self.next_close:
            return "等待弹窗关闭。"
        if not matches(previous):
            return f"正在核对{label}。"

        def guard():
            if not allowed() or not self.device.foreground():
                return False
            fresh = find_target(self.device.screenshot(size, fast=True) if quick else self.device.screenshot(size))
            return matches(fresh) and allowed() and self.device.foreground()

        self.previous_target = None
        self.next_close = now + (FAST_POPUP_RETRY if quick else 1.5)
        try:
            if self.device.tap(point, lambda: not allowed(), guard):
                if label == WAVE_RANKING:
                    self.wave_rewards_until = now + 30
                elif label == WAVE_REWARDS:
                    # A delivered tap can miss during the reward animation. Allow a checked retry.
                    self.wave_rewards_until = min(self.wave_rewards_until, now + 3)
                else:
                    self.wave_rewards_until = 0.
                return f"已点击{label}，正在重新识别画面。"
        except OSError:
            pass  # The game may already have received the tap.
        return "弹窗操作未确认，正在重新识别画面。"
