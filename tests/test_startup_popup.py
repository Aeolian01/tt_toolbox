# SPDX-License-Identifier: GPL-3.0-only
from pathlib import Path
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from fisher.android_runtime import AndroidRuntime, android_config
from toolbox.android import PACKAGE
from toolbox.game import GameRecovery
from toolbox.popup import find_close_mark
from toolbox.video import VideoFrame


SIZE = (432, 960)
NATIVE = (1080, 2400)
ICON = Path(__file__).resolve().parents[1] / "assets/rally/list-close.png"


def dialog(center=(389, 157)):
    frame = np.full((960, 432, 3), 82, np.uint8)
    icon = cv2.imdecode(np.frombuffer(ICON.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    h, w = icon.shape[:2]
    x, y = center[0] - w // 2, center[1] - h // 2
    frame[y:y+h, x:x+w] = icon
    return frame


class CloseMarkTests(unittest.TestCase):
    def test_game_icon_at_different_positions_and_resolutions(self):
        for center in ((389, 157), (216, 824)):
            frame = dialog(center)
            for size in (SIZE, NATIVE, (270, 600)):
                with self.subTest(center=center, size=size):
                    x, y = find_close_mark(cv2.resize(frame, size), NATIVE)
                    self.assertAlmostEqual(x, center[0] * 2.5, delta=4)
                    self.assertAlmostEqual(y, center[1] * 2.5, delta=4)

    def test_dark_cross_on_light_panel(self):
        frame = np.full((960, 432, 3), 230, np.uint8)
        cv2.line(frame, (362, 155), (382, 175), (30, 30, 30), 4)
        cv2.line(frame, (382, 155), (362, 175), (30, 30, 30), 4)
        self.assertEqual(find_close_mark(frame, SIZE), (372, 165))

    def test_footer_quantity_and_other_glyphs_are_ignored(self):
        footer = dialog((216, 932))
        footer[902:, :185] = footer[902:, 248:] = 27
        self.assertIsNone(find_close_mark(footer, SIZE))
        count = dialog()
        cv2.putText(count, "2", (405, 167), cv2.FONT_HERSHEY_SIMPLEX, .73, (255, 255, 255), 3)
        self.assertIsNone(find_close_mark(count, SIZE))
        buttons = np.full_like(count, 45)
        cv2.drawMarker(buttons, (380, 150), (255, 255, 255), cv2.MARKER_CROSS, 24, 5)
        cv2.polylines(buttons, [np.array([(195, 810), (204, 819), (217, 802)])], False, (255, 255, 255), 4)
        self.assertIsNone(find_close_mark(buttons, SIZE))

    def test_two_visible_marks_are_ambiguous(self):
        frame = dialog()
        frame[600:] = dialog((216, 824))[600:]
        self.assertIsNone(find_close_mark(frame, SIZE))


class StartupPopupTests(unittest.TestCase):
    def setUp(self):
        self.device = Mock(launcher_package="android.home")
        self.device.foreground.return_value = True
        self.device.game_running.return_value = False
        self.allowed = Mock(return_value=True)
        self.exited = Mock()
        self.game = GameRecovery(self.device)
        self.game.update(PACKAGE, 0, self.allowed, self.exited)
        self.clicks = []

        def tap(point, cancelled, guard):
            if not cancelled() and guard() and not cancelled():
                self.clicks.append(point)
                return True
            return False

        self.device.tap.side_effect = tap

    def step(self, frame, now, *, active_page=False):
        return self.game.startup_popup(frame, NATIVE, now, self.allowed, in_activity=active_page)

    def test_relaunch_handles_stacked_dialogs_and_returns_to_activity(self):
        first, second = dialog(), dialog((216, 824))
        self.assertIsNone(self.step(first, .5, active_page=True))
        self.game.update("android.home", 1, self.allowed, self.exited)
        self.game.update("android.home", 3, self.allowed, self.exited)
        self.exited.assert_called_once()
        self.device.launch_game.assert_called_once()
        self.game.update(PACKAGE, 5, self.allowed, self.exited)
        for frame, now in ((first, 5), (first, 5.3), (first, 5.6), (second, 6), (second, 7)):
            self.device.screenshot.return_value = cv2.resize(frame, NATIVE)
            self.step(frame, now)
        self.assertEqual(self.clicks, [find_close_mark(frame, NATIVE) for frame in (first, second)])
        self.assertIsNone(self.step(second, 9, active_page=True))
        self.assertIsNone(self.step(second, 10))
        self.assertEqual(len(self.clicks), 2)

    def test_changed_fresh_frame_or_focus_cancels_the_click(self):
        frame, moved = dialog(), dialog((216, 824))
        self.step(frame, 1)
        self.device.screenshot.return_value = moved
        self.step(frame, 2)
        self.assertEqual(self.clicks, [])
        self.device.foreground.side_effect = [True, False]
        self.step(moved, 4)
        self.step(moved, 5)
        self.assertEqual(self.clicks, [])

    def test_fishing_can_start_from_a_popup_before_the_home_screen(self):
        runtime = AndroidRuntime(self.device, android_config(dry_run=False))
        runtime.focus = (True, 12)
        runtime.size = NATIVE
        runtime.frame = VideoFrame(dialog(), 12, 1)
        runtime.command("start")
        runtime._commands(12)
        self.assertTrue(runtime.active)
        self.device.tap.assert_not_called()

    def test_observation_pause_and_reconnect_require_new_evidence(self):
        frame = dialog()
        self.allowed.return_value = False
        self.step(frame, 1)
        self.step(frame, 2)
        self.device.tap.assert_not_called()
        self.allowed.return_value = True
        self.step(frame, 3)
        self.game.connection_lost()
        self.game.update(PACKAGE, 4, self.allowed, self.exited)
        self.step(frame, 4)
        self.device.tap.assert_not_called()

        def pause_on_capture(_):
            self.allowed.return_value = False
            return frame

        self.device.screenshot.side_effect = pause_on_capture
        self.step(frame, 5)
        self.assertEqual(self.clicks, [])
