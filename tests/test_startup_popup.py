# SPDX-License-Identifier: GPL-3.0-only
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from fisher.android_runtime import AndroidRuntime, android_config
from rally.vision import Scene as RallyScene
from rally.wave import Trip
from toolbox.android import PACKAGE
from toolbox.game import GameRecovery
from toolbox.popup import OKAY_BUTTON, WAVE_RANKING, WAVE_REWARDS, find_close_mark, find_popup_target
from toolbox.video import VideoFrame
from toolbox.wave import BEIJING, Run, Scene as WaveScene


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


def wave_ranking():
    path = Path(__file__).parent / "assets/wave-ranking-header.jpg"
    header = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    frame = np.zeros((960, 432, 3), np.uint8)
    frame[:header.shape[0]] = header
    return frame


def okay_dialog(x=124, y=868):
    frame = np.full((960, 432, 3), 35, np.uint8)
    path = Path(__file__).parent / "assets/popup-okay-button.png"
    button = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    h, w = button.shape[:2]
    frame[y:y+h, x:x+w] = button
    return frame


def wave_rewards():
    frame = np.full((960, 432, 3), 30, np.uint8)
    for x in (113, 315):
        cv2.circle(frame, (x, 428), 32, (185, 69, 151), -1)
    frame[851:901, 20:412] = (45, 211, 135)
    path = ICON.parents[1] / "home/wave-reward-confirm.png"
    text = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    frame[862:892, 187:245] = text[:, :, None]
    return frame


class CloseMarkTests(unittest.TestCase):
    def test_okay_tracks_the_labeled_button_instead_of_the_reward_layout(self):
        for x, y in ((124, 868), (32, 422)):
            frame = okay_dialog(x, y)
            for size in (SIZE, NATIVE, (270, 600), (248, 552)):
                with self.subTest(x=x, y=y, size=size):
                    label, point = find_popup_target(cv2.resize(frame, size), SIZE, in_activity=True)
                    self.assertEqual(label, OKAY_BUTTON)
                    self.assertAlmostEqual(point[0], x + 92, delta=2)
                    self.assertAlmostEqual(point[1], y + 32, delta=2)

    def test_duplicate_or_longer_okay_labels_do_not_authorize_a_click(self):
        frame = okay_dialog()
        frame[:700] = okay_dialog(30, 422)[:700]
        self.assertIsNone(find_popup_target(frame, SIZE, in_activity=True))
        frame = okay_dialog()
        frame[888:911, 260:265] = 240
        self.assertIsNone(find_popup_target(frame, SIZE, in_activity=True))

    def test_rank_can_change_but_title_band_and_clear_space_are_required(self):
        frame = wave_ranking()
        frame[238:278, 185:247] = 42
        for size in (SIZE, NATIVE, (270, 600)):
            with self.subTest(size=size):
                label, point = find_popup_target(cv2.resize(frame, size), NATIVE)
                self.assertEqual(label, WAVE_RANKING)
                self.assertLessEqual(abs(point[0]-540) + abs(point[1]-492), 4)
        for top, bottom, left, right in ((75, 180, 50, 360), (230, 290, 0, 432), (185, 209, 198, 232)):
            changed = frame.copy()
            changed[top:bottom, left:right] = 180
            self.assertIsNone(find_popup_target(changed, SIZE))

    def test_short_ranking_subtitle_also_identifies_the_dimmed_reward_backdrop(self):
        rank = wave_ranking()
        rank[148:175, 55:375] = 45
        rank[153:168, 180:252] = 240
        self.assertEqual(find_popup_target(rank, SIZE), (WAVE_RANKING, (216, 197)))
        reward = wave_rewards()
        reward[:320] = cv2.GaussianBlur(rank[:320], (13, 13), 0) // 4
        self.assertEqual(find_popup_target(reward, SIZE), (WAVE_REWARDS, (216, 877)))
        reward[75:148] = 30
        self.assertIsNone(find_popup_target(reward, SIZE))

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

    def test_fast_settlement_handles_two_dialogs_without_the_normal_delay(self):
        first, second = dialog(), dialog((216, 824))
        for frame, now in ((first, 0), (first, .08), (second, .17), (second, .46)):
            self.device.screenshot.return_value = cv2.resize(frame, NATIVE)
            self.game.startup_popup(frame, NATIVE, now, self.allowed, in_activity=False, quick=True)
        self.assertEqual(self.clicks, [find_close_mark(frame, NATIVE) for frame in (first, second)])
        self.device.screenshot.assert_called_with(NATIVE, fast=True)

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

    def test_okay_after_restart_and_during_activity_requires_a_fresh_match(self):
        frame = okay_dialog()
        self.step(frame, .5)
        self.game.update("android.home", 1, self.allowed, self.exited)
        self.game.update("android.home", 3, self.allowed, self.exited)
        self.device.launch_game.assert_called_once()
        self.game.update(PACKAGE, 4, self.allowed, self.exited)
        self.device.screenshot.return_value = frame
        self.assertIn("核对", self.step(frame, 4))
        self.assertIn(OKAY_BUTTON, self.step(frame, 4.3))
        self.assertEqual(len(self.clicks), 1)
        self.step(frame, 6, active_page=True)
        self.device.screenshot.return_value = okay_dialog(30, 422)
        self.step(frame, 6.3, active_page=True)
        self.assertEqual(len(self.clicks), 1)
        self.device.screenshot.return_value = frame
        self.step(frame, 8, active_page=True)
        self.step(frame, 8.3, active_page=True)
        self.assertEqual(len(self.clicks), 2)

    def test_wave_rank_reveal_never_authorizes_a_tap_even_during_recheck(self):
        rank = wave_ranking()
        reveal = rank.copy()
        cv2.circle(reveal, (216, 260), 59, (255, 255, 255), -1)
        self.assertIn("动画", self.step(reveal, 1))
        self.assertIn("动画", self.step(reveal, 2))
        self.device.screenshot.return_value = reveal
        self.step(rank, 3)
        self.step(rank, 4)
        self.assertFalse(self.clicks)
        self.device.screenshot.return_value = rank
        self.step(rank, 6)
        self.step(rank, 7)
        self.assertEqual(self.clicks, [(540, 492)])

    def test_common_handler_closes_wave_ranking_and_rewards_on_activity_screens(self):
        rank, reward = wave_ranking(), wave_rewards()
        self.assertIsNone(self.step(reward, 2, active_page=True))
        self.device.screenshot.return_value = reward
        self.assertIn(WAVE_RANKING, self.step(rank, 4, active_page=True))
        self.step(rank, 4.3, active_page=True)
        self.assertEqual(self.clicks, [])
        self.device.screenshot.return_value = rank
        self.step(rank, 6, active_page=True)
        self.step(rank, 6.3, active_page=True)
        self.assertEqual(self.clicks, [(540, 492)])
        self.assertIsNone(self.step(dialog(), 7, active_page=True))
        self.device.screenshot.return_value = reward
        self.assertIn(WAVE_REWARDS, self.step(reward, 8, active_page=True))
        self.assertIn(WAVE_REWARDS, self.step(reward, 8.3, active_page=True))
        self.assertEqual(self.clicks, [(540, 492), (540, 2192)])
        changed = reward.copy()
        changed[340:535] = 30
        self.assertIsNone(self.step(changed, 9, active_page=True))
        self.step(reward, 10)
        self.step(reward, 10.4)
        self.assertEqual(self.clicks[-2:], [(540, 2192), (540, 2192)])
        self.assertIsNone(self.step(reward, 12))

    def test_wave_reward_popup_can_be_closed_without_seeing_the_ranking_first(self):
        reward = wave_rewards()
        backdrop = cv2.GaussianBlur(wave_ranking()[:320], (13, 13), 0)
        reward[:320] = cv2.convertScaleAbs(backdrop, alpha=.25)
        self.device.screenshot.return_value = cv2.resize(reward, NATIVE)
        self.assertIsNone(find_popup_target(wave_rewards(), SIZE, allow_close_mark=False))
        self.assertIn(WAVE_REWARDS, self.game.startup_popup(
            reward, NATIVE, 1, self.allowed, in_activity=True, allow_close_mark=False,
        ))
        self.assertEqual(self.clicks, [])
        self.assertIn(WAVE_REWARDS, self.game.startup_popup(
            reward, NATIVE, 2, self.allowed, in_activity=True, allow_close_mark=False,
        ))
        self.assertEqual(self.clicks, [(540, 2192)])

    def test_rally_to_wave_closes_old_rewards_before_opening_the_wave_entrance(self):
        slot = datetime(2026, 12, 8, 9, tzinfo=BEIJING)
        with TemporaryDirectory() as directory:
            log = Mock()
            ledger = Path(directory) / "wave-slots.json"
            trip = Trip(self.device, ledger, log, clock=lambda: slot)
            trip.run = Run(ledger, "test-device", log)
            trip.detector = Mock()
            trip.detector.read.return_value = WaveScene("camp", (38, 126))
            trip.configure(True)
            home = RallyScene("home")

            def switch(frame, tick):
                self.device.screenshot.return_value = cv2.resize(frame, NATIVE)
                return trip.step(frame, NATIVE, tick, home.kind, lambda _: home, self.allowed,
                                 safe=True, handle_popup=self.game.startup_popup)

            ranking, reward = wave_ranking(), wave_rewards()
            camp = np.zeros_like(reward)
            self.step(camp, 0, active_page=True)
            for frame, label, tick in ((ranking, WAVE_RANKING, 1), (reward, WAVE_REWARDS, 3)):
                self.assertIn(label, switch(frame, tick))
                self.assertIn(label, switch(frame, tick + .3))
                self.assertFalse(trip.active)
            self.assertEqual(self.clicks, [(540, 492), (540, 2192)])

            switch(camp, 5)
            self.assertEqual(len(self.clicks), 2)
            switch(camp, 5.3)
            self.assertEqual(self.clicks, [(540, 492), (540, 2192), (95, 315)])

    def test_wave_prizes_outside_the_middle_row_need_the_ranking_backdrop(self):
        reward = wave_rewards()
        reward[330:535] = 30
        cv2.circle(reward, (216, 600), 36, (30, 190, 235), -1)
        self.assertIsNone(find_popup_target(reward, SIZE, after_wave_ranking=True))
        reward[:320] = cv2.GaussianBlur(wave_ranking()[:320], (13, 13), 0) // 4
        self.assertEqual(find_popup_target(reward, SIZE), (WAVE_REWARDS, (216, 877)))
        for top, bottom, left, right in ((540, 660, 150, 280), (851, 901, 20, 130), (851, 901, 180, 250)):
            changed = reward.copy()
            changed[top:bottom, left:right] = 30
            self.assertIsNone(find_popup_target(changed, SIZE))

    def test_close_mark_can_be_reenabled_during_return_to_camp(self):
        reward = dialog()
        self.step(reward, 1, active_page=True)
        self.assertIsNone(self.step(reward, 2))
        self.device.screenshot.return_value = cv2.resize(reward, NATIVE)
        for tick in (3, 4):
            self.game.startup_popup(reward, NATIVE, tick, self.allowed, in_activity=False, allow_close_mark=True)
        self.assertEqual(self.clicks, [find_close_mark(reward, NATIVE)])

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
