# SPDX-License-Identifier: GPL-3.0-only
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from fisher.android import AndroidDetector
from fisher.android_runtime import AndroidRuntime, android_config
from fisher.bait import BaitReader, BaitSession, BaitView
from fisher.config import ROOT
from fisher.controller import Decision
from fisher.vision import read_image
from toolbox.local import load_settings, setting_values, write_json
from toolbox.modes import fishing_config
from toolbox.video import VideoFrame


FIELD = BaitView(7, 13, (500, 295), None, False, False)
MENU = replace(FIELD, menu=True, use=(441, 140))
EMPTY = replace(FIELD, stock=None, bag=None, empty_slot=True)


class BaitVisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = read_image(ROOT/"tests/assets/fish-bait-menu.png")
        cls.reader = BaitReader()
        cls.addClassCleanup(cls.reader.close)

    def test_untimed_level_waits_for_upgrade_tip_to_clear_before_opening_bag(self):
        hud = read_image(ROOT/"tests/assets/fish-bait-upgrade-hud.png")
        original = np.full((993, 447, 3), (222, 207, 135), np.uint8)
        original[-len(hud):] = hud
        # Replay the same scene after the tip clears, using the uncovered control from the menu fixture.
        clear = cv2.resize(original, (560, 1244))
        reference = cv2.resize(self.frame, (560, 1244))[-540:]
        clear[-540:][260:360, 247:553] = reference[259:359, 243:549]
        detector = AndroidDetector(ROOT/"assets/templates")
        for size in ((447, 993), (432, 960), (1080, 2400)):
            with self.subTest(size=size):
                frame = cv2.resize(original, size)
                r = AndroidRuntime(Mock(), android_config(auto_bait=True))
                r.size = size
                r.scene = detector.detect(frame)
                self.assertEqual(r.scene.observation.state, "IDLE")
                r.bait_reader = self.reader
                r.controller.cast_count = 1
                r.active = True
                r.cancel.clear()
                r.focus = True, 100.
                for n, t in enumerate((90., 90.1, 90.5, 90.7, 99.9)):
                    r.frame = VideoFrame(frame, t, n)
                    decision = r.fishing_step(t, t)
                    self.assertIsNone(decision.action)
                self.assertIn("等待提示气泡消失", decision.reason)
                self.assertEqual((r.bait_view.level, r.bait_view.stock, r.bait_view.empty_slot), (3, None, False))
                self.assertIsNone(r.bait_view.point("BAIT_OPEN"))
                r.device.tap.assert_not_called()
                frame = cv2.resize(clear, size)
                r.scene = detector.detect(frame)
                r.frame = VideoFrame(frame, 100., 5)
                decision = r.fishing_step(100., 100.)
                self.assertEqual((r.bait_view.level, r.bait_view.stock, r.bait_view.bag_covered), (3, 13, False))
                self.assertEqual(decision.action, "BAIT_OPEN")
                with patch("fisher.android_runtime.time.perf_counter", return_value=100.):
                    self.assertTrue(r.dispatch(decision))
                x, y = r.device.tap.call_args.args[0]
                self.assertAlmostEqual(x * 447 / size[0], 402, delta=1)
                self.assertAlmostEqual(y * 993 / size[1], 798, delta=1)

    def test_menu_stock_and_level_follow_the_icons_when_shifted(self):
        shifted = cv2.warpAffine(self.frame, np.float32([[1, 0, 3], [0, 1, 1]]), self.frame.shape[1::-1])
        view = self.reader.read(shifted)
        self.assertEqual((view.level, view.stock, view.menu), (8, 13, True))

    def test_compressed_video_can_open_and_use_bait_with_or_without_readable_digits(self):
        frame = np.full((960, 432, 3), (222, 207, 135), np.uint8)
        for stock, level, action in ((37, 4, "BAIT_OPEN"), (38, 8, "BAIT_USE")):
            with self.subTest(stock=stock):
                hud = read_image(ROOT/f"tests/assets/fish-bait-{stock}-hud.png")
                frame[-len(hud):] = hud
                view = self.reader.read(frame)
                self.assertEqual((view.stock, view.level), (stock, level))
                session = BaitSession()
                self.assertEqual(session.step(view, 8, 0., before_first_cast=True).action, action)

                frame[792:810, 369:402] = 15
                hidden = self.reader.read(frame)
                self.assertIsNotNone(hidden.bag)
                self.assertIsNone(hidden.stock)
                decision = session.step(hidden, 8, 9., before_first_cast=True)
                self.assertEqual(decision.action, action)
                self.assertEqual(hidden.point(action), view.point(action))

    def test_real_menu_and_limit_at_video_and_native_sizes(self):
        for w, h in ((432, 960), (1080, 2400)):
            frame = cv2.resize(self.frame, (w, h))
            self.assertEqual(AndroidDetector(ROOT/"assets/templates").detect(frame).observation.state, "IDLE")
            view = self.reader.read(frame)
            self.assertEqual((view.level, view.stock, view.menu, view.capped), (8, 13, True, True))
            self.assertIsNone(view.point("BAIT_USE"))
            frame[:h//4] = (220, 205, 135)
            view = self.reader.read(frame)
            self.assertFalse(view.capped)
            self.assertEqual(view.point("BAIT_USE"), (441, 140))

    def test_empty_water_requires_visible_guide_and_absent_timer(self):
        frame = cv2.resize(self.frame, (560, 1244))
        hud = frame[-540:]
        hud[264:348, 18:101] = (222, 207, 135)
        self.assertEqual(self.reader.read(frame).level, 0)
        hud[303:331, 22:94] = (38, 132, 82)
        self.assertEqual(self.reader.read(frame).level, 0)
        hud[323:342, 30:82] = 12
        self.assertIsNone(self.reader.read(frame).level)
        hud[264:422, 18:101] = (222, 207, 135)
        self.assertIsNone(self.reader.read(frame).level)

    def test_empty_bag_slot_requires_visible_reward_and_background_in_both_regions(self):
        frame = cv2.resize(self.frame, (560, 1244))
        hud = frame[-540:]
        hud[420:441, 478:523] = cv2.cvtColor(self.reader.templates["fish-reward"], cv2.COLOR_GRAY2BGR)
        self.assertFalse(self.reader.read(frame).empty_slot)
        water = (222, 207, 135)
        hud[260:321, 454:549] = water
        self.assertFalse(self.reader.read(frame).empty_slot)  # Quantity label still visible.
        hud[321:351, 454:549] = (38, 132, 82)
        view = self.reader.read(frame)
        self.assertTrue(view.empty_slot)
        self.assertIsNone(view.stock)
        hud[281:314, 462:535] = 245  # Tooltip covers the bag.
        self.assertFalse(self.reader.read(frame).empty_slot)
        hud[281:314, 462:535] = water
        hud[408:452, 465:536] = water
        self.assertFalse(self.reader.read(frame).empty_slot)

    def test_visible_bag_without_green_button_cannot_authorize_use(self):
        frame = cv2.resize(self.frame, (560, 1244))
        frame[:len(frame)//4] = (220, 205, 135)
        hud = frame[-540:]
        hud[300:316, 35:80] = (12, 10, 220)
        hud[332:342, 503:521] = (12, 10, 220)
        hud[110:166, 356:530] = (12, 190, 220)
        view = self.reader.read(frame)
        self.assertEqual((view.level, view.stock, view.menu, view.use), (None, None, True, None))
        self.assertIsNotNone(view.bag)
        self.assertFalse(view.capped)
        self.assertIsNone(view.point("BAIT_USE"))


class BaitFlowTests(unittest.TestCase):
    def test_tip_returning_after_opening_bag_blocks_use_until_clear(self):
        s = BaitSession()
        self.assertEqual(s.step(FIELD, 8, 0., before_first_cast=True).action, "BAIT_OPEN")
        s.commit("BAIT_OPEN", FIELD, 0.)
        covered = replace(MENU, bag_covered=True)
        for t in (.5, 10.):
            self.assertIsNone(covered.point("BAIT_USE"))
            self.assertIsNone(s.step(covered, 8, t).action)
        self.assertIsNone(s.step(replace(MENU, bag=None, stock=None), 8, 10.1).action)
        self.assertEqual(s.step(replace(MENU, stock=None), 8, 10.2).action, "BAIT_USE")

    def test_luck_drops_after_reaching_limit_below_threshold(self):
        s = BaitSession()
        s.step(MENU, 8, 0., before_first_cast=True)
        s.commit("BAIT_USE", MENU, 0.)
        s.step(replace(MENU, capped=True), 8, .5)
        s.step(FIELD, 8, .8)
        low = replace(FIELD, level=3)
        for view, t in ((FIELD, 4.), (low, 4.1), (FIELD, 4.2), (low, 4.3)):
            decision = s.step(view, 8, t)
            self.assertFalse(decision and decision.action)
        self.assertEqual(s.step(low, 8, 4.4).action, "BAIT_OPEN")

    def test_first_cast_requires_bait_even_with_high_or_unreadable_luck(self):
        for level in (8, 12, None):
            with self.subTest(level=level):
                runtime = AndroidRuntime(Mock(), android_config(auto_bait=True))
                frame = read_image(ROOT/"tests/assets/fish-bait-menu.png")
                runtime.scene = AndroidDetector(ROOT/"assets/templates").detect(frame)
                runtime.frame = VideoFrame(frame, 0., 1)
                runtime.bait_reader = Mock()
                runtime.bait_reader.read.return_value = replace(FIELD, level=level)
                cast = Decision("CAST")
                self.assertEqual(runtime.before_cast(cast, 0.).action, "BAIT_OPEN")
                runtime.bait_reader.read.return_value = replace(MENU, level=level)
                use = runtime.before_cast(cast, .5)
                self.assertEqual(use.action, "BAIT_USE")
                runtime.bait.commit(use.action, runtime.bait_view, .5)
                self.assertIsNone(runtime.before_cast(cast, 4.).action)
                runtime.bait_reader.read.return_value = replace(FIELD, level=level, capped=True)
                self.assertIsNone(runtime.before_cast(cast, 4.5).action)
                self.assertTrue(runtime.bait.initial_done)
                runtime.bait_reader.read.return_value = replace(FIELD, level=level)
                self.assertEqual(runtime.before_cast(cast, 5.).action, "CAST")
                runtime.command("new")
                runtime._commands(6.)
                self.assertEqual(runtime.before_cast(cast, 6.).action, "BAIT_OPEN")

    def test_first_cast_waits_for_confirmed_empty_slot_and_observing_keeps_it_pending(self):
        s = BaitSession()
        unknown = replace(FIELD, level=None, bag=None, stock=None)
        self.assertIn("仅观察", s.step(unknown, 8, 0., observe=True, before_first_cast=True).reason)
        self.assertFalse(s.initial_done)
        self.assertIsNone(s.step(unknown, 8, .1, before_first_cast=True).action)
        empty = replace(unknown, empty_slot=True)
        self.assertIsNone(s.step(empty, 8, .2, before_first_cast=True).action)
        self.assertFalse(s.initial_done)
        self.assertIn("用完", s.step(empty, 8, .3, before_first_cast=True).reason)
        self.assertTrue(s.initial_done)
        self.assertIsNone(s.step(empty, 8, .4, before_first_cast=True))

    def test_complete_batch_waits_for_inventory_and_rearms_after_level_recovers(self):
        session = BaitSession()
        def action(view, now):
            decision = session.step(view, 8, now)
            if decision and decision.action:
                session.commit(decision.action, view, now)
            return decision.action if decision else None
        self.assertIsNone(action(FIELD, 0))
        self.assertEqual(action(FIELD, .1), "BAIT_OPEN")
        self.assertIsNone(action(FIELD, .45))
        self.assertEqual(action(MENU, .55), "BAIT_USE")
        self.assertIsNone(action(MENU, .85))
        spent = replace(MENU, stock=12)
        self.assertIsNone(action(spent, 1))
        self.assertIsNone(action(spent, 1.1))
        self.assertIsNone(action(spent, 1.2))
        self.assertIsNone(action(spent, 3.54))
        self.assertEqual(action(spent, 3.55), "BAIT_USE")
        limit = replace(spent, capped=True)
        self.assertIsNone(action(limit, 3.65))
        self.assertEqual(action(limit, 4.1), "BAIT_DISMISS")
        self.assertIsNone(action(FIELD, 4.3))
        for t in (4.4, 4.5, 4.6):
            self.assertIsNone(session.step(FIELD, 8, t))
        for t in (5., 5.1):
            self.assertIsNone(action(replace(FIELD, level=8), t))
        self.assertIsNone(action(FIELD, 5.2))
        self.assertIsNone(action(FIELD, 5.3))
        self.assertEqual(action(FIELD, 6.55), "BAIT_OPEN")

    def test_toast_during_animation_after_inventory_ack_releases_fishing(self):
        frame = read_image(ROOT/"tests/assets/fish-bait-menu.png")
        # Leave the toast visible while the animation covers both menu and casting controls.
        frame[frame.shape[0]//2:] = 105
        scene = AndroidDetector(ROOT/"assets/templates").detect(frame)
        self.assertEqual(scene.observation.state, "UNKNOWN")
        r = AndroidRuntime(Mock(), android_config(auto_bait=True))
        r.bait.step(MENU, 8, 0.)
        r.bait.step(MENU, 8, .1)
        r.bait.commit("BAIT_USE", MENU, .1)
        for t in (.3, .4):
            self.assertIsNone(r.bait.step(replace(MENU, stock=12), 8, t).action)
        r.scene, r.frame = scene, VideoFrame(frame, .5, 1)
        self.assertEqual(r.bait.phase, "ready")
        result = r.fishing_step(.5, .5)
        self.addCleanup(r.bait_reader.close)
        self.assertIn("已达使用上限", result.reason)
        self.assertIsNone(result.action)
        self.assertEqual(r.bait.phase, "idle")

    def test_success_already_visible_during_cooldown_cannot_ack_the_next_click(self):
        s = BaitSession()
        s.step(MENU, 8, 0.)
        s.step(MENU, 8, .1)
        s.commit("BAIT_USE", MENU, .1)
        spent = replace(MENU, stock=12)
        for t in (.2, .3):
            s.step(spent, 8, t)
        toast = replace(spent, success=True)
        self.assertIsNone(s.step(toast, 8, 1.).action)
        self.assertEqual(s.step(toast, 8, 3.1).action, "BAIT_USE")
        s.commit("BAIT_USE", toast, 3.1)
        self.assertIsNone(s.step(toast, 8, 6.2).action)
        self.assertEqual(s.phase, "feedback")

    def test_batch_continues_above_threshold_and_old_success_does_not_authorize_another_use(self):
        s = BaitSession()
        s.step(MENU, 8, 0)
        self.assertEqual(s.step(MENU, 8, .1).action, "BAIT_USE")
        s.commit("BAIT_USE", MENU, .1)
        high = replace(MENU, level=9, success=True)
        self.assertIsNone(s.step(high, 8, .5).action)
        self.assertIsNone(s.step(high, 8, .6).action)
        self.assertEqual(s.step(high, 8, 3.1).action, "BAIT_USE")
        s.commit("BAIT_USE", high, 3.1)
        for t in (3.9, 6.1, 6.2):
            self.assertIsNone(s.step(high, 8, t).action)
        self.assertIn("使用上限", s.step(replace(high, capped=True), 8, 6.3).reason)

    def test_empty_slot_ends_batch_and_unknown_slot_still_accepts_late_feedback(self):
        s = BaitSession()
        for level in (8, 9, None, None):
            self.assertIsNone(s.step(replace(FIELD, level=level), 8, 0))
        for level in (0, None, 0):
            decision = s.step(replace(FIELD, level=level), 8, .1)
            self.assertFalse(decision and decision.action)
        self.assertEqual(s.step(replace(FIELD, level=0), 8, .2).action, "BAIT_OPEN")
        self.assertIsNone(s.step(EMPTY, 8, .3).action)
        self.assertIn("用完", s.step(EMPTY, 8, .4).reason)
        self.assertEqual(s.phase, "idle")
        self.assertIsNone(s.step(EMPTY, 8, 20))
        s = BaitSession()
        s.step(MENU, 8, 0)
        s.step(MENU, 8, .1)
        s.commit("BAIT_USE", MENU, .1)
        missing = replace(MENU, stock=None, bag=None)
        self.assertIsNone(missing.point("BAIT_USE"))
        self.assertIn("待确认", s.step(missing, 8, 12.2).reason)
        self.assertIsNone(s.step(missing, 8, 14).action)
        self.assertEqual(s.phase, "feedback")
        self.assertEqual(s.step(replace(MENU, stock=12), 8, 14.1).action, "BAIT_USE")

    def test_visible_icon_allows_another_use_after_animation_when_counter_is_unreliable(self):
        for before, after in ((None, None), (None, 37), (38, None), (0, 0), (38, 0)):
            with self.subTest(before=before, after=after):
                session = BaitSession()
                menu = replace(MENU, stock=before)
                self.assertEqual(session.step(menu, 8, 0., before_first_cast=True).action, "BAIT_USE")
                session.commit("BAIT_USE", menu, 0.)
                current = replace(menu, stock=after)
                self.assertIsNone(session.step(current, 8, 2.99).action)
                self.assertIsNone(session.step(replace(current, bag_covered=True), 8, 3.).action)
                self.assertIsNone(session.step(current, 8, 3.1, idle_screen=False).action)
                self.assertEqual(session.step(current, 8, 3.2).action, "BAIT_USE")
                session.commit("BAIT_USE", current, 3.2)
                self.assertIn("使用上限", session.step(replace(current, capped=True), 8, 3.4).reason)

    def test_unchanged_counter_delays_retry_but_cannot_block_a_visible_bag_forever(self):
        session = BaitSession()
        session.commit("BAIT_USE", MENU, 0.)
        self.assertIsNone(session.step(MENU, 8, 3.).action)
        self.assertEqual(session.step(FIELD, 8, 8.).action, "BAIT_OPEN")

    def test_last_bait_disappearing_closes_menu_and_resumes_casting(self):
        for stock in (1, None):
            with self.subTest(stock=stock):
                runtime = AndroidRuntime(Mock(), android_config(auto_bait=True))
                frame = read_image(ROOT/"tests/assets/fish-bait-menu.png")
                runtime.scene = AndroidDetector(ROOT/"assets/templates").detect(frame)
                runtime.frame = VideoFrame(frame, 0., 1)
                runtime.bait_reader = Mock()
                last = replace(MENU, stock=stock)
                runtime.bait.step(last, 8, 0.)
                runtime.bait.step(last, 8, .1)
                runtime.bait.commit("BAIT_USE", last, .1)
                empty = replace(EMPTY, menu=True, use=MENU.use)
                runtime.bait_reader.read.return_value = empty
                for t in (.3, .4, 3.2):
                    self.assertIsNone(runtime.fishing_step(t, t).action)
                    self.assertEqual(runtime.bait.phase, "feedback")
                runtime.bait_reader.read.return_value = replace(empty, empty_slot=False)
                runtime.fishing_step(3.3, 3.3)
                runtime.bait_reader.read.return_value = empty
                self.assertIsNone(runtime.fishing_step(3.4, 3.4).action)
                self.assertEqual(runtime.bait.phase, "feedback")
                self.assertIn("用完", runtime.fishing_step(3.5, 3.5).reason)
                self.assertEqual(runtime.fishing_step(3.6, 3.6).action, "BAIT_DISMISS")
                runtime.bait.commit("BAIT_DISMISS", empty, 3.6)
                runtime.bait_reader.read.return_value = replace(empty, menu=False, use=None)
                runtime.fishing_step(3.8, 3.8)
                for t in (4., 4.1, 4.6):
                    decision = runtime.fishing_step(t, t)
                self.assertEqual(decision.action, "CAST")

    def test_auto_closed_menu_reopens_only_after_confirmed_consumption(self):
        s = BaitSession()
        s.step(MENU, 8, 1.)
        s.step(MENU, 8, 1.1)
        s.commit("BAIT_USE", MENU, 1.1)
        self.assertIsNone(s.step(FIELD, 8, 1.3).action)
        stock = replace(FIELD, stock=12)
        self.assertIsNone(s.step(stock, 8, 1.4).action)
        self.assertIsNone(s.step(stock, 8, 1.5).action)
        self.assertIsNone(s.step(stock, 8, 4.09).action)
        self.assertEqual(s.step(stock, 8, 4.1).action, "BAIT_OPEN")

    def test_runtime_dispatch_dry_run_pause_and_priority(self):
        device = Mock()
        device.tap.side_effect = lambda point, cancelled, guard: not cancelled() and guard()
        runtime = AndroidRuntime(device, android_config(auto_bait=True))
        runtime.size = (1080, 2400)
        frame = read_image(ROOT/"tests/assets/fish-bait-menu.png")
        runtime.scene = AndroidDetector(ROOT/"assets/templates").detect(frame)
        runtime.active = True
        runtime.active_since = 99.
        runtime.cancel.clear()
        runtime.focus = True, 100.
        runtime.bait_reader = Mock()
        runtime.bait_reader.read.return_value = MENU
        cast = Decision("CAST")
        with patch("fisher.android_runtime.time.perf_counter", return_value=100.):
            runtime.cfg["dry_run"] = True
            for n in (1, 2):
                runtime.frame = VideoFrame(frame, 100., n)
                result = runtime.before_cast(cast, 100.)
            self.assertIn("仅观察", result.reason)
            self.assertFalse(runtime.dispatch(Decision("BAIT_USE")))
            runtime.cfg["dry_run"] = False
            runtime.frame = VideoFrame(frame, 100., 3)
            use = runtime.before_cast(cast, 100.)
            self.assertTrue(runtime.dispatch(use))
            self.assertEqual(device.tap.call_args.args[0], (850, 1629))
            self.assertFalse(runtime.dispatch(use))
            self.assertEqual(runtime.controller.cast_count, 0)
            self.assertIsNone(runtime.controller.pending_ack)
            runtime.command("pause")
            self.assertFalse(runtime.dispatch(use))
            runtime._commands(100.)
            resumed = AndroidRuntime(device, android_config(auto_bait=True), progress=runtime.progress)
            self.assertTrue(resumed.bait.blocked)
            self.assertEqual(resumed.bait.phase, "feedback")
            self.assertEqual(resumed.bait.animation_until, 103.)
            runtime.command("start")
            runtime._commands(100.)
            self.assertEqual(runtime.bait.phase, "feedback")
            runtime.frame = VideoFrame(frame, 100., 4)
            runtime.scene = AndroidDetector(ROOT/"assets/templates").detect(frame)
            self.assertIsNone(runtime.before_cast(cast, 100.).action)
            for state in ("UNKNOWN", "WAIT", "BITE", "TIMING", "RESULT"):
                runtime.scene.observation.state = state
                self.assertIsNone(runtime.fishing_step(101., 101.).action)
                self.assertEqual(runtime.bait.phase, "feedback")
                self.assertEqual(runtime.controller.result_count, 0)
            runtime.scene.observation.state = "IDLE"
            self.assertFalse(runtime.dispatch(cast))
            runtime.scene.observation.state = "UNKNOWN"
            runtime.bait_reader.read.return_value = replace(MENU, capped=True)
            self.assertIn("已达使用上限", runtime.fishing_step(101.1, 101.1).reason)
            runtime.scene.observation.state = "IDLE"
            runtime.bait_reader.read.return_value = FIELD
            self.assertIsNone(runtime.fishing_step(101.2, 101.2).action)
            self.assertEqual(runtime.bait.phase, "idle")
            for t in (101.3, 101.4, 101.8):
                result = runtime.fishing_step(t, t)
            self.assertEqual(result.action, "CAST")
        self.assertEqual(device.tap.call_count, 1)

    def test_settings_round_trip_legacy_defaults_and_validation(self):
        with TemporaryDirectory() as temp:
            data = Path(temp)
            write_json(data/"settings.json", {"fish": {"continuous": True}})
            cfg, _ = load_settings(data)
            self.assertEqual((cfg["fish"]["auto_bait"], cfg["fish"]["bait_below"]), (False, 8))
            self.assertEqual((cfg["fish"]["require_cast_luck"], cfg["fish"]["min_cast_luck"]), (False, 8))
            cfg["fish"].update(auto_bait=True, bait_below=12, require_cast_luck=True, min_cast_luck=6)
            write_json(data/"settings.json", cfg)
            saved, _ = load_settings(data)
            runtime = fishing_config(saved["fish"], False)
            self.assertTrue(runtime["auto_bait"])
            self.assertEqual(runtime["bait_below"], 12)
            self.assertEqual((runtime["require_cast_luck"], runtime["min_cast_luck"]), (True, 6))
        for invalid in (0, 100, 1.5, True):
            with self.assertRaises(ValueError):
                android_config(bait_below=invalid)
            self.assertEqual(setting_values("fish", {"bait_below": invalid})["bait_below"], 8)
            with self.assertRaises(ValueError):
                android_config(min_cast_luck=invalid)
            self.assertEqual(setting_values("fish", {"min_cast_luck": invalid})["min_cast_luck"], 8)


class CastLuckTests(unittest.TestCase):
    def setUp(self):
        self.runtime = AndroidRuntime(Mock(), android_config(require_cast_luck=True, min_cast_luck=8))
        self.frame = read_image(ROOT/"tests/assets/fish-bait-menu.png")
        self.runtime.scene = AndroidDetector(ROOT/"assets/templates").detect(self.frame)
        self.runtime.size = self.frame.shape[1::-1]
        self.runtime.active = True
        self.runtime.cancel.clear()
        self.runtime.focus = True, 100.
        self.runtime.bait_reader = Mock()

    def check(self, view, now=100.):
        self.runtime.bait_reader.read.return_value = view
        self.runtime.frame = VideoFrame(self.frame, now, 1)
        return self.runtime.before_cast(Decision("CAST"), now)

    def test_limit_alone_checks_each_cast_including_retries(self):
        r = self.runtime
        r.controller.pending_ack = ("IDLE", 90.)
        with patch("fisher.android_runtime.time.perf_counter", return_value=100.):
            for level in (0, 7, None):
                decision = self.check(replace(FIELD, level=level))
                self.assertIsNone(decision.action)
                self.assertFalse(r.dispatch(Decision("CAST")))
            r.device.tap.assert_not_called()
            self.assertEqual(self.check(replace(FIELD, level=9)).action, "CAST")
            r.frame = VideoFrame(self.frame, 100., 2)
            self.assertFalse(r.dispatch(Decision("CAST")))
            self.assertTrue(r.dispatch(self.check(replace(FIELD, level=8))))
            r.device.tap.assert_called_once()
        for action, state in (("HOOK", "BITE"), ("HIT", "TIMING"), ("CLOSE", "RESULT")):
            r.scene.observation.state = state
            self.assertEqual(r.before_cast(Decision(action), 101.).action, action)

    def test_bait_has_priority_then_cap_or_empty_still_requires_luck(self):
        for ending in (replace(FIELD, capped=True), EMPTY):
            with self.subTest(ending=ending):
                r = self.runtime
                r.cfg.update(auto_bait=True, bait_below=5)
                r.bait = BaitSession()
                self.assertEqual(self.check(FIELD).action, "BAIT_OPEN")
                if ending.empty_slot:
                    self.assertIsNone(self.check(ending, 100.9).action)
                self.assertIsNone(self.check(ending, 101.).action)
                wait = self.check(EMPTY if ending.empty_slot else FIELD, 102.)
                self.assertIsNone(wait.action)
                self.assertIn("等待达到 8 级", wait.reason)
                self.assertEqual(self.check(replace(FIELD, level=8, stock=0), 103.).action, "CAST")
