# SPDX-License-Identifier: GPL-3.0-only
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from rally.runtime import Runtime as RallyRuntime
from rally.session import Action as RallyAction
from rally.vision import Scene as RallyScene
from rally.wave import Trip
from toolbox.android import PACKAGE
from toolbox.navigation import SIZE
from toolbox.wave import BEIJING, HOURS, Detector, Run, Scene, current_slot, next_slot, slot_at
from toolbox.wave_runtime import Runtime


class WaveEntranceTests(unittest.TestCase):
    def test_selects_only_the_visible_top_left_difficulty_one_across_layouts(self):
        detector = Detector()
        frame = np.zeros((960, 432, 3), np.uint8)

        def place(name, x, y):
            template = detector.templates[name]
            h, w = template.shape
            frame[y:y+h, x:x+w] = template[:, :, None]

        place("title", 153, 9)
        place("prepare-back", 14, 897)
        place("difficulty-up", 267, 689)
        place("first-option", 260, 498)
        place("first-option", 113, 556)
        blocked = Scene("difficulty", back=(33, 915))
        self.assertEqual(detector.read(frame), blocked)
        for x, y in ((109, 469), (113, 498), (113, 419)):
            with self.subTest(row=y):
                place("first-option", x, y)
                expected = Scene("difficulty", (x + 25, y + 10), (33, 915))
                self.assertEqual(detector.read(frame), expected)
                frame[y:y+20, x:x+50] //= 2
                self.assertEqual(detector.read(frame), blocked)
                frame[y:y+20, x:x+50] = 0
        # In the seven-option menu the next row falls inside the old first-row range.
        place("first-option", 112, 478)
        frame[478:498, 147:162] = 225  # Keep 难度 but erase the digit.
        self.assertEqual(detector.read(frame), blocked)
        place("first-option", 113, 498)
        frame[681:723, 259:302] = 0
        self.assertEqual(detector.read(frame), Scene("prepare", back=(33, 915)))

    def test_recognizes_the_top_banner_on_camp_with_bottom_navigation_visible(self):
        path = Path(__file__).parent / "assets/wave-camp-banner.png"
        frame = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        detector = Detector()
        scene = detector.read(frame)
        self.assertEqual(scene.kind, "camp")
        self.assertIsNotNone(scene.point)
        x, y = scene.point
        self.assertTrue(20 <= x <= 190 and 35 <= y <= 105)
        frame[850:] = 0
        self.assertEqual(detector.read(frame), Scene())


class WaveScheduleTests(unittest.TestCase):
    def test_all_six_windows_and_rollover(self):
        for hour in HOURS:
            with self.subTest(hour=hour):
                start = datetime(2026, 12, 8, hour, tzinfo=BEIJING)
                self.assertIsNone(slot_at(start - timedelta(microseconds=1)))
                self.assertEqual(slot_at(start), start)
                self.assertEqual(slot_at(start + timedelta(minutes=4, seconds=59)), start)
                self.assertIsNone(slot_at(start + timedelta(minutes=5)))
                self.assertEqual(slot_at(start.astimezone(timezone.utc)), start)
        self.assertIsNone(slot_at(datetime(2026, 12, 8, 10, tzinfo=BEIJING)))
        self.assertEqual(next_slot(datetime(2026, 12, 8, 21, 5, tzinfo=BEIJING)),
                         datetime(2026, 12, 9, 1, tzinfo=BEIJING))

    def test_immediate_matches_only_during_the_three_open_hours(self):
        for hour in HOURS:
            with self.subTest(hour=hour):
                start = datetime(2026, 12, 9, hour, tzinfo=BEIJING)
                self.assertIsNone(current_slot(start - timedelta(hours=1)))
                self.assertIsNone(current_slot(start - timedelta(seconds=1)))
                self.assertEqual(current_slot(start), start)
                self.assertEqual(current_slot(start + timedelta(hours=3, seconds=-1)), start)
                self.assertIsNone(current_slot(start + timedelta(hours=3)))


class WaveRunTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        self.ledger = self.data / "wave-slots.json"
        self.start = datetime(2026, 12, 8, 9, tzinfo=BEIJING)
        self.now = self.start
        self.device = Mock()
        self.device.screenshot.return_value = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
        self.device.foreground.return_value = True
        self.device.tap.side_effect = lambda _, cancelled, guard: not cancelled() and guard() and not cancelled()
        self.runtime = Runtime(self.device, self.data, clock=lambda: self.now)
        self.addCleanup(self.runtime.log.close)
        self.runtime.begin()
        self.run = self.restore_run()
        self.detector = Mock()

    def restore_run(self):
        return Run(self.ledger, "test-device", Mock())

    def step(self, scene, tick=0):
        return self.run.step(scene, self.now, tick)[0]

    def send(self, action, fresh=None):
        self.detector.read.return_value = action.scene if fresh is None else fresh
        return self.runtime.actions.send(action, self.detector.read, self.run, SIZE, 0, self.runtime.allowed)

    @staticmethod
    def ready():
        return Scene("ready", (339, 913), (33, 915))

    def test_navigates_confirms_and_finishes_one_round_after_deadline(self):
        for scene in (Scene("candy", (390, 919)), Scene("camp", (38, 126)),
                      Scene("lobby", (216, 810)), Scene("prepare", (280, 702)),
                      Scene("difficulty", (134, 479))):
            with self.subTest(scene=scene.kind):
                self.assertEqual(self.step(scene).kind, scene.kind)
        submitted = self.step(self.ready())
        self.assertTrue(self.send(submitted))
        self.now += timedelta(minutes=8)
        self.assertIsNone(self.step(Scene("queue"), 480))
        confirm = self.step(Scene("found", (217, 610)), 480)
        self.assertEqual(confirm.kind, "confirm")
        self.assertTrue(self.send(confirm))
        self.assertIsNone(self.step(Scene("battle"), 490))
        result = self.step(Scene("result", (216, 895)), 600)
        self.assertTrue(self.send(result))
        self.assertEqual(self.step(Scene("candy", (390, 919)), 605).kind, "camp")
        self.assertIsNone(self.step(Scene("camp", (38, 126)), 610))
        self.assertEqual(self.run.entry["state"], "complete")
        self.assertEqual(self.restore_run().entry, self.run.entry)

    def test_window_expiry_unwinds_visit_without_matching(self):
        self.assertIsNotNone(self.step(Scene("camp", (38, 126))))
        candidate = self.step(self.ready())
        self.now += timedelta(minutes=5)
        self.assertFalse(self.send(candidate))
        self.assertFalse(self.ledger.exists())
        self.assertEqual(self.step(self.ready()).kind, "back")
        self.assertEqual(self.step(Scene("candy", (390, 919))).kind, "camp")

    def test_exhausted_slot_exits_immediately_and_stays_skipped_after_reconnect(self):
        exhausted = Scene("no_attempts", back=(33, 915))
        leave = self.step(exhausted)
        self.assertEqual((leave.kind, leave.slot), ("back", None))
        self.assertTrue(self.send(leave))
        self.run = self.restore_run()
        self.assertTrue(self.run.pending)
        self.assertEqual(self.step(Scene("candy", (390, 919)), 1).kind, "camp")
        self.assertIsNone(self.step(Scene("camp", (38, 126)), 2))
        self.assertEqual(self.restore_run().entry["state"], "skipped")
        self.assertIsNone(self.step(self.ready(), 3))
        self.now += timedelta(hours=4)
        self.assertEqual(self.step(self.ready(), 4).kind, "match")

    def test_changed_screen_pause_and_observe_send_no_input(self):
        candidate = self.step(self.ready())
        self.assertFalse(self.send(candidate, fresh=Scene()))
        self.runtime.pause()
        self.assertFalse(self.send(candidate))
        self.runtime.observe = True
        self.runtime.begin()
        self.assertFalse(self.send(candidate))
        self.assertFalse(self.ledger.exists())

    def test_pause_then_resume_continues_the_same_match(self):
        self.assertTrue(self.send(self.step(self.ready())))
        found = Scene("found", (216, 610))
        self.runtime.pause()
        self.assertFalse(self.send(self.step(found)))
        self.runtime.begin()
        self.run = self.restore_run()
        self.assertTrue(self.send(self.step(found)))
        self.assertEqual(self.run.entry["state"], "submitted")
        self.assertIsNone(self.step(self.ready(), 1))

    def test_disconnect_after_submission_does_not_submit_again(self):
        candidate = self.step(self.ready())

        def disconnect_during_tap(_, cancelled, guard):
            self.assertFalse(cancelled())
            self.assertTrue(guard())
            raise OSError("连接断开")

        self.device.tap.side_effect = disconnect_during_tap
        with self.assertRaises(OSError):
            self.send(candidate)
        self.run = self.restore_run()
        self.assertIsNone(self.step(self.ready(), 1))
        self.assertEqual(self.step(self.ready(), 15).kind, "back")
        self.assertIsNone(self.step(Scene("camp", (38, 126)), 20))
        self.assertIsNone(self.step(self.ready(), 21))
        self.now += timedelta(hours=4)
        self.assertEqual(self.step(self.ready(), 22).kind, "match")

    def test_cancel_before_adb_spawn_releases_slot(self):
        candidate = self.step(self.ready())

        def stop_before_input(_, cancelled, guard):
            self.assertTrue(guard())
            self.runtime.pause()
            self.assertTrue(cancelled())
            return False

        self.device.tap.side_effect = stop_before_input
        self.assertFalse(self.send(candidate))
        self.assertIsNone(self.restore_run().entry)
        self.assertEqual(self.step(self.ready()).kind, "match")

    def test_immediate_start_after_grace_uses_the_same_slot_and_does_not_arm_schedule(self):
        self.now += timedelta(hours=2)
        self.runtime.pause()
        self.runtime.immediate.begin(self.now)
        request = self.runtime.immediate.request
        self.runtime.immediate.begin(self.now)
        self.assertIs(self.runtime.immediate.request, request)
        self.assertTrue(self.runtime.allowed())
        self.assertFalse(self.runtime.enabled.is_set())
        self.assertIsNone(self.step(self.ready()))
        action, _ = self.run.step(self.ready(), self.now, 1, start=False, manual_slot=request.slot)
        self.assertTrue(action.manual)
        self.assertTrue(self.send(action))
        restored = self.restore_run()
        self.assertEqual(restored.entry["slot"], self.start.isoformat())
        self.assertFalse(restored.can_submit(self.start))
        self.run.step(Scene("camp"), self.now, 15, start=False, manual_slot=request.slot)
        self.assertIsNone(self.runtime.immediate.check(self.run, self.now, 16))
        self.assertFalse(self.runtime.allowed())
        self.assertIn("09:00", self.runtime.immediate.notice)

    def test_immediate_request_at_closing_time_returns_to_camp_without_counting(self):
        self.now += timedelta(hours=2, minutes=59, seconds=59)
        self.runtime.immediate.begin(self.now)
        request = self.runtime.immediate.request
        action, _ = self.run.step(self.ready(), self.now, 1, manual_slot=request.slot)
        self.now += timedelta(seconds=1)
        self.assertFalse(self.send(action))
        self.assertIsNone(self.runtime.immediate.check(self.run, self.now, 2))
        self.assertIs(self.runtime.immediate.request, request)
        self.assertEqual(self.run.step(self.ready(), self.now, 3, start=False)[0].kind, "back")
        self.run.step(Scene("camp"), self.now, 4, start=False)
        self.runtime.immediate.check(self.run, self.now, 5)
        self.assertIsNone(self.runtime.immediate.request)
        self.assertIn("13:00", self.runtime.immediate.notice)
        self.assertFalse(self.ledger.exists())
        self.now += timedelta(hours=1)
        self.runtime.immediate.begin(self.now)
        self.assertIsNone(self.runtime.immediate.check(self.run, self.now, self.runtime.immediate.request.until))
        self.assertFalse(self.ledger.exists())

    def test_immediate_request_during_closure_does_not_interrupt_rally(self):
        self.now += timedelta(hours=3, minutes=10)
        self.runtime.pause()
        self.runtime.immediate.begin(self.now)
        self.assertFalse(self.runtime.allowed())
        self.assertIn("13:00", self.runtime.immediate.notice)
        trip = Trip(self.device, self.ledger, Mock(), clock=lambda: self.now)
        trip.configure(True)
        trip.immediate.begin(self.now)
        self.assertIsNone(trip.immediate.request)
        self.assertIn("13:00", trip.immediate.notice)
        frame = self.device.screenshot.return_value
        self.assertIsNone(trip.step(frame, SIZE, 1, "chat", lambda _: RallyScene("chat"),
                                   lambda: True, safe=True))
        self.device.tap.assert_not_called()
        self.assertFalse(self.ledger.exists())

    def test_already_submitted_match_can_settle_after_closure(self):
        self.now += timedelta(hours=2, minutes=59, seconds=59)
        self.runtime.immediate.begin(self.now)
        request = self.runtime.immediate.request
        action, _ = self.run.step(self.ready(), self.now, 1, manual_slot=request.slot)
        self.assertTrue(self.send(action))
        self.now += timedelta(seconds=1)
        self.assertIs(self.runtime.immediate.check(self.run, self.now, 2), request)
        result, _ = self.run.step(Scene("result", (246, 907)), self.now, 60, start=False)
        self.assertTrue(self.send(result))
        self.run.step(Scene("camp"), self.now, 62, start=False)
        self.assertEqual(self.restore_run().entry["state"], "complete")
        self.assertEqual(self.run.entry["slot"], self.start.isoformat())

    def test_rally_trip_returns_and_shares_the_standalone_slot_record(self):
        trip = Trip(self.device, self.ledger, Mock(), clock=lambda: self.now)
        trip.run, trip.detector = self.run, self.detector
        frame = self.device.screenshot.return_value
        popup = Mock(return_value=None)

        def visit(kind, wave, tick, *, safe=False, rally_priority=False):
            self.detector.read.return_value = wave
            read_rally = lambda _: RallyScene(kind)
            return trip.step(frame, SIZE, tick, kind, read_rally, self.runtime.allowed,
                             safe=safe, rally_priority=rally_priority, handle_popup=popup)

        chat = Scene("rally-chat", back=(216, 932))
        self.assertIsNone(visit("chat", chat, 0, safe=True))
        trip.configure(True)
        self.assertIsNone(visit("chat", chat, 1))
        self.assertIsNotNone(visit("chat", chat, 2, safe=True))
        self.assertEqual(self.device.tap.call_count, 0)
        visit("chat", chat, 3, safe=True)
        visit("map", Scene("rally-map", back=(216, 932)), 4)
        visit("map", Scene("rally-map", back=(216, 932)), 5)
        self.assertEqual(self.device.tap.call_count, 2)
        popup.return_value = "正在核对弹窗关闭键 ×。"
        camp = Scene("camp", (38, 126))
        self.assertEqual(visit("home", camp, 6, safe=True), popup.return_value)
        self.assertEqual(popup.call_args.kwargs, {"in_activity": False, "allow_close_mark": True})
        self.assertEqual(self.device.tap.call_count, 2)
        popup.return_value = None
        visit("home", camp, 7, safe=True)
        visit("home", camp, 8, safe=True)
        self.assertEqual(self.device.tap.call_args.args[0], camp.point)
        visit("grouped_rewards", self.ready(), 9, rally_priority=True)
        visit("grouped_rewards", self.ready(), 10, rally_priority=True)
        self.assertFalse(self.restore_run().can_submit(self.start))
        trip.configure(False)
        result = Scene("result", (246, 905))
        visit("unknown", result, 60)
        visit("unknown", result, 61)
        visit("home", camp, 62, safe=True)
        self.assertIn("继续监听总攻", visit("home", camp, 63, safe=True))
        self.assertFalse(trip.active)
        self.assertEqual(self.restore_run().entry["state"], "complete")
        trip.configure(True)
        self.assertIsNone(visit("chat", chat, 64, safe=True))

    def test_rally_closes_a_popup_appearing_after_wave_has_returned_to_camp(self):
        rally = RallyRuntime(self.device, wave_path=self.ledger)
        rally.begin(after_restart=True)
        rally.game.reset(check_popups=False)
        rally.wave.run, rally.wave.detector = self.run, self.detector
        rally.wave.active = True
        self.run.store({"slot": self.start.isoformat(), "state": "returning"})
        self.detector.read.return_value = Scene("camp", (38, 126))
        self.device.focused_app.return_value = PACKAGE
        clear = self.device.screenshot.return_value
        covered = np.full_like(clear, 90)
        self.device.screenshot.return_value = covered
        close_point = (389, 157)
        home = RallyScene("home", action_point=(239, 859))
        unknown = RallyScene("unknown")
        frames = [clear, clear, covered, covered, clear, clear]
        detector = Mock()
        detector.read.side_effect = [home, home, unknown, unknown, home, home]

        def find_target(image, size, *, allow_close_mark, **kwargs):
            if allow_close_mark and image is covered:
                self.assertFalse(rally.wave.active)
                return "弹窗关闭键 ×", close_point
            return None

        def send(action, *args):
            self.device.tap.assert_called_once()
            self.assertEqual(self.device.tap.call_args.args[0], close_point)
            self.assertEqual((action.kind, action.point), ("open_gold", home.action_point))
            return True

        with (patch.object(rally, "capture", side_effect=frames) as capture,
              patch.object(rally, "send", side_effect=send) as navigate,
              patch.object(rally.stop, "wait", side_effect=lambda _: capture.call_count == len(frames)
                           and rally.stop.set()),
              patch("toolbox.game.find_popup_target", side_effect=find_target)):
            rally.monitor(detector, SIZE)
        navigate.assert_called_once()
        self.assertEqual(self.run.entry["state"], "complete")

    def test_rally_dismisses_verified_wave_receipt_then_returns_after_deadline(self):
        trip = Trip(self.device, self.ledger, Mock(), clock=lambda: self.now)
        trip.run, trip.detector = self.run, Detector()
        trip.active = True
        self.run.store({"slot": self.start.isoformat(), "state": "returning"})
        self.now += timedelta(minutes=15)
        unknown = RallyScene("unknown")

        def visit(frame, tick):
            return trip.step(frame, SIZE, tick, unknown.kind, lambda _: unknown, self.runtime.allowed,
                             safe=False, handle_popup=self.runtime.game.startup_popup)

        receipt = np.full_like(self.device.screenshot.return_value, 15)
        receipt[86:148, 109:323] = trip.detector.templates["receipt"][:, :, None]
        self.assertEqual(trip.detector.read(receipt), Scene())
        cv2.circle(receipt, (216, 430), 34, (240, 190, 200), -1)
        blocked = receipt.copy()
        blocked[175:185, 210:222] = 210
        self.assertEqual(trip.detector.read(blocked), Scene())
        visit(receipt, 1)
        self.device.tap.assert_not_called()
        self.device.screenshot.return_value = blocked
        self.assertIn("重新核对", visit(receipt, 2))
        self.device.screenshot.return_value = receipt
        visit(receipt, 4)
        self.assertIn("恭喜获得", visit(receipt, 5))
        self.assertEqual(self.device.tap.call_args.args[0], (216, 180))
        self.assertEqual(self.restore_run().entry["state"], "returning")
        camp = cv2.imdecode(np.frombuffer((Path(__file__).parent / "assets/wave-camp-banner.png").read_bytes(),
                                          np.uint8), cv2.IMREAD_COLOR)
        visit(camp, 6)
        self.assertIn("继续监听总攻", visit(camp, 7))
        self.assertFalse(trip.active)
        self.assertEqual(self.restore_run().entry["state"], "complete")
        self.assertIsNone(self.step(trip.detector.read(receipt), 8))

    def test_unrecognized_wave_return_saves_a_sample_during_rally(self):
        rally = RallyRuntime(self.device, wave_path=self.ledger)
        rally.begin(after_restart=True)
        rally.watch.sample_dir = self.data
        rally.wave.run, rally.wave.detector = self.run, self.detector
        rally.wave.active = True
        self.run.store({"slot": self.start.isoformat(), "state": "returning"})
        self.device.focused_app.return_value = PACKAGE
        self.detector.read.return_value = Scene()
        detector = Mock()
        detector.read.return_value = RallyScene("unknown")
        with patch.object(rally.stop, "wait", side_effect=lambda _: detector.read.call_count == 3
                          and rally.stop.set()):
            rally.monitor(detector, SIZE)
        self.assertEqual(len(list(self.data.glob("sample-*.png"))), 1)
        self.assertTrue(self.run.pending)
        self.device.tap.assert_not_called()

    def test_rally_prioritizes_an_unconfirmed_application_and_settlement(self):
        rally = RallyRuntime(self.device)
        rally.wave = Mock()
        frame = self.device.screenshot.return_value
        chat = RallyScene("chat")
        rally.session.pending = RallyAction("apply", "eligible", (210, 900))
        rally.wave_step(Mock(), frame, SIZE, chat, True, 0, self.runtime.allowed)
        self.assertFalse(rally.wave.step.call_args.kwargs["safe"])
        rally.wave.reset_mock()
        result = RallyScene("battle_result", close=(216, 895))
        self.assertIsNone(rally.wave_step(Mock(), frame, SIZE, result, True, 1, self.runtime.allowed))
        rally.wave.step.assert_not_called()
        rally.session.pending = RallyAction("open_chat", "map", (390, 789))
        rally.wave.step.return_value = "正在复核臭潮切换画面。"
        rally.wave_step(Mock(), frame, SIZE, chat, True, 2, self.runtime.allowed)
        self.assertTrue(rally.wave.step.call_args.kwargs["safe"])
        self.assertIsNone(rally.session.pending)

    def test_wave_resumes_from_camp_after_single_button_groups_without_reusing_progress(self):
        rally = RallyRuntime(self.device, wave_path=self.ledger)
        rally.wave = Trip(self.device, self.ledger, Mock(), clock=lambda: self.now)
        rally.wave.run, rally.wave.detector = self.run, self.detector
        rally.wave.configure(True)
        rally.wave.active = True
        frame = self.device.screenshot.return_value
        detector = Mock()
        self.detector.read.return_value = Scene()
        group = RallyScene("grouped_rewards", action_point=(216, 876), group_progress=(5, 11))
        self.assertIsNone(rally.wave_step(detector, frame, SIZE, group, True, 1, self.runtime.allowed))
        action, _ = rally.session.step(group, 1)
        rally.session.record(action, 1)
        self.assertIsNone(rally.session.step(group, 3)[0])
        self.device.tap.assert_not_called()
        self.detector.read.return_value = Scene("camp", (38, 126))
        detector.read.return_value = home = RallyScene("home")
        for tick in (4, 5):
            rally.wave_step(detector, frame, SIZE, home, tick == 5, tick, self.runtime.allowed)
        self.assertIsNone(rally.session.group_progress)
        self.assertIsNone(rally.session.result_since)
        self.assertEqual(self.device.tap.call_args.args[0], (38, 126))

    def test_rally_wave_uses_shared_popup_handling_when_return_is_obscured(self):
        trip = Trip(self.device, self.ledger, Mock(), clock=lambda: self.now)
        trip.run, trip.detector = self.run, self.detector
        trip.configure(True)
        self.run.store({"slot": self.start.isoformat(), "state": "submitted"})
        frame = self.device.screenshot.return_value
        popup = Mock(return_value="正在核对弹窗关闭键 ×。")
        unknown = RallyScene("unknown")
        self.detector.read.return_value = Scene()
        self.assertEqual(trip.step(frame, SIZE, 50, "unknown", lambda _: unknown, self.runtime.allowed,
                                   safe=False, handle_popup=popup), popup.return_value)
        self.assertEqual(popup.call_args.kwargs, {"in_activity": False, "allow_close_mark": True})
        self.assertTrue(self.run.pending)
        popup.reset_mock()
        popup.return_value = None
        self.detector.read.return_value = Scene("battle")
        trip.step(frame, SIZE, 51, "unknown", lambda _: unknown, self.runtime.allowed,
                  safe=False, handle_popup=popup)
        self.assertEqual(popup.call_args.kwargs, {"in_activity": True, "allow_close_mark": True})

    def test_standalone_wave_uses_shared_popup_handling_after_the_match_window(self):
        self.now += timedelta(minutes=30)
        self.run.store({"slot": self.start.isoformat(), "state": "submitted"})
        self.device.dimensions.return_value = SIZE
        self.device.focused_app.return_value = PACKAGE
        self.detector.read.return_value = Scene()
        with (patch.object(self.runtime.stop, "wait", side_effect=lambda _: self.runtime.stop.set()),
              patch.object(self.runtime.game, "startup_popup", return_value="正在核对弹窗关闭键 ×。") as popup):
            self.runtime.monitor(self.detector, self.run)
        self.assertEqual(popup.call_args.kwargs, {"in_activity": False, "allow_close_mark": True})
        self.assertTrue(self.run.pending)

    def test_standalone_wave_checks_startup_popups_while_waiting_for_the_next_slot(self):
        self.now += timedelta(minutes=30)
        self.device.dimensions.return_value = SIZE
        self.device.focused_app.return_value = PACKAGE
        self.detector.read.return_value = Scene()
        with (patch.object(self.runtime.stop, "wait", side_effect=lambda _: self.runtime.stop.set()),
              patch("toolbox.game.find_popup_target", return_value=("弹窗关闭键 ×", (389, 157))) as find):
            self.runtime.monitor(self.detector, self.run)
        self.assertTrue(find.call_args.kwargs["allow_close_mark"])
        self.assertIn("正在核对弹窗", self.runtime.status.message)

    def test_rally_immediate_works_outside_grace_without_enabling_the_schedule(self):
        self.now += timedelta(hours=2)
        trip = Trip(self.device, self.ledger, Mock(), clock=lambda: self.now)
        trip.run, trip.detector = self.run, self.detector
        trip.immediate.begin(self.now)
        frame = self.device.screenshot.return_value

        def visit(kind, wave, tick, *, safe=False):
            self.detector.read.return_value = wave
            return trip.step(frame, SIZE, tick, kind, lambda _: RallyScene(kind), self.runtime.allowed, safe=safe)

        chat = Scene("rally-chat", back=(216, 932))
        self.assertIsNone(visit("chat", chat, 0))
        self.device.tap.assert_not_called()
        self.assertIsNotNone(visit("chat", chat, 1, safe=True))
        visit("chat", chat, 2, safe=True)
        self.device.tap.assert_called_once()
        visit("unknown", self.ready(), 3)
        visit("unknown", self.ready(), 4)
        self.assertFalse(trip.enabled.is_set())
        self.assertEqual(self.run.entry["slot"], self.start.isoformat())
        self.assertFalse(self.restore_run().can_submit(self.start))
        result = Scene("result", (246, 905))
        visit("unknown", result, 65)
        visit("unknown", result, 66)
        camp = Scene("camp", (38, 126))
        visit("home", camp, 67, safe=True)
        self.assertIn("继续监听总攻", visit("home", camp, 68, safe=True))
        self.assertIsNone(trip.immediate.request)
        self.assertIn("计入 09:00", trip.immediate.notice)
        self.assertFalse(trip.active)
        trip.immediate.begin(self.now)
        self.device.tap.reset_mock()
        self.assertIsNone(visit("chat", chat, 69, safe=True))
        self.assertIn("已有匹配记录", trip.immediate.notice)
        self.device.tap.assert_not_called()

    def test_rally_manual_request_can_resume_on_difficulty_screen_after_reconnect(self):
        self.now += timedelta(hours=2)
        trip = Trip(self.device, self.ledger, Mock(), clock=lambda: self.now)
        trip.run, trip.detector = self.run, self.detector
        frame = self.device.screenshot.return_value

        def visit(scene, tick, kind="unknown"):
            self.detector.read.return_value = scene
            return trip.step(frame, SIZE, tick, kind, lambda _: RallyScene(kind),
                             self.runtime.allowed, safe=False, rally_priority=kind == "grouped_rewards")

        menu = Scene("difficulty", (138, 508), (33, 915))
        self.assertIsNone(visit(menu, 0))
        trip.immediate.begin(self.now)
        visit(menu, 1)
        self.device.tap.assert_not_called()
        visit(menu, 2, "grouped_rewards")
        self.assertEqual(self.device.tap.call_args.args[0], menu.point)
        self.assertIsNone(self.run.entry)
        visit(self.ready(), 3)
        self.device.tap.assert_called_once()
        visit(self.ready(), 4)
        self.assertEqual(self.device.tap.call_args.args[0], self.ready().point)
        self.assertEqual(self.run.entry["state"], "submitted")
        self.assertFalse(trip.enabled.is_set())

    def test_scheduled_trip_does_not_take_over_an_open_difficulty_menu(self):
        trip = Trip(self.device, self.ledger, Mock(), clock=lambda: self.now)
        trip.run, trip.detector = self.run, self.detector
        trip.configure(True)
        self.detector.read.return_value = Scene("difficulty", (138, 508), (33, 915))
        for tick in (1, 2):
            self.assertIsNone(trip.step(self.device.screenshot.return_value, SIZE, tick, "unknown",
                                        lambda _: RallyScene("unknown"), self.runtime.allowed, safe=False))
        self.device.tap.assert_not_called()

    def test_rally_returns_to_listening_when_immediate_match_has_no_attempts(self):
        self.now += timedelta(hours=2)
        trip = Trip(self.device, self.ledger, Mock(), clock=lambda: self.now)
        trip.run, trip.detector = self.run, self.detector
        trip.immediate.begin(self.now)
        frame = self.device.screenshot.return_value

        def visit(kind, wave, tick):
            self.detector.read.return_value = wave
            return trip.step(frame, SIZE, tick, kind, lambda _: RallyScene(kind), self.runtime.allowed, safe=False)

        exhausted = Scene("no_attempts", back=(33, 915))
        visit("unknown", exhausted, 0)
        self.assertIn("次数已用完", visit("unknown", exhausted, 1))
        self.assertEqual(self.run.entry["state"], "depleted")
        self.device.tap.assert_called_once()
        self.assertEqual(self.device.tap.call_args.args[0], (33, 915))
        camp = Scene("camp", (38, 126))
        visit("home", camp, 2)
        self.assertIn("继续监听总攻", visit("home", camp, 3))
        self.assertIsNone(trip.immediate.request)
        self.assertIn("09:00 场次次数已用完", trip.immediate.notice)
        self.assertFalse(trip.active)
        trip.immediate.begin(self.now)
        self.assertIsNone(visit("chat", Scene("rally-chat", back=(216, 932)), 4))
        self.assertIn("次数已用完", trip.immediate.notice)
        self.device.tap.assert_called_once()
