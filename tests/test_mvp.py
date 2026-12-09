# SPDX-License-Identifier: GPL-3.0-only
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from toolbox.android import PACKAGE
from toolbox.local import parse_mvp_uids, write_json
from toolbox.mvp import BEIJING, PASSES, POLL_SECONDS, WEEK_SECONDS, Run, latest_settlement
from toolbox.mvp_runtime import (
    FAST_FRAME_DELAY, GIFT_FOCUS_WAIT, RECEIPT_WAIT, SEARCH_RESULT_WAIT, Input, Journey, Runtime,
)
from toolbox.mvp_vision import Detector, Scene, SIZE


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "periods.json"
        self.log = Mock()
        self.run = Run(self.path, "emulator", self.log)
        self.end = int(datetime(2026, 12, 9, 8, tzinfo=BEIJING).timestamp())
        self.uids = ("00123", "654")
        self.run.schedule(self.end - 1)

    def test_uid_list_is_strict(self):
        self.assertEqual(parse_mvp_uids("00123，654 \n 00123, 7"), ["00123", "654", "7"])
        with self.assertRaises(ValueError):
            parse_mvp_uids("00123, UID:654")
    def test_wednesday_beijing_boundary_and_late_start(self):
        self.assertEqual(latest_settlement(self.end - .1), self.end - WEEK_SECONDS)
        self.assertEqual(latest_settlement(self.end), self.end)
        self.assertEqual(latest_settlement(self.end + WEEK_SECONDS - .1), self.end)
        fresh = Run(self.path, "other emulator", self.log)
        fresh.schedule(self.end + 60)
        fresh.advance(self.end + 60, self.uids)
        self.assertEqual(fresh.entry.end, self.end)
        self.assertEqual(fresh.entry.queue, list(self.uids))

    def test_an_old_pending_pass_does_not_block_next_wednesday(self):
        self.run.advance(self.end, self.uids)
        self.assertTrue(self.run.entry.queue)
        self.run.schedule(self.end + WEEK_SECONDS - 1)
        self.assertEqual(self.run.entry.end, self.end + WEEK_SECONDS)
        self.assertIsNone(self.run.target)

    def test_first_pass_waits_for_settlement_and_keeps_uid_order(self):
        self.run.schedule(self.end - .5)
        self.run.advance(self.end - .1, self.uids)
        self.assertIsNone(self.run.target)
        self.run.advance(self.end, self.uids)
        self.assertEqual(self.run.entry.queue, list(self.uids))
        self.assertEqual(self.run.entry.end, self.end)

    def test_retries_coalesce_and_keep_verified_targets_out(self):
        self.run.advance(self.end, self.uids)
        self.run.finish_target("empty")
        self.run.finish_target("unavailable")
        self.run.advance(self.end + PASSES[1] - 1, self.uids)
        self.assertIsNone(self.run.target)
        self.run.advance(self.end + PASSES[3], self.uids)
        self.assertEqual(self.run.entry.pass_index, 3)
        self.assertEqual(self.run.entry.queue, ["654"])
        self.run.finish_target("expired")
        self.run.advance(self.end + PASSES[3] + 1, self.uids)
        self.assertTrue(self.run.entry.complete)
        self.assertEqual(self.run.count, 0)

    def test_resuming_with_an_edited_list_removes_uids_from_the_saved_queue(self):
        self.run.advance(self.end, self.uids)
        resumed = Run(self.path, "emulator", self.log)
        resumed.schedule(self.end + 45)
        resumed.advance(self.end + 45, ["654"])
        self.assertEqual(resumed.entry.queue, ["654"])
        self.assertEqual(Run(self.path, "emulator", self.log).entry.queue, ["654"])

    def test_follow_up_pass_uses_edited_list_and_retains_claim_history(self):
        self.run.advance(self.end, ["00123", "654", "777"])
        self.run.mark_submitted()
        self.run.finish_target("claimed")
        self.run.finish_target("unavailable")
        self.run.finish_target("unavailable")
        self.run.advance(self.end + PASSES[1], ["654", "999"])
        self.assertEqual(self.run.entry.queue, ["654", "999"])
        resumed = Run(self.path, "emulator", self.log)
        self.assertEqual(resumed.count, 1)
        self.assertEqual(resumed.entry.submitted, ["00123"])
        self.assertEqual(resumed.entry.outcomes["00123"], "claimed")

    def test_first_ten_minutes_immediately_repeat_unresolved_targets(self):
        self.run.advance(self.end, self.uids)
        self.run.finish_target("claimed")
        self.run.finish_target("unavailable")
        self.run.advance(self.end + 30, self.uids)
        self.assertEqual(self.run.entry.queue, ["654"])
        self.run.finish_target("unavailable")
        self.run.advance(self.end + POLL_SECONDS - 1, self.uids)
        self.assertEqual(self.run.entry.queue, ["654"])
        self.run.finish_target("expired")
        self.run.advance(self.end + POLL_SECONDS - .5, self.uids)
        self.assertTrue(self.run.entry.complete)

    def test_polling_deadline_defers_unvisited_targets_until_first_retry(self):
        self.assertEqual(PASSES[1:], tuple(minutes * 60 for minutes in (12, 15, 25, 40, 70, 130)))
        self.run.advance(self.end + POLL_SECONDS - 1, self.uids)
        self.run.advance(self.end + POLL_SECONDS, self.uids, visiting=True)
        self.assertEqual(self.run.target, "00123")
        self.run.finish_target("claimed")
        self.run.advance(self.end + POLL_SECONDS, self.uids)
        self.assertIsNone(self.run.target)
        self.run.advance(self.end + PASSES[1] - 1, self.uids)
        self.assertIsNone(self.run.target)
        self.run.advance(self.end + PASSES[1], self.uids)
        self.assertEqual(self.run.entry.queue, ["654"])

    def test_first_start_between_polling_and_retry_waits(self):
        self.run.advance(self.end + POLL_SECONDS, self.uids)
        self.assertIsNone(self.run.target)
        self.run.advance(self.end + PASSES[1], self.uids)
        self.assertEqual(self.run.entry.pass_index, 1)
        self.assertEqual(self.run.entry.queue, list(self.uids))

    def test_legacy_progress_keeps_results_and_counts_earlier_checks(self):
        write_json(self.path, {"emulator": {
            "end": self.end + 5, "pass_index": 3, "uids": list(self.uids),
            "outcomes": {"00123": "claimed", "654": "uid_mismatch"},
        }})
        resumed = Run(self.path, "emulator", self.log)
        self.assertEqual(resumed.entry.pass_index, 2)
        resumed.schedule(self.end + PASSES[2])
        self.assertEqual(resumed.entry.end, self.end)
        resumed.advance(self.end + PASSES[2], self.uids)
        self.assertIsNone(resumed.target)
        resumed.advance(self.end + PASSES[3], self.uids)
        self.assertEqual(resumed.entry.queue, ["654"])
        self.assertEqual(resumed.count, 1)

    def test_final_retry_and_next_settlement(self):
        self.run.advance(self.end + PASSES[-1], self.uids)
        for _ in self.uids:
            self.run.finish_target("unavailable")
        self.run.advance(self.end + PASSES[-1], self.uids)
        self.assertTrue(self.run.entry.complete)
        self.run.schedule(self.end + PASSES[-1])
        self.assertEqual(self.run.entry.end, self.end + WEEK_SECONDS)
        self.assertFalse(self.run.entry.complete)

    def test_settlement_popups_run_before_uid_search_at_the_fast_interval(self):
        device = Mock()
        device.focused_app.return_value = PACKAGE
        frame = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
        device.screenshot.return_value = frame
        runtime = Runtime(device, self.path.parent)
        runtime.begin(self.uids)
        first = Scene("notice", back=(216, 810), notice="昨日战报")
        second = Scene("notice", back=(216, 810), notice="总攻结算")
        home = Scene("home", point=(403, 787))
        detector = Mock()
        detector.read.side_effect = [first, first, second, second, home, home]
        waits = []

        def wait(delay):
            waits.append(delay)
            if len(waits) == 6:
                runtime.stop.set()

        with patch.object(runtime.stop, "wait", side_effect=wait), patch.object(runtime, "send") as send:
            with patch("toolbox.mvp_runtime.time.time", return_value=self.end):
                runtime.monitor(detector, self.run, SIZE)
        self.assertEqual([args.args[0].point for args in send.call_args_list],
                         [(216, 810), (216, 810), (403, 787)])
        self.assertEqual(waits, [FAST_FRAME_DELAY] * 6)

    def test_before_settlement_stays_at_home(self):
        device = Mock()
        device.focused_app.return_value = PACKAGE
        device.screenshot.return_value = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
        runtime = Runtime(device, self.path.parent)
        runtime.begin(self.uids)
        detector = Mock()
        detector.read.return_value = Scene("home", point=(403, 787))
        with patch.object(runtime.stop, "wait", side_effect=lambda _: runtime.stop.set()):
            with patch("toolbox.mvp_runtime.time.time", return_value=self.end - 1):
                runtime.monitor(detector, self.run, SIZE)
        device.tap.assert_not_called()
        self.assertIn("北京时间", runtime.status.message)

    def test_resume_a_sent_claim_without_sending_it_again(self):
        self.run.advance(self.end, self.uids)
        journey = Journey()
        journey.bind(self.run.target, 0)
        journey.stage = "gift"
        action, _ = journey.step(self.run, Scene("confirm_gift", (210, 847)), 1)
        self.assertIsNone(action)
        self.run.mark_submitted()
        resumed = Run(self.path, "emulator", self.log)
        self.assertTrue(resumed.awaiting_receipt)
        action, _ = journey.step(resumed, Scene("claim", (110, 840)), 1)
        self.assertIsNone(action)
        action, _ = journey.step(resumed, Scene("confirm_gift", (210, 847)), 2)
        self.assertEqual(action, Input((210, 847), next_stage="acknowledged"))
        self.assertEqual(resumed.count, 0)
        journey.stage = action.next_stage
        receipt = Scene("claimed", (216, 764))
        self.assertEqual(journey.step(resumed, receipt, 3)[0], Input(receipt.point))
        self.assertEqual(journey.step(resumed, receipt, 4)[0], Input(receipt.point))
        self.assertEqual(resumed.count, 1)
        self.assertEqual(resumed.target, "654")

    def test_unconfirmed_receipt_closes_and_keeps_submission_for_retry(self):
        self.run.advance(self.end, self.uids)
        self.run.mark_submitted()
        journey = Journey()
        journey.bind(self.run.target, 0)
        journey.stage = "receipt"
        partial = Scene("receipt", (216, 764))
        self.assertIsNone(journey.step(self.run, partial, RECEIPT_WAIT - .1)[0])
        self.assertEqual(journey.step(self.run, partial, RECEIPT_WAIT)[0], Input(partial.point))
        self.assertEqual(self.run.entry.outcomes, {"00123": "unconfirmed"})
        self.assertEqual(self.run.entry.submitted, ["00123"])
        self.assertEqual(self.run.target, "654")
        self.assertEqual(self.run.count, 0)
        self.assertEqual(journey.step(self.run, Scene(), 2 * RECEIPT_WAIT)[0], Input(android_back=True))
        visitor = Scene("visitor", point=(100, 500), back=(216, 940))
        self.assertEqual(journey.step(self.run, visitor, 6)[0], Input(visitor.back))
        home = Scene("home", (403, 787))
        self.assertEqual(journey.step(self.run, home, 7)[0], Input(home.point, next_stage="search"))
        self.assertEqual(journey.target, self.uids[1])

    def test_profile_visit_uses_the_checked_search_result(self):
        self.run.advance(self.end, self.uids)
        journey = Journey()
        journey.bind(self.run.target, 0)
        profile = Scene("profile", (60, 840), back=(216, 940))
        self.assertEqual(journey.step(self.run, profile, 1)[0], Input(profile.back))
        journey.stage = "results"
        wrong = Scene("results", (70, 500), uid="123")
        self.assertIsNone(journey.step(self.run, wrong, 2)[0])
        result = Scene("results", (70, 500), uid=self.run.target)
        open_profile, _ = journey.step(self.run, result, 2)
        self.assertEqual(open_profile, Input(result.point, next_stage="profile"))
        device = Mock()
        device.tap.side_effect = lambda point, cancelled, guard: not cancelled() and guard()
        runtime = Runtime(device, self.path.parent)
        runtime.begin(self.uids)
        self.assertFalse(runtime.send(open_profile, result, SIZE, lambda _: wrong, self.run))
        self.assertTrue(runtime.send(open_profile, result, SIZE, lambda _: result, self.run))
        journey.stage = open_profile.next_stage
        visit, _ = journey.step(self.run, profile, 3)
        self.assertEqual(visit, Input(profile.point, next_stage="visitor"))
        self.assertTrue(runtime.send(visit, profile, SIZE, lambda _: profile, self.run))

    def test_changed_scene_and_pause_prevent_claim_input(self):
        self.run.advance(self.end, self.uids)
        device = Mock()
        runtime = Runtime(device, self.path.parent)
        scene = Scene("claim", (110, 840))
        device.tap.side_effect = lambda point, cancelled, guard: not cancelled() and guard()
        runtime.begin(self.uids)
        self.assertFalse(runtime.send(Input(scene.point, claim=True), scene, SIZE,
                                      lambda _: Scene("unknown"), self.run))
        self.assertFalse(self.run.awaiting_receipt)
        runtime.pause()
        self.assertFalse(runtime.send(Input(scene.point, claim=True), scene, SIZE, lambda _: scene, self.run))
        self.assertFalse(self.run.awaiting_receipt)

    def test_waits_for_auto_focus_after_arriving_then_exits_if_no_gift(self):
        self.run.advance(self.end, self.uids)
        journey = Journey()
        journey.bind(self.run.target, 0)
        journey.stage = "visitor"
        scene = Scene("visitor", back=(216, 932))
        arrived = 8
        self.assertIsNone(journey.step(self.run, scene, arrived)[0])
        self.assertIsNone(journey.step(self.run, scene, arrived + 1.49)[0])
        self.assertEqual(self.run.target, self.uids[0])
        self.assertEqual(journey.step(self.run, scene, arrived + 1.5)[0], Input(scene.back))
        self.assertEqual(self.run.target, self.uids[1])
        self.assertEqual(journey.stage, "return")

    def test_opens_the_auto_focused_gift_as_soon_as_its_marker_appears(self):
        self.run.advance(self.end, self.uids)
        journey = Journey()
        journey.bind(self.run.target, 0)
        journey.stage = "visitor"
        self.assertIsNone(journey.step(self.run, Scene("visitor", back=(216, 932)), 8)[0])
        focused = Scene("visitor", (205, 471), back=(216, 932))
        self.assertEqual(journey.step(self.run, focused, 9.25)[0], Input(focused.point, next_stage="gift"))

    def test_moving_gift_is_rechecked_before_tap_and_logged_after_opening(self):
        self.run.advance(self.end, self.uids)
        uid = self.run.target
        device = Mock()
        device.focused_app.return_value = PACKAGE
        device.screenshot.return_value = np.zeros((960, 432, 3), np.uint8)
        taps = []

        def tap(point, cancelled, guard):
            if cancelled() or not guard():
                return False
            taps.append(point)
            return True

        device.tap.side_effect = tap
        runtime = Runtime(device, self.path.parent)
        runtime.log = Mock()
        runtime.begin(self.uids)
        journey = Journey()
        journey.bind(uid, 0)
        journey.stage = "visitor"
        camp = Scene("visitor", (90, 680), (216, 932), marker_scale=1.35)
        moving = Scene("visitor", (96, 680), camp.back, marker_scale=1.35)
        stable = Scene("visitor", (93, 684), camp.back, marker_scale=1.35)
        options = Scene("claim", (120, 845), back=camp.back)
        detector = Mock()
        detector.read.side_effect = [camp, moving, camp, stable, options]
        waits = []

        def wait(delay):
            waits.append(delay)
            if len(waits) == 3:
                runtime.stop.set()

        with patch("toolbox.mvp_runtime.Journey", return_value=journey), \
                patch("toolbox.mvp_runtime.time.time", return_value=self.end), \
                patch("toolbox.mvp_runtime.time.monotonic", return_value=10.), \
                patch.object(runtime.stop, "wait", side_effect=wait):
            runtime.monitor(detector, self.run, (1080, 2400))
        self.assertEqual(taps, [(225, 1700)])
        runtime.log.write.assert_any_call("点击营地礼盒", UID=uid, 倍率=1.35,
                                          识别坐标=(90, 680), 点击坐标=(225, 1700))
        runtime.log.write.assert_any_call("礼盒入口复核", UID=uid, 结果="已打开", 回显="claim")
        self.assertEqual(runtime.log.write.call_count, 2)

    def test_unstable_marker_exits_on_deadline_using_verified_back_button(self):
        self.run.advance(self.end, self.uids)
        journey = Journey()
        journey.bind(self.run.target, 0)
        journey.stage = "visitor"
        first = Scene("visitor", (90, 680), (216, 932), marker_scale=1.)
        moving = Scene("visitor", (102, 680), first.back, marker_scale=1.)
        device = Mock()
        device.tap.side_effect = lambda point, cancelled, guard: not cancelled() and guard()
        runtime = Runtime(device, self.path.parent)
        runtime.log = Mock()
        runtime.begin(self.uids)
        open_gift, _ = journey.step(self.run, first, 1)
        self.assertFalse(runtime.send(open_gift, first, SIZE, lambda _: moving, self.run))
        leave, _ = journey.step(self.run, moving, 1 + GIFT_FOCUS_WAIT + .01)
        self.assertEqual(leave, Input(first.back))
        self.assertTrue(runtime.send(leave, moving, SIZE, lambda _: first, self.run))
        self.assertFalse(runtime.send(leave, moving, SIZE, lambda _: Scene("home"), self.run))
        runtime.log.write.assert_not_called()

    def test_only_reaching_the_hall_does_not_confirm_opening_a_gift(self):
        self.run.advance(self.end, self.uids)
        uid = self.run.target
        device = Mock()
        device.focused_app.return_value = PACKAGE
        device.screenshot.return_value = np.zeros((960, 432, 3), np.uint8)
        runtime = Runtime(device, self.path.parent)
        runtime.log = Mock()
        runtime.begin(self.uids)
        runtime.pending_marker_uid = uid
        journey = Journey()
        journey.bind(uid, 0)
        journey.stage = "gift"
        detector = Mock()
        detector.read.side_effect = [Scene("gift"), Scene("hall"), Scene("hall")]

        def wait(_):
            if detector.read.call_count == 3:
                runtime.stop.set()

        with patch("toolbox.mvp_runtime.Journey", return_value=journey), \
                patch("toolbox.mvp_runtime.time.time", return_value=self.end), \
                patch("toolbox.mvp_runtime.time.monotonic", return_value=8.), \
                patch.object(runtime.stop, "wait", side_effect=wait):
            runtime.monitor(detector, self.run, SIZE)
        runtime.log.write.assert_called_once_with("礼盒入口复核", UID=uid, 结果="未确认打开", 回显=None)

    def test_search_that_stays_on_suggestions_yields_to_the_next_uid(self):
        self.run.advance(self.end, self.uids)
        journey = Journey()
        journey.bind(self.run.target, 0)
        journey.stage = "results"
        suggestions = Scene("friends", (392, 399), (216, 932), self.run.target)
        self.assertIsNone(journey.step(self.run, suggestions, SEARCH_RESULT_WAIT - .1)[0])
        self.assertEqual(self.run.target, self.uids[0])
        result = Scene("results", (71, 493), suggestions.back, self.run.target)
        self.assertEqual(journey.step(self.run, result, SEARCH_RESULT_WAIT)[0],
                         Input(result.point, next_stage="profile"))
        self.assertIsNone(journey.step(self.run, suggestions, SEARCH_RESULT_WAIT)[0])
        self.assertEqual(self.run.target, self.uids[1])

    def test_reuses_find_friends_after_exiting_a_visitor_camp(self):
        self.run.advance(self.end, self.uids)
        journey = Journey()
        journey.bind(self.run.target, 0)
        past_uid = journey.target
        self.run.finish_target("unavailable")
        journey.stage = "return"
        search = (392, 396)
        stale_result = Scene("results", (71, 493), (216, 932), past_uid, search_button=search)
        open_editor, _ = journey.step(self.run, stale_result, 1)
        self.assertEqual(open_editor, Input((100, 396), next_stage="typing"))
        self.assertEqual(journey.target, self.uids[1])
        journey.stage = open_editor.next_stage
        filled_editor = Scene("editor", (403, 936), uid=past_uid)
        self.assertEqual(journey.step(self.run, filled_editor, 2)[0], Input(clear_uid=past_uid))
        blank_editor = Scene("editor", (403, 936), uid="")
        self.assertEqual(journey.step(self.run, blank_editor, 3)[0], Input(uid=self.uids[1]))
        stale_after_edit = Scene("results", stale_result.point, stale_result.back, self.uids[1],
                                 search_button=search)
        self.assertEqual(journey.step(self.run, stale_after_edit, 4)[0],
                         Input(stale_result.back, next_stage="search"))
        cleared_results = Scene("friends", back=(216, 932), uid=self.uids[1], search_button=search)
        self.assertEqual(journey.step(self.run, cleared_results, 4)[0], Input(search, next_stage="results"))


def read_fixture(path, flags=cv2.IMREAD_COLOR):
    # The Windows portable verifier extracts into a path containing Chinese characters.
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), flags)
    if image is None:
        raise ValueError(f"Cannot decode replay fixture: {path}")
    return image


class ReplayTests(unittest.TestCase):
    def test_original_aspect_gifts_across_camp_at_five_sizes(self):
        assets = Path(__file__).with_name("assets")
        # Only the annotated bubble is composited; its original building stays behind.
        source = read_fixture(assets / "mvp-camp-gift.png", cv2.IMREAD_UNCHANGED)
        source[source[:, :, 3] == 0] = 0
        camp = read_fixture(assets / "mvp-visitor-camp.jpg")
        detector = Detector(Mock())
        self.assertEqual(detector.read(camp, looking_for_gift=True), Scene("visitor", back=(216, 932)))
        cases = ((.50, 50, 190), (.67, 335, 260), (1., 215, 490), (1.33, 90, 680), (2., 345, 735))
        for scale, x, y in cases:
            interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
            gift = cv2.resize(source, None, fx=scale, fy=scale, interpolation=interpolation)
            frame = camp.copy()
            left, top = x - round(39 * scale), y - round(40 * scale)
            height, width = gift.shape[:2]
            background = frame[top:top+height, left:left+width]
            mixed = gift[:, :, :3] + background * (1 - gift[:, :, 3:4] / 255.)
            background[:] = np.clip(mixed.round(), 0, 255).astype(np.uint8)
            _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 84])
            compressed = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
            for size in ((1080, 2400), (720, 1600)):
                with self.subTest(scale=scale, point=(x, y), size=size):
                    native = cv2.resize(compressed, size, interpolation=cv2.INTER_NEAREST)
                    scene = detector.read(cv2.resize(native, SIZE, interpolation=cv2.INTER_AREA),
                                          looking_for_gift=True)
                    self.assertEqual(scene.kind, "visitor")
                    self.assertIsNotNone(scene.point)
                    self.assertLessEqual(np.hypot(scene.point[0] - x, scene.point[1] - y), 1)
                    self.assertAlmostEqual(scene.marker_scale, scale, delta=.05)

    def test_highest_scoring_color_valid_gift_wins(self):
        assets = Path(__file__).with_name("assets")
        detector = Detector(Mock())
        camp = read_fixture(assets / "mvp-visitor-camp.jpg")
        gift = read_fixture(assets / "mvp-camp-gift.png")
        gray = cv2.cvtColor(gift, cv2.COLOR_BGR2GRAY)
        camp[190:268, 40:120] = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        self.assertIsNone(detector.read(camp, looking_for_gift=True).point)
        camp[320:398, 70:150] = cv2.GaussianBlur(gift, (3, 3), .65)
        self.assertEqual(detector.read(camp, looking_for_gift=True).point, (109, 360))
        camp[600:678, 260:340] = gift
        scene = detector.read(camp, looking_for_gift=True)
        self.assertEqual((scene.point, scene.marker_scale), ((299, 640), 1.))

    def test_gift_matches_independently_of_its_building(self):
        assets = Path(__file__).with_name("assets")
        source = read_fixture(assets / "mvp-camp-gift.png", cv2.IMREAD_UNCHANGED)
        camp = read_fixture(assets / "mvp-visitor-camp.jpg")
        detector = Detector(Mock())
        bubble = source[:, :, 3] != 0
        region = camp[420:498, 170:250]
        original_background = region.copy()
        for backdrop in (original_background, source[:, :, :3]):
            region[:] = backdrop
            region[bubble] = source[:, :, :3][bubble]
            scene = detector.read(camp, looking_for_gift=True)
            self.assertEqual((scene.point, scene.marker_scale), ((209, 460), 1.))
        # Keep the real building pixels and remove only the icon.
        region[bubble] = original_background[bubble]
        self.assertIsNone(detector.read(camp, looking_for_gift=True).point)

    def test_home_friends_button_at_camp_and_candy_machine_heights(self):
        detector = Detector(Mock())
        for friend_y in (784, 840):
            gray = np.zeros((960, 432), np.uint8)
            for name, x, y in (("play", 125, 936), ("gold", 212, 936), ("friend-icon", 402, friend_y)):
                template = detector.templates[name]
                h, w = template.shape
                left, top = x - w // 2, y - h // 2
                gray[top:top + h, left:left + w] = template
            self.assertEqual(detector.read(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)), Scene("home", (402, friend_y)))

    def test_visit_button_on_a_short_player_card(self):
        ocr = Mock()
        detector = Detector(ocr)
        gray = np.zeros((SIZE[1], SIZE[0]), np.uint8)
        for name, (x, y) in (("magnifier", (392, 395)), ("visit", (62, 805))):
            template = detector.templates[name]
            height, width = template.shape
            left, top = x - width // 2, y - height // 2
            gray[top:top + height, left:left + width] = template
        close = (216, 932)
        self.assertEqual(detector.find_player(gray, close), Scene("profile", (62, 805), close))
        ocr.read.assert_not_called()

    def test_visitor_camp_with_an_unlabeled_like_button(self):
        detector = Detector(Mock())
        gray = np.zeros((SIZE[1], SIZE[0]), np.uint8)
        like = detector.templates["visitor-like"][:45]
        close = detector.templates["close"]
        gray[795:795 + like.shape[0], 365:365 + like.shape[1]] = like
        gray[918:918 + close.shape[0], 201:201 + close.shape[1]] = close
        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        self.assertEqual(detector.read(frame).kind, "visitor")

    def test_gift_controls_follow_moved_buttons_and_reward_at_five_sizes(self):
        assets = Path(__file__).with_name("assets")
        source = read_fixture(assets / "mvp-gift-controls.png")
        blessing, choose, recorded_ok, title, orb = np.vsplit(source, [32, 68, 110, 166])
        # The video player covers the bottom of the label in the recorded button.
        clean_ok = read_fixture(assets / "popup-okay-button.png")
        ocr = Mock()
        ocr.read_lines.return_value = [[]]
        detector = Detector(ocr)

        def place(frame, control, scale, cx, cy):
            interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
            patch = cv2.resize(control, None, fx=scale, fy=scale, interpolation=interpolation)
            h, w = patch.shape[:2]
            x, y = cx - w//2, cy - h//2
            frame[y:y+h, x:x+w] = patch

        cases = ((.50, 56, 187), (.67, 353, 678), (1., 120, 396), (1.33, 304, 810), (2., 186, 556))
        for scale, x, y in cases:
            for heading, control, kind in ((blessing, choose, "claim"), (None, recorded_ok, "confirm_gift"),
                                           (None, clean_ok, "confirm_gift"),
                                           (title, orb, "claimed")):
                with self.subTest(scale=scale, point=(x, y), kind=kind, clean_ok=control is clean_ok):
                    frame = np.full((SIZE[1], SIZE[0], 3), 20, np.uint8)
                    # Shift the label separately so it cannot serve as a fixed offset for taps.
                    if heading is not None:
                        place(frame, heading, scale, SIZE[0] - x, y - round(112 * scale))
                    place(frame, control, scale, x, y)
                    _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    replay = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
                    scene = detector.read(replay, looking_for_gift=True, gift_open=True)
                    self.assertEqual(scene.kind, kind)
                    tx, ty = scene.point
                    if kind == "claimed":
                        self.assertAlmostEqual(tx, x, delta=5)
                        self.assertGreater(ty, y + round(orb.shape[0] * scale / 2))
                        self.assertLessEqual(replay[ty, tx].max(), 45)
                    else:
                        self.assertLessEqual(np.hypot(tx - x, ty - y), 2)

    def test_gift_ok_requires_the_correct_label_and_an_open_gift(self):
        ocr = Mock()
        ocr.read_lines.return_value = [[]]
        detector = Detector(ocr)
        assets = Path(__file__).with_name("assets")
        ok = read_fixture(assets / "popup-okay-button.png")
        choose = read_fixture(assets / "mvp-gift-controls.png")[32:68]
        confirm = read_fixture(assets.parents[1] / "assets/rally/result-confirm.png")
        for control, opened in ((ok, False), (choose, True), (confirm, True)):
            frame = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
            h, w = control.shape[:2]
            frame[328:328+h, 77:77+w] = control
            scene = detector.read(frame, looking_for_gift=True, gift_open=opened)
            self.assertEqual(scene, Scene())

    def test_public_recording_claim_and_confirmation_without_upper_labels(self):
        source = Path(__file__).with_name("assets") / "mvp-gift-replay.jpg"
        frames = np.hsplit(read_fixture(source), 4)
        detector = Detector(Mock())
        for size in ((1080, 2400), (720, 1600)):
            with self.subTest(size=size):
                options, confirm, receipt = [
                    cv2.resize(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), SIZE,
                               interpolation=cv2.INTER_AREA) for frame in frames[1:]
                ]
                scenes = [detector.read(frame, looking_for_gift=True, gift_open=True)
                          for frame in (options, confirm, receipt)]
                self.assertEqual([scene.kind for scene in scenes], ["claim", "confirm_gift", "claimed"])
                self.assertLess(scenes[0].point[0], SIZE[0] // 2)
                x, y = scenes[-1].point
                self.assertAlmostEqual(x, 216, delta=5)
                self.assertGreater(y, 638)
                receipt[638:] = 90
                above = detector.read(receipt, looking_for_gift=True, gift_open=True)
                self.assertEqual(above.kind, "claimed")
                self.assertLess(above.point[1], 395)
                receipt[395:638, 145:287] = 0
                partial = detector.read(receipt, looking_for_gift=True, gift_open=True)
                self.assertEqual(partial.kind, "receipt")
                self.assertIsNotNone(partial.point)
                receipt[200:] = 90
                blocked = detector.read(receipt, looking_for_gift=True, gift_open=True)
                self.assertEqual(blocked, Scene("receipt"))
                self.assertEqual(detector.read(options).kind, "unknown")
                self.assertEqual(detector.read(confirm, looking_for_gift=True).kind, "unknown")
                options[790:916, :SIZE[0] // 2] = 0
                right = detector.read(options, looking_for_gift=True)
                self.assertEqual(right.kind, "claim")
                self.assertGreater(right.point[0], SIZE[0] // 2)
                options[588:721] = 0
                self.assertEqual(detector.read(options, looking_for_gift=True).kind, "unknown")

    def test_gift_result_text_requires_an_open_gift(self):
        ocr = Mock()
        ocr.read_lines.return_value = [[("已 抢 完", (30, 61, 86, 90))]]
        detector = Detector(ocr)
        frame = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
        self.assertEqual(detector.read(frame, looking_for_gift=True).kind, "unknown")
        ocr.read_lines.assert_not_called()
        self.assertEqual(detector.read(frame, looking_for_gift=True, gift_open=True).kind, "empty")
        self.assertEqual(ocr.read_lines.call_args.args[0][0][1].shape, frame.shape[:2])
