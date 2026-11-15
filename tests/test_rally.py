# SPDX-License-Identifier: GPL-3.0-only
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from rally.runtime import Runtime
from rally.session import Action, Session
from rally.vision import Detector, Invite, Scene, button_status


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.ocr = Mock()
        self.detector = Detector(self.ocr)
        self.frame = np.zeros((960, 432, 3), np.uint8)

    def place(self, name, x, y):
        template = self.detector.templates[name]
        h, w = template.shape
        self.frame[y:y + h, x:x + w] = template[:, :, None]

    def test_chat_finds_only_active_cards_and_requires_faction_anchors(self):
        self.place("chat-rally", 227, 555)
        self.frame[634:667, 154:370] = (35, 208, 142)
        self.assertEqual(self.detector.read(self.frame).kind, "unknown")
        self.place("faction-notice", 87, 190)
        self.place("chat-emoji", 296, 750)
        scene = self.detector.read(self.frame)
        self.assertEqual(scene.kind, "chat")
        self.assertEqual(len(scene.invites), 1)
        self.assertEqual(scene.invites[0].point, (274, 587))
        self.frame[634:667, 154:370] = (133, 133, 133)
        self.assertEqual(self.detector.read(self.frame), Scene("chat"))
        self.ocr.read.assert_not_called()

    def test_detail_requires_both_a_green_button_and_participation_text(self):
        self.place("detail-roster", 8, 585)
        self.place("detail-back", 14, 895)
        self.ocr.read.return_value = ["参 与", "参与"]
        self.assertEqual(self.detector.read(self.frame).kind, "detail")
        self.frame[892:936, 74:423] = (35, 208, 142)
        self.place("detail-participate", 221, 899)
        self.assertEqual(self.detector.read(self.frame).kind, "eligible")
        self.ocr.read.return_value = ["参与 50", "参与"]
        self.assertEqual(self.detector.read(self.frame).kind, "detail")

    def test_another_rally_title_uses_the_same_card_shape(self):
        self.place("faction-notice", 87, 190)
        self.place("chat-emoji", 296, 750)
        self.frame[632:662, 154:370] = (35, 208, 142)
        self.ocr.read.return_value = ["我发起了强力总攻！"]
        self.assertEqual(len(self.detector.read(self.frame).invites), 1)
        self.ocr.read.return_value = ["我发起了换卡！"]
        self.assertEqual(self.detector.read(self.frame), Scene("chat"))

    def test_same_tile_rallies_are_applied_separately(self):
        def render_chat(cards):
            self.frame.fill(0)
            self.place("faction-notice", 87, 190)
            self.place("chat-emoji", 296, 750)
            for y, name, stamp in cards:
                self.frame[y - 60:y + 77, 144:356] = 242
                for label, origin in ((name, (147, y - 16)), (stamp, (235, y - 44)),
                                      ("9, 12", (228, y + 35))):
                    cv2.putText(self.frame, label, origin, cv2.FONT_HERSHEY_SIMPLEX,
                                .35, (85, 85, 85), 1)
                self.place("chat-rally", 227, y)
                self.frame[y + 79:y + 112, 154:370] = (35, 208, 142)
            return self.detector.read(self.frame)

        for name, stamp in (("B", "09:22"), ("A", "09:57")):
            with self.subTest(name=name, stamp=stamp):
                original = render_chat([(340, "A", "09:22"), (555, name, stamp)])
                newest, oldest = original.invites
                self.assertNotEqual(newest.key, oldest.key)

                session = Session()
                for start, offset, expected in ((0, 0, newest), (6, -12, oldest)):
                    chat = render_chat([(340 + offset, "A", "09:22"), (555 + offset, name, stamp)])
                    inspect, _ = session.step(chat, start)
                    self.assertEqual(inspect.invite.key, expected.key)
                    session.record(inspect, start)
                    apply, _ = session.step(Scene("eligible"), start + 1)
                    self.assertEqual(apply.kind, "apply")
                    session.record(apply, start + 1)
                    back, _ = session.step(Scene("applied"), start + 2)
                    self.assertEqual(back.kind, "back")
                    session.record(back, start + 2)
                    open_chat, _ = session.step(Scene("map"), start + 3)
                    self.assertEqual(open_chat.kind, "open_chat")
                    session.record(open_chat, start + 3)

                self.assertIsNone(session.step(original, 12)[0])
                self.assertEqual(session.count, 2)

    def test_chat_card_uses_static_labels_while_the_background_changes(self):
        self.place("faction-notice", 87, 190)
        self.place("chat-emoji", 296, 750)
        self.place("chat-rally", 227, 555)
        self.frame[521:543, 144:333] = 242
        self.frame[525:536, 149:160] = 42
        self.frame[634:667, 154:370] = (35, 208, 142)
        before = self.detector.read(self.frame)
        self.frame[577:597, 225:348] = 170
        self.assertEqual(len(before.invites), 1)
        self.assertEqual(self.detector.read(self.frame), before)

    def test_list_uses_the_right_button_and_skips_battling_or_paid_rows(self):
        self.place("list-title", 78, 244)
        self.place("list-close", 200, 920)
        for index, start in enumerate((310, 480, 650)):
            end = start + 132
            self.frame[start:end, 29:43] = 241
            self.frame[start + 14:start + 26, 145:158 + index] = 255
            self.frame[end - 52:end - 18, 283:389] = (35, 208, 142) if index else 143
        self.ocr.read.return_value = ["战斗中", "战斗中", "参与", "参与", "参与", "参与 20"]
        before = self.detector.read(self.frame)
        self.assertEqual(before.kind, "list")
        self.assertEqual(before.close, (216, 936))
        self.assertEqual(len(before.viewport), 3)
        self.assertEqual(len(before.invites), 1)
        selected = before.invites[0]
        self.assertEqual(selected.point, (336, 577))
        self.assertTrue(selected.can_submit)

        self.frame[560:594, 283:389] = 143
        self.ocr.read.return_value[2:4] = ["申请中", "申请中"]
        after = self.detector.read(self.frame)
        self.assertEqual(after.invites, ())
        self.assertEqual(after.applied, {selected.key})
        self.assertEqual(after.viewport, before.viewport)

    def test_already_applied_detail_is_recognized_without_ocr(self):
        self.place("detail-roster", 8, 585)
        self.place("detail-back", 14, 895)
        self.place("detail-applied", 210, 899)
        self.assertEqual(self.detector.read(self.frame).kind, "applied")
        self.ocr.read.assert_not_called()

    def test_home_requires_both_bottom_navigation_labels(self):
        self.place("home-gold", 190, 922)
        self.assertEqual(self.detector.read(self.frame), Scene("unknown"))
        self.place("home-play", 110, 926)
        self.assertEqual(self.detector.read(self.frame), Scene("home"))

    def test_button_text_keeps_unconfirmed_or_cost_actions_out(self):
        self.assertEqual(button_status(["参与", ""], True), "eligible")
        self.assertEqual(button_status(["参与", ""], False), "detail")
        self.assertEqual(button_status(["参与", "消耗 20 饮料"], True), "detail")
        self.assertEqual(button_status(["总攻", "发起"], False), "detail")
        self.assertEqual(button_status(["申 请 中", ""], False), "applied")


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.run = Session()
        self.invite = Invite("tile", (270, 500))
        self.chat = Scene("chat", (self.invite,))

    def test_entire_flow_counts_only_confirmed_applications_and_skips_duplicate(self):
        open_chat, _ = self.run.step(Scene("map"), 0)
        self.assertEqual(open_chat.kind, "open_chat")
        self.run.record(open_chat, 0)
        inspect, _ = self.run.step(self.chat, 2)
        self.assertEqual(inspect.kind, "inspect")
        self.run.record(inspect, 2)
        self.assertIsNone(self.run.step(Scene("map"), 3)[0])
        apply, _ = self.run.step(Scene("eligible"), 4)
        self.assertEqual(apply.kind, "apply")
        self.run.record(apply, 4)
        self.assertEqual(self.run.count, 0)
        self.assertIsNone(self.run.step(Scene("eligible"), 6)[0])
        back, _ = self.run.step(Scene("applied"), 7)
        self.assertEqual(back.kind, "back")
        self.assertEqual(self.run.count, 1)
        self.run.record(back, 7)
        self.assertIsNone(self.run.step(self.chat, 9)[0])
        self.assertEqual(self.run.count, 1)

    def test_timed_out_submission_is_not_sent_again(self):
        inspect, _ = self.run.step(self.chat, 0)
        self.run.record(inspect, 0)
        apply, _ = self.run.step(Scene("eligible"), 1)
        self.run.record(apply, 1)
        self.assertIsNone(self.run.step(Scene("unknown"), 14)[0])
        back, _ = self.run.step(Scene("eligible"), 15)
        self.assertEqual(back.kind, "back")
        self.assertEqual(self.run.count, 0)
        self.run.record(back, 15)
        self.assertIsNone(self.run.step(self.chat, 18)[0])

    def test_manually_opened_detail_does_not_submit(self):
        action, _ = self.run.step(Scene("eligible"), 0)
        self.assertEqual(action.kind, "back")

    def test_relaunch_resumes_via_home_and_keeps_application_state(self):
        invite = Invite("list:pending", (336, 420), can_submit=True)
        self.run.count = 1
        self.run.record(Action("select", "list", invite.point, invite), 0)
        self.run.game_exited(2)
        self.assertIn(invite.key, self.run.skipped)
        self.assertIsNone(self.run.pending)
        enter, _ = self.run.step(Scene("home"), 7)
        self.assertEqual(enter.kind, "open_gold")
        self.assertFalse(enter.valid_for(Scene("unknown")))
        self.run.record(enter, 7)
        chat, _ = self.run.step(Scene("map"), 8)
        self.assertEqual(chat.kind, "open_chat")
        self.run.record(chat, 8)
        self.assertIsNone(self.run.step(Scene("chat"), 9)[0])
        self.assertEqual(self.run.count, 1)

    def test_multi_rally_list_confirms_each_row_then_returns_to_chat(self):
        first = Invite("list:first", (336, 420), can_submit=True)
        second = Invite("list:second", (336, 590))
        close = (216, 936)
        both = Scene("list", (first, second), close=close)
        one_left = Scene("list", (second,), frozenset({first.key}), close)
        done = Scene("list", close=close)
        steps = (
            (0, self.chat, "inspect", 0), (1, both, "select", 0),
            (2, one_left, "select", 1), (3, Scene("eligible"), "apply", 1),
            (4, Scene("applied"), "back", 2), (5, done, "scroll_list", 2),
            (7, done, "scroll_list", 2), (9, done, "close_list", 2),
            (10, Scene("map"), "open_chat", 2), (11, self.chat, None, 2),
        )
        for now, scene, expected, count in steps:
            with self.subTest(now=now):
                action, _ = self.run.step(scene, now)
                self.assertEqual(action.kind if action else None, expected)
                self.assertEqual(self.run.count, count)
                if action:
                    self.assertTrue(action.valid_for(scene))
                    self.run.record(action, now)

    def test_unconfirmed_list_click_retries_the_other_row_only(self):
        first = Invite("list:first", (336, 420), can_submit=True)
        second = Invite("list:second", (336, 590), can_submit=True)
        scene = Scene("list", (first, second), close=(216, 936))
        select, _ = self.run.step(scene, 0)
        self.run.record(select, 0)
        self.assertIsNone(self.run.step(scene, 2)[0])
        followup, _ = self.run.step(scene, 11)
        self.assertEqual(followup.invite, second)
        self.assertEqual(self.run.count, 0)


class GuardTests(unittest.TestCase):
    def test_stale_card_or_manual_pause_blocks_action(self):
        device = Mock()
        device.foreground.return_value = True
        device.tap.side_effect = lambda point, cancelled, guard: not cancelled() and guard() and not cancelled()
        runtime = Runtime(device)
        runtime.enabled.set()
        runtime.capture = Mock()
        detector = Mock()
        invite = Invite("tile", (270, 500))
        action = Action("inspect", "chat", invite.point, invite)
        detector.read.return_value = Scene("chat", (Invite("different", (270, 500)),))
        self.assertFalse(runtime.send(action, detector, (1080, 2400)))
        self.assertIsNone(runtime.session.pending)
        runtime.enabled.clear()
        device.tap.reset_mock()
        self.assertFalse(runtime.send(action, detector, (1080, 2400)))
        device.tap.assert_not_called()

    def test_observation_does_not_dispatch(self):
        device = Mock()
        runtime = Runtime(device, observe=True)
        runtime.enabled.set()
        self.assertFalse(runtime.send(Action("open_chat", "map", (403, 788)), Mock(), (1080, 2400)))
        device.tap.assert_not_called()

    def test_game_exit_on_launcher_recovers_with_a_retry_interval(self):
        device = Mock(launcher_package="android.home")
        device.game_running.return_value = False
        runtime = Runtime(device)
        runtime.enabled.set()
        runtime.last_game_focus = 100
        runtime.recover_on_launcher("android.home", 101)
        device.launch_game.assert_not_called()
        runtime.recover_on_launcher("android.home", 103)
        device.launch_game.assert_called_once()
        self.assertTrue(runtime.recovering)
        runtime.recover_on_launcher("android.home", 110)
        device.launch_game.assert_called_once()
        runtime.recover_on_launcher("android.home", 119)
        self.assertEqual(device.launch_game.call_count, 2)
        runtime.enabled.clear()
        self.assertTrue(device.launch_game.call_args.args[0]())

    def test_background_game_or_other_foreground_does_not_trigger_relaunch(self):
        device = Mock(launcher_package="android.home")
        runtime = Runtime(device)
        runtime.enabled.set()
        runtime.last_game_focus = 100
        device.game_running.return_value = True
        runtime.recover_on_launcher("android.home", 101)
        runtime.recover_on_launcher("android.home", 103)
        runtime.recover_on_launcher("android.browser", 104)
        device.game_running.return_value = False
        runtime.recover_on_launcher("android.home", 105)
        runtime.recover_on_launcher("android.home", 107)
        device.launch_game.assert_not_called()


if __name__ == "__main__":
    unittest.main()
