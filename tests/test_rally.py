# SPDX-License-Identifier: GPL-3.0-only
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np

from rally.runtime import Runtime
from rally.session import Action, Session
from rally.vision import ASSETS, FACTION_HEADER, DetailKey, Detector, Invite, Scene, button_status
from toolbox.android import PACKAGE


HOME = Scene("home", action_point=(216, 914))
MAP = Scene("map", action_point=(403, 788))
APPLIED = Scene("applied", close=(33, 915))


def eligible_detail(detail_key="selected"):
    key = None
    if detail_key is not None:
        ink = np.zeros((22, 80), np.uint8)
        cv2.putText(ink, detail_key, (3, 17), cv2.FONT_HERSHEY_SIMPLEX, .6, 255, 2)
        key = DetailKey(ink.tobytes())
    return Scene("eligible", close=(33, 915), action_point=(247, 913), detail_key=key,
                 participate_box=(72, 894, 422, 933))


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.ocr = Mock()
        self.detector = Detector(self.ocr)
        self.frame = np.zeros((960, 432, 3), np.uint8)

    def place(self, name, x, y):
        template = self.detector.templates[name]
        h, w = template.shape
        self.frame[y:y + h, x:x + w] = template[:, :, None]

    def place_color(self, name, x, y):
        png = (ASSETS / f"{name}.png").read_bytes()
        template = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
        h, w = template.shape[:2]
        self.frame[y:y + h, x:x + w] = template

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

    def test_chat_recognizes_shifted_notice_as_announcement_content_changes(self):
        self.place("faction-notice", 96, 190)
        self.place("chat-emoji", 296, 750)
        self.place("chat-rally", 227, 555)
        self.frame[634:667, 154:370] = (35, 208, 142)
        self.frame[219:288, 96:391] = 248
        before = self.detector.read(self.frame)
        self.frame[219:288, 96:391] = 135
        self.assertEqual(before.kind, "chat")
        self.assertEqual(len(before.invites), 1)
        self.assertEqual(self.detector.read(self.frame), before)
        self.ocr.read.assert_not_called()

    def test_fullscreen_chat_checks_visible_cards_and_rechecks_expiry_before_inspection(self):
        self.place("chat-emoji", 311, 852)
        self.place("faction-notice", 75, 67)
        for y in (122, 297, 511, 713):
            self.place("chat-rally", 216, y)
            self.frame[y + 79:y + 110, 141:360] = (35, 208, 142)
        self.frame[376:407, 141:360] = 156
        self.frame[590:621, 141:360] = 156
        scene = self.detector.read(self.frame)
        self.assertEqual(scene.kind, "chat")
        self.assertEqual([item.point for item in scene.invites], [(263, 745), (263, 154)])
        self.assertEqual(sorted(y for _, y in scene.unavailable_chat), [297, 511])
        action, _ = Session().step(scene, 0)
        self.assertEqual((action.kind, action.point), ("inspect", (263, 745)))
        self.frame[792:823, 141:360] = 156
        self.assertFalse(action.valid_for(self.detector.read(self.frame)))
        self.ocr.read.assert_not_called()

    def test_fullscreen_chat_excludes_clipped_buttons_and_checks_other_titles(self):
        self.place("chat-emoji", 311, 852)
        self.place("faction-notice", 75, 67)
        self.place("chat-rally", 216, 735)
        self.frame[814:833, 141:360] = (35, 208, 142)
        self.frame[245:275, 141:360] = (35, 208, 142)
        self.ocr.read.return_value = ["我发起了强力总攻！"]
        scene = self.detector.read(self.frame)
        self.assertEqual([item.point for item in scene.invites], [(263, 200)])
        self.ocr.read.return_value = ["我发起了换卡！"]
        self.assertEqual(self.detector.read(self.frame).invites, ())

    def test_fullscreen_chat_keeps_channel_and_header_checks_in_the_same_panel(self):
        self.place("chat-emoji", 311, 852)
        self.place("faction-notice", 87, 190)
        self.place("chat-find", 22, 652)
        self.place("chat-rally", 216, 511)
        self.frame[590:621, 141:360] = (35, 208, 142)
        self.assertEqual(self.detector.read(self.frame).kind, "unknown")
        self.frame[652:698, 22:71] = 0
        self.place("chat-find", 10, 843)
        self.frame[879:889, 10:59] = 0
        self.frame[750:762, 16:53] = 245
        self.ocr.read.return_value = ["藍 色 方", ""]
        scene = self.detector.read(self.frame)
        self.assertEqual((scene.kind, scene.faction_channel), ("chat_channels", (34, 756)))
        self.assertFalse(scene.invites)
        self.frame[16:36, 84:144] = 242
        self.ocr.read.return_value = ["蓝色方"]
        self.assertEqual(self.detector.read(self.frame).kind, "chat")

    def test_collapsed_channels_ignore_private_contacts_and_require_a_lit_close(self):
        self.place("chat-emoji", 311, 852)
        self.place("chat-find", 10, 843)
        self.place("chat-channels-collapsed", 8, 92)
        self.place("list-close", 200, 915)
        self.frame[356:368, 16:53] = 245
        scene = self.detector.read(self.frame)
        self.assertEqual(scene, Scene("chat_channels", close=(216, 931), action_point=(37, 120)))
        self.frame[915:947, 200:233] //= 2
        self.assertIsNone(self.detector.read(self.frame).close)
        self.ocr.read.assert_not_called()

    def test_fullscreen_alliance_labels_are_matched_by_row_and_checked_after_switching(self):
        self.place("chat-emoji", 311, 852)
        self.place("chat-find", 10, 843)
        self.frame[208:220, 9:59] = 245
        self.frame[283:295, 9:59] = 245
        native = cv2.resize(self.frame, (1080, 2400))
        for name in ("困困水母", "电嘟狗", "小海兔", "猫冰", "火果蛙", "电音蝠", "小火柴", "卡橘巴拉"):
            for suffix in ("盟", "联盟"):
                with self.subTest(name=name, suffix=suffix):
                    self.ocr.read.return_value = ["夺金小队"] * 3 + ["", "", name + suffix]
                    scene = self.detector.read(self.frame, native_frame=native)
                    self.assertEqual(scene.faction_channel, (34, 289))
                    self.assertTrue(np.shares_memory(self.ocr.read.call_args.args[0][-1][1], native))
        self.ocr.read.return_value = ["猫冰盟"] * 2 + ["小海兔联盟"] * 2
        self.assertIsNone(self.detector.read(self.frame).faction_channel)
        self.ocr.read.return_value = ["自建联盟"] * 2 + ["夺金小队"] * 2
        self.assertIsNone(self.detector.read(self.frame).faction_channel)
        self.frame[16:36, 84:184] = 242
        self.ocr.read.return_value = ["小海兔联盟"]
        self.assertEqual(self.detector.read(self.frame).kind, "chat")

    def test_chat_accepts_faction_titles_when_announcement_is_missing(self):
        self.place("chat-emoji", 296, 750)
        self.place("chat-rally", 227, 555)
        self.frame[634:667, 154:370] = (35, 208, 142)
        self.frame[147:164, 88:143] = 242
        for title in ("红 色 方", "蓝色方", "黄色方", "绿色方", "紫色方",
                      "困困水母盟", "电嘟狗盟", "小海兔盟", "猫冰盟", "火果蛙盟",
                      "电 音 蝠 盟", "小火柴盟", "卡橘巴拉盟"):
            with self.subTest(title=title):
                self.ocr.read.return_value = [title, "", ""]
                scene = self.detector.read(self.frame)
                self.assertEqual(scene.kind, "chat")
                self.assertEqual(len(scene.invites), 1)
        self.ocr.read.return_value = ["黄 色 泞", "黄色方", "黄 色 方"]
        self.assertEqual(self.detector.read(self.frame).kind, "chat")

    def test_chat_reads_colored_header_with_matching_background_brightness(self):
        self.place("chat-emoji", 296, 750)
        x1, y1, x2, y2 = FACTION_HEADER
        header = self.frame[y1:y2, x1:x2]
        header[:] = (96, 75, 140)
        header[14:31, 16:70] = (255, 115, 0)
        levels = cv2.cvtColor(header, cv2.COLOR_BGR2GRAY)
        self.assertLessEqual(abs(int(levels[0, 0]) - int(levels[18, 20])), 2)

        def read_title(crops):
            return ["蓝色方" if image.ndim == 2 and image.min() == 0 and image.max() == 255 else ""
                    for _, image in crops]

        self.ocr.read.side_effect = read_title
        self.assertEqual(self.detector.read(self.frame).kind, "chat")

    def test_faction_title_requires_chat_anchor_and_does_not_match_chat_content(self):
        self.frame[147:164, 88:143] = 242
        self.ocr.read.return_value = ["蓝色方", "蓝色方", ""]
        self.assertEqual(self.detector.read(self.frame).kind, "unknown")
        self.ocr.read.assert_not_called()
        self.place("chat-emoji", 296, 750)
        for readings in (["世界", "世界", ""], ["私聊", "", ""], ["欢迎蓝色方", "", ""],
                         ["欢迎电音蝠盟", "自建盟", ""], ["", "", ""]):
            with self.subTest(readings=readings):
                self.ocr.read.return_value = readings
                self.assertEqual(self.detector.read(self.frame).kind, "unknown")
        self.ocr.read.return_value = ["世界", "红色方", ""]
        self.assertEqual(self.detector.read(self.frame).kind, "chat")

    def test_chat_finds_shifted_faction_channel_only_in_verified_sidebar(self):
        self.place("chat-emoji", 296, 750)
        self.frame[240:257, 23:72] = 245
        self.frame[326:342, 23:72] = 245
        self.ocr.read.return_value = ["世界", "世界", "蓝 色 方", "蓝色方"]
        self.assertEqual(self.detector.read(self.frame), Scene("unknown"))
        self.ocr.read.assert_not_called()
        self.place("chat-find", 22, 652)
        scene = self.detector.read(self.frame)
        self.assertEqual(scene.kind, "chat_channels")
        self.assertEqual(scene.faction_channel, (47, 334))
        self.ocr.read.return_value = ["世界", "世界", "欢迎蓝色方", "蓝色方"]
        self.assertEqual(self.detector.read(self.frame).faction_channel, (47, 334))
        self.ocr.read.return_value = ["自建盟", "自建盟", "卡 橘 巴 拉 盟", "卡橘巴拉盟"]
        self.assertEqual(self.detector.read(self.frame).faction_channel, (47, 334))
        self.ocr.read.return_value = ["困困水母盟", "困困水母盟", "卡橘巴拉盟", "卡橘巴拉盟"]
        self.assertIsNone(self.detector.read(self.frame).faction_channel)

    def test_detail_requires_both_a_green_button_and_participation_text(self):
        self.place("detail-roster", 28, 545)
        self.place("detail-back", 27, 822)
        self.ocr.read.return_value = ["参 与", "参与"]
        self.assertEqual(self.detector.read(self.frame).kind, "detail")
        self.frame[821:862, 103:374] = (35, 208, 142)
        self.place("detail-participate", 212, 825)
        scene = self.detector.read(self.frame)
        self.assertEqual((scene.kind, scene.action_point, scene.close),
                         ("eligible", (238, 841), (46, 842)))
        self.ocr.read.return_value = ["参与 50", "参与"]
        self.assertEqual(self.detector.read(self.frame).kind, "detail")

    def squad_frame(self, name="LUNA", level="11", button_x=85):
        self.frame.fill(0)
        self.place("detail-roster", 10, 545)
        self.place("detail-back", 27, 822)
        self.frame[650:678, 10:90] = 240
        cv2.putText(self.frame, name, (15, 670), cv2.FONT_HERSHEY_SIMPLEX, .57, (20, 20, 20), 2)
        cv2.putText(self.frame, level, (19, 531), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
        self.frame[819:865, button_x:button_x+160] = (35, 208, 142)
        self.place_color("detail-participate", button_x+48, 825)

    def test_selected_invite_survives_map_animation_and_button_jitter_but_not_a_different_squad(self):
        self.ocr.read.return_value = ["参与", ""]
        self.squad_frame()
        original = self.detector.read(self.frame)
        self.assertIsNotNone(original.detail_key.level)
        session = Session()
        open_card, _ = session.step(Scene("chat", (Invite("card", (270, 500)),)), 0)
        device = Mock()
        taps = []
        def tap(point, cancelled, guard):
            if cancelled() or not guard():
                return False
            taps.append(point)
            return True

        device.tap.side_effect = tap
        device.foreground.return_value = True
        runtime = Runtime(device, session=session)
        runtime.enabled.set()
        runtime.capture = Mock(return_value=self.frame)
        for name, level, x in (("ORION", "11", 88), ("LUNA", "19", 88), ("LUNA", "11", 261)):
            with self.subTest(name=name, level=level, x=x):
                session.record(open_card, 0)
                apply, _ = session.step(original, 1)
                self.squad_frame(name, level, x)
                changed = self.detector.read(self.frame)
                self.assertEqual(changed.kind, "eligible")
                self.assertFalse(changed.stable_after(original))
                self.assertFalse(runtime.send(apply, self.detector, (432, 960)))
                self.assertIsNone(session.pending)
                self.assertEqual(session.target, "card" if x == 261 else None)
        self.squad_frame(button_x=88)
        self.frame[60:300] = 215
        self.frame[505:535, 165:265] = 250
        self.frame[650:675, 120:390] = 37
        label = self.frame[650:678, 10:90]
        label[:] = np.roll(label, (1, 1), axis=(0, 1))
        fresh = self.detector.read(self.frame)
        self.assertNotEqual(original.action_point, fresh.action_point)
        self.assertTrue(fresh.stable_after(original))
        session.target = "another-card"
        self.assertFalse(runtime.send(apply, self.detector, (432, 960)))
        session.target = "card"
        self.assertTrue(runtime.send(apply, self.detector, (432, 960)))
        self.assertEqual(taps, [original.action_point])

    def test_second_row_avatar_change_does_not_cancel_first_members_application(self):
        self.ocr.read.return_value = ["参与", ""]
        self.squad_frame(name="")
        cv2.putText(self.frame, "MOON", (17, 664), cv2.FONT_HERSHEY_SIMPLEX, .4, (20, 20, 20), 2)
        cv2.line(self.frame, (48, 668), (27, 674), (20, 20, 20), 2)
        cv2.line(self.frame, (48, 668), (69, 674), (20, 20, 20), 2)
        selected = self.detector.read(self.frame)
        self.assertIsNotNone(selected.detail_key.member_name)
        session = Session()
        opening, _ = session.step(Scene("chat", (Invite("card", (270, 500)),)), 0)
        session.record(opening, 0)
        apply, _ = session.step(selected, 1)
        session.record(apply, 1)
        self.frame[667:675, 24:73] = 240
        self.frame[819:865, 85:] = 0
        self.place("detail-applied", 210, 825)
        confirmed = self.detector.read(self.frame)
        self.assertEqual(confirmed.kind, "applied")
        self.assertFalse(selected.detail_key.conflicts_with(confirmed.detail_key))
        session.step(confirmed, 2)
        session.step(confirmed, 3)
        self.assertEqual(session.count, 1)

    def test_unreadable_name_allows_free_button_but_still_compares_level_and_cost(self):
        self.ocr.read.return_value = ["参与", ""]
        self.squad_frame()
        original = self.detector.read(self.frame)
        self.frame[650:678, 10:90] = 240
        missing = self.detector.read(self.frame)
        self.assertIsNone(missing.detail_key.member_name)
        self.assertEqual(missing.detail_key.level, original.detail_key.level)
        self.assertTrue(missing.stable_after(original))
        apply = Action("apply", "eligible", original.action_point, detail_key=missing.detail_key)
        self.assertTrue(apply.valid_for(missing))
        self.ocr.read.return_value = ["参与", "参与消耗20饮料"]
        self.assertFalse(apply.valid_for(self.detector.read(self.frame)))
        self.ocr.read.return_value = ["参与", ""]
        self.squad_frame(name="", level="19")
        changed = self.detector.read(self.frame)
        self.assertFalse(apply.valid_for(changed))
        self.assertFalse(changed.stable_after(missing))

    def test_temporarily_hidden_level_waits_and_recovers_for_the_same_invitation(self):
        self.ocr.read.return_value = ["参与", ""]
        self.squad_frame()
        original = self.detector.read(self.frame)
        session = Session()
        opening, _ = session.step(Scene("chat", (Invite("card", (270, 500)),)), 0)
        session.record(opening, 0)
        apply, _ = session.step(original, 1)
        self.squad_frame(level="")
        missing = self.detector.read(self.frame)
        self.assertIsNone(missing.detail_key.level)
        self.assertFalse(apply.valid_for(missing))
        self.assertIsNone(session.step(missing, 2)[0])
        self.assertEqual(session.step(original, 3)[0], apply)

    def test_detail_rereads_an_isolated_digit_only_inside_a_plain_participate_button(self):
        for retry, expected in ((["参与", ""], "eligible"), (["参与", "7"], "detail"),
                                (["参与", "消耗7"], "detail"), (["参与", "已满"], "detail"),
                                (["已申请", ""], "applied")):
            with self.subTest(retry=retry):
                self.squad_frame()
                self.ocr.read.side_effect = [["参与", "7"], retry]
                self.assertEqual(self.detector.read(self.frame).kind, expected)
        self.squad_frame()
        cv2.putText(self.frame, "7", (208, 850), cv2.FONT_HERSHEY_SIMPLEX, .75, (255, 255, 255), 2)
        self.ocr.read.side_effect = [["参与", "7"]]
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
                    apply, _ = session.step(eligible_detail(), start + 1)
                    self.assertEqual(apply.kind, "apply")
                    session.record(apply, start + 1)
                    back, _ = session.step(APPLIED, start + 2)
                    self.assertEqual(back.kind, "back")
                    session.record(back, start + 2)
                    open_chat, _ = session.step(MAP, start + 3)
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

    def test_fullscreen_invite_ignores_animated_avatar_edge_but_rechecks_sender(self):
        self.place("chat-emoji", 311, 852)
        self.place("faction-notice", 75, 67)
        self.place("chat-rally", 216, 599)
        self.frame[678:709, 141:360] = (35, 208, 142)
        self.frame[565:587, 130:322] = 242
        self.frame[570:584, 137:149] = 42
        before = self.detector.read(self.frame)
        self.frame[578:586, 133:135] = 25
        after = self.detector.read(self.frame)
        self.assertTrue(after.stable_after(before))
        session = Session()
        action, _ = session.step(before, 0)
        self.assertTrue(action.valid_for(after))
        session.skipped[action.invite.key] = 360
        self.assertIsNone(session.step(after, 1)[0])
        self.frame[570:584, 137:142] = 242
        changed = self.detector.read(self.frame)
        self.assertFalse(changed.stable_after(after))
        self.assertFalse(action.valid_for(changed))

    def test_list_uses_the_right_button_and_skips_battling_or_paid_rows(self):
        self.place("list-title", 78, 244)
        self.place("list-close", 200, 920)
        for index, start in enumerate((310, 480, 650)):
            end = start + 132
            self.frame[start:end, 29:43] = 241
            self.frame[start + 14:start + 26, 145:158 + index] = 255
            self.frame[end - 52:end - 18, 283:389] = (35, 208, 142) if index else 143
        self.ocr.read.return_value = ["参与", "参与", "参与", "参与 20"]
        before = self.detector.read(self.frame)
        self.assertEqual(before.kind, "list")
        self.assertEqual(before.close, (216, 936))
        self.assertEqual(len(before.viewport), 3)
        self.assertEqual(len(before.invites), 1)
        self.assertEqual(len(self.ocr.read.call_args.args[0]), 4)
        self.assertIn((before.viewport[0][0], "灰色按钮不可参与"), before.ignored)
        selected = before.invites[0]
        self.assertEqual(selected.point, (336, 577))
        self.assertTrue(selected.can_submit)

        self.frame[560:594, 283:389] = 143
        self.ocr.read.return_value[:2] = ["申请中", "申请中"]
        after = self.detector.read(self.frame, pending_list_key=selected.key)
        self.assertEqual(after.invites, ())
        self.assertEqual(after.applied, {selected.key})
        self.assertEqual(after.viewport, before.viewport)
        self.assertEqual(len(self.ocr.read.call_args.args[0]), 4)

    def test_already_applied_detail_is_recognized_without_ocr(self):
        self.place("detail-roster", 8, 585)
        self.place("detail-back", 14, 895)
        self.place("detail-applied", 210, 899)
        self.assertEqual(self.detector.read(self.frame).kind, "applied")
        self.ocr.read.assert_not_called()

    def test_list_recovers_the_free_participate_button_when_ocr_is_blank(self):
        self.place("list-title", 78, 244)
        self.place("list-close", 200, 920)
        for start, captain_end in ((310, 155), (480, 166)):
            self.frame[start:start + 132, 29:43] = 241
            self.frame[start + 14:start + 26, 145:captain_end] = 255
        self.place_color("list-participate", 280, 388)
        self.frame[560:594, 283:389] = 143
        self.ocr.read.return_value = ["参 与", ""]
        before = self.detector.read(self.frame)
        self.assertEqual(len(self.ocr.read.call_args.args[0]), 2)
        self.assertEqual(len(before.invites), 1)
        self.assertTrue(before.invites[0].can_submit)
        action, _ = Session().step(before, 0)
        self.assertEqual((action.kind, action.point), ("select", (336, 407)))
        self.assertNotIn(action.invite.key, before.applied)
        self.ocr.read.return_value[0] = ""
        self.assertEqual(self.detector.read(self.frame).invites, before.invites)
        self.ocr.read.return_value[0] = "参与"
        for conflict in ("查看", "购买", "参与 20"):
            with self.subTest(conflict=conflict):
                self.ocr.read.return_value[1] = conflict
                result = self.detector.read(self.frame)
                self.assertFalse(result.invites)
                self.assertIn(action.invite.key, result.uncertain)
        cv2.putText(self.frame, "20", (364, 413), cv2.FONT_HERSHEY_SIMPLEX,
                    .45, (255, 255, 255), 1)
        for raw in ("参与", ""):
            self.ocr.read.return_value[:2] = [raw, ""]
            self.assertFalse(self.detector.read(self.frame).invites)

    def test_result_requires_its_title_rank_and_exact_confirm_text(self):
        self.place("result-title", 129, 165)
        self.place("result-rank", 28, 463)
        self.place_color("result-confirm", 118, 760)
        box = (37, 79, 81, 99)
        self.ocr.read_lines.return_value = [[], [("确 定", box)]]
        self.assertEqual(self.detector.read(self.frame),
                         Scene("battle_result", close=(210, 790)))
        self.ocr.read_lines.return_value = [[("确定", box)], [("确认", box)]]
        self.assertEqual(self.detector.read(self.frame).close, (210, 790))
        self.ocr.read_lines.return_value = [[], [("确定", box)]]
        self.frame[165:221, 129:345] = 0
        self.assertEqual(self.detector.read(self.frame), Scene("result_wait"))
        self.place("result-title", 129, 165)
        self.frame[463:486, 28:110] = 0
        self.assertEqual(self.detector.read(self.frame), Scene("result_wait"))
        self.frame[165:221, 129:345] = 0
        self.ocr.read_lines.reset_mock()
        self.assertEqual(self.detector.read(self.frame), Scene("unknown"))
        self.ocr.read_lines.assert_not_called()

    def test_result_under_a_cover_or_loading_does_not_close(self):
        self.place("result-title", 129, 165)
        self.place("result-rank", 28, 463)
        self.ocr.read_lines.return_value = [[], []]
        self.assertEqual(self.detector.read(self.frame), Scene("result_wait"))
        self.ocr.read_lines.assert_called_once()

    def test_daily_report_requires_lit_title_continue_hint_and_clear_tap_area(self):
        self.place("daily-report-continue", 164, 894)
        self.assertEqual(self.detector.read(self.frame), Scene("unknown"))
        self.place("daily-report-title", 113, 137)
        report = self.detector.read(self.frame)
        self.assertEqual(report, Scene("daily_report", close=(148, 916)))
        action, _ = Session().step(report, 1)
        self.assertTrue(action.valid_for(report))

        self.frame[911:922, 142:155] = 220
        self.assertFalse(action.valid_for(self.detector.read(self.frame)))
        self.frame[890:] = 0
        waiting = self.detector.read(self.frame)
        self.assertEqual(waiting, Scene("daily_report"))
        self.assertIsNone(Session().step(waiting, 2)[0])
        self.place("daily-report-continue", 172, 882)
        moved = self.detector.read(self.frame)
        self.assertEqual(moved.close, (156, 904))
        self.assertFalse(action.valid_for(moved))
        self.frame[130:200] //= 3
        self.assertEqual(self.detector.read(self.frame), Scene("unknown"))

    def test_day_card_uses_only_the_large_gold_day_heading_and_clear_space_below(self):
        gold = (40, 210, 255)
        for left, right in ((153, 196), (203, 228), (235, 279)):
            self.frame[301:348, left:right] = gold
        for text, normalized in (("第 6 天", "第6天"), ("第１２天", "第12天"), ("第十天", "第十天")):
            with self.subTest(text=text):
                self.ocr.read.return_value = [text]
                shown = self.detector.read(self.frame)
                self.assertEqual(shown, Scene("day_card", close=(216, 359), day_heading=normalized))
        action, _ = Session().step(shown, 1)
        self.assertTrue(action.valid_for(shown))
        self.frame[356:363, 209:223] = 235
        covered = self.detector.read(self.frame)
        self.assertEqual(covered, Scene("day_card", day_heading="第十天"))
        self.assertFalse(action.valid_for(covered))
        self.assertIsNone(Session().step(covered, 2)[0])
        self.frame[356:363, 209:223] = 0
        for text in ("", "第6天购买", "剩余6天", "第六关"):
            self.ocr.read.return_value = [text]
            self.assertEqual(self.detector.read(self.frame), Scene("unknown"))
        self.ocr.read.return_value = ["第十天"]
        moved = self.detector.read(np.roll(self.frame, (9, -7), axis=(0, 1)))
        self.assertEqual(moved.close, (209, 368))
        self.assertFalse(action.valid_for(moved))
        self.frame[301:348] //= 3
        self.assertEqual(self.detector.read(self.frame), Scene("unknown"))

    def test_two_day_cards_leave_only_a_narrow_gap_below_the_heading(self):
        self.ocr.read.return_value = ["第3天"]
        for left, right in ((153, 196), (203, 228), (235, 279)):
            self.frame[256:303, left:right] = (40, 210, 255)
        self.frame[320:475, 70:365] = self.frame[497:650, 70:365] = 175
        shown = self.detector.read(self.frame)
        self.assertEqual(shown, Scene("day_card", close=(216, 314), day_heading="第3天"))
        action, _ = Session().step(shown, 1)
        self.frame[310:318, 212:218] = 235
        self.assertFalse(action.valid_for(self.detector.read(self.frame)))

    def test_grouped_rewards_take_priority_and_require_both_button_labels(self):
        self.place("result-title", 129, 165)
        self.place("result-rank", 28, 463)
        for center in ((216, 203), (90, 353), (340, 353), (115, 550), (315, 550)):
            cv2.circle(self.frame, center, 45, (230, 190, 175), -1)
        self.frame[851:901, 21:207] = (49, 216, 136)
        self.frame[851:901, 225:411] = (33, 217, 255)
        group = [("再开一组", (45, 12, 142, 37))]
        open_all = [("开启全部", (45, 12, 142, 37))]
        self.ocr.read_lines.return_value = [group, [], open_all, []]
        scene = self.detector.read(self.frame)
        action, _ = Session().step(scene, 1)
        self.assertEqual((action.source, action.kind, action.point), ("grouped_rewards", "open_all", (318, 876)))
        self.assertTrue(action.valid_for(scene))
        for labels in ([[], [], open_all, []], [group, [], group, []]):
            self.ocr.read_lines.return_value = labels
            changed = self.detector.read(self.frame)
            self.assertFalse(action.valid_for(changed))
            self.assertIsNone(Session().step(changed, 1)[0])
        self.frame[:700] = 0
        self.ocr.read_lines.return_value = [group, [], open_all, []]
        self.assertEqual(self.detector.read(self.frame), Scene("unknown"))

    def test_wave_prepare_controls_are_not_grouped_rewards(self):
        for center in ((216, 203), (90, 353), (340, 353)):
            cv2.circle(self.frame, center, 45, (230, 190, 175), -1)
        self.frame[889:939, 73:241] = (49, 216, 136)
        self.frame[889:939, 254:420] = (33, 217, 255)
        self.ocr.read_lines.return_value = [
            [], [("编 队", (65, 18, 109, 38))], [("自 动 匹 配", (42, 14, 129, 36))], []]
        self.assertIsNone(self.detector.grouped_rewards(self.frame))
        self.ocr.read_lines.assert_called_once()

    def test_wave_group_with_dark_characters_and_blue_halos_requires_several_rows(self):
        path = Path(__file__).parent / "assets/wave-blue-rewards.jpg"
        self.frame[100:910] = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        self.ocr.read_lines.return_value = [[("再 开 一 组", (151, 15, 239, 35))], []]
        self.ocr.read.return_value = ["5/13", "5/13"]
        scene = self.detector.read(self.frame)
        self.assertEqual(scene, Scene("grouped_rewards", action_point=(216, 876), group_progress=(5, 13)))
        self.frame[100:480] = 0
        self.assertEqual(self.detector.read(self.frame).kind, "unknown")

    def test_single_group_requires_matching_progress_and_a_verified_final_reward(self):
        path = Path(__file__).parent / "assets/ruins-gacha-group-buttons.png"
        buttons = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        for center in ((216, 200), (90, 355), (340, 355), (115, 550), (315, 550)):
            cv2.circle(self.frame, center, 48, (230, 190, 175), -1)
        self.frame[820:910] = buttons[:90]
        self.ocr.read_lines.return_value = [[("再 开 一 组", (146, 11, 245, 37))], []]
        run = Session()
        for readings in ([""], ["购买5/11"], ["11/11"], ["5/11", "5/17"]):
            self.ocr.read.return_value = readings
            self.assertIsNone(run.step(self.detector.read(self.frame), 0)[0])
        self.ocr.read.return_value = ["5/11"]
        first = self.detector.read(self.frame)
        self.assertEqual(first, Scene("grouped_rewards", action_point=(216, 876), group_progress=(5, 11)))
        action, _ = run.step(first, 1)
        self.assertTrue(action.valid_for(first))
        run.record(action, 1)
        self.assertFalse(run.last_group)
        self.assertIsNone(run.step(first, 11)[0])
        self.ocr.read.return_value = ["10/15"]
        self.assertIsNone(run.step(self.detector.read(self.frame), 12)[0])
        self.ocr.read.return_value = ["10/11"]
        second = self.detector.read(self.frame)
        self.assertFalse(second.stable_after(first))
        self.assertFalse(action.valid_for(second))
        action, _ = run.step(second, 13)
        self.assertEqual(action.kind, "open_group")
        run.record(action, 13)
        self.assertTrue(run.last_group)
        self.assertIsNone(run.step(first, 14)[0])
        self.frame[:820] = 0
        cv2.circle(self.frame, (216, 425), 50, (210, 75, 135), -1)
        self.ocr.read_lines.return_value = [[("确定", (173, 14, 216, 35))], []]
        self.assertEqual(self.detector.read(self.frame).kind, "unknown")
        final = self.detector.read(self.frame, last_group=run.last_group)
        confirm, _ = run.step(final, 15)
        self.assertEqual(confirm.kind, "confirm_group")
        self.assertTrue(confirm.valid_for(final))
        self.ocr.read_lines.return_value = [[("确定", (174, 14, 217, 35))], []]
        self.assertTrue(confirm.valid_for(self.detector.read(self.frame, last_group=True)))
        self.assertFalse(confirm.valid_for(second))
        self.ocr.read_lines.return_value = [[("确定购买", (146, 11, 245, 37))], []]
        self.assertFalse(confirm.valid_for(self.detector.read(self.frame, last_group=True)))
        run.record(confirm, 15)
        self.assertIsNone(run.step(final, 16)[0])
        self.assertEqual(run.step(HOME, 17)[0].kind, "open_gold")
        self.assertFalse(run.last_group)
        self.assertEqual(run.count, 0)

    def test_one_read_can_locate_confirm_after_an_ambiguous_read(self):
        self.place("result-title", 129, 165)
        self.place("result-rank", 28, 463)
        first = ("确定", (40, 79, 78, 99))
        second = ("确定", (46, 112, 82, 132))
        self.ocr.read_lines.return_value = [[first, second], [first]]
        self.assertEqual(self.detector.read(self.frame).close, (210, 790))

    def test_one_read_finds_eligible_detail_but_a_fee_still_blocks_it(self):
        self.place("detail-roster", 28, 545)
        self.place("detail-back", 27, 822)
        self.frame[821:862, 103:374] = (35, 208, 142)
        self.ocr.read.return_value = ["?", "参与"]
        self.assertEqual(self.detector.read(self.frame).kind, "eligible")
        for veto in ("消耗20", "已过期", "已申请"):
            with self.subTest(veto=veto):
                self.ocr.read.return_value = [veto, "参与"]
                self.assertNotEqual(self.detector.read(self.frame).kind, "eligible")

    def test_result_behind_rally_details_uses_only_the_visible_back_button(self):
        self.place("result-title", 129, 165)
        self.place("result-rank", 28, 463)
        self.place("detail-back", 16, 898)
        self.ocr.read_lines.return_value = [[("参与", (40, 79, 78, 99))], []]
        self.assertEqual(self.detector.read(self.frame), Scene("result_wait"))
        self.place("detail-roster", 8, 585)
        covered = self.detector.read(self.frame)
        self.assertEqual(covered, Scene("result_covered", close=(35, 918)))
        exit_detail, _ = Session().step(covered, 0)
        self.assertEqual((exit_detail.kind, exit_detail.point), ("uncover_result", covered.close))
        self.assertFalse(exit_detail.valid_for(Scene("result_covered", close=(33, 915))))
        self.assertFalse(exit_detail.valid_for(eligible_detail()))

        self.ocr.read_lines.return_value = [[("确定", (40, 79, 78, 99))], []]
        exposed = self.detector.read(self.frame)
        self.assertEqual(exposed.kind, "battle_result")
        self.assertFalse(exit_detail.valid_for(exposed))

    def test_squad_badge_hiding_rank_prefix_allows_only_uncovering_the_result(self):
        self.place("result-title", 140, 171)
        self.place("result-rank", 44, 440)
        self.frame[440:463, 44:82] = 0
        self.place("detail-back", 14, 895)
        self.frame[890:940, 74:422] = (35, 208, 142)
        self.ocr.read.return_value = ["参与", "参与"]
        self.ocr.read_lines.return_value = [[("确定", (40, 79, 78, 99))], []]
        self.assertEqual(self.detector.read(self.frame), Scene("result_wait"))
        self.place("detail-roster", 8, 585)
        covered = self.detector.read(self.frame)
        self.assertEqual(covered, Scene("result_covered", close=(33, 915)))
        back, _ = Session().step(covered, 0)
        self.assertEqual((back.kind, back.point), ("uncover_result", (33, 915)))
        self.assertFalse(back.submits)
        self.ocr.read_lines.assert_not_called()

        # Confetti can briefly hide the title while the green participation button stays visible.
        self.frame[171:227, 140:356] = 0
        self.assertEqual(self.detector.read(self.frame), Scene("result_wait"))
        self.place("result-rank", 44, 440)
        self.ocr.read_lines.return_value = [[], []]
        self.assertEqual(self.detector.read(self.frame), Scene("result_wait"))
        self.frame[440:463, 44:126] = 0
        detail = self.detector.read(self.frame)
        self.assertEqual(detail.kind, "eligible")
        self.assertFalse(back.valid_for(detail))

    def test_partial_rank_must_align_with_result_title_and_have_both_detail_anchors(self):
        self.place("result-title", 140, 171)
        self.place("detail-roster", 8, 585)
        self.place("result-rank", 44, 440)
        self.frame[440:463, 44:82] = 0
        self.assertEqual(self.detector.read(self.frame), Scene("result_wait"))
        self.place("detail-back", 14, 895)
        self.frame[440:463, 44:126] = 0
        self.assertEqual(self.detector.read(self.frame), Scene("result_wait"))
        self.place("result-rank", 44, 365)
        self.frame[365:388, 44:82] = 0
        self.assertEqual(self.detector.read(self.frame), Scene("result_wait"))

    def test_result_uses_the_text_position_without_checking_button_size_or_color(self):
        self.place("result-title", 129, 197)
        self.place("result-rank", 44, 466)
        for box, center in (((48, 48, 82, 66), (216, 761)), ((61, 93, 105, 122), (234, 811))):
            with self.subTest(box=box):
                self.ocr.read_lines.return_value = [[("确定", box)], []]
                scene = self.detector.read(self.frame)
                self.assertEqual(scene, Scene("battle_result", close=center))
                self.assertTrue(scene.confirms_result_at((center[0] + 2, center[1] - 1)))
                self.assertFalse(scene.confirms_result_at((center[0] + 40, center[1])))

    def test_result_waits_for_an_unambiguous_confirm_text_at_the_dialog_bottom(self):
        self.place("result-title", 129, 165)
        self.place("result-rank", 28, 463)
        self.ocr.read_lines.return_value = [[("确定", (40, 79, 78, 99)),
                                              ("确定", (46, 112, 82, 132))], []]
        self.assertEqual(self.detector.read(self.frame), Scene("result_wait"))
        self.ocr.read_lines.return_value = [[("确定", (40, 0, 78, 20))], []]
        self.assertEqual(self.detector.read(self.frame), Scene("result_wait"))

    def test_attack_failure_rechecks_title_and_confirm_without_reading_the_body(self):
        self.place("failure-title", 153, 377)
        self.ocr.read.return_value = ["总 攻 未 完 成", "总攻未完成"]
        box = (84, 52, 130, 74)
        self.ocr.read_lines.return_value = [[("确 定", box)], [("确定", box)]]
        failure = self.detector.read(self.frame)
        self.assertEqual(failure, Scene("rally_failure", close=(216, 629)))
        action, _ = Session().step(failure, 0)
        self.assertTrue(action.valid_for(failure))
        self.assertFalse(action.valid_for(Scene("battle_result", close=failure.close)))

        self.ocr.read_lines.return_value = [[("确定", (14, 52, 60, 74))], []]
        self.assertEqual(self.detector.read(self.frame), Scene("rally_failure_wait"))
        self.ocr.read.return_value = ["总攻未完成", "总攻已完成"]
        self.assertEqual(self.detector.read(self.frame), Scene("rally_failure_wait"))
        self.ocr.read.return_value = ["系统提示", "系统提示"]
        self.assertEqual(self.detector.read(self.frame), Scene("unknown"))

    def test_short_failure_dialog_blocks_the_map_even_if_title_ocr_fails(self):
        self.place("map-chat", 353, 717)
        self.place("map-battle", 110, 793)
        self.assertEqual(self.detector.read(self.frame).kind, "map")
        title = cv2.resize(self.detector.templates["failure-title"], None, fx=.94, fy=.94)
        self.frame[338:364, 156:276] = title[:, :, None]
        self.frame[378:550] = 250

        # The wide title crop includes part of the white body on this layout.
        self.ocr.read.side_effect = lambda crops: [
            "总 攻 未 完 成" if image.ndim == 3 and image[-1].mean() < 250
            else "" for _, image in crops]
        self.ocr.read_lines.return_value = [[("确定", (86, 42, 129, 63))], []]
        failure = self.detector.read(self.frame)
        self.assertEqual(failure, Scene("rally_failure", close=(215, 578)))
        action, _ = Session().step(failure, 0)
        self.ocr.read.side_effect = None
        self.ocr.read.return_value = ["总 攻 耒 成", ""] * 2
        uncertain = self.detector.read(self.frame)
        self.assertEqual(uncertain.kind, "unknown")
        self.assertFalse(action.valid_for(uncertain))
        self.assertIsNone(Session().step(uncertain, 1)[0])

    def test_home_requires_both_bottom_navigation_labels(self):
        self.place("home-gold", 207, 850)
        self.assertEqual(self.detector.read(self.frame), Scene("unknown"))
        self.place("home-play", 120, 854)
        scene = self.detector.read(self.frame)
        self.assertEqual(scene, Scene("home", action_point=(229, 864)))

        self.frame[850:860, 207:252] = 0
        scene = self.detector.read(self.frame)
        self.assertEqual(scene, Scene("home", action_point=(229, 869)))
        action, _ = Session().step(scene, 0)
        self.assertEqual((action.kind, action.point), ("open_gold", scene.action_point))

    def test_map_uses_shifted_chat_control_and_rechecks_its_position(self):
        self.place("map-chat", 353, 717)
        self.assertEqual(self.detector.read(self.frame).kind, "unknown")
        self.place("map-battle", 110, 793)
        scene = self.detector.read(self.frame)
        action, _ = Session().step(scene, 0)
        self.assertEqual((action.kind, action.point), ("open_chat", (370, 728)))
        self.assertTrue(action.valid_for(scene))
        self.frame[717:740, 353:387] = 0
        self.place("map-chat", 370, 750)
        self.assertFalse(action.valid_for(self.detector.read(self.frame)))

    def test_button_text_keeps_unconfirmed_or_cost_actions_out(self):
        self.assertEqual(button_status(["参与", ""], True), "eligible")
        self.assertEqual(button_status(["参与", ""], False), "eligible")
        self.assertEqual(button_status(["?", "参与"], False), "eligible")
        self.assertEqual(button_status(["参与", "消耗 20 饮料"], True), "detail")
        self.assertEqual(button_status(["总攻", "发起"], False), "detail")
        self.assertEqual(button_status(["申 请 中", ""], False), "applied")


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.run = Session()
        self.invite = Invite("tile", (270, 500))
        self.chat = Scene("chat", (self.invite,))

    def test_wrong_chat_reopens_from_map_once_then_expands_and_switches(self):
        hidden = Scene("chat_channels", close=(216, 931), action_point=(37, 120))
        visible = Scene("chat_channels", close=hidden.close, faction_channel=(34, 289))
        close, _ = self.run.step(hidden, 0)
        self.assertEqual((close.kind, close.point), ("close_chat", hidden.close))
        self.assertFalse(close.valid_for(visible))
        self.assertFalse(close.valid_for(Scene("chat_channels")))
        self.run.record(close, 0)
        self.assertIsNone(self.run.step(hidden, 1)[0])
        reopen, _ = self.run.step(MAP, 2)
        self.assertEqual(reopen.kind, "open_chat")
        self.run.record(reopen, 2)
        expand, _ = self.run.step(hidden, 3)
        self.assertEqual((expand.kind, expand.point), ("expand_channels", hidden.action_point))
        self.assertFalse(expand.valid_for(visible))
        self.assertFalse(expand.valid_for(Scene("chat_channels", action_point=(37, 200))))
        self.run.record(expand, 3)
        self.assertIsNone(self.run.step(visible, 3.5)[0])
        switch, _ = self.run.step(visible, 5)
        self.assertEqual((switch.kind, switch.point), ("switch_faction", visible.faction_channel))
        self.run.record(switch, 5)
        self.assertEqual(self.run.step(self.chat, 6)[0].kind, "inspect")
        self.assertEqual(self.run.step(hidden, 7)[0].kind, "close_chat")

    def test_expand_can_open_faction_directly_and_invalidates_stale_scroll(self):
        collapsed = Scene("chat_channels", action_point=(37, 120))
        scroll, _ = self.run.step(Scene("chat_channels"), 0)
        self.assertFalse(scroll.valid_for(collapsed))
        expand, _ = self.run.step(collapsed, 1)
        self.assertTrue(expand.valid_for(collapsed))
        self.run.record(expand, 1)
        self.assertEqual(self.run.step(self.chat, 2)[0].kind, "inspect")

    def test_faction_search_scrolls_the_sidebar_and_rechecks_target_before_switching(self):
        start, _ = self.run.step(MAP, 0)
        self.run.record(start, 0)
        hidden = Scene("chat_channels", viewport=(("other", 202),))
        scroll, _ = self.run.step(hidden, 1)
        self.assertEqual((scroll.kind, scroll.point, scroll.swipe_to),
                         ("scroll_channels", (47, 206), (47, 565)))
        self.run.record(scroll, 1)
        visible = Scene("chat_channels", viewport=(("faction", 290),), faction_channel=(47, 290))
        self.assertFalse(scroll.valid_for(visible))
        self.assertIsNone(self.run.step(visible, 2)[0])
        switch, _ = self.run.step(visible, 3)
        self.assertTrue(switch.valid_for(visible))
        self.assertFalse(switch.valid_for(Scene("chat_channels", viewport=visible.viewport,
                                                faction_channel=(47, 310))))
        self.assertEqual((switch.kind, switch.point), ("switch_faction", (47, 290)))
        self.run.record(switch, 3)
        self.assertEqual(self.run.step(self.chat, 4)[0].kind, "inspect")
        self.assertEqual(self.run.count, 0)

    def test_faction_search_reverses_at_boundary_then_waits_to_retry(self):
        hidden = Scene("chat_channels", viewport=(("other", 202),))
        first, _ = self.run.step(hidden, 0)
        self.run.record(first, 0)
        reverse, _ = self.run.step(hidden, 2)
        self.assertEqual((reverse.point, reverse.swipe_to), (first.swipe_to, first.point))
        self.run.record(reverse, 2)
        self.assertIsNone(self.run.step(hidden, 4)[0])
        self.assertIsNone(self.run.step(hidden, 15)[0])
        self.assertEqual(self.run.step(hidden, 16)[0], first)

    def test_channel_navigation_ignores_moving_contacts_but_rechecks_the_faction_row(self):
        first = Scene("chat_channels", viewport=(("contact1", 134),))
        second = Scene("chat_channels", viewport=(("contact2", 133),))
        self.assertTrue(second.stable_after(first))
        scroll, _ = self.run.step(first, 0)
        self.assertTrue(scroll.valid_for(second))

        def visible(contact, label="blue"):
            return Scene("chat_channels", viewport=contact.viewport + ((label, 289),),
                         faction_channel=(34, 289))

        switch, _ = self.run.step(visible(first), 1)
        self.assertTrue(visible(second).stable_after(visible(first)))
        self.assertTrue(switch.valid_for(visible(second)))
        self.assertFalse(visible(second, "red").stable_after(visible(first)))
        self.assertFalse(switch.valid_for(visible(second, "red")))
        self.assertFalse(second.stable_after(visible(first)))
        self.assertFalse(switch.valid_for(second))

    def test_entire_flow_counts_only_confirmed_applications_and_skips_duplicate(self):
        open_chat, _ = self.run.step(MAP, 0)
        self.assertEqual(open_chat.kind, "open_chat")
        self.run.record(open_chat, 0)
        inspect, _ = self.run.step(self.chat, 2)
        self.assertEqual(inspect.kind, "inspect")
        self.run.record(inspect, 2)
        self.assertIsNone(self.run.step(MAP, 3)[0])
        apply, _ = self.run.step(eligible_detail(), 4)
        self.assertEqual(apply.kind, "apply")
        self.run.record(apply, 4)
        self.assertEqual(self.run.count, 0)
        self.assertIsNone(self.run.step(eligible_detail(), 6)[0])
        back, _ = self.run.step(APPLIED, 7)
        self.assertEqual(back.kind, "back")
        self.assertEqual(self.run.count, 1)
        self.run.record(back, 7)
        self.assertIsNone(self.run.step(self.chat, 9)[0])
        self.assertEqual(self.run.count, 1)

    def test_timed_out_submission_is_not_sent_again(self):
        inspect, _ = self.run.step(self.chat, 0)
        self.run.record(inspect, 0)
        apply, _ = self.run.step(eligible_detail(), 1)
        self.run.record(apply, 1)
        self.assertIsNone(self.run.step(Scene("unknown"), 14)[0])
        back, _ = self.run.step(eligible_detail(detail_key=None), 15)
        self.assertEqual(back.kind, "back")
        self.assertEqual(self.run.count, 0)
        self.run.record(back, 15)
        self.assertIsNone(self.run.step(self.chat, 18)[0])

    def test_manually_opened_detail_does_not_submit(self):
        action, _ = self.run.step(eligible_detail(), 0)
        self.assertEqual(action.kind, "back")

    def test_relaunch_resumes_via_home_and_keeps_application_state(self):
        invite = Invite("list:pending", (336, 420), can_submit=True)
        self.run.count = 1
        self.run.record(Action("select", "list", invite.point, invite), 0)
        self.run.game_exited(2)
        self.assertIn(invite.key, self.run.skipped)
        self.assertIsNone(self.run.pending)
        enter, _ = self.run.step(HOME, 7)
        self.assertEqual(enter.kind, "open_gold")
        self.assertFalse(enter.valid_for(Scene("unknown")))
        self.run.record(enter, 7)
        chat, _ = self.run.step(MAP, 8)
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
            (2, one_left, "select", 1), (3, eligible_detail(), "apply", 1),
            (4, APPLIED, "back", 2), (5, done, "scroll_list", 2),
            (7, done, "scroll_list", 2), (9, done, "close_list", 2),
            (10, MAP, "open_chat", 2), (11, self.chat, None, 2),
        )
        for now, scene, expected, count in steps:
            with self.subTest(now=now):
                action, _ = self.run.step(scene, now)
                self.assertEqual(action.kind if action else None, expected)
                self.assertEqual(self.run.count, count)
                if action:
                    self.assertTrue(action.valid_for(scene))
                    self.run.record(action, now)

    def test_unconfirmed_list_click_retries_same_active_row_once_at_fresh_position(self):
        first = Invite("list:first", (336, 420), can_submit=True)
        second = Invite("list:second", (336, 590), can_submit=True)
        scene = Scene("list", (first, second), close=(216, 936))
        select, _ = self.run.step(scene, 0)
        self.run.record(select, 0)
        self.assertIsNone(self.run.step(scene, 2)[0])
        moved = Invite(first.key, (336, 455), can_submit=True)
        current = Scene("list", (second, moved), close=scene.close)
        retry, _ = self.run.step(current, 11)
        self.assertEqual(retry.invite, moved)
        self.assertTrue(retry.retry)
        self.assertFalse(retry.valid_for(scene))
        self.run.record(retry, 11)
        followup, _ = self.run.step(current, 22)
        self.assertEqual(followup.invite, second)
        self.assertEqual(self.run.count, 0)

    def test_submitted_detail_can_retry_only_when_identity_is_confirmed(self):
        opening, _ = self.run.step(self.chat, 0)
        self.run.record(opening, 0)
        same = eligible_detail()
        apply, _ = self.run.step(same, 1)
        self.run.record(apply, 1)
        retry, _ = self.run.step(same, 11)
        self.assertTrue(retry.retry)
        self.assertFalse(retry.valid_for(eligible_detail("other")))
        self.run.record(retry, 11)
        self.assertEqual(self.run.step(APPLIED, 12)[0].kind, "back")
        self.assertEqual(self.run.count, 1)

    def test_changed_detail_after_submit_timeout_returns_to_listener(self):
        opening, _ = self.run.step(self.chat, 0)
        self.run.record(opening, 0)
        apply, _ = self.run.step(eligible_detail(), 1)
        self.run.record(apply, 1)
        back, _ = self.run.step(eligible_detail("other"), 11)
        self.assertEqual(back.kind, "back")
        self.assertEqual(self.run.count, 0)

    def test_uncertain_list_button_is_rechecked_before_swiping(self):
        busy = Scene("list", close=(216, 936), viewport=(("row", 420),),
                     uncertain=frozenset({"row"}))
        self.assertIsNone(self.run.step(busy, 0)[0])
        self.assertIsNone(self.run.step(busy, .5)[0])
        ready = Scene("list", (Invite("row", (336, 420), True),),
                      close=busy.close, viewport=busy.viewport)
        self.assertEqual(self.run.step(ready, 1)[0].kind, "select")

    def test_four_scrolls_without_a_selectable_rally_return_to_chat(self):
        for index in range(5):
            scene = Scene("list", close=(216, 936), viewport=(("row", 420 + index),))
            action, _ = self.run.step(scene, index * 2)
            if index < 4:
                self.assertEqual(action.kind, "scroll_list")
                self.run.record(action, index * 2)
            else:
                self.assertEqual(action.kind, "close_list")

    def test_list_navigation_is_cancelled_if_a_button_becomes_selectable(self):
        viewport = (("row", 420),)
        empty = Scene("list", close=(216, 936), viewport=viewport)
        ready = Scene("list", (Invite("row", (336, 420), True),),
                      close=empty.close, viewport=viewport)
        scroll, _ = self.run.step(empty, 0)
        self.assertTrue(scroll.valid_for(empty))
        self.assertFalse(scroll.valid_for(ready))
        self.run.empty_scrolls = 4
        close, _ = self.run.step(empty, 1)
        self.assertTrue(close.valid_for(empty))
        self.assertFalse(close.valid_for(ready))

    def test_result_click_keeps_an_application_pending_and_waits_for_a_known_return(self):
        row = Invite("list:row", (336, 420), True)
        select = Action("select", "list", row.point, row)
        self.run.record(select, 2)
        self.run.count = 3
        result = Scene("battle_result", close=(210, 790))
        close, _ = self.run.step(result, 3)
        self.assertEqual(close.kind, "dismiss_result")
        self.run.record(close, 3)
        self.assertIs(self.run.pending, select)
        for scene in (Scene("unknown"), Scene("result_wait")):
            self.assertIsNone(self.run.step(scene, 40)[0])
            self.assertEqual(self.run.count, 3)
        retry, _ = self.run.step(result, 40)
        self.assertEqual(retry.kind, "dismiss_result")
        self.assertTrue(retry.retry)
        self.run.record(retry, 40)
        self.assertIsNone(self.run.step(result, 40.5)[0])
        self.assertIsNone(self.run.step(Scene("list", (row,), close=(216, 936)), 41)[0])
        self.assertIs(self.run.pending, select)
        applied = Scene("list", applied=frozenset({row.key}), close=(216, 936))
        self.run.step(applied, 42)
        self.assertEqual(self.run.count, 4)

    def test_result_from_a_manual_application_does_not_increment_the_counter(self):
        result = Scene("battle_result", close=(210, 790))
        action, _ = self.run.step(result, 1)
        self.run.record(action, 1)
        self.assertIsNone(self.run.step(result, 2)[0])
        self.assertEqual(self.run.step(MAP, 3)[0].kind, "open_chat")
        self.assertEqual(self.run.step(result, 4)[0].kind, "dismiss_result")
        self.assertEqual(self.run.count, 0)

    def test_daily_report_and_successive_day_cards_dismiss_separately_and_resume_on_map(self):
        enter = Action("open_gold", "home", HOME.action_point)
        self.run.record(enter, 1)
        report = Scene("daily_report", close=(148, 916))
        day5 = Scene("day_card", close=(216, 380), day_heading="第5天")
        close_report, _ = self.run.step(report, 2)
        self.run.record(close_report, 2)
        self.assertFalse(close_report.valid_for(day5))
        self.run.step(Scene("unknown"), 2.5)
        close_day5, _ = self.run.step(day5, 3)
        self.assertEqual(close_day5, Action("dismiss_result", "day_card", (216, 380), day_heading="第5天"))
        self.run.record(close_day5, 3)
        self.assertIsNone(self.run.step(day5, 4)[0])
        day6 = Scene("day_card", close=(216, 380), day_heading="第6天")
        self.assertFalse(day6.stable_after(day5))
        self.assertFalse(close_day5.valid_for(day6))
        close_day6, _ = self.run.step(day6, 4)
        self.assertEqual(close_day6, Action("dismiss_result", "day_card", (216, 380), day_heading="第6天"))
        self.run.record(close_day6, 4)
        self.assertIsNone(self.run.step(day6, 4.5)[0])
        self.assertIs(self.run.pending, enter)
        self.assertEqual(self.run.step(MAP, 5)[0].kind, "open_chat")
        self.assertEqual(self.run.count, 0)

    def test_open_all_runs_once_per_reward_sheet_and_preserves_the_pending_application(self):
        row = Invite("list:row", (336, 420), True)
        select = Action("select", "list", row.point, row)
        self.run.record(select, 1)
        result = Scene("battle_result", close=(216, 735))
        confirm, _ = self.run.step(result, 2)
        self.run.record(confirm, 2)
        rewards = Scene("grouped_rewards", action_point=(318, 876))
        action, _ = self.run.step(rewards, 3)
        self.assertFalse(action.valid_for(result))
        self.assertFalse(action.valid_for(Scene("grouped_rewards", action_point=(318, 850))))
        self.run.record(action, 3)
        self.run.step(Scene("unknown"), 4)
        self.assertIsNone(self.run.step(rewards, 20)[0])
        self.assertIs(self.run.pending, select)
        self.assertEqual(self.run.count, 0)
        self.run.step(Scene("list", applied=frozenset({row.key}), close=(216, 936)), 21)
        self.assertEqual(self.run.count, 1)
        self.assertEqual(self.run.step(rewards, 22)[0], action)

    def test_uncovering_result_during_inspection_does_not_skip_the_invitation(self):
        inspect, _ = self.run.step(self.chat, 0)
        self.run.record(inspect, 0)
        covered = Scene("result_covered", close=(33, 915))
        back, _ = self.run.step(covered, 1)
        self.run.record(back, 1)
        dismiss, _ = self.run.step(Scene("battle_result", close=(216, 735)), 2)
        self.run.record(dismiss, 2)
        reopen, _ = self.run.step(MAP, 3)
        self.assertEqual(reopen.kind, "open_chat")
        self.run.record(reopen, 3)
        retry, _ = self.run.step(self.chat, 4)
        self.assertEqual(retry, inspect)
        self.assertFalse(retry.valid_for(Scene("chat")))
        self.assertEqual(self.run.count, 0)

    def test_overlapping_result_is_revealed_then_dismissed_with_application_still_pending(self):
        row = Invite("list:row", (336, 420), True)
        select = Action("select", "list", row.point, row)
        self.run.record(select, 0)
        covered = Scene("result_covered", close=(33, 915))
        back, _ = self.run.step(covered, 1)
        self.run.record(back, 1)
        self.assertIs(self.run.pending, select)
        self.assertIsNone(self.run.step(covered, 2)[0])
        self.assertEqual(self.run.step(covered, 7)[0].kind, "uncover_result")
        self.assertIsNone(self.run.step(Scene("unknown"), 8)[0])
        result = Scene("battle_result", close=(210, 790))
        dismiss, _ = self.run.step(result, 9)
        self.assertEqual(dismiss.kind, "dismiss_result")
        self.run.record(dismiss, 9)
        self.assertIsNone(self.run.step(result, 10)[0])
        applied = Scene("list", applied=frozenset({row.key}), close=(216, 936))
        self.run.step(applied, 11)
        self.assertEqual(self.run.count, 1)

    def test_failure_popup_closes_then_resumes_listening_without_counting_success(self):
        self.run.count = 4
        failure = Scene("rally_failure", close=(216, 629))
        action, _ = self.run.step(failure, 1)
        self.assertEqual((action.kind, action.point), ("dismiss_result", (216, 629)))
        self.run.record(action, 1)
        self.assertIsNone(self.run.step(failure, 2)[0])
        self.assertIsNone(self.run.step(Scene("unknown"), 3)[0])
        self.assertEqual(self.run.step(MAP, 4)[0].kind, "open_chat")
        self.assertEqual(self.run.count, 4)

    def test_repeated_failure_prompts_recheck_each_button_without_shortening_other_retries(self):
        failure = Scene("rally_failure", close=(216, 578))
        result = Scene("battle_result", close=(216, 735))
        self.run.count = 4
        for now in (0, 2, 4, 6):
            action, _ = self.run.step(failure, now)
            self.assertEqual(action.kind, "dismiss_result")
            self.assertEqual(action.retry, now > 0)
            self.assertFalse(action.valid_for(MAP))
            self.assertFalse(action.valid_for(Scene("rally_failure", close=(216, 629))))
            self.run.record(action, now)
            self.assertIsNone(self.run.step(failure, now + 1.9)[0])
        self.assertIsNone(self.run.step(Scene("rally_failure_wait"), 8)[0])
        self.assertEqual(self.run.step(MAP, 9)[0].kind, "open_chat")
        self.assertEqual(self.run.count, 4)
        dismiss, _ = self.run.step(result, 10)
        self.run.record(dismiss, 10)
        self.assertIsNone(self.run.step(result, 14.9)[0])
        self.assertTrue(self.run.step(result, 15)[0].retry)


class GuardTests(unittest.TestCase):
    def test_login_elsewhere_blocks_navigation_and_drops_unconfirmed_submission_until_chat_returns(self):
        prompt = np.zeros((960, 432, 3), np.uint8)
        prompt[411:528, 20:412] = 245
        prompt[439:448, 131:270] = (65, 65, 220)
        ocr = Mock()
        ocr.read.return_value = ["已 在 另 一 台 设 备 登 录 ， 请 重 新 登 录 。"]
        notice = Detector(ocr).read(prompt)
        self.assertEqual(notice, Scene("login_interrupted"))
        device = Mock()
        device.focused_app.return_value = PACKAGE
        device.screenshot.return_value = prompt
        detector = Mock()
        detector.read.side_effect = [notice] * 3 + [Scene("chat")] * 2
        runtime = Runtime(device)
        runtime.enabled.set()
        runtime.session.count = 7
        invite = Invite("list:old", (231, 577), can_submit=True)
        runtime.session.record(Action("select", "list", invite.point, invite), 0)
        runtime.log = Mock()
        runtime.wave_step = Mock(return_value=None)
        runtime.game.startup_popup = Mock(return_value=None)
        messages = []

        def tick(_):
            messages.append(runtime.status.message)
            if len(messages) <= 3:
                self.assertIn("另一台设备登录", runtime.status.message)
                self.assertIsNone(runtime.watch.since)
                runtime.game.startup_popup.assert_not_called()
                runtime.wave_step.assert_not_called()
            if len(messages) == 5:
                runtime.stop.set()

        runtime.stop.wait = tick
        runtime.monitor(detector, (432, 960))
        self.assertIn("等待势力聊天里的新总攻", messages[-1])
        self.assertEqual(runtime.session.count, 7)
        self.assertIsNone(runtime.session.pending)
        self.assertIn("list:old", runtime.session.skipped)
        runtime.log.assert_any_call("申请", 场次="list:old", 结果="未确认", 原因="另一台设备登录", 页面="list")
        device.tap.assert_not_called()
        device.swipe.assert_not_called()

    def test_monitor_closes_private_chat_on_second_frame_despite_animated_contact(self):
        device = Mock()
        device.focused_app.return_value = PACKAGE
        device.foreground.return_value = True
        device.screenshot.return_value = np.zeros((960, 432, 3), np.uint8)
        runtime = Runtime(device)
        runtime.enabled.set()
        detector = Mock()
        detector.read.side_effect = [
            Scene("chat_channels", close=(216, 931), viewport=((key, y),))
            for key, y in (("start", 134), ("next", 133), ("guard", 134))
        ]

        def tap(point, cancelled, guard):
            self.assertFalse(cancelled())
            self.assertTrue(guard())
            runtime.stop.set()
            return True

        device.tap.side_effect = tap
        runtime.monitor(detector, (432, 960))
        self.assertEqual(device.tap.call_args.args[0], (216, 931))
        self.assertEqual(runtime.session.pending.kind, "close_chat")

    def test_free_first_application_can_send_without_name_but_cannot_retry_without_identity(self):
        device = Mock()
        device.foreground.return_value = True
        device.tap.side_effect = lambda point, cancelled, guard: not cancelled() and guard()
        runtime = Runtime(device)
        runtime.enabled.set()
        runtime.capture = Mock()
        chat = Scene("chat", (Invite("card", (270, 500)),))
        opening, _ = runtime.session.step(chat, 0)
        runtime.session.record(opening, 0)
        selected = eligible_detail(detail_key=None)
        apply, _ = runtime.session.step(selected, 1)
        detector = Mock()
        detector.read.return_value = selected
        self.assertTrue(runtime.send(apply, detector, (1080, 2400)))
        self.assertEqual(runtime.session.pending, apply)
        self.assertEqual(runtime.session.count, 0)
        back, _ = runtime.session.step(selected, runtime.session.sent_at + 11)
        self.assertEqual(back.kind, "back")
        self.assertEqual(runtime.session.count, 0)

    def test_change_on_preclick_frame_requires_a_fresh_invitation_even_if_name_then_disappears(self):
        device = Mock()
        device.tap.side_effect = lambda point, cancelled, guard: not cancelled() and guard()
        runtime = Runtime(device)
        runtime.enabled.set()
        runtime.capture = Mock()
        session, detector = runtime.session, Mock()
        first_chat = Scene("chat", (Invite("first-card", (270, 500)),))
        opening, _ = session.step(first_chat, 0)
        session.record(opening, 0)
        original = eligible_detail("LUNA")
        session.observe_detail(original)
        # The name disappears before planning, then the fresh guard sees another squad.
        missing = eligible_detail(detail_key=None)
        apply, _ = session.step(missing, 2)
        self.assertEqual(apply.detail_key, original.detail_key)
        detector.read.return_value = eligible_detail("ORION")
        self.assertFalse(runtime.send(apply, detector, (1080, 2400)))
        self.assertIsNone(session.target)
        self.assertIsNone(session.pending)
        back, _ = session.step(missing, 3)
        self.assertEqual(back.kind, "back")
        session.record(back, 3)
        second_chat = Scene("chat", (Invite("second-card", (270, 500)),))
        opening, _ = session.step(second_chat, 4)
        session.record(opening, 4)
        self.assertEqual(session.step(missing, 5)[0].invite_key, "second-card")
        self.assertFalse(runtime.send(apply, detector, (1080, 2400)))
        self.assertEqual(session.count, 0)

    def test_other_squads_applied_page_does_not_confirm_old_submission(self):
        session = Session()
        chat = Scene("chat", (Invite("card", (270, 500)),))
        opening, _ = session.step(chat, 0)
        session.record(opening, 0)
        apply, _ = session.step(eligible_detail("LUNA"), 1)
        session.record(apply, 1)
        other = Scene("applied", close=(33, 915), detail_key=eligible_detail("ORION").detail_key)
        self.assertEqual(session.step(other, 2)[0].kind, "back")
        self.assertIsNone(session.target)
        self.assertEqual(session.count, 0)

    def test_changed_detail_cannot_become_the_target_on_the_next_poll(self):
        session = Session()
        chat = Scene("chat", (Invite("card", (270, 500)),))
        opening, _ = session.step(chat, 0)
        session.record(opening, 0)
        selected = eligible_detail()
        apply, _ = session.step(selected, 1)
        self.assertEqual(apply.detail_key, selected.detail_key)
        changed = eligible_detail("other")
        self.assertFalse(apply.valid_for(changed))
        back, _ = session.step(changed, 2)
        self.assertEqual(back.kind, "back")
        session.record(back, 2)
        next_opening, _ = session.step(chat, 3)
        session.record(next_opening, 3)
        next_apply, _ = session.step(changed, 4)
        self.assertTrue(next_apply.valid_for(changed))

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
        self.assertFalse(runtime.send(Action("scroll_channels", "chat_channels", (47, 206),
                                             swipe_to=(47, 565)), Mock(), (1080, 2400)))
        device.tap.assert_not_called()
        device.swipe.assert_not_called()

    def test_result_click_is_rechecked_and_obeys_observe_or_pause(self):
        device = Mock()
        device.foreground.return_value = True
        runtime = Runtime(device)
        runtime.enabled.set()
        runtime.capture = Mock()
        clicks = []

        def tap(point, cancelled, guard):
            if cancelled() or not guard() or cancelled():
                return False
            clicks.append(point)
            return True

        device.tap.side_effect = tap
        shown = Scene("battle_result", close=(210, 790))
        action, _ = runtime.session.step(shown, 0)
        detector = Mock()
        for changed in (Scene("battle_result", close=(220, 790)),
                        Scene("result_wait"), Scene("unknown")):
            detector.read.return_value = changed
            self.assertFalse(runtime.send(action, detector, (1080, 2400)))
        detector.read.return_value = Scene("battle_result", close=(211, 791),
                                           confirm_text=(190, 780, 232, 802))
        runtime.observe = True
        self.assertFalse(runtime.send(action, detector, (1080, 2400)))
        runtime.observe = False
        runtime.enabled.clear()
        self.assertFalse(runtime.send(action, detector, (1080, 2400)))
        self.assertEqual(clicks, [])
        runtime.enabled.set()
        self.assertTrue(runtime.send(action, detector, (1080, 2400)))
        self.assertEqual(clicks, [(525, 1975)])

    def test_game_exit_on_launcher_recovers_with_a_retry_interval(self):
        device = Mock(launcher_package="android.home")
        device.game_running.return_value = False
        runtime = Runtime(device)
        runtime.enabled.set()
        exited = Mock()
        runtime.game.update(PACKAGE, 100, runtime.live, exited)
        runtime.game.update("android.home", 101, runtime.live, exited)
        device.launch_game.assert_not_called()
        runtime.game.update("android.home", 103, runtime.live, exited)
        device.launch_game.assert_called_once()
        self.assertTrue(runtime.game.recovering)
        runtime.game.update("android.home", 110, runtime.live, exited)
        device.launch_game.assert_called_once()
        runtime.game.update("android.home", 119, runtime.live, exited)
        self.assertEqual(device.launch_game.call_count, 2)
        exited.assert_called_once_with(103)
        runtime.enabled.clear()
        self.assertTrue(device.launch_game.call_args.args[0]())
        runtime.game.update("android.home", 135, runtime.live, exited)
        self.assertEqual(device.launch_game.call_count, 2)

    def test_background_game_or_other_foreground_does_not_trigger_relaunch(self):
        device = Mock(launcher_package="android.home")
        runtime = Runtime(device)
        runtime.enabled.set()
        exited = Mock()
        runtime.game.update(PACKAGE, 100, runtime.live, exited)
        device.game_running.return_value = True
        runtime.game.update("android.home", 101, runtime.live, exited)
        runtime.game.update("android.home", 103, runtime.live, exited)
        runtime.game.update("android.browser", 104, runtime.live, exited)
        device.game_running.return_value = False
        runtime.game.update("android.home", 105, runtime.live, exited)
        runtime.game.update("android.home", 107, runtime.live, exited)
        device.launch_game.assert_not_called()
        exited.assert_not_called()


if __name__ == "__main__":
    unittest.main()
