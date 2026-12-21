# SPDX-License-Identifier: GPL-3.0-only
"""Replay the expedition state transitions and input guards without an emulator."""
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from toolbox.video import VideoFrame
from fisher.ruins import (
    BALANCE_ROWS, Expedition, Move, RuinsDetector, Scene, TEMPLATE_REGIONS, balance_crops,
    native_crop, probability, verified_probability,
)
from fisher.ruins_odds import SYMBOLS
from fisher.ruins_bag import read_backpack
from fisher.ruins_runtime import RuinsRuntime


def advance(floor=1, multiplier=1, balance=50):
    return Scene("advance", floor=floor, multiplier=multiplier, balance=balance,
                 action_points=(("advance", (216, 813)),))


def encounter(base, bonus=0):
    return Scene("encounter", floor=5, base_chance=base, bonus=bonus,
                 action_points=(("battle", (312, 758)), ("retreat", (113, 757))))


class ProbabilityTests(unittest.TestCase):
    def test_recognizes_separate_friend_bonus(self):
        for text, expected in (
            ("我 方 胜 率 90 ％ + 5％", (90, 5)),
            ("我 方 胜 90 ％ · 5 ％ 。", (90, 5)),
            ("我方胜率 22% ＋ 8%", (22, 8)),
            ("我方胜率 20% +10%", (20, 10)),
            ("我方胜率 70%", (70, 0)),
        ):
            with self.subTest(text=text):
                self.assertEqual(probability(text), expected)

    def test_uses_one_complete_percentage_and_prefers_an_explicit_bonus(self):
        self.assertEqual(probability("25%", "25% +5%"), (25, 5))
        self.assertEqual(probability("25% +", "25%"), (25, 0))
        self.assertEqual(probability("garbage", "", "0%"), (0, 0))
        for texts in (("25% +", "25%+5丨"), ("25%+7%",), ("+5%",), ("110%",), ("?",)):
            with self.subTest(texts=texts):
                self.assertEqual(probability(*texts), (None, 0))

    def test_combat_panel_border_does_not_hide_a_valid_bonus(self):
        result = probability("司 我方胜率 20 ％ + 5 ％@", "· 我方胜 20 ％ 5 ％ ．",
                             "方胜率 20 ％ + 5 ％ 丨")
        self.assertEqual(result, (20, 5))
        self.assertEqual(Expedition(20).step(encounter(*result), 10), (Move("retreat"), ""))

    def test_bonus_must_belong_to_the_confirmed_base(self):
        self.assertEqual(verified_probability(("90%+5%", "20%"), "20%"), (20, 0))
        self.assertEqual(verified_probability(("90%+5%", "20%+8%"), "20%"), (20, 8))
        self.assertEqual(verified_probability(("90%+5%", "20%+8%"), "20%+10%"), (20, 10))
        self.assertEqual(probability("90%+5%", "20%", "20%+5%"), (20, 5))

    def test_conflicting_odds_wait_instead_of_crossing_the_retreat_threshold(self):
        for groups in ((("90%+5%", "90 % + 5 %"), ("20%+5%",)), (("25%+5%",), ("25%+8%",)),
                       (("20%", "90%"),)):
            with self.subTest(groups=groups):
                result = verified_probability(groups, None)
                self.assertEqual(result, (None, 0))
                move, reason = Expedition(20).step(encounter(*result), 10)
                self.assertIsNone(move)
                self.assertIn("胜率", reason)

    def test_decision_and_exact_threshold_use_combined_chance(self):
        run = Expedition(20)
        run.acknowledge(Scene("entrance"), 0)
        for base, bonus, action in (
            (29, 0, "retreat"), (30, 0, "battle"), (31, 0, "battle"),
            (24, 5, "retreat"), (25, 5, "battle"), (22, 8, "battle"), (20, 10, "battle"),
        ):
            with self.subTest(base=base, bonus=bonus):
                self.assertEqual(run.step(encounter(base, bonus), 10), (Move(action), ""))
        self.assertEqual(encounter(95, 10).chance, 100)
        self.assertIn("胜率", Expedition(20).step(encounter(None), 10)[1])

    def test_set_threshold_applies_without_resetting_budget(self):
        run = Expedition(20, retreat_below=35)
        run.acknowledge(Scene("entrance"), 0)
        run.record(Move("advance", 1), advance(), 10)
        self.assertEqual(run.step(encounter(25, 8), 15), (Move("retreat"), ""))
        run.set_retreat_threshold(33)
        self.assertEqual(run.step(encounter(25, 8), 15), (Move("battle"), ""))
        self.assertEqual(run.spent, 1)
        with self.assertRaises(ValueError):
            run.set_retreat_threshold(101)
        self.assertEqual(run.retreat_below, 33)


class ExpeditionTests(unittest.TestCase):
    def test_unreadable_backpack_times_out_for_this_encounter_only(self):
        unknown_bag = Scene("backpack", action_points=(("close_bag", (44, 567)),))
        for threshold, chance, expected in ((30, 48, "battle"), (50, 48, "retreat"), (48, 48, "battle")):
            with self.subTest(threshold=threshold):
                run = Expedition(20, retreat_below=threshold)
                run.record(Move("open_bag"), encounter(54), 5)
                self.assertIsNone(run.step(unknown_bag, 10)[0])
                self.assertIsNone(run.step(unknown_bag, 69.99)[0])
                close, _ = run.step(unknown_bag, 70)
                self.assertEqual(close, Move("close_bag"))
                run.record(close, unknown_bag, 70)
                self.assertIsNone(run.step(unknown_bag, 79.99)[0])
                self.assertEqual(run.step(unknown_bag, 80)[0], close)
                run.record(close, unknown_bag, 80)
                self.assertIsNone(run.step(encounter(None), 82)[0])
                self.assertEqual(run.step(encounter(chance), 83)[0], Move(expected))
                self.assertIsNone(run.has_s_treasure)
                run.step(advance(), 85)
                self.assertEqual(run.step(encounter(54), 87)[0], Move("open_bag"))
                self.assertEqual((run.spent, run.rounds), (0, 0))

    def test_confirmed_s_wins_over_backpack_timeout(self):
        run = Expedition(20)
        unreadable = Scene("backpack")
        run.step(unreadable, 0)
        run.track_treasure(Scene("backpack", inventory_s=True), 59)
        close, _ = run.step(unreadable, 60)
        self.assertEqual(close, Move("close_bag"))
        run.record(close, unreadable, 60)
        self.assertEqual(run.step(encounter(48), 62)[0], Move("retreat"))
        self.assertIs(run.has_s_treasure, True)

    def test_inventory_is_needed_only_when_the_two_thresholds_disagree(self):
        for normal, with_s, expected in ((30, 60, "battle"), (60, 30, "retreat")):
            with self.subTest(normal=normal):
                run = Expedition(20, normal, with_s)
                fight = encounter(33, 5)
                self.assertEqual(run.step(encounter(20), 1)[0], Move("retreat"))
                self.assertEqual(run.step(encounter(60), 2)[0], Move("battle"))
                self.assertEqual(run.step(fight, 3)[0], Move("open_bag"))
                run.acknowledge(Scene("backpack", inventory_s=False), 4)
                self.assertEqual(run.step(fight, 5)[0], Move(expected))

    def test_s_retreat_uses_total_odds_until_this_expedition_ends(self):
        run = Expedition(20)
        run.acknowledge(Scene("entrance"), 0)
        self.assertEqual(run.step(encounter(51, 8), 10)[0], Move("battle"))
        self.assertEqual(run.step(Scene("reward", s_treasure=True), 11)[0], Move("dismiss"))
        run.step(Scene("reward"), 12)
        self.assertEqual(run.step(encounter(51, 8), 13)[0], Move("retreat"))
        self.assertEqual(run.step(encounter(50, 10), 14)[0], Move("battle"))
        self.assertIn("胜率", run.step(encounter(None), 15)[1])
        for end in (Scene("settlement"), Scene("entrance"), Scene("reward_confirm", reward_at_entrance=True)):
            with self.subTest(end=end.state):
                run.step(Scene("reward", s_treasure=True), 16)
                run.step(end, 17)
                self.assertEqual(run.step(encounter(51, 8), 18)[0], Move("battle"))

    def test_retry_uses_edited_s_threshold_without_losing_the_treasure(self):
        run = Expedition(20, retreat_below=70, s_retreat_below=50)
        run.step(Scene("reward", s_treasure=True), 0)
        fight = encounter(45, 5)
        move, _ = run.step(fight, 1)
        self.assertEqual(move, Move("battle"))
        run.record(move, fight, 1)
        run.set_retreat_threshold(70, 51)
        self.assertEqual(run.step(fight, 18)[0], Move("retreat"))

    def test_budget_stops_after_exactly_one_paid_move_and_free_reward(self):
        run = Expedition(5)
        source = advance(multiplier=5)
        self.assertEqual(run.step(source, 10), (Move("advance", 5), ""))
        run.record(Move("advance", 5), source, 10)
        self.assertEqual(run.step(advance(multiplier=5, balance=45), 11), (None, ""))
        reward = Scene("reward")
        self.assertEqual(run.step(reward, 13), (Move("dismiss"), ""))
        run.record(Move("dismiss"), reward, 13)
        move, reason = run.step(advance(2, multiplier=5, balance=45), 15)
        self.assertIsNone(move)
        self.assertIn("预算", reason)
        self.assertEqual(run.spent, 5)

    def test_accepts_missing_numbers_and_rejects_a_different_in_run_multiplier(self):
        run = Expedition(20)
        self.assertEqual(run.step(advance(floor=None, multiplier=5, balance=None), 10), (Move("advance", 5), ""))
        self.assertEqual(run.step(Scene("entrance", multiplier=5), 10), (Move("enter"), ""))
        self.assertEqual(run.step(Scene("encounter", base_chance=20), 10), (Move("retreat"), ""))
        lobby = Scene("entrance", multiplier=5, balance=50)
        run.record(Move("enter"), lobby, 11)
        self.assertIn("倍率", run.step(advance(multiplier=2), 12)[1])

    def test_unlimited_stops_on_game_warning_and_releases_rejected_cost(self):
        run = Expedition(None)
        for floor in range(1, 6):
            source = advance(floor, multiplier=20, balance=200)
            now = floor * 5
            self.assertEqual(run.step(source, now), (Move("advance", 20), ""))
            run.record(Move("advance", 20), source, now)
        self.assertEqual(run.spent, 100)
        source = advance(6, multiplier=20, balance=19)
        self.assertEqual(run.step(source, 30), (Move("advance", 20), ""))
        run.record(Move("advance", 20), source, 30)
        move, reason = run.step(Scene("torch_empty"), 31)
        self.assertIsNone(move)
        self.assertIn("游戏提示火把不足", reason)
        self.assertEqual(run.spent, 100)
        self.assertIsNone(run.pending)

    def test_battle_loss_or_retreat_can_settle_and_return_to_entrance(self):
        for base, action in ((25, "retreat"), (70, "battle")):
            with self.subTest(base=base):
                run = Expedition(20)
                start = encounter(base)
                run.record(Move(action), start, 10)
                self.assertEqual(run.step(Scene("wait"), 11), (None, ""))
                settlement = Scene("settlement")
                self.assertEqual(run.step(settlement, 14), (Move("collect"), ""))
                run.record(Move("collect"), settlement, 14)
                self.assertEqual(run.rounds, 0)
                run.acknowledge(Scene("entrance"), 16)
                self.assertEqual(run.rounds, 1)
                self.assertEqual(run.spent, 0)

    def test_verified_unchanged_advance_retries_the_same_budget_reservation(self):
        run = Expedition(1)
        original = advance()
        run.record(Move("advance", 1), original, 10)
        self.assertEqual(run.step(original, 14), (None, ""))
        retry, reason = run.step(original, 21)
        self.assertEqual((retry, reason), (Move("advance", 1), ""))
        run.record(retry, original, 21)
        self.assertEqual(run.step(original, 25), (None, ""))
        move, reason = run.step(advance(2, balance=49), 26)
        self.assertIsNone(move)
        self.assertIn("预算", reason)
        self.assertEqual(run.spent, 1)

    def test_early_advance_retry_requires_sustained_identical_readings(self):
        move, source = Move("advance", 1), advance()
        run = Expedition(1)
        run.record(move, source, 10)
        for now in (11, 12, 14.9):
            self.assertEqual(run.step(source, now), (None, ""))
        self.assertEqual(run.step(source, 15), (move, ""))
        run.record(move, source, 15)
        self.assertEqual(run.spent, 1)
        for change in (advance(balance=None), advance(floor=None), advance(multiplier=2),
                       advance(balance=49), Scene("unknown"), Scene("advance", 1, 1, 50)):
            with self.subTest(change=change):
                run.record(move, source, 20)
                run.step(source, 21)
                run.step(change, 24)
                self.assertEqual(run.step(source, 25), (None, ""))

    def test_fast_reward_retry_does_not_shorten_a_paid_retry(self):
        run = Expedition(2)
        run.record(Move("advance", 1), advance(), 10)
        self.assertEqual(run.step(advance(), 13), (None, ""))
        reward = Scene("reward")
        self.assertEqual(run.step(reward, 14), (Move("dismiss"), ""))
        run.record(Move("dismiss"), reward, 14)
        self.assertIsNone(run.step(reward, 16)[0])
        self.assertEqual(run.step(reward, 16.5), (Move("dismiss"), ""))
        run.record(Move("dismiss"), reward, 16.5)
        self.assertIsNone(run.step(advance(2), 16.9)[0])
        self.assertEqual(run.step(advance(2), 17.1), (Move("advance", 1), ""))
        self.assertEqual(run.spent, 1)

    def test_arrival_waits_only_after_a_region_boundary_and_does_not_confirm_a_press(self):
        for floor in (4, 5, 10):
            with self.subTest(floor=floor):
                run = Expedition(2)
                source, target = advance(floor), advance(floor + 1, balance=49)
                run.record(Move("advance", 1), source, 10)
                reward = Scene("reward")
                move, _ = run.step(reward, 14)
                run.record(move, reward, 14)
                early, _ = run.step(target, 14.7)
                self.assertEqual(early, Move("advance", 1) if floor == 4 else None)
                self.assertIsNone(run.step(Scene("arrival"), 16)[0])
                self.assertEqual(run.step(target, 16.7), (Move("advance", 1), ""))
                run.record(Move("advance", 1), target, 17)
                self.assertIsNone(run.step(Scene("arrival"), 18)[0])
                self.assertFalse(run.pending.saw_wait)
                self.assertEqual(run.step(target, 21), (None, ""))
                self.assertEqual(run.spent, 2)

    def test_unreadable_paid_result_waits_then_uses_a_new_reservation(self):
        run = Expedition(20)
        run.record(Move("advance", 5), advance(multiplier=5), 10)
        missing = advance(floor=None, multiplier=5, balance=None)
        self.assertEqual(run.step(missing, 15), (None, ""))
        self.assertIsNone(run.step(advance(multiplier=2, balance=45), 21)[0])
        self.assertEqual(run.step(missing, 22), (Move("advance", 5), ""))
        self.assertIsNone(run.pending)
        run.record(Move("advance", 5), missing, 22)
        self.assertEqual(run.spent, 10)

    def test_button_reappearing_resumes_without_digits_and_budget_still_applies(self):
        run = Expedition(5)
        source = advance(floor=None, multiplier=5, balance=None)
        run.record(Move("advance", 5), source, 10)
        self.assertIsNone(run.step(Scene("wait"), 11)[0])
        self.assertIsNone(run.step(source, 12)[0])
        move, reason = run.step(source, 14)
        self.assertIsNone(move)
        self.assertIn("预算", reason)
        self.assertEqual(run.spent, 5)
        self.assertIsNone(run.pending)

    def test_return_to_entrance_releases_pending_paid_click_without_refund(self):
        run = Expedition(20)
        run.record(Move("advance", 1), advance(), 10)
        lobby = Scene("entrance", multiplier=1, balance=49)
        self.assertEqual(run.step(lobby, 30), (Move("enter"), ""))
        self.assertIsNone(run.pending)
        self.assertEqual(run.spent, 1)

    def test_free_entry_can_retry_only_the_unchanged_lobby_after_three_seconds(self):
        run = Expedition(1)
        start = Scene("entrance", multiplier=1, action_points=(("enter", (249, 845)),))
        move = Move("enter")
        run.record(move, start, 10)
        self.assertIsNone(run.step(start, 12.99)[0])
        for scene in (Scene("wait"), Scene("unknown"), Scene("entrance", multiplier=1),
                      Scene("entrance", multiplier=2, action_points=start.action_points)):
            self.assertIsNone(run.step(scene, 13)[0])
        self.assertEqual(run.step(start, 13), (move, ""))
        self.assertEqual((run.spent, run.rounds), (0, 0))

    def test_retries_unchanged_free_clicks_and_counts_settlement_once(self):
        for action, source, next_scene in (
            ("enter", Scene("entrance", multiplier=1, balance=50), advance()),
            ("dismiss", Scene("reward"), advance(2)),
            ("collect", Scene("settlement"), Scene("entrance", multiplier=1, balance=50)),
        ):
            with self.subTest(action=action):
                run = Expedition(20)
                move = Move(action)
                run.record(move, source, 10)
                self.assertEqual(run.step(Scene("unknown"), 21)[0], None)
                self.assertEqual(run.step(source, 21), (move, ""))
                run.record(move, source, 21)
                run.acknowledge(next_scene, 22)
                run.acknowledge(next_scene, 23)
                self.assertEqual(run.rounds, int(action == "collect"))
                self.assertEqual(run.spent, 0)

    def test_transient_advance_during_battle_cannot_spend_torches(self):
        run = Expedition(20)
        run.record(Move("battle"), encounter(90), 10)
        self.assertEqual(run.step(advance(5), 14), (None, ""))
        self.assertEqual(run.step(Scene("reward"), 15), (Move("dismiss"), ""))

    def test_timed_out_encounter_retries_only_after_the_same_scene_is_confirmed(self):
        for chance, action, timeout in ((90, "battle", 16), (20, "retreat", 10)):
            with self.subTest(action=action):
                run = Expedition(10)
                source = encounter(chance)
                run.spent = 5
                move = Move(action)
                run.record(move, source, 10)
                self.assertIsNone(run.step(source, 9 + timeout)[0])
                self.assertIsNone(run.step(encounter(None), 10 + timeout)[0])
                self.assertEqual(run.step(source, 10 + timeout)[0], move)
                run.record(move, source, 10 + timeout)
                self.assertEqual(run.spent, 5)

    def test_battle_can_finish_without_a_reward_screen_and_return_to_advance(self):
        run = Expedition(None)
        run.spent, run.rounds = 65, 5
        source = Scene("encounter", floor=8, base_chance=90)
        run.record(Move("battle"), source, 10)
        back = advance(8, balance=166)
        self.assertEqual(run.step(back, 25), (None, ""))
        self.assertEqual(run.step(advance(None, balance=None), 26), (Move("advance", 1), ""))
        self.assertIsNone(run.pending)
        self.assertEqual((run.spent, run.rounds), (65, 5))


class RecognitionTests(unittest.TestCase):
    def test_sailor_background_does_not_extend_the_two_backpack_rows(self):
        assets = Path(__file__).parent / "assets"
        frame = np.full((960, 432, 3), 185, np.uint8)
        path = assets / "ruins-backpack-sailor.png"
        frame[245:510, :285] = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)
        self.assertIs(read_backpack(frame, (44, 567)), False)
        # An obscured grade in the short bottom row is still unknown, not empty.
        label = frame[444:462, 24:40]
        label[:] = 90
        self.assertIsNone(read_backpack(frame, (44, 567)))
        mark = cv2.imdecode(np.frombuffer((assets / "ruins-backpack-s-mark.png").read_bytes(), np.uint8), 1)
        label[:] = cv2.resize(mark, (16, 18), interpolation=cv2.INTER_AREA)
        self.assertIs(read_backpack(frame, (44, 567)), True)

    def test_midrun_encounter_verifies_inventory_and_rechecks_after_closing(self):
        detector = RuinsDetector(None)
        assets = Path(__file__).parent / "assets"
        bag = cv2.imdecode(np.frombuffer((assets / "ruins-backpack-d.png").read_bytes(), np.uint8), 1)
        mark = cv2.imdecode(np.frombuffer((assets / "ruins-backpack-s-mark.png").read_bytes(), np.uint8), 1)
        for grade, expected in (("D", "battle"), ("S", "retreat"), ("B", "battle"), ("obscured", None)):
            with self.subTest(grade=grade):
                frame = np.zeros((960, 432, 3), np.uint8)
                for name in ("floor", "fight", "retreat"):
                    x, y, right, bottom = TEMPLATE_REGIONS[name]
                    frame[y:bottom, x:right] = detector.templates[name][:, :, None]
                # Move the captured popup and its button from the floor to their combat position.
                frame[428:604, 6:93] = bag
                if grade in ("S", "B"):
                    stamp = cv2.resize(mark, (16, 18), interpolation=cv2.INTER_AREA)
                    if grade == "B":
                        # Identical letter shape, B ink instead of S ink.
                        hsv = cv2.cvtColor(stamp, cv2.COLOR_BGR2HSV)
                        hsv[:, :, 0][hsv[:, :, 0] >= 158] = 146
                        stamp = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
                    frame[444:462, 24:40] = stamp
                elif grade == "obscured":
                    frame[444:462, 24:40] = 90
                scene = detector.read(frame, detector.identify(frame))
                self.assertEqual(scene.state, "backpack")
                fight = encounter(33, 5)
                run = Expedition(20)
                self.assertEqual(run.step(fight, 1)[0], Move("open_bag"))
                run.record(Move("open_bag"), fight, 1)
                result, reason = run.step(scene, 3)
                if expected is None:
                    self.assertIsNone(result)
                    self.assertIn("尚未读全", reason)
                    continue
                self.assertEqual(result, Move("close_bag"))
                run.record(result, scene, 3)
                self.assertEqual(run.step(fight, 5)[0], Move(expected))
                self.assertEqual(run.spent, 0)

    def test_backpack_checks_the_last_slot_before_confirming_no_s(self):
        assets = Path(__file__).parent / "assets"
        mark = cv2.imdecode(np.frombuffer((assets / "ruins-backpack-s-mark.png").read_bytes(), np.uint8), 1)
        # These real popups overlap characters and the advance button. The eight-item
        # capture also includes the compression used for the last check before tapping.
        for file, top, button_y, label_x, label_y in (
                ("ruins-backpack-c-d.png", 406, 567, 88, 445),
                ("ruins-backpack-b-c-d.png", 695, 853, 150, 732),
                ("ruins-backpack-eight.png", 343, 567, 214, 445)):
            with self.subTest(file=file):
                popup = cv2.imdecode(np.frombuffer((assets / file).read_bytes(), np.uint8), 1)
                frame = np.full((960, 432, 3), 185, np.uint8)
                h, w = popup.shape[:2]
                frame[top:top+h, :w] = popup
                button = (44, button_y)
                self.assertIs(read_backpack(frame, button), False)
                label = frame[label_y:label_y+18, label_x:label_x+16]
                label[:] = cv2.resize(mark, (16, 18), interpolation=cv2.INTER_AREA)
                self.assertIs(read_backpack(frame, button), True)
                label[:] = 90
                self.assertIsNone(read_backpack(frame, button))

    def test_backpack_counts_items_when_the_last_row_is_partial(self):
        path = Path(__file__).parent / "assets" / "ruins-backpack-partial-row.png"
        frame = np.full((960, 432, 3), 185, np.uint8)
        frame[347:533, :366] = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)
        button = (44, 567)
        # The actual layout is four items over two. Scenery looked like a fifth column.
        self.assertIs(read_backpack(frame, button), False)
        with_gap = frame.copy()
        with_gap[377:439, 81:146] = 185
        self.assertIsNone(read_backpack(with_gap, button))
        frame[440:504, 80:111] = 185
        self.assertIsNone(read_backpack(frame, button))

    def test_backpack_reads_real_s_above_a_short_bottom_row(self):
        path = Path(__file__).parent / "assets" / "ruins-backpack-held-s.png"
        frame = np.full((960, 432, 3), 185, np.uint8)
        frame[282:533, :366] = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)
        button = (44, 567)
        self.assertIs(read_backpack(frame, button), True)
        frame[317:337, 150:169] = 90
        self.assertIsNone(read_backpack(frame, button))

    def test_s_grade_and_dismiss_prompt_survive_an_obscured_reward_title(self):
        detector = RuinsDetector(None)
        frame = np.zeros((960, 432, 3), np.uint8)
        path = Path(__file__).parent / "assets" / "ruins-treasure-s.png"
        banner = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        frame[270:322, 80:352] = banner[76:]
        self.assertEqual(detector.identify(frame), "unknown")
        x, y, right, bottom = TEMPLATE_REGIONS["reward"]
        frame[y:bottom, x:right] = detector.templates["reward"][:, :, None]
        reward = detector.read(frame, detector.identify(frame))
        self.assertEqual(reward, Scene("reward", s_treasure=True))
        self.assertEqual(Scene("reward").stable_with(reward), reward)
        self.assertEqual(reward.stable_with(Scene("reward")), reward)
        run = Expedition(20)
        run.record(Move("dismiss"), reward, 1)
        self.assertEqual(run.step(encounter(33, 5), 4)[0], Move("retreat"))

    def test_ordinary_treasure_grade_selects_the_move_at_38_percent(self):
        detector = RuinsDetector(None)
        for grade, action in (("s", "retreat"), ("b", "open_bag")):
            with self.subTest(grade=grade):
                frame = np.zeros((960, 432, 3), np.uint8)
                assets = Path(__file__).parent / "assets"
                path = assets / ("ruins-treasure-s.png" if grade == "s" else "ruins-ordinary-treasure-b.png")
                label = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
                if grade == "s":
                    # Render an independently captured S name at the ordinary drop's measured scale.
                    label = cv2.resize(label[78:125], None, fx=.68, fy=.68, interpolation=cv2.INTER_AREA)
                    frame[505:505+label.shape[0], 111:111+label.shape[1]] = label
                else:
                    frame[496:541, 64:368] = label
                for name in ("reward_floor", "reward"):
                    x, y, right, bottom = TEMPLATE_REGIONS[name]
                    frame[y:bottom, x:right] = detector.templates[name][:, :, None]
                scene = detector.read(frame, detector.identify(frame))
                self.assertEqual(scene, Scene("reward", s_treasure=grade == "s"))
                run = Expedition(20)
                run.step(scene, 1)
                self.assertEqual(run.step(encounter(33, 5), 2)[0], Move(action))

    def test_item_grade_on_real_treasure_banner_controls_retreat(self):
        detector = RuinsDetector(None)
        for grade in ("s", "b"):
            path = Path(__file__).parent / "assets" / f"ruins-treasure-{grade}.png"
            banner = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            frame = np.zeros((960, 432, 3), np.uint8)
            frame[194:322, 80:352] = banner
            self.assertEqual(detector.identify(frame), "unknown")
            x, y, right, bottom = TEMPLATE_REGIONS["reward"]
            frame[y:bottom, x:right] = detector.templates["reward"][:, :, None]
            scene = detector.read(frame, detector.identify(frame))
            with self.subTest(grade=grade):
                self.assertEqual(scene, Scene("reward", s_treasure=grade == "s"))
                run = Expedition(20)
                run.step(scene, 1)
                expected = "retreat" if grade == "s" else "open_bag"
                self.assertEqual(run.step(encounter(59), 2)[0], Move(expected))

    def test_balance_uses_first_complete_number_with_expected_glyph_count(self):
        self.assertEqual(RuinsDetector.balance("297)", "297"), 297)
        self.assertEqual(RuinsDetector.balance("297", "297"), 297)
        self.assertEqual(RuinsDetector.balance("", "0"), 0)
        self.assertEqual(RuinsDetector.balance("297", "292"), 297)
        self.assertEqual(RuinsDetector.balance("23456", "123456", glyph_count=6), 123456)

    def test_native_balance_skips_small_ocr_only_when_all_digits_match(self):
        # Reconstruct the misread 746 from native 742 and 736 captures.
        path = Path(__file__).parent / "assets/ruins-balance-746.png"
        row = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)
        raw = np.zeros((2400, 1080, 3), np.uint8)
        bounds = BALANCE_ROWS["advance"]
        native_crop(raw, bounds)[:] = row
        ocr = Mock()
        detector = RuinsDetector(ocr)
        frame = detector.canvas(raw)
        left, top, right, bottom = TEMPLATE_REGIONS["inside-1x"]
        frame[top:bottom, left:right] = detector.templates["inside-1x"][:, :, None]
        ocr.read.return_value = ["探险第7层"]
        self.assertEqual(detector.read(frame, "advance", raw=raw).balance, 746)
        self.assertEqual(len(ocr.read.call_args.args[0]), 1)  # Floor only.
        self.assertIsNone(detector.native_balance(raw, bounds, 2))
        with patch.object(detector.odds_glyphs, "match", return_value=None):
            ocr.read.return_value = ["746", "746", "探险第7层"]
            self.assertEqual(detector.read(frame, "advance", raw=raw).balance, 746)
            self.assertEqual(len(ocr.read.call_args.args[0]), 3)

    def test_balance_crop_tracks_width_and_ignores_torch_icon(self):
        detector = RuinsDetector(None)
        previous_width = 0
        for label in ("8", "64", "166", "1024", "98765432"):
            with self.subTest(label=label):
                frame = np.full((960, 432, 3), (81, 53, 48), np.uint8)
                cv2.circle(frame, (175, 881), 8, (12, 164, 244), -1)
                offset = 185
                for digit in label:
                    sample = detector.odds_glyphs.glyphs[0, SYMBOLS.index(digit)].astype(np.uint8) * 255
                    x, y, w, h = cv2.boundingRect(sample)
                    shape = (round(12*w/h), 12)
                    ink = cv2.resize(sample[y:y+h, x:x+w], shape, interpolation=cv2.INTER_AREA)
                    frame[875:887, offset:offset + shape[0]][ink >= 105] = 245
                    offset += shape[0] + 2
                crops, glyphs = balance_crops(frame, BALANCE_ROWS["advance"])
                self.assertEqual(len(glyphs), len(label))
                self.assertEqual(detector.read_balance((label,), glyphs), int(label))
                width = crops[0][1].shape[1]
                self.assertGreater(width, previous_width)
                self.assertFalse(np.any(crops[0][1][:, :, 2] == 244))
                previous_width = width

    def test_single_balance_requires_intact_numeric_context(self):
        detector = RuinsDetector(Mock())
        glyph = np.zeros((11, 8), np.uint8)
        cv2.ellipse(glyph, (4, 5), (3, 4), 0, 0, 360, 255, 1)
        detector.ocr.read.return_value = ["27083", "37061"]
        self.assertEqual(detector.read_single_balance(glyph), 0)
        detector.ocr.read.return_value = ["27083", "37861"]
        self.assertEqual(detector.read_single_balance(glyph), 0)
        detector.ocr.read.return_value = ["21083", "3O761"]
        self.assertIsNone(detector.read_single_balance(glyph))

    def test_screen_anchors_keep_actions_bound_to_their_page(self):
        detector = RuinsDetector(None)
        for state, names in (
            ("entrance", ("entrance", "enter")),
            ("wait", ("entrance", "enter", "flying_coin")),
            ("advance", ("floor", "advance", "advance_ring")),
            ("advance", ("advance", "advance_ring")),
            ("arrival", ("floor", "advance", "advance_ring", "arrival")),
            ("encounter", ("floor", "fight", "retreat")),
            ("reward", ("reward_floor", "reward")),
            ("reward", ("treasure_value", "reward")),
            ("reward", ("treasure_title", "reward")),
            ("reward_accept", ("reward_floor", "reward_accept")),
            ("reward_accept", ("triple_bonus", "reward_accept")),
            ("reward_accept", ("golden_touch", "reward_accept")),
            ("settlement", ("settlement", "collect")),
            ("settlement", ("settlement_total", "collect")),
            ("unknown", ("triple_bonus",)),
            ("unknown", ("golden_touch",)),
            ("unknown", ("settlement_total",)),
            ("unknown", ("collect",)),
            ("unknown", ("reward",)),
            ("unknown", ("treasure_value",)),
            ("unknown", ("treasure_title",)),
            ("unknown", ("reward_accept",)),
            ("unknown", ("reward_floor",)),
            ("wait", ("floor", "fight")),
        ):
            with self.subTest(state=state):
                frame = np.zeros((960, 432, 3), np.uint8)
                for name in names:
                    left, top, right, bottom = TEMPLATE_REGIONS[name]
                    frame[top:bottom, left:right, :] = detector.templates[name][:, :, None]
                self.assertEqual(detector.identify(frame), state)
                if state == "arrival":
                    self.assertFalse(detector.action_points(frame[:, :, 0], "advance"))
                if "flying_coin" in names:
                    self.assertFalse(detector.action_points(frame[:, :, 0], "entrance"))

    def test_advance_in_compressed_preview_requires_both_label_and_ring(self):
        detector = RuinsDetector(None)
        for name in ("ruins-advance-preview.png", "ruins-advance-floor-16.png", "ruins-advance-upgraded-torch.png"):
            with self.subTest(name=name):
                path = Path(__file__).parent / "assets" / name
                button = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
                gray = np.zeros((960, 432), np.uint8)
                gray[768:871, 144:241] = button
                self.assertEqual(detector.action_points(gray, "advance"), (("advance", (216, 813)),))
                self.assertEqual(detector.action_points(gray // 2, "advance"), ())

                for missing in ("advance", "advance_ring"):
                    with self.subTest(missing=missing):
                        masked = gray.copy()
                        left, top, right, bottom = TEMPLATE_REGIONS[missing]
                        masked[top:bottom, left:right] = 0
                        self.assertEqual(detector.action_points(masked, "advance"), ())

    def test_unrelated_advance_text_nearby_does_not_validate_the_ring(self):
        detector = RuinsDetector(None)
        gray = np.zeros((960, 432), np.uint8)
        for name, dx in (("advance_ring", 0), ("advance", 16)):
            left, top, right, bottom = TEMPLATE_REGIONS[name]
            gray[top:bottom, left+dx:right+dx] = detector.templates[name]
        self.assertEqual(detector.action_points(gray, "advance"), ())

    def test_shifted_entrance_heading_releases_battle_wait_before_reentry(self):
        detector = RuinsDetector(None)
        for x, y, dx, dy in ((155, 10, -30, -32), (108, 119, 26, 20), (206, 149, 0, -64)):
            with self.subTest(heading=(x, y)):
                frame = np.zeros((960, 432, 3), np.uint8)
                title = detector.templates["entrance"]
                height, width = title.shape
                frame[y:y+height, x:x+width] = title[:, :, None]
                self.assertEqual(detector.identify(frame), "unknown")
                left, top, right, bottom = TEMPLATE_REGIONS["enter"]
                frame[top+dy:bottom+dy, left+dx:right+dx] = detector.templates["enter"][:, :, None]
                self.assertEqual(detector.identify(frame), "entrance")

                run = Expedition(50)
                run.spent, run.rounds = 48, 5
                run.record(Move("battle"), encounter(70), 2)
                lobby = detector.read(frame, detector.identify(frame))
                self.assertIsNone(run.step(lobby, 22)[0])
                self.assertIsNone(run.pending)

                left, top, right, bottom = TEMPLATE_REGIONS["entry-1x"]
                frame[top+dy:bottom+dy, left+dx:right+dx] = detector.templates["entry-1x"][:, :, None]
                lobby = detector.read(frame, detector.identify(frame))
                self.assertEqual(lobby.action_points, (("enter", (249+dx, 845+dy)),))
                self.assertEqual(run.step(lobby, 23), (Move("enter"), ""))
                self.assertEqual((run.spent, run.rounds), (48, 5))

    def test_shifted_advance_button_and_floor_header_are_located_independently(self):
        ocr = Mock()
        ocr.read.return_value = ["探险第5层"]
        ocr.read_lines.return_value = [[], []]
        detector = RuinsDetector(ocr)
        frame = np.zeros((960, 432, 3), np.uint8)
        for name, dx, dy in (("floor", 20, 38), ("inside-1x", 20, 38),
                             ("advance", -35, -43), ("advance_ring", -35, -43)):
            left, top, right, bottom = TEMPLATE_REGIONS[name]
            frame[top+dy:bottom+dy, left+dx:right+dx] = detector.templates[name][:, :, None]
        scene = detector.read(frame, detector.identify(frame))
        self.assertEqual((scene.state, scene.floor, scene.multiplier), ("advance", 5, 1))
        self.assertEqual(scene.action_points, (("advance", (181, 770)),))
        self.assertEqual(Expedition(1).step(scene, 10), (Move("advance", 1), ""))
        ocr.read.reset_mock()
        reduced = detector.read(frame, "advance", read_counters=False)
        self.assertEqual((reduced.floor, reduced.balance, reduced.multiplier), (None, None, 1))
        self.assertEqual(reduced.action_points, scene.action_points)
        ocr.read.assert_not_called()
        frame[730:797, 114:149] = 0
        self.assertEqual(detector.identify(frame), "wait")

    def test_entry_and_floor_badges_agree_on_the_cost_of_each_multiplier(self):
        detector = RuinsDetector(None)
        for value in (1, 2, 5, 10, 20, 50, 100):
            with self.subTest(value=value):
                frame = np.zeros((960, 432, 3), np.uint8)
                for name in (f"entry-{value}x", f"inside-{value}x"):
                    x, y, r, b = TEMPLATE_REGIONS[name]
                    frame[y+3:b+3, x-5:r-5] = detector.templates[name][:, :, None]
                lobby = detector.read(frame, "entrance", read_counters=False)
                floor = detector.read(frame, "advance", read_counters=False)
                self.assertEqual((lobby.multiplier, floor.multiplier), (value, value))

                run = Expedition(value)
                enter, _ = run.step(lobby, 1)
                self.assertEqual(enter, Move("enter"))
                run.record(enter, lobby, 1)
                move, _ = run.step(floor, 3)
                self.assertEqual(move, Move("advance", value))
                self.assertEqual(run.spent, 0)
                run.record(move, floor, 3)
                self.assertEqual(run.spent, value)

    def test_one_times_label_survives_partial_or_missing_badge_background(self):
        detector = RuinsDetector(None)
        path = Path(__file__).parent / "assets/ruins-plain-1x.png"
        plain = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        for split in (0, 12, 27, 46):
            with self.subTest(split=split):
                frame = np.zeros((960, 432, 3), np.uint8)
                badge = plain.copy()
                badge[:, :split] = detector.templates["inside-1x"][:, :split]
                frame[48:69, 192:241] = badge[:, :, None]
                self.assertEqual(detector.read(frame, "advance", read_counters=False).multiplier, 1)
                frame[48:69, 192:205] = 0
                self.assertIsNone(detector.read(frame, "advance", read_counters=False).multiplier)

    def test_unmatched_floor_badge_requires_a_complete_supported_ocr_label(self):
        ocr = Mock()
        detector = RuinsDetector(ocr)
        frame = np.zeros((960, 432, 3), np.uint8)
        for text, expected in (("100 倍 场", 100), ("200倍场", None), ("10倍扬", None), ("", None)):
            with self.subTest(text=text):
                ocr.read.return_value = [text]
                scene = detector.read(frame, "advance", read_counters=False)
                self.assertEqual(scene.multiplier, expected)

    def test_floor_multiplier_rejects_conflicting_retries_or_a_decimal(self):
        self.assertEqual(RuinsDetector.multiplier("１００ 倍 場", "100倍场"), 100)
        self.assertIsNone(RuinsDetector.multiplier("10倍场", "100倍场"))
        self.assertIsNone(RuinsDetector.multiplier("1·0倍场", "1，0倍场", "010倍场"))

    def test_resampled_entry_badge_needs_a_clear_match_to_recover(self):
        detector = RuinsDetector(None)
        for value, expected in ((1, 1), (2, None)):
            with self.subTest(multiplier=value):
                name = f"entry-{value}x"
                left, top, right, bottom = TEMPLATE_REGIONS[name]
                frame = np.full((960, 432, 3), 51, np.uint8)
                frame[top:bottom, left:right] = detector.templates[name][:, :, None]
                preview = cv2.resize(frame, (248, 552), interpolation=cv2.INTER_AREA)
                resampled = cv2.resize(preview, (432, 960), interpolation=cv2.INTER_LINEAR)
                self.assertEqual(detector.entry_multiplier(resampled), expected)

    def test_shifted_settlement_title_and_button_release_battle_wait(self):
        detector = RuinsDetector(None)
        frame = np.zeros((960, 432, 3), np.uint8)
        title = detector.templates["settlement"]
        height, width = title.shape
        frame[29:29+height, 112:112+width] = title[:, :, None]
        self.assertEqual(detector.identify(frame), "unknown")

        button = detector.templates["collect"]
        height, width = button.shape
        frame[850:850+height, 204:204+width] = button[:, :, None]
        scene = detector.read(frame, detector.identify(frame))
        self.assertEqual(scene, Scene("settlement", reward_button=(238, 867)))

        run = Expedition(None)
        run.spent = 14
        run.record(Move("battle"), encounter(38), 2)
        self.assertEqual(run.step(scene, 22), (Move("collect"), ""))
        run.record(Move("collect"), scene, 22)
        self.assertIsNone(run.step(scene, 22.5)[0])
        lobby = Scene("entrance", multiplier=1)
        self.assertEqual(run.step(lobby, 24), (Move("enter"), ""))
        run.acknowledge(lobby, 25)
        self.assertEqual((run.spent, run.rounds), (14, 1))

    def test_shortage_recognizes_game_notice_and_ignores_a_numeric_balance(self):
        ocr = Mock()
        detector = RuinsDetector(ocr)
        frame = np.zeros((960, 432, 3), np.uint8)
        ocr.read.return_value = ["火 把 数 量 不 足！", ""]
        self.assertTrue(detector.torch_shortage(frame))
        ocr.read.return_value = ["火把 0", "游戏余额"]
        self.assertFalse(detector.torch_shortage(frame))

    def test_optional_number_changes_do_not_make_the_same_button_unstable(self):
        previous = advance(floor=4, balance=64)
        current = advance(floor=None, balance=63)
        stable = current.stable_with(previous)
        self.assertEqual(stable, advance(floor=None, balance=None))
        self.assertTrue(stable.rechecks(current))
        self.assertIsNone(current.stable_with(advance(multiplier=2)))

    def test_reward_button_works_across_different_event_art(self):
        detector = RuinsDetector(None)
        for color in ((65, 110, 230), (188, 63, 100), (115, 200, 75)):
            with self.subTest(color=color):
                frame = np.zeros((960, 432, 3), np.uint8)
                frame[260:560, :] = color
                for name in ("reward_floor", "reward_accept"):
                    left, top, right, bottom = TEMPLATE_REGIONS[name]
                    frame[top:bottom, left:right, :] = detector.templates[name][:, :, None]
                scene = detector.read(frame, detector.identify(frame))
                self.assertEqual(Expedition(20).step(scene, 10), (Move("dismiss"), ""))

    def test_anywhere_reward_recognizes_the_prompt_without_a_fixed_suffix(self):
        detector = RuinsDetector(None)
        frame = np.zeros((960, 432, 3), np.uint8)
        for name, shift in (("reward_floor", 0), ("reward", 18)):
            left, top, right, bottom = TEMPLATE_REGIONS[name]
            frame[top:bottom, left+shift:right+shift, :] = detector.templates[name][:, :, None]
        scene = detector.read(frame, detector.identify(frame))
        self.assertEqual(scene.state, "reward")
        self.assertEqual(Expedition(1).step(scene, 10), (Move("dismiss"), ""))

    def test_reward_title_works_without_footer_on_ruins_floor_and_entrance(self):
        ocr = Mock()
        detector = RuinsDetector(ocr)
        title = ("恭 喜 获 得！", (88, 48, 214, 75))
        for name, template, state in (
            ("reward_floor", detector.templates["reward_floor"], "reward_popup"),
            ("entrance", detector.blurred_entrance, "reward_lobby"),
        ):
            with self.subTest(state=state):
                frame = np.zeros((960, 432, 3), np.uint8)
                left, top, right, bottom = TEMPLATE_REGIONS[name]
                frame[top:bottom, left:right] = template[:, :, None]
                ocr.read_lines.return_value = [[], [(title[0] + "更多", title[1])]]
                self.assertNotIn(detector.identify(frame), {"reward_popup", "reward_lobby"})
                ocr.read_lines.return_value = [[], [title]]
                scene = detector.read(frame, detector.identify(frame))
                self.assertEqual(scene.state, state)
                self.assertEqual(Expedition(1).step(scene, 10), (Move("dismiss"), ""))
                self.assertEqual(detector.identify(np.zeros_like(frame)), "unknown")

    def test_card_and_gacha_buttons_are_verified_separately(self):
        ocr = Mock()
        detector = RuinsDetector(ocr)
        frame = np.zeros((960, 432, 3), np.uint8)
        left, top, right, bottom = TEMPLATE_REGIONS["entrance"]
        frame[top:bottom, left:right] = detector.blurred_entrance[:, :, None]
        green, yellow = (31, 204, 124), (22, 210, 250)

        frame[786:840, 14:418] = green
        ocr.read_lines.return_value = [[("开 心 收 下", (148, 14, 248, 40))], []]
        cards = detector.read(frame, "unknown")
        self.assertEqual(cards, Scene("reward_accept", reward_button=(212, 813), reward_at_entrance=True))
        self.assertEqual(Expedition(1).step(cards, 10), (Move("dismiss"), ""))

        frame[786:840, 207:226] = 0
        frame[786:840, 226:418] = yellow
        group = ("再 开 一 组", (48, 15, 142, 39))
        all_groups = ("开 启 全 部", (50, 15, 148, 39))
        ocr.read_lines.return_value = [[group], [], [all_groups], []]
        gacha = detector.read(frame, "unknown")
        self.assertEqual(gacha, Scene("reward_gacha", reward_button=(322, 813), reward_at_entrance=True))
        self.assertEqual(Expedition(1).step(gacha, 10), (Move("open_all"), ""))

        ocr.read_lines.return_value = [[], [], [all_groups], []]
        self.assertIsNone(Expedition(1).step(detector.read(frame, "reward_lobby"), 10)[0])
        ocr.read_lines.return_value = [[group], [], [all_groups], [group]]
        self.assertEqual(detector.read(frame, "unknown"), Scene("wait"))
        ocr.read_lines.return_value = [[group], [], [all_groups], []]
        frame[:150] = 0
        self.assertEqual(detector.read(frame, "unknown"), Scene("unknown"))

    def test_gacha_results_confirm_only_the_labeled_button_under_the_rewards(self):
        ocr = Mock()
        detector = RuinsDetector(ocr)
        frame = np.zeros((960, 432, 3), np.uint8)
        left, top, right, bottom = TEMPLATE_REGIONS["entrance"]
        frame[top:bottom, left:right] = detector.blurred_entrance[:, :, None]
        frame[851:901, 21:411] = (31, 204, 124)
        for center in ((216, 200), (90, 355), (340, 355), (115, 550), (315, 550)):
            cv2.circle(frame, center, 48, (230, 190, 175), -1)

        def read_lines(crops):
            return [[(label, (173, 14, 216, 35))]] + [[] for _ in crops[1:]]

        ocr.read_lines.side_effect = read_lines
        for label in ("确 定", "确 认"):
            with self.subTest(label=label):
                scene = detector.read(frame, "unknown")
                self.assertEqual(scene, Scene("reward_confirm", reward_button=(215, 875), reward_at_entrance=True))
                run = Expedition(1)
                run.record(Move("open_all"), Scene("reward_gacha", reward_button=(320, 820)), 10)
                self.assertEqual(run.step(scene, 12), (Move("dismiss"), ""))
                run.record(Move("dismiss"), scene, 12)
                self.assertIsNone(run.step(scene, 13)[0])
                self.assertEqual(run.step(Scene("entrance", multiplier=1), 14), (Move("enter"), ""))
                self.assertEqual(run.spent, 0)

        label = "确定购买"
        self.assertIsNone(Expedition(1).step(detector.read(frame, "unknown"), 12)[0])
        label = "确定"
        frame[120:700] = 0
        self.assertEqual(detector.read(frame, "reward_lobby"), Scene("wait"))

    def test_compact_okay_button_on_grouped_and_single_rewards(self):
        ocr = Mock()
        detector = RuinsDetector(ocr)
        frame = np.zeros((960, 432, 3), np.uint8)
        x, y, r, b = TEMPLATE_REGIONS["entrance"]
        frame[y:b, x:r] = detector.blurred_entrance[:, :, None]
        for center in ((90, 350), (215, 350), (340, 350), (90, 550)):
            cv2.circle(frame, center, 44, (230, 190, 175), -1)
        frame[874:925, 130:302] = (31, 204, 124)

        def read_lines(crops):
            return [[(label, (64, 12, 108, 39))]] + [[] for _ in crops[1:]]

        ocr.read_lines.side_effect = read_lines
        label = "好 的"
        scene = detector.read(frame, "reward_lobby")
        self.assertEqual(scene, Scene("reward_ok", reward_button=(216, 899), reward_at_entrance=True))
        self.assertEqual(Expedition(1).step(scene, 1)[0], Move("dismiss"))
        for label in ("", "好的，购买"):
            self.assertEqual(detector.read(frame, "reward_lobby"), Scene("wait"))
        label = "好的"
        frame[120:700] = 0
        cv2.circle(frame, (216, 210), 32, (230, 190, 175), -1)
        self.assertFalse(detector.has_gacha_results(frame))
        self.assertEqual(detector.read(frame, "reward_lobby"), scene)

    def test_single_reward_claim_can_use_a_small_shifted_button(self):
        ocr = Mock()
        detector = RuinsDetector(ocr)
        frame = np.zeros((960, 432, 3), np.uint8)
        left, top, right, bottom = TEMPLATE_REGIONS["entrance"]
        frame[top-50:bottom-50, left:right] = detector.blurred_entrance[:, :, None]
        frame[892:930, 173:268] = (31, 204, 124)
        ocr.read_lines.return_value = [[], [("开 心 收 下", (14, 10, 87, 34))]]

        scene = detector.read(frame, "unknown")
        self.assertEqual(scene, Scene("reward_accept", reward_button=(220, 911), reward_at_entrance=True))
        self.assertEqual(Expedition(1).step(scene, 10), (Move("dismiss"), ""))
        images = [image for _, image in ocr.read_lines.call_args.args[0]]
        self.assertEqual([image.shape for image in images], [(38, 95, 3), (44, 101)])

        ocr.read_lines.return_value[0] = [("再开一组", (11, 7, 84, 31))]
        self.assertEqual(detector.read(frame, "unknown"), Scene("wait"))

    def test_single_gacha_group_advances_only_after_the_progress_changes(self):
        ocr = Mock()
        detector = RuinsDetector(ocr)
        frame = np.zeros((960, 432, 3), np.uint8)
        x, y, r, b = TEMPLATE_REGIONS["entrance"]
        frame[y:b, x:r] = detector.blurred_entrance[:, :, None]
        path = Path(__file__).parent / "assets" / "ruins-gacha-group-buttons.png"
        buttons = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)
        for center in ((216, 200), (90, 355), (340, 355), (115, 550), (315, 550)):
            cv2.circle(frame, center, 48, (230, 190, 175), -1)
        ocr.read_lines.return_value = [[("再 开 一 组", (146, 11, 245, 37))], []]
        run = Expedition(20)
        run.record(Move("collect"), Scene("settlement"), 1)
        previous = None
        for index, (tick, count) in enumerate(((4, 5), (8, 10))):
            frame[820:910] = buttons[index*90:(index+1)*90]
            ocr.read.return_value = [f"{count}/15"]
            scene = detector.read(frame, "unknown")
            self.assertEqual(scene, Scene("reward_group", reward_button=(216, 876-index),
                                         reward_at_entrance=True, group_progress=(count, 15)))
            self.assertIsNone(scene.stable_with(previous))
            self.assertEqual(run.step(scene, tick), (Move("open_group"), ""))
            run.record(Move("open_group"), scene, tick)
            self.assertIsNone(run.step(scene, tick+2)[0])
            previous = scene
        self.assertEqual((run.rounds, run.spent), (1, 0))
        for badge in ("", "15/15", "15/5", "购买5/15"):
            ocr.read.return_value = [badge]
            self.assertEqual(detector.read(frame, "unknown"), Scene("wait"))
        frame[120:700] = 0
        ocr.read.return_value = ["5/15"]
        self.assertEqual(detector.read(frame, "unknown"), Scene("wait"))

    def test_grouped_capsule_labels_are_read_without_the_count_badge(self):
        ocr = Mock()
        detector = RuinsDetector(ocr)
        for dx, dy in ((0, 0), (-18, 68)):
            with self.subTest(dx=dx, dy=dy):
                frame = np.zeros((960, 432, 3), np.uint8)
                left, top, right, bottom = TEMPLATE_REGIONS["entrance"]
                frame[top-50:bottom-50, left:right] = detector.blurred_entrance[:, :, None]
                y = 807 + dy
                frame[y:y+44, 42+dx:196+dx] = (31, 204, 124)
                frame[y:y+44, 204+dx:379+dx] = (22, 210, 250)
                frame[y-12:y, 88+dx:136+dx] = 220
                ocr.read_lines.return_value = [
                    [], [("再 开 一 组", (42, 14, 127, 34))],
                    [("开 启 全 部", (43, 11, 133, 32))], [],
                ]

                scene = detector.read(frame, "unknown")
                self.assertEqual(scene, Scene("reward_gacha", reward_button=(291+dx, y+22),
                                              reward_at_entrance=True))
                images = [image for _, image in ocr.read_lines.call_args.args[0]]
                self.assertEqual([image.shape for image in images],
                                 [(44, 154, 3), (50, 160), (44, 175, 3), (50, 181)])
                self.assertFalse(np.any(images[0] == 220))

    def test_chained_reward_controls_can_be_dismissed_without_charging_again(self):
        run = Expedition(20)
        run.record(Move("advance", 1), advance(), 10)
        claim = Scene("reward_accept")
        self.assertEqual(run.step(claim, 13), (Move("dismiss"), ""))
        run.record(Move("dismiss"), claim, 13)
        self.assertEqual(run.step(Scene("reward"), 15), (Move("dismiss"), ""))
        self.assertEqual(run.spent, 1)

    def test_entrance_reward_can_close_after_settlement_without_counting_twice(self):
        run = Expedition(1)
        run.record(Move("advance", 1), advance(), 10)
        settlement = Scene("settlement")
        self.assertEqual(run.step(settlement, 12), (Move("collect"), ""))
        run.record(Move("collect"), settlement, 12)
        popup = Scene("reward_lobby")
        self.assertEqual(run.step(popup, 14), (Move("dismiss"), ""))
        run.record(Move("dismiss"), popup, 14)
        self.assertEqual(run.step(popup, 15), (None, ""))
        run.step(Scene("entrance", multiplier=1), 16)
        self.assertEqual((run.spent, run.rounds), (1, 1))

    def test_open_all_gacha_resumes_reward_handling_without_spending_torches(self):
        run = Expedition(1)
        run.record(Move("advance", 1), advance(), 10)
        gacha = Scene("reward_gacha", reward_button=(319, 823))
        self.assertEqual(run.step(gacha, 12), (Move("open_all"), ""))
        run.record(Move("open_all"), gacha, 12)
        self.assertEqual(run.step(gacha, 12.5), (None, ""))
        self.assertEqual(run.step(Scene("reward_popup"), 14), (Move("dismiss"), ""))
        self.assertEqual(run.spent, 1)


class OddsImageTests(unittest.TestCase):
    def setUp(self):
        self.detector = RuinsDetector(Mock())

    def fixture(self, color):
        file = Path(__file__).parent / "assets" / f"ruins-odds-{color}.png"
        return cv2.imdecode(np.frombuffer(file.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)

    def test_game_panel_and_friend_bonus_reference(self):
        odds = self.detector.odds_glyphs
        self.assertEqual(odds.read_color(self.fixture("red")), "20%+5%")
        self.assertEqual(odds.read_color(self.fixture("green")), "90%+5%")

    def test_original_frame_adds_a_filtered_ocr_read_and_template_confirmation(self):
        raw = np.zeros((2400, 1080, 3), np.uint8)
        native_crop(raw, (280, 846, 393, 870))[:] = self.fixture("red")
        frame = self.detector.canvas(raw)
        self.detector.ocr.read.return_value = ["探险第17层", "20%+5%", "20%", "20% + 5", ""]
        scene = self.detector.read(frame, "encounter", raw=raw)
        self.assertEqual((scene.floor, scene.base_chance, scene.bonus, scene.chance), (17, 20, 5, 25))
        (_, native_ocr), (_, canvas_ocr) = self.detector.ocr.read.call_args.args[0][1:3]
        self.assertEqual(native_ocr.ndim, 2)
        self.assertGreater(native_ocr.shape[1], 2 * canvas_ocr.shape[1])
        self.detector.ocr.read.return_value = ["20%+5%", "20%", "20% + 5", ""]
        reduced = self.detector.read(frame, "encounter", raw=raw, read_counters=False)
        self.assertEqual((reduced.floor, reduced.chance), (None, 25))
        self.assertEqual(len(self.detector.ocr.read.call_args.args[0]), 4)

    def test_shifted_combat_cards_move_click_positions_and_native_odds_crop(self):
        raw = np.zeros((2400, 1080, 3), np.uint8)
        native_crop(raw, (295, 785, 408, 809))[:] = self.fixture("red")
        frame = self.detector.canvas(raw)
        for name, dx, dy in (("floor", -34, 44), ("fight", 15, -61), ("retreat", -24, -58)):
            left, top, right, bottom = TEMPLATE_REGIONS[name]
            frame[top+dy:bottom+dy, left+dx:right+dx] = self.detector.templates[name][:, :, None]
        self.detector.ocr.read_lines.return_value = [[], []]
        self.detector.ocr.read.return_value = ["探险第5层", "20%+5%", "20%", "20% + 5", ""]
        scene = self.detector.read(frame, self.detector.identify(frame), raw=raw)
        self.assertEqual((scene.state, scene.chance), ("encounter", 25))
        self.assertEqual(scene.action_points, (("battle", (327, 697)), ("retreat", (89, 699))))
        self.assertEqual(Expedition(1).step(scene, 10), (Move("retreat"), ""))

    def test_card_border_is_excluded_from_probability_ocr(self):
        frame = np.zeros((960, 432, 3), np.uint8)
        frame[837:886, 398:404] = (25, 150, 250)

        def ocr_read(crops):
            wide_crop = crops[2][1]
            border_visible = np.any(wide_crop[:, :, 2] == 250)
            return ["探险第13层", "25%", "25%1" if border_visible else "25%", "25%", "25%"]

        self.detector.ocr.read.side_effect = ocr_read
        scene = self.detector.read(frame, "encounter", raw=frame)
        self.assertEqual((scene.floor, scene.chance), (13, 25))
        self.assertEqual(Expedition(20, retreat_below=30).step(scene, 10)[0], Move("retreat"))

    def test_glyph_or_ocr_alone_can_supply_the_complete_probability(self):
        self.assertEqual(verified_probability(("29%", "29%"), "30%"), (30, 0))
        self.assertEqual(verified_probability(("25%", "25%+"), "25%"), (25, 0))
        self.assertEqual(verified_probability(("", "25%+5"), "25%+5%"), (25, 5))
        self.assertEqual(verified_probability(("90%", ""), None), (90, 0))

    def test_offline_odds_images_cover_threshold_and_all_bonus_values(self):
        run = Expedition(20)
        run.acknowledge(Scene("entrance"), 0)
        for text, action in (("29%", "retreat"), ("30%", "battle"), ("31%", "battle"), ("67%", "battle"),
                             ("24%+5%", "retreat"), ("25%+5%", "battle"), ("22%+8%", "battle"),
                             ("21%+8%", "retreat"), ("20%+10%", "battle"), ("19%+10%", "retreat")):
            with self.subTest(text=text):
                odds = self.detector.odds_glyphs
                # Render synthetic rows from the captured game font at gameplay size.
                row = np.zeros((60, 300, 3), np.uint8)
                offset = 7
                color = (45, 215, 100) if action == "battle" else (20, 105, 250)
                for char in text:
                    glyph = odds.glyphs[0, SYMBOLS.index(char)].astype(np.uint8)
                    left, top, width, height = cv2.boundingRect(glyph)
                    height_out = 16 if char == "+" else 37
                    width_out = max(1, round(width * height_out / height))
                    ink = cv2.resize(glyph[top:top + height, left:left + width],
                                     (width_out, height_out), interpolation=cv2.INTER_NEAREST)
                    row[47 - height_out:47, offset:offset + width_out][ink != 0] = color
                    offset += width_out + 7
                self.assertEqual(odds.read_color(row), text)
                result = verified_probability((text,), odds.read_color(row))
                self.assertEqual(run.step(encounter(*result), 10), (Move(action), ""))


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.device = Mock()
        self.device.dimensions.return_value = (1080, 2400)
        self.device.foreground.return_value = True
        self.runtime = RuinsRuntime(self.device, Expedition(10))
        self.runtime.active = True
        self.runtime.cancel.clear()
        self.runtime.size = (1080, 2400)
        self.runtime.stream = Mock()
        self.runtime.stream.latest = VideoFrame(None, 99.9, 10)
        self.runtime._capture = Mock(return_value=VideoFrame(None, 100, 11))
        self.detector = Mock()
        self.detector.identify.return_value = "encounter"
        self.detector.torch_shortage.return_value = False

    @patch("fisher.ruins_runtime.time.perf_counter", return_value=100)
    def test_preview_must_be_new_and_only_replaces_reward_or_settlement_samples(self, _):
        runtime = RuinsRuntime(self.device, Expedition(5))
        runtime.size = (1080, 2400)
        runtime.active = True
        runtime.cancel.clear()
        runtime.stream = self.runtime.stream
        previous = VideoFrame(None, 99.8, 1)
        preview = runtime.stream.latest
        for state in ("reward", "settlement", "reward_accept"):
            self.detector.identify.return_value = state
            self.assertIs(runtime._sample(previous, self.detector), preview)
        self.device.screenshot.assert_not_called()
        for state in ("advance", "entrance", "encounter", "backpack", "unknown", "wait"):
            self.detector.identify.return_value = state
            self.assertEqual(runtime._sample(previous, self.detector).received_at, 100)
        self.detector.identify.return_value = "reward"
        self.assertIsNot(runtime._sample(preview, self.detector), preview)
        self.assertIsNot(runtime._sample(None, self.detector), preview)
        runtime.expedition.record(Move("advance", 1), advance(), 99.95)
        self.assertIsNot(runtime._sample(previous, self.detector), preview)
        self.device.screenshot.assert_called_with(runtime.size, fast=True)

    def test_warning_ocr_runs_before_payment_and_during_unresolved_advance(self):
        runtime = self.runtime
        frame = runtime._capture(1)
        self.detector.identify.return_value = "advance"
        runtime._read_scene(frame, self.detector)
        self.detector.torch_shortage.assert_not_called()
        runtime._read_scene(frame, self.detector, check_payment=True)
        self.detector.torch_shortage.assert_called_once()
        runtime.expedition.record(Move("advance", 1), advance(), 100)
        self.detector.identify.return_value = "wait"
        self.detector.torch_shortage.return_value = True
        self.assertEqual(runtime._read_scene(frame, self.detector), Scene("torch_empty"))
        self.detector.identify.return_value = "reward"
        self.detector.read.return_value = Scene("reward")
        self.assertEqual(runtime._read_scene(frame, self.detector), Scene("reward"))
        self.assertEqual(self.detector.torch_shortage.call_count, 2)

    @patch("fisher.ruins_runtime.time.perf_counter", return_value=100)
    def test_renderer_rechecks_the_device_and_falls_back_to_adb_on_mismatch_or_retry(self, _):
        runtime = RuinsRuntime(self.device, Expedition(1))
        runtime.size = (108, 240)
        runtime.stream = Mock()
        image = np.full((240, 108, 3), 200, np.uint8)
        renderer = runtime.renderer = Mock()
        renderer.capture.return_value = image
        runtime.stream.latest = VideoFrame(image.copy(), 99.9, 1)
        self.assertIs(runtime._capture(-1).image, image)
        self.device.verify_instance.assert_called_once()
        self.device.screenshot.assert_not_called()
        for video in (None, VideoFrame(image, 98, 2), VideoFrame(255-image, 99.9, 3)):
            runtime.stream.latest = video
            self.assertIs(runtime._capture(-1).image, self.device.screenshot.return_value)
        runtime.stream.latest = VideoFrame(image, 99.9, 4)
        runtime.expedition.record(Move("advance", 1), advance(), 95)
        self.assertIs(runtime._capture(-1).image, self.device.screenshot.return_value)
        renderer.capture.return_value = None
        self.assertIs(runtime._capture(5).image, self.device.screenshot.return_value)
        renderer.close.assert_called_once()
        self.assertIsNone(runtime.renderer)
        self.device.screenshot.assert_called_with(runtime.size, fast=True)

    @patch("fisher.ruins_runtime.time.perf_counter", return_value=100)
    def test_early_retry_aborts_when_independent_reading_is_missing_or_changed(self, _):
        move, source = Move("advance", 1), advance()
        self.detector.identify.return_value = "advance"
        for changed in (advance(balance=None), advance(floor=None), advance(balance=49), advance(2)):
            self.runtime.expedition = Expedition(2)
            self.runtime.expedition.record(move, source, 95)
            self.runtime.expedition.step(source, 96)
            self.detector.read.return_value = changed
            self.runtime._progress(source, 100, self.detector)
            self.device.tap.assert_not_called()
            self.assertEqual(self.runtime.expedition.spent, 1)

    @patch("fisher.ruins_runtime.time.perf_counter", return_value=100)
    def test_close_bag_reads_grades_at_the_button_in_the_latest_frame(self, _):
        detector = RuinsDetector(None)
        path = Path(__file__).parent / "assets/ruins-backpack-d.png"
        preview = np.full((960, 432, 3), 185, np.uint8)
        preview[428:604, 6:93] = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)
        capture = np.roll(preview, 5, axis=1)
        source = detector.read(capture, "backpack")
        self.assertIs(source.inventory_s, False)
        self.runtime._read_scene = Mock(return_value=source)
        self.runtime.stream.latest = VideoFrame(preview, 100, 12)
        self.device.tap.side_effect = lambda point, cancelled, guard: not cancelled() and guard()
        self.runtime._send(Move("close_bag"), source, detector)
        self.assertIsNotNone(self.runtime.expedition.pending)
        self.assertEqual(self.runtime.expedition.pending.move, Move("close_bag"))
        # The position still agrees, but covering the grade must block the next click.
        self.runtime.expedition.reset(10)
        preview[444:462, 24:40] = 90
        self.runtime._send(Move("close_bag"), source, detector)
        self.assertIsNone(self.runtime.expedition.pending)

    def test_game_exit_preserves_torch_budget_and_clears_the_old_input(self):
        expedition = self.runtime.expedition
        expedition.record(Move("advance", 1), advance(), 99)
        self.runtime.game_exited(102)
        self.assertEqual((expedition.spent, expedition.rounds, expedition.ready_at), (1, 0, 102))
        self.assertIsNone(expedition.pending)

    def test_pause_resume_and_game_restart_begin_a_fresh_backpack_wait(self):
        runtime = self.runtime
        unreadable = Scene("backpack")
        runtime.expedition.step(unreadable, 0)
        runtime.command("pause")
        runtime.command("start", (10, 30, 60))
        runtime._commands(None)
        self.assertIsNone(runtime.expedition.step(unreadable, 100)[0])
        runtime.game_exited(150)
        self.assertIsNone(runtime.expedition.step(unreadable, 165)[0])
        self.assertEqual(runtime.expedition.step(unreadable, 225)[0], Move("close_bag"))

    @patch("fisher.ruins_runtime.time.perf_counter", return_value=100)
    def test_timeout_closes_verified_bag_but_a_new_s_in_the_live_frame_vetoes_it(self, _):
        detector = RuinsDetector(None)
        assets = Path(__file__).parent / "assets"
        frame = np.full((960, 432, 3), 185, np.uint8)
        path = assets / "ruins-backpack-d.png"
        for name in ("floor", "fight", "retreat"):
            x, y, right, bottom = TEMPLATE_REGIONS[name]
            frame[y:bottom, x:right] = detector.templates[name][:, :, None]
        frame[428:604, 6:93] = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)
        frame[444:462, 24:40] = 90
        scene = detector.read(frame, detector.identify(frame))
        self.assertIsNone(scene.inventory_s)
        self.assertIn("close_bag", dict(scene.action_points))
        self.runtime._capture.return_value = VideoFrame(frame, 100, 11)
        self.runtime.stream.latest = VideoFrame(frame, 100, 12)
        self.device.tap.side_effect = lambda point, cancelled, guard: not cancelled() and guard()
        for late_s in (False, True):
            with self.subTest(late_s=late_s):
                self.runtime.expedition.reset(10)
                if late_s:
                    latest = frame.copy()
                    mark = cv2.imdecode(np.frombuffer((assets / "ruins-backpack-s-mark.png").read_bytes(), np.uint8), 1)
                    latest[444:462, 24:40] = cv2.resize(mark, (16, 18), interpolation=cv2.INTER_AREA)
                    self.runtime.stream.latest = VideoFrame(latest, 100, 12)
                self.runtime._progress(scene, 40, detector)
                self.runtime._progress(scene, 100, detector)
                if late_s:
                    self.assertIsNone(self.runtime.expedition.pending)
                    self.assertIs(self.runtime.expedition.has_s_treasure, True)
                else:
                    self.assertEqual(self.runtime.expedition.pending.move, Move("close_bag"))
                    self.assertIn("无 S 阈值 30%", self.runtime.last_action)

    def test_pause_and_resume_apply_edited_s_threshold_to_current_expedition(self):
        runtime = self.runtime
        runtime.expedition.acknowledge(Scene("reward", s_treasure=True), 0)
        runtime.command("pause")
        runtime.command("start", (10, 35, 75))
        runtime._commands(None)
        self.assertIsNone(runtime.snapshot(None, encounter(65)).has_s_treasure)
        self.assertEqual(runtime.expedition.step(encounter(65), 8)[0], Move("open_bag"))
        runtime.expedition.acknowledge(Scene("backpack", inventory_s=True), 9)
        self.assertEqual(runtime.expedition.step(encounter(65), 10)[0], Move("retreat"))

    @patch("fisher.ruins_runtime.time.perf_counter", return_value=100)
    def test_observation_never_sends_a_touch(self, _):
        self.runtime.observe = True
        self.runtime._send(Move("battle"), encounter(30), self.detector)
        self.device.tap.assert_not_called()

    @patch("fisher.ruins_runtime.time.perf_counter", return_value=100)
    def test_group_button_requires_the_same_progress_at_dispatch(self, _):
        source = Scene("reward_group", reward_button=(216, 876), group_progress=(5, 15))
        self.runtime._read_scene = Mock(return_value=source)
        self.runtime.stream.latest = VideoFrame(None, 100, 12)
        self.device.tap.side_effect = lambda point, cancelled, guard: not cancelled() and guard()
        self.detector.read_reward_buttons.return_value = Scene("reward_group", reward_button=(216, 876),
                                                              group_progress=(10, 15))
        move = Move("open_group")
        self.runtime._send(move, source, self.detector)
        self.assertIsNone(self.runtime.expedition.pending)
        self.detector.read_reward_buttons.return_value = source
        self.runtime._send(move, source, self.detector)
        self.assertEqual(self.runtime.expedition.pending.move, move)
        self.assertEqual(self.runtime.expedition.spent, 0)

    @patch("fisher.ruins_runtime.time.perf_counter", return_value=100)
    def test_changed_bonus_rechecks_before_touch(self, _):
        self.detector.read.return_value = encounter(25, 0)
        self.runtime._send(Move("battle"), encounter(25, 5), self.detector)
        self.device.tap.assert_not_called()
        self.assertTrue(self.runtime.active)
        self.assertIn("重新识别", self.runtime.reason)

    @patch("fisher.ruins_runtime.time.perf_counter", return_value=100)
    def test_changed_video_pixels_require_matching_base_and_bonus_before_combat(self, _):
        scene = encounter(90)
        frame = np.zeros((960, 432, 3), np.uint8)
        self.runtime._read_scene = Mock(return_value=scene)
        self.runtime._capture = Mock(return_value=VideoFrame(frame, 99.9, 8))
        self.runtime.stream.latest = VideoFrame(frame, 100, 9)
        self.detector.canvas.side_effect = lambda image: image
        self.detector.action_points.return_value = scene.action_points
        self.detector.encounter_odds_unchanged.return_value = False
        self.device.tap.side_effect = lambda point, cancelled, guard: guard()
        for base, bonus, accepted in ((90, 0, True), (80, 10, False), (90, 5, False),
                                      (89, 0, False), (None, 0, False)):
            with self.subTest(base=base, bonus=bonus):
                self.runtime.expedition.reset(10)
                self.detector.read_encounter.return_value = encounter(base, bonus)
                self.runtime._send(Move("battle"), scene, self.detector)
                self.assertEqual(self.runtime.expedition.pending is not None, accepted)
                if not accepted:
                    self.assertIn("胜率", self.runtime.reason)

        def read_while_video_changes(*_):
            self.runtime.stream.latest = VideoFrame(frame, 100, 10)
            return scene

        self.runtime.stream.latest = VideoFrame(frame, 99.95, 9)
        self.detector.read_encounter.side_effect = read_while_video_changes
        self.detector.backpack_open.return_value = False
        self.runtime._send(Move("battle"), scene, self.detector)
        self.assertIsNone(self.runtime.expedition.pending)
        self.assertIn("复读期间", self.runtime.reason)

    @patch("fisher.ruins_runtime.time.perf_counter", return_value=100)
    def test_pause_keeps_budget_and_cancels_touch(self, _):
        self.runtime.expedition.record(Move("advance", 1), advance(), 99)
        self.runtime.command("pause")
        self.runtime._commands(None)
        self.runtime._send(Move("battle"), encounter(30), self.detector)
        self.device.tap.assert_not_called()
        self.assertEqual(self.runtime.expedition.spent, 1)

    @patch("fisher.ruins_runtime.time.perf_counter", return_value=100)
    def test_stale_video_falls_back_to_a_fresh_capture(self, _):
        self.detector.read.return_value = encounter(30)
        self.device.tap.side_effect = lambda point, cancelled, guard: guard() and not cancelled()
        self.runtime.stream.latest = VideoFrame(None, 98, 10)
        self.runtime._send(Move("battle"), encounter(30), self.detector)
        self.assertEqual(self.runtime.expedition.pending.move, Move("battle"))

    @patch("fisher.ruins_runtime.time.perf_counter", return_value=100)
    def test_advance_uses_one_preclick_capture_and_checks_the_button_in_newer_video(self, _):
        source = advance()
        detector = RuinsDetector(None)
        self.runtime._read_scene = Mock(return_value=source)
        path = Path(__file__).parent / "assets/ruins-advance-upgraded-torch.png"
        button = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        preview = np.zeros((960, 432, 3), np.uint8)
        preview[768:871, 144:241] = button
        self.device.tap.side_effect = lambda point, cancelled, guard: guard() and not cancelled()
        for retry, dimmed in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(retry=retry, dimmed=dimmed):
                self.runtime.expedition.reset(1)
                if retry:
                    self.runtime.expedition.record(Move("advance", 1), source, 88)
                self.runtime._capture.reset_mock()
                self.runtime.stream.latest = VideoFrame(preview // 2 if dimmed else preview, 100, 12)
                self.runtime._progress(source, 100, detector)
                self.runtime._capture.assert_called_once()
                self.assertEqual(self.runtime.expedition.spent, int(retry or not dimmed))
                pending = self.runtime.expedition.pending
                if dimmed and not retry:
                    self.assertIsNone(pending)
                else:
                    self.assertEqual(pending.sent_at, 88 if dimmed else 100)

    @patch("fisher.ruins_runtime.time.perf_counter", return_value=100)
    def test_shifted_control_is_tapped_only_if_the_newest_frame_agrees(self, _):
        source = Scene("advance", multiplier=1, action_points=(("advance", (181, 770)),))
        current = Scene("advance", multiplier=1, action_points=(("advance", (186, 774)),))
        self.detector.read.return_value = current
        self.detector.canvas.return_value = np.zeros((960, 432, 3), np.uint8)
        self.runtime.stream.latest = VideoFrame(None, 100, 12)
        touches = []

        def tap(point, cancelled, guard):
            if not cancelled() and guard():
                touches.append(point)
                return True
            return False

        self.device.tap.side_effect = tap
        self.detector.action_points.return_value = (("advance", (196, 790)),)
        self.runtime._send(Move("advance", 1), source, self.detector)
        self.assertEqual((touches, self.runtime.expedition.spent), ([], 0))
        self.detector.action_points.return_value = current.action_points
        self.runtime._send(Move("advance", 1), source, self.detector)
        self.assertEqual((touches, self.runtime.expedition.spent), ([(465, 1935)], 1))

    @patch("fisher.ruins_runtime.time.perf_counter", return_value=100)
    def test_anywhere_reward_taps_above_the_footer_and_waits_for_confirmation(self, _):
        for state in ("reward", "reward_popup", "reward_lobby"):
            with self.subTest(state=state):
                self.runtime.expedition.reset(10)
                self.device.tap.reset_mock()
                scene = Scene(state)
                self.detector.identify.return_value = state
                self.detector.read.return_value = scene
                self.device.tap.side_effect = lambda point, cancelled, guard: guard() and not cancelled()
                self.runtime._progress(scene, 100, self.detector)
                self.runtime._progress(scene, 100.5, self.detector)
                self.device.tap.assert_called_once()
                self.assertEqual(self.device.tap.call_args.args[0], (540, 1625))
                self.assertEqual(self.runtime.expedition.spent, 0)

    @patch("fisher.ruins_runtime.time.perf_counter", return_value=100)
    def test_open_all_uses_the_recognized_button_and_checks_newer_video(self, _):
        gacha = Scene("reward_gacha", reward_button=(318, 823))
        self.detector.identify.return_value = "unknown"
        self.detector.read.return_value = gacha
        self.runtime.stream.latest = VideoFrame(None, 100, 12)
        sent = []

        def tap(point, cancelled, guard):
            if cancelled() or not guard():
                return False
            sent.append(point)
            return True

        self.device.tap.side_effect = tap
        self.detector.reward_button_unchanged.return_value = False
        self.runtime._send(Move("open_all"), gacha, self.detector)
        self.assertEqual(sent, [])
        self.detector.reward_button_unchanged.return_value = True
        self.runtime._send(Move("open_all"), gacha, self.detector)
        self.assertEqual(sent, [(795, 2058)])
        self.assertEqual(self.runtime.expedition.pending.move, Move("open_all"))

    @patch("fisher.ruins_runtime.time.perf_counter", return_value=100)
    def test_result_confirmation_waits_if_the_rewards_disappear_before_touch(self, _):
        scene = Scene("reward_confirm", reward_button=(215, 875), reward_at_entrance=True)
        self.detector.read.return_value = scene
        self.detector.reward_button_unchanged.return_value = True
        self.detector.has_gacha_results.return_value = False
        self.runtime.stream.latest = VideoFrame(None, 100, 12)
        self.device.tap.side_effect = lambda point, cancelled, guard: not cancelled() and guard()
        self.runtime._progress(scene, 100, self.detector)
        self.assertIsNone(self.runtime.expedition.pending)
        self.assertIn("重新核对", self.runtime.reason)

    @patch("fisher.ruins_runtime.time.perf_counter", return_value=100)
    def test_background_game_waits_without_touch(self, _):
        self.device.foreground.return_value = False
        self.runtime._send(Move("battle"), encounter(30), self.detector)
        self.device.tap.assert_not_called()
        self.assertTrue(self.runtime.active)

    @patch("fisher.ruins_runtime.time.perf_counter", return_value=100)
    def test_connection_failure_during_guard_keeps_budget(self, _):
        source = advance()
        self.detector.identify.return_value = source.state
        self.detector.read.return_value = source
        self.device.foreground.side_effect = [True, OSError("offline")]
        self.device.tap.side_effect = lambda point, cancelled, guard: guard()
        with self.assertRaises(OSError):
            self.runtime._send(Move("advance", 1), source, self.detector)
        self.assertEqual(self.runtime.expedition.spent, 0)
        self.assertIsNone(self.runtime.expedition.pending)

    @patch("fisher.ruins_runtime.time.perf_counter", return_value=100)
    def test_dispatched_paid_click_timeout_without_balance_budgets_the_next_press(self, _):
        source = advance()
        self.detector.identify.return_value = source.state
        self.detector.read.return_value = source

        def fail_after_guard(point, cancelled, guard):
            self.assertTrue(guard())
            raise OSError("input timeout")

        self.device.tap.side_effect = fail_after_guard
        with self.assertRaises(OSError):
            self.runtime._send(Move("advance", 1), source, self.detector)
        self.runtime._progress(advance(balance=None), 106, self.detector)
        self.device.tap.assert_called_once()
        self.detector.read.return_value = advance(balance=None)
        self.device.tap.side_effect = lambda point, cancelled, guard: guard() and not cancelled()
        self.runtime._progress(advance(balance=None), 111, self.detector)
        self.assertEqual(self.device.tap.call_count, 2)
        self.assertEqual(self.runtime.expedition.spent, 2)
        self.assertTrue(self.runtime.active)

    @patch("fisher.ruins_runtime.time.perf_counter", return_value=100)
    def test_preclick_warning_pauses_without_sending_another_press(self, _):
        source = advance(floor=None, balance=None)
        self.detector.identify.return_value = "advance"
        self.detector.torch_shortage.return_value = True
        self.runtime._send(Move("advance", 1), source, self.detector)
        self.device.tap.assert_not_called()
        self.assertFalse(self.runtime.active)
        self.assertIn("火把不足", self.runtime.reason)

    @patch("fisher.ruins_runtime.time.perf_counter", return_value=100)
    def test_paid_retry_rechecks_current_balance_before_touch(self, _):
        source = advance()
        self.runtime.expedition.record(Move("advance", 1), source, 88)
        self.detector.identify.return_value = source.state
        self.detector.read.return_value = advance(balance=49)
        self.runtime._progress(source, 100, self.detector)
        self.device.tap.assert_not_called()
        self.detector.read.return_value = source
        self.device.tap.side_effect = lambda point, cancelled, guard: guard() and not cancelled()
        self.runtime._progress(source, 100, self.detector)
        self.device.tap.assert_called_once()
        self.assertEqual(self.runtime.expedition.spent, 1)

    @patch("fisher.ruins_runtime.time.perf_counter", return_value=100)
    def test_regular_advance_uses_counters_for_confirmation_without_gating_the_click(self, _):
        frame = self.runtime._capture(1)
        self.detector.identify.return_value = "advance"
        self.detector.read.return_value = advance(floor=2, balance=49)
        self.runtime._read_scene(frame, self.detector)
        self.assertFalse(self.detector.read.call_args.kwargs["read_counters"])

        self.device.tap.side_effect = lambda point, cancelled, guard: guard() and not cancelled()
        self.runtime._send(Move("advance", 1), advance(), self.detector)
        self.device.tap.assert_called_once()
        self.assertTrue(self.detector.read.call_args.kwargs["read_counters"])
        pending = self.runtime.expedition.pending
        self.assertEqual((pending.source.floor, pending.source.balance), (2, 49))
        self.runtime._read_scene(frame, self.detector)
        self.assertTrue(self.detector.read.call_args.kwargs["read_counters"])
        self.runtime.expedition.acknowledge(Scene("wait"), 101)
        self.runtime._read_scene(frame, self.detector)
        self.assertFalse(self.detector.read.call_args.kwargs["read_counters"])

    @patch("fisher.ruins_runtime.time.perf_counter", return_value=100)
    def test_retry_rebudgets_when_latest_frame_has_unreadable_numbers(self, _):
        source = advance()
        self.detector.identify.return_value = "advance"
        self.detector.read.return_value = advance(floor=None, balance=None)
        self.device.tap.side_effect = lambda point, cancelled, guard: guard() and not cancelled()
        for budget in (1, 2):
            with self.subTest(budget=budget):
                self.runtime.expedition = Expedition(budget)
                self.runtime.expedition.record(Move("advance", 1), source, 88)
                self.runtime.active = True
                self.runtime.cancel.clear()
                self.device.tap.reset_mock()
                self.runtime._progress(source, 100, self.detector)
                self.assertEqual(self.device.tap.call_count, budget - 1)
                self.assertEqual(self.runtime.expedition.spent, budget)
                self.assertEqual(self.runtime.active, budget == 2)

    def test_unreadable_screen_recovers_and_budget_stop_still_applies(self):
        with patch.object(self.runtime, "_send") as send:
            self.runtime._progress(advance(multiplier=None, balance=None), 110, self.detector)
            self.runtime._progress(None, 125, self.detector)
            send.assert_not_called()
            self.assertTrue(self.runtime.active)
            source = advance(floor=None, balance=None)
            self.runtime._progress(source, 126, self.detector)
            send.assert_called_once_with(Move("advance", 1), source, self.detector)
            self.runtime.expedition.spent = 10
            self.runtime._progress(source, 127, self.detector)
            self.assertFalse(self.runtime.active)
            self.assertIn("预算", self.runtime.reason)

    def test_resume_ignores_prestart_frames_and_preserves_paid_reservation(self):
        source = advance()
        self.runtime.active = False
        self.runtime.cancel.set()
        self.runtime.last_action = "前进"
        self.runtime.expedition.record(Move("advance", 1), source, 99)
        pending = self.runtime.expedition.pending
        self.detector.read.return_value = source
        self.runtime.stream.error = None
        now, frames = 100, 0

        def wait(_):
            nonlocal now, frames
            now += .3
            frames += 1
            if frames == 2:
                self.runtime.command("start")
            elif frames == 4:
                self.runtime.stop.set()

        with (patch("fisher.ruins_runtime.time.perf_counter", side_effect=lambda: now),
              patch.object(self.runtime.stop, "wait", side_effect=wait),
              patch.object(self.runtime, "_progress") as progress):
            self.runtime._monitor(self.detector)
        self.assertEqual([call.args[0] for call in progress.call_args_list], [None, source])
        self.assertIs(self.runtime.expedition.pending, pending)
        self.assertEqual((self.runtime.expedition.spent, self.runtime.last_action), (1, ""))

    def test_start_waits_for_two_ready_frames_without_a_second_f8(self):
        runtime = self.runtime
        runtime.active = False
        runtime.cancel.set()
        runtime.command("start")
        entrance = Scene("entrance", multiplier=1)
        self.detector.read.side_effect = [Scene("unknown"), entrance, entrance]
        runtime.stream.error = None
        now = 100.0
        sending_at = []

        def wait(_):
            nonlocal now
            now += .3
            if now >= 100.85:
                runtime.stop.set()

        with (patch("fisher.ruins_runtime.time.perf_counter", side_effect=lambda: now),
              patch.object(runtime.stop, "wait", side_effect=wait),
              patch.object(runtime, "_send", side_effect=lambda *args: sending_at.append(now)) as send):
            runtime._monitor(self.detector)
        send.assert_called_once_with(Move("enter"), entrance, self.detector)
        self.assertAlmostEqual(sending_at[0], 100.6)

    def test_pause_cancels_start_while_waiting_for_the_board(self):
        self.runtime.active = False
        self.runtime.cancel.set()
        self.runtime.command("start")
        self.assertTrue(self.runtime._commands(None))
        self.assertTrue(self.runtime.active)
        self.runtime.command("pause")
        self.runtime._commands(None)
        self.assertFalse(self.runtime.active)
        self.assertTrue(self.runtime.cancel.is_set())

    def test_reconnect_preserves_progress_and_respects_f9(self):
        for manual_pause in (False, True):
            with self.subTest(manual_pause=manual_pause):
                runtime = RuinsRuntime(self.device, Expedition(10))
                runtime.active = True
                runtime.cancel.clear()
                runtime.expedition.record(Move("advance", 1), advance(), 99)
                pending = runtime.expedition.pending

                def first_attempt(detector):
                    if manual_pause:
                        runtime.command("pause")
                    raise OSError("device offline")

                def second_attempt(detector):
                    self.assertIs(runtime.expedition.pending, pending)
                    self.assertEqual(runtime.expedition.spent, 1)
                    self.assertEqual(runtime.active, not manual_pause)
                    runtime.stop.set()

                with patch.object(runtime, "_connect") as connect:
                    connect.side_effect = lambda detector: (
                        first_attempt(detector) if connect.call_count == 1 else second_attempt(detector)
                    )
                    runtime.run()
                    self.assertEqual(connect.call_count, 2)


if __name__ == "__main__":
    unittest.main()
