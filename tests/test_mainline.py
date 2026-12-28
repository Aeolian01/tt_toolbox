# SPDX-License-Identifier: GPL-3.0-only
from dataclasses import replace
from itertools import cycle, product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from fisher.vision import read_image
from toolbox.android import AdbUnavailable, InputGate, PACKAGE
from toolbox.diagnostics import LocalLog
from toolbox.mainline import (CHAPTER_SETTLE_SECONDS, REPORT_SETTLE_SECONDS, TRANSITION_SECONDS, UNLOCK_SECONDS,
                              BoardInput, Cancelled, Runtime, Session)
from toolbox.mainline_formation import (RECOGNITION_ATTEMPTS, Card, Editor, FormationError, LEFT, Portraits, RIGHT,
                                       RosterCache, RosterChanged, board_patch, card_patch, rack_card_spans)
from toolbox.mainline_guides import Guide, Unit
from toolbox.mainline_vision import BOARD_POINTS, Detector, Scene, SIZE, StageReading


ASSETS = Path(__file__).with_name("assets")
PREP = Scene("formation", (30, 15), (339, 914), True, 15)
REPORT_PREP = replace(PREP, report_point=(40, 586))
FIGHT = Scene("battle", (30, 15))
DEFEAT = Scene("defeat", point=(173, 857))
SHORT_LINEUP = Scene("confirm-short", point=(318, 541))


def lineup(stages=(15,), *, name="current", offset=0, count=15):
    units = tuple(Unit(f"unit-{n + offset}", f"塔塔 {n + offset}", "T3") for n in range(count))
    return Guide(30, stages, f"stage-30-{name}", "2026-11-28", units + (None,) * (25 - count),
                 source_url="https://www.bilibili.com/video/BV1i11YzSE5M/?t=9")


def corroborated(scene, stage):
    text = f"{stage[0]}-{stage[1]}"
    return replace(scene, stage=stage, reading=StageReading(stage, stage, (text,) * 3, ()))


class GuideTests(unittest.TestCase):
    def test_normal_evolution_and_glitter_share_one_family(self):
        buddi = Unit("buddi", "盆盆葵", "T1")
        solaflora = Unit("solaflora-glitter", "冲浪葵", "T3 · Glitter")
        heliabloom = Unit("heliabloom", "逐日金葵", "T4")
        self.assertEqual({unit.family for unit in (buddi, solaflora, heliabloom)}, {"buddi"})
        guide = lineup()
        first = replace(guide, board=(buddi,) + guide.board[1:])
        second = replace(guide, board=(heliabloom,) + guide.board[1:])
        self.assertEqual(first.key, second.key)
        self.assertEqual(first.matching_sprites["solaflora-glitter"], "buddi")


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.gate = InputGate()
        self.gate.set(True)
        self.device = Mock(gate=self.gate)
        self.session = Session()
        self.worker = Runtime(self.device, session=self.session)
        self.worker.size = (1080, 2400)
        self.worker.send = Mock(return_value=True)
        self.worker.begin()
        self.frame = np.zeros((960, 432, 3), np.uint8)

    def observe(self, scene, now=None):
        for _ in range(2):
            self.worker.step(self.worker.epoch, self.frame, scene, time.monotonic() if now is None else now)

    def backup_defeat(self):
        detector = Detector(Mock())
        defeat = detector.read(read_image(ASSETS / "mainline-defeat.jpg"))
        guide = replace(lineup(), backup_names=("测试塔塔",))
        self.worker.start_fight(self.worker.epoch, self.frame, PREP, attempt=(guide, guide.key))
        self.observe(FIGHT)
        self.observe(defeat)
        self.assertEqual(self.worker.transition, "defeat")
        self.assertEqual(self.worker.send.call_args.args[1], defeat.point)
        return guide.key

    def observe_settled_report(self, report):
        self.observe(report)
        self.observe(report, self.worker.report_ready_at)

    def observe_report_retry(self, report):
        # close_report schedules the next attempt from the clock at the simulated deadline.
        deadline = self.worker.deadline
        with patch("toolbox.mainline.time.monotonic", return_value=deadline):
            self.observe(report, deadline)

    def test_backup_defeat_report_closes_and_retries_original_stage(self):
        board = self.backup_defeat()
        self.observe(REPORT_PREP)
        self.assertEqual(self.worker.transition, "open-report")
        self.assertEqual(self.worker.send.call_args.args[1], REPORT_PREP.report_point)
        check = self.worker.send.call_args.args[2]
        self.assertTrue(check(self.frame, REPORT_PREP))
        self.assertFalse(check(self.frame, PREP))
        self.assertFalse(check(self.frame, replace(REPORT_PREP, report_point=(45, 592))))
        self.assertFalse(check(self.frame, DEFEAT))
        self.frame = read_image(ASSETS / "mainline-defeat-report.jpg")
        report = Detector(Mock()).read(self.frame)
        self.observe_settled_report(report)
        self.assertEqual(self.worker.transition, "close-report")
        last = self.worker.status.battle_report
        self.assertEqual((last.stage, last.board, last.columns), (PREP.stage, board, (4,)))
        self.assertIs(last.frame, self.frame)
        self.assertEqual(self.worker.send.call_args.args[1], report.point)
        with patch.object(self.worker, "fight_with_guide") as retry:
            self.observe(REPORT_PREP)
        retry.assert_called_once()
        self.assertEqual(self.worker.send.call_count, 4)
        self.worker.set_stage((30, 16))
        self.assertIsNone(self.worker.retry_report)
        self.assertIs(self.session.last_report, last)

    def test_backup_report_open_timeout_arranges_on_original_formation(self):
        self.backup_defeat()
        self.observe(REPORT_PREP)
        with patch.object(self.worker, "fight_with_guide") as retry:
            self.observe(REPORT_PREP, self.worker.deadline - .1)
            retry.assert_not_called()
            self.worker.step(self.worker.epoch, self.frame, REPORT_PREP, self.worker.deadline)
            retry.assert_called_once()
        self.assertEqual(self.worker.send.call_count, 3)
        self.assertIsNone(self.worker.report_battle)
        self.assertIsNone(self.session.last_report)

    def test_flickering_report_icon_does_not_block_start_or_guarded_retry(self):
        worker = self.worker
        worker.step(worker.epoch, self.frame, PREP, 0)
        worker.step(worker.epoch, self.frame, REPORT_PREP, .25)
        worker.send.assert_called_once()
        check = worker.send.call_args.args[2]
        self.assertTrue(check(self.frame, PREP))
        self.assertFalse(check(self.frame, replace(PREP, count=14, full=False)))
        worker.step(worker.epoch, self.frame, REPORT_PREP, worker.deadline - .2)
        worker.step(worker.epoch, self.frame, PREP, worker.deadline)
        self.assertEqual(worker.send.call_count, 2)
        self.assertEqual(worker.send.call_args.args[1], PREP.point)

    def test_unstable_entry_skips_report_without_tapping_it(self):
        self.backup_defeat()
        with patch.object(self.worker, "fight_with_guide") as retry:
            self.worker.step(self.worker.epoch, self.frame, PREP, 10)
            self.worker.step(self.worker.epoch, self.frame, REPORT_PREP, 11)
            retry.assert_called_once()
        self.assertEqual(self.worker.send.call_count, 2)

    def test_report_deadline_survives_flickering_entry_on_the_same_stage(self):
        self.backup_defeat()
        self.observe(REPORT_PREP)
        worker = self.worker
        with patch.object(worker, "fight_with_guide") as retry:
            for i in range(8):
                worker.step(worker.epoch, self.frame, PREP if i % 2 else REPORT_PREP, worker.deadline - 2 + i / 4)
            retry.assert_not_called()
            worker.step(worker.epoch, self.frame, REPORT_PREP, worker.deadline)
            retry.assert_called_once()
        self.assertIsNone(worker.transition)
        self.assertEqual(worker.send.call_count, 3)

    def test_report_deadline_stops_on_unconfirmed_stage_without_tapping(self):
        self.backup_defeat()
        self.observe(REPORT_PREP)
        worker = self.worker
        with patch.object(worker, "fight_with_guide") as retry:
            worker.step(worker.epoch, self.frame, Scene(), worker.deadline - .25)
            worker.step(worker.epoch, self.frame, PREP, worker.deadline)
            retry.assert_not_called()
        self.assertFalse(worker.enabled.is_set())
        self.assertIn("战报操作超时", worker.message)
        self.assertEqual(worker.send.call_count, 3)

    def test_missing_formation_report_entry_uses_normal_backup_selection(self):
        self.backup_defeat()
        with patch.object(self.worker, "fight_with_guide") as retry:
            self.observe(PREP)
            retry.assert_called_once()
        self.assertEqual(self.worker.send.call_count, 2)
        self.assertIsNone(self.worker.report_battle)

    def test_pausing_after_open_report_blocks_closing_input(self):
        self.backup_defeat()
        self.observe(REPORT_PREP)
        self.worker.pause()
        report = Detector(Mock()).read(read_image(ASSETS / "mainline-defeat-report.jpg"))
        self.observe(report)
        self.assertEqual(self.worker.send.call_count, 3)
        self.assertIsNone(self.session.last_report)

    def test_report_waits_and_rechecks_close_after_transient_guard_failure(self):
        self.backup_defeat()
        self.observe(REPORT_PREP)
        report = Detector(Mock()).read(read_image(ASSETS / "mainline-defeat-report.jpg"))
        start = time.monotonic()
        self.observe(report, start)
        self.worker.send.return_value = False
        self.observe(report, start + REPORT_SETTLE_SECONDS - .01)
        self.assertEqual(self.worker.send.call_count, 3)
        self.observe(report, start + REPORT_SETTLE_SECONDS)
        self.assertTrue(self.worker.enabled.is_set())
        self.assertEqual(self.worker.send.call_count, 4)
        self.assertIn("暂未确认战报", self.worker.message)
        check = self.worker.send.call_args.args[2]
        self.assertTrue(check(self.frame, replace(report, failed_columns=())))
        self.assertFalse(check(self.frame, REPORT_PREP))
        self.assertFalse(check(self.frame, replace(report, point=(40, 586))))
        self.worker.send.return_value = True
        self.observe_report_retry(report)
        self.assertEqual(self.worker.send.call_count, 5)
        self.assertIn("2/3", self.worker.message)
        with patch.object(self.worker, "fight_with_guide") as retry:
            self.observe(REPORT_PREP)
            retry.assert_called_once()
        self.assertEqual(self.worker.send.call_count, 5)

    def test_report_close_retries_twice_and_stops_if_the_popup_remains(self):
        self.backup_defeat()
        self.observe(REPORT_PREP)
        report = Detector(Mock()).read(read_image(ASSETS / "mainline-defeat-report.jpg"))
        self.observe_settled_report(report)
        for attempt in (1, 2, 3):
            deadline = self.worker.deadline
            self.observe(report, deadline - .01)
            self.assertEqual(self.worker.send.call_count, 3 + attempt)
            self.observe_report_retry(report)
        self.assertEqual([c.args[1] for c in self.worker.send.call_args_list[3:]], [report.point] * 3)
        self.assertFalse(self.worker.enabled.is_set())
        self.assertIn("战报仍未关闭", self.worker.message)

    def test_report_close_retry_is_cancelled_by_f9(self):
        self.backup_defeat()
        self.observe(REPORT_PREP)
        report = Detector(Mock()).read(read_image(ASSETS / "mainline-defeat-report.jpg"))
        self.observe_settled_report(report)
        self.worker.pause()
        self.observe(report, self.worker.deadline)
        self.assertEqual(self.worker.send.call_count, 4)

    def test_report_on_wrong_retry_stage_stops_before_arranging(self):
        self.backup_defeat()
        with patch.object(self.worker, "fight_with_guide") as retry:
            self.observe(replace(REPORT_PREP, stage=(30, 16)))
        retry.assert_not_called()
        self.assertEqual(self.worker.send.call_count, 2)
        self.assertFalse(self.worker.enabled.is_set())

    def test_closing_report_on_wrong_stage_stops_before_arranging(self):
        self.backup_defeat()
        self.observe(REPORT_PREP)
        self.frame = read_image(ASSETS / "mainline-defeat-report.jpg")
        self.observe_settled_report(Detector(Mock()).read(self.frame))
        with patch.object(self.worker, "fight_with_guide") as retry:
            self.observe(replace(REPORT_PREP, stage=(30, 16)))
        retry.assert_not_called()
        self.assertFalse(self.worker.enabled.is_set())

    def test_report_opens_after_map_retry_and_keeps_timeout_screenshot(self):
        self.backup_defeat()
        retry_map = Scene("map", point=(215, 868), map_retry=True)
        self.observe(retry_map)
        self.assertEqual(self.worker.transition, "map-retry")
        self.observe(REPORT_PREP)
        self.assertEqual(self.worker.transition, "open-report")
        self.frame = read_image(ASSETS / "mainline-report-timeout.jpg")
        self.observe_settled_report(Detector(Mock()).read(self.frame))
        self.assertEqual(self.session.last_report.columns, ())
        with patch.object(self.worker, "fight_with_guide") as retry:
            self.observe(REPORT_PREP)
        retry.assert_called_once()

    def test_unconfirmed_or_non_backup_fight_skips_report(self):
        defeat = Detector(Mock()).read(read_image(ASSETS / "mainline-defeat.jpg"))
        guide = replace(lineup(), backup_names=("测试塔塔",))
        self.worker.start_fight(self.worker.epoch, self.frame, PREP, attempt=(guide, guide.key))
        self.observe(defeat)
        self.assertEqual(self.worker.send.call_args.args[1], defeat.point)
        self.assertIsNone(self.worker.report_battle)
        self.worker.reset_transitions()
        self.worker.start_fight(self.worker.epoch, self.frame, PREP)
        self.observe(FIGHT)
        self.observe(defeat)
        self.assertEqual(self.worker.send.call_args.args[1], defeat.point)
        self.assertIsNone(self.worker.report_battle)

    def test_new_chapter_waits_for_continuous_stable_formation(self):
        self.session.stage = (36, 80)
        self.worker.transition = "victory"
        first = replace(PREP, stage=(37, 1))
        self.observe(first, 10)
        self.assertEqual(self.worker.status.stage, first.stage)
        self.observe(Scene(), 11)
        self.observe(first, 12)
        self.observe(first, 12 + CHAPTER_SETTLE_SECONDS - .01)
        self.worker.send.assert_not_called()
        self.observe(first, 12 + CHAPTER_SETTLE_SECONDS)
        self.worker.send.assert_called_once()
        self.assertEqual(self.session.stage, first.stage)
        self.observe(replace(FIGHT, stage=first.stage))
        self.observe(replace(first, stage=(37, 2)))
        self.assertEqual(self.worker.send.call_count, 2)

    def test_pause_during_chapter_delay_cancels_start(self):
        first = replace(PREP, stage=(37, 1))
        self.observe(first, 10)
        epoch = self.worker.epoch
        self.worker.pause()
        self.worker.begin()
        self.worker.step(epoch, self.frame, first, 20)
        self.worker.send.assert_not_called()

    @patch("toolbox.mainline.time")
    def test_start_retries_twice_at_separate_deadlines_without_charging_another_lineup(self, clock):
        guide = lineup()
        clock.monotonic.return_value = 10
        with patch.object(self.session, "record_attempt", wraps=self.session.record_attempt) as record:
            self.worker.start_fight(self.worker.epoch, self.frame, PREP, attempt=(guide, guide.key))
            for n in (1, 2, 3):
                deadline = 10 + n * TRANSITION_SECONDS
                self.observe(PREP, deadline - .01)
                self.assertEqual(self.worker.send.call_count, n)
                self.assertTrue(self.worker.enabled.is_set())
                clock.monotonic.return_value = deadline
                self.observe(PREP, deadline)
            record.assert_called_once_with((guide, guide.key))
        self.assertEqual(self.worker.send.call_count, 3)
        self.assertFalse(self.worker.enabled.is_set())
        self.assertIn("已补点开战 2 次", self.worker.message)

    def test_entering_battle_after_retry_stops_further_start_taps(self):
        self.observe(PREP)
        self.observe(PREP, self.worker.deadline)
        self.assertIn("1/2", self.worker.message)
        self.observe(FIGHT, self.worker.deadline + 1)
        self.assertIsNone(self.worker.pending_start)
        self.assertIsNone(self.worker.transition)
        self.assertTrue(self.worker.enabled.is_set())
        self.assertEqual(self.worker.send.call_count, 2)

    def test_retry_requires_same_stage_count_and_button(self):
        for changed in (replace(PREP, stage=(30, 16)), replace(PREP, count=14, full=False),
                        replace(PREP, point=(320, 910)), replace(PREP, boss=True)):
            with self.subTest(changed=changed):
                self.worker.begin()
                self.worker.send.reset_mock()
                self.worker.start_fight(self.worker.epoch, self.frame, PREP)
                self.observe(changed, self.worker.deadline)
                self.worker.send.assert_called_once()
                self.assertFalse(self.worker.enabled.is_set())

    def test_retry_rechecks_verified_placement_on_fresh_frame(self):
        verify = Mock(return_value=False)
        self.worker.start_fight(self.worker.epoch, self.frame, PREP, verify=verify)
        self.worker.send = Runtime.send.__get__(self.worker)
        self.worker.capture = Mock(return_value=(self.frame, PREP))
        self.worker.retry_recognition = Mock()
        self.device.tap.side_effect = lambda point, cancelled, guard: guard() and not cancelled()
        self.observe(PREP, self.worker.deadline)
        self.assertEqual(verify.call_count, RECOGNITION_ATTEMPTS)
        self.assertFalse(self.worker.enabled.is_set())
        self.assertIn("仍未确认站位", self.worker.message)

    def test_disconnect_or_game_exit_discards_a_pending_start(self):
        self.observe(PREP)
        self.worker.disconnect()
        self.observe(PREP, self.worker.deadline)
        self.worker.send.assert_called_once()
        self.worker.game_exited(100)
        self.assertIsNone(self.worker.pending_start)
        self.assertIsNone(self.worker.transition)

    def test_short_lineup_retries_only_the_formation_button(self):
        short = replace(PREP, count=14, full=False)
        guide = lineup(count=14)
        self.worker.start_fight(self.worker.epoch, self.frame, short, attempt=(guide, guide.key))
        self.observe(short, self.worker.deadline)
        self.assertFalse(self.session.tried)
        self.observe(SHORT_LINEUP)
        self.assertEqual(self.session.tried, {PREP.stage: {guide.key}})
        self.observe(SHORT_LINEUP, self.worker.deadline)
        self.assertEqual([call.args[1] for call in self.worker.send.call_args_list],
                         [short.point, short.point, SHORT_LINEUP.point])
        self.assertFalse(self.worker.enabled.is_set())

    def test_map_that_closes_by_itself_still_advances_to_next_stage(self):
        self.session.stage = (30, 20)
        self.worker.transition = "victory"
        self.worker.send.side_effect = (False, True)
        self.observe(Scene("map", point=(214, 868)))
        self.assertTrue(self.worker.enabled.is_set())
        self.assertEqual(self.worker.transition, "map")
        self.observe(replace(PREP, stage=(30, 21)))
        self.assertEqual(self.session.stage, (30, 21))
        self.assertEqual(self.worker.transition, "fight")

    def test_fresh_start_opens_boss_formation_from_chapter_map(self):
        chapter_map = Scene("map", point=(214, 868))
        self.observe(chapter_map)
        self.worker.send.assert_called_once()
        _, point, check = self.worker.send.call_args.args
        self.assertEqual(point, chapter_map.point)
        self.assertTrue(check(self.frame, chapter_map))
        self.assertFalse(check(self.frame, Scene("map")))
        self.assertIsNone(self.session.stage)

        boss = replace(PREP, stage=(30, 60), boss=True)
        self.observe(boss)
        self.assertEqual(self.worker.send.call_count, 2)
        self.assertEqual(self.worker.send.call_args.args[1], boss.point)
        self.assertEqual(self.session.stage, boss.stage)

    def test_fresh_start_waits_for_a_verified_map_entry(self):
        self.observe(Scene("map"))
        self.worker.send.assert_not_called()
        self.assertFalse(self.worker.enabled.is_set())

    def test_recovery_opens_home_map_and_preserves_failed_stage_and_attempts(self):
        self.session.stage = self.session.failed = PREP.stage
        self.session.tried = {PREP.stage: {lineup().key}}
        self.worker.pending_guide = lineup(offset=15).key
        self.worker.transition = "confirm-short"
        self.worker.game_exited(time.monotonic())
        self.assertIsNone(self.worker.pending_guide)

        self.observe(Scene("home", point=(44, 921)))
        self.assertEqual(self.worker.transition, "home")
        self.observe(Scene("map", point=(214, 868)))
        self.assertEqual(self.worker.transition, "map")
        with patch.object(self.worker, "fight_with_guide") as arrange:
            self.observe(PREP)
        arrange.assert_called_once_with(self.worker.epoch, self.frame, PREP)
        self.assertEqual(self.worker.send.call_count, 2)
        self.assertEqual(self.session.failed, PREP.stage)
        self.assertEqual(self.session.attempt_keys(), {lineup().key})
        self.assertIsNone(self.worker.resume_until)

    def test_only_a_confirmed_game_exit_reopens_the_launcher(self):
        self.device.launcher_package = "launcher"
        self.device.game_running.return_value = False
        self.device.launch_game.return_value = True
        epoch = self.worker.epoch
        self.device.focused_app.return_value = PACKAGE
        self.worker.advance(epoch, self.frame, FIGHT, 10)
        self.device.focused_app.return_value = "launcher"
        self.worker.advance(epoch, self.frame, Scene(), 11)
        self.device.launch_game.assert_not_called()
        self.worker.advance(epoch, self.frame, Scene(), 13)
        self.device.launch_game.assert_called_once()
        self.assertIsNotNone(self.worker.resume_until)
        self.worker.pause()
        self.assertTrue(self.device.launch_game.call_args.args[0]())
        self.worker.advance(epoch, self.frame, Scene(), 29)
        self.device.launch_game.assert_called_once()

    def test_recovery_rejects_an_older_stage(self):
        self.session.stage = (30, 16)
        self.worker.game_exited(time.monotonic())
        self.observe(PREP)
        self.worker.send.assert_not_called()
        self.assertFalse(self.worker.enabled.is_set())

    def test_transport_failure_preserves_an_armed_task_for_the_coordinator(self):
        self.device.dimensions.side_effect = AdbUnavailable("offline")
        with patch.object(self.worker.stop, "wait", side_effect=lambda _: self.worker.stop.set()):
            self.worker.run()
        self.assertTrue(self.worker.enabled.is_set())
        self.assertIn("正在重连", self.worker.status.message)

    def test_exit_during_opening_click_keeps_recovery_armed(self):
        self.worker.send.return_value = False
        self.device.foreground.return_value = False
        self.observe(PREP)
        self.assertTrue(self.worker.enabled.is_set())

    def test_exit_during_formation_edit_keeps_recovery_armed(self):
        self.device.foreground.return_value = False
        self.worker.game.last_focus = time.monotonic() - 30
        with patch.object(self.worker, "capture", return_value=(self.frame, PREP)), \
                patch.object(self.worker, "advance", side_effect=FormationError("换阵画面已变化")), \
                patch.object(self.worker.stop, "wait", side_effect=lambda _: self.worker.stop.set()):
            self.worker.monitor()
        self.assertTrue(self.worker.enabled.is_set())
        self.assertTrue(self.worker.game.interrupted)

    def test_map_retry_can_open_the_same_stage(self):
        self.session.stage = (30, 75)
        retry = Scene("map", point=(215, 868), map_retry=True)
        self.observe(retry)
        self.assertEqual(self.worker.transition, "map-retry")
        check = self.worker.send.call_args.args[2]
        self.assertTrue(check(self.frame, retry))
        self.assertFalse(check(self.frame, replace(retry, map_retry=False)))

        self.observe(replace(PREP, stage=self.session.stage))
        self.assertTrue(self.worker.enabled.is_set())
        self.assertEqual(self.worker.transition, "fight")

    def test_chained_battle_updates_failed_stage_before_choosing_guide(self):
        self.session.stage = (49, 4)
        detector = Detector(Mock(read=Mock(return_value=["49-5", "49_5", "49_5"])))
        battle = read_image(ASSETS / "mainline-battle.jpg")
        battle[7:39, 163:243] = read_image(ASSETS / "mainline-stage-49-5.png")
        self.observe(detector.read(battle))
        self.observe(DEFEAT)
        prep = replace(REPORT_PREP, stage=(49, 5))
        with patch.object(self.worker, "fight_with_guide") as arrange:
            self.observe(prep)
        self.assertEqual(self.session.failed, (49, 5))
        arrange.assert_called_once_with(self.worker.epoch, self.frame, prep)

    def test_defeat_can_return_to_formation_through_map_retry(self):
        self.session.stage = (30, 75)
        self.observe(DEFEAT)
        self.observe(Scene("map"))
        self.assertEqual(self.worker.transition, "defeat")
        self.worker.send.assert_called_once()
        self.observe(Scene("map", point=(215, 868), map_retry=True))
        self.assertEqual(self.worker.transition, "map-retry")
        self.assertEqual(self.worker.send.call_count, 2)
        prep = replace(PREP, stage=self.session.stage)
        with patch.object(self.worker, "fight_with_guide") as arrange:
            self.observe(prep)
        arrange.assert_called_once_with(self.worker.epoch, self.frame, prep)
        self.assertEqual(self.session.failed, (30, 75))

    def test_unreadable_chained_battle_recovers_only_on_third_verified_retry_frame(self):
        self.observe(corroborated(FIGHT, (49, 4)))
        self.session.tried[(49, 4)] = {lineup().key}
        self.observe(Scene("map"))
        self.observe(Scene("battle"))
        self.observe(DEFEAT)
        self.assertEqual(self.session.failed, (49, 4))
        prep = corroborated(REPORT_PREP, (49, 5))
        with patch.object(self.worker, "arrange_guide") as arrange:
            self.observe(prep)
            self.assertEqual(self.session.stage, (49, 4))
            self.worker.step(self.worker.epoch, self.frame, replace(prep, reading=None), time.monotonic())
            self.observe(prep)
            arrange.assert_not_called()
            self.worker.step(self.worker.epoch, self.frame, prep, time.monotonic())
        arrange.assert_called_once()
        guide = arrange.call_args.args[-1]
        self.assertEqual(guide.chapter, 49)
        self.assertIn(5, guide.stages)
        self.assertIn("bilibili.com", guide.url)
        self.assertEqual(self.session.stage, (49, 5))
        self.assertEqual(self.session.failed, (49, 5))
        self.assertEqual(self.session.tried, {(49, 4): {lineup().key}})

    def test_map_retry_can_recover_a_missed_battle(self):
        self.observe(FIGHT)
        self.observe(Scene("battle"))
        self.observe(DEFEAT)
        self.observe(Scene("map", point=(215, 868), map_retry=True))
        prep = corroborated(REPORT_PREP, (30, 16))
        with patch.object(self.worker, "fight_with_guide") as arrange:
            self.observe(prep)
            arrange.assert_not_called()
            self.worker.step(self.worker.epoch, self.frame, prep, time.monotonic())
        arrange.assert_called_once()
        self.assertEqual(self.session.failed, (30, 16))

    def test_retry_cannot_correct_known_battle_or_skip_a_stage_or_survive_focus_loss(self):
        for missing, focus_loss, number in ((False, False, 16), (True, False, 17), (True, True, 16)):
            with self.subTest(missing=missing, focus_loss=focus_loss, number=number):
                self.worker.reset_transitions()
                self.worker.begin()
                self.observe(FIGHT)
                if missing:
                    self.observe(Scene("battle"))
                if focus_loss:
                    self.device.focused_app.return_value = "other"
                    self.worker.advance(self.worker.epoch, self.frame, Scene(), time.monotonic())
                self.observe(DEFEAT)
                with patch.object(self.worker, "fight_with_guide") as arrange:
                    self.observe(corroborated(REPORT_PREP, (30, number)))
                arrange.assert_not_called()
                self.assertFalse(self.worker.enabled.is_set())
                self.assertEqual(self.session.stage, FIGHT.stage)

    def test_progress_rechecks_skips_and_never_rewinds_or_credits_unseen_clears(self):
        self.observe(FIGHT)
        gap = corroborated(FIGHT, (30, 18))
        with patch.object(self.worker.clear_screenshots, "observe") as observe:
            self.observe(gap, 10)
            self.assertEqual(self.session.stage, FIGHT.stage)
            observe.assert_not_called()
            self.worker.step(self.worker.epoch, self.frame, gap, 11)
            self.assertEqual(self.session.stage, (30, 18))
            observe.assert_called_once()
            self.observe(corroborated(PREP, (30, 17)), 12)
            self.observe(corroborated(PREP, (30, 17)), 12 + TRANSITION_SECONDS)
            self.assertEqual(self.session.stage, (30, 18))
            self.assertFalse(self.worker.enabled.is_set())
            self.worker.send.assert_not_called()

    def test_unverified_jump_cannot_replace_progress_and_next_stage_still_chains(self):
        self.observe(corroborated(FIGHT, (49, 4)))
        self.observe(replace(FIGHT, stage=(49, 45)))
        self.observe(replace(FIGHT, stage=(49, 45)))
        self.assertEqual(self.session.stage, (49, 4))
        self.observe(corroborated(FIGHT, (49, 5)))
        self.assertEqual(self.session.stage, (49, 5))
        self.assertTrue(self.worker.enabled.is_set())
        self.worker.send.assert_not_called()

    def test_unresolved_jump_cannot_credit_or_retry_an_older_stage(self):
        for result in (DEFEAT, Scene("victory", point=(156, 865))):
            with self.subTest(result=result.kind):
                self.worker.reset_transitions()
                self.worker.begin()
                self.observe(FIGHT)
                self.observe(corroborated(FIGHT, (30, 18)))
                self.observe(result)
                self.assertFalse(self.worker.enabled.is_set())
                self.assertIsNone(self.session.failed)
                self.assertEqual(self.session.stage, FIGHT.stage)
                self.worker.send.assert_not_called()

    def test_retry_without_report_entry_does_not_assume_next_stage(self):
        self.observe(FIGHT)
        self.observe(Scene("battle"))
        self.observe(DEFEAT)
        prep = corroborated(PREP, (30, 16))
        with patch.object(self.worker, "fight_with_guide") as arrange:
            self.observe(prep, 10)
            self.observe(prep, 10 + TRANSITION_SECONDS)
        arrange.assert_not_called()
        self.assertFalse(self.worker.enabled.is_set())
        self.assertEqual(self.session.failed, (30, 15))

    def test_conflicting_stage_saves_one_sample_and_logs_votes_and_stop(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.worker.log = LocalLog(folder / "mainline.jsonl")
        self.addCleanup(self.worker.log.close)
        self.worker.watch.sample_dir = folder / "samples"
        self.session.stage = (30, 14)
        self.frame = read_image(ASSETS / "mainline-formation.jpg")
        detector = Detector(Mock(read=Mock(return_value=["30-16"] * 3)))
        scene = detector.read(self.frame)
        self.assertIsNone(scene.stage)
        self.observe(scene, 10)
        self.observe(scene, 10 + TRANSITION_SECONDS)
        self.worker.send.assert_not_called()
        self.assertEqual(self.session.stage, (30, 14))
        sample, = self.worker.watch.sample_dir.glob("*.png")
        records = [json.loads(line) for line in self.worker.log.path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([e["事件"] for e in records], ["关卡识别异常", "主线暂停"])
        self.assertEqual(records[0]["上一关"], [30, 14])
        self.assertEqual(records[0]["模板"], [30, 15])
        self.assertEqual(records[0]["OCR"], ["30-16"] * 3)
        self.assertEqual(len(records[0]["数字分数及领先差值"]), 4)
        self.assertIn(sample.name, records[0]["截图"])
        self.assertIn("无法确认", records[1]["原因"])

    def test_unlocks_once_waits_for_reward_and_returns_to_mainline(self):
        self.session.stage = (30, 20)
        unlock = Scene("unlock", point=(331, 648))
        reward = Scene("milestone", point=(215, 931))
        self.observe(unlock)
        self.worker.send.assert_called_once()
        check = self.worker.send.call_args.args[2]
        self.assertFalse(check(self.frame, reward))
        self.assertTrue(check(self.frame, unlock))

        epoch = self.worker.epoch
        start = self.worker.deadline - UNLOCK_SECONDS
        for seconds, scene in ((.3, unlock), (.6, reward), (1.1, reward), (2, Scene()),
                               (6, Scene()), (7, reward)):
            self.worker.step(epoch, self.frame, scene, start + seconds)
        self.worker.send.assert_called_once()
        self.worker.step(epoch, self.frame, reward, start + 8)
        self.assertEqual(self.worker.send.call_count, 2)
        self.assertEqual(self.worker.send.call_args.args[1], reward.point)

        self.observe(replace(PREP, stage=(30, 21)))
        self.assertEqual(self.session.stage, (30, 21))
        self.assertEqual(self.worker.transition, "fight")
        self.assertEqual(self.worker.send.call_count, 3)
        self.assertFalse(self.session.tried)

    @patch("toolbox.mainline.Editor")
    @patch("toolbox.mainline.tatafish_guides")
    def test_exact_fourteen_unit_guide_confirms_and_can_be_reused(self, fetch, editor):
        direct = lineup((51, 52, 53, 54), name="51", count=14)
        fetch.return_value = (direct,)
        initial = replace(PREP, stage=(30, 53))
        placed = replace(initial, count=14, full=False)
        edit = editor.return_value
        edit.scan.return_value = set(direct.matching_sprites.values())
        verify = edit.apply.return_value = Mock(return_value=True)
        edit.io.read.return_value = self.frame, placed
        self.worker.portraits.load = Mock()
        self.session.stage = self.session.failed = initial.stage
        self.observe(initial)

        edit.apply.assert_called_once_with(direct, direct.matching_sprites)
        self.assertFalse(self.session.tried.get(initial.stage))
        self.assertEqual(self.worker.status.guide_url, direct.url)
        check = self.worker.send.call_args.args[2]
        self.assertTrue(check(self.frame, placed))
        self.assertFalse(check(self.frame, initial))
        self.assertFalse(check(self.frame, replace(placed, count=13)))
        verify.return_value = False
        self.assertFalse(check(self.frame, placed))

        self.observe(SHORT_LINEUP)
        self.assertEqual(self.session.tried, {initial.stage: {direct.key}})
        confirm = self.worker.send.call_args.args[2]
        self.assertTrue(confirm(self.frame, SHORT_LINEUP))
        self.assertFalse(confirm(self.frame, Scene()))
        self.observe(SHORT_LINEUP)
        self.assertEqual(self.worker.send.call_count, 2)
        self.observe(Scene("battle", initial.stage))
        verify.return_value = True
        edit.io.read.return_value = self.frame, replace(placed, stage=(30, 54))
        self.observe(replace(placed, stage=(30, 54)))
        self.assertEqual(self.session.stage, (30, 54))
        self.assertEqual(self.worker.send.call_count, 3)
        fetch.assert_called_once_with(30, 53)

    def test_existing_short_lineup_prompt_requires_a_fresh_start(self):
        self.observe(SHORT_LINEUP)
        self.worker.send.assert_not_called()
        self.assertFalse(self.worker.enabled.is_set())

    def test_start_button_guard_rechecks_animation_on_the_latest_native_frame(self):
        guide = lineup()
        empty = self.frame
        placed = empty.copy()
        for cell in range(15):
            board_patch(placed, cell)[:] = (50, 120, 210)
        animated = placed.copy()
        board_patch(animated, 8)[:] = (200, 100, 0)
        native = np.repeat(np.repeat(animated, 2, axis=0), 2, axis=1)
        io = Mock(native_frame=None)
        io.read.return_value = empty, replace(PREP, count=0)
        portraits = Mock()
        editor = Editor(io, portraits)
        editor.first_page = Mock(return_value=empty)

        def place_visible(frame, sprites, remaining, verified, omitted, *, page):
            for cell in remaining.values():
                verified[cell] = [board_patch(placed, cell).copy() for _ in range(2)]
            remaining.clear()
            return placed

        editor.place_visible = place_visible
        verify = editor.apply(guide, guide.matching_sprites)
        self.assertFalse(verify(animated))

        def capture():
            self.worker.native_frame = native
            return animated, PREP

        self.worker.capture = Mock(side_effect=capture)
        self.worker.send = Runtime.send.__get__(self.worker)
        taps = []

        def tap(point, cancelled, guard):
            if cancelled() or not guard():
                return False
            taps.append(point)
            return True

        self.device.tap.side_effect = tap
        portraits.identify.return_value = (guide.board[0].family, 30)
        self.worker.start_fight(self.worker.epoch, placed, PREP, verify=verify)
        self.assertFalse(taps)
        self.assertIn("仍未确认站位", self.worker.status.message)
        self.assertEqual(self.worker.capture.call_count, RECOGNITION_ATTEMPTS)

        self.worker.capture.reset_mock()
        self.worker.capture.side_effect = ((animated, replace(PREP, count=None, full=False)),
                                           (animated, PREP), (animated, PREP))
        portraits.identify.side_effect = (None, (guide.board[8].family, 30))
        self.worker.begin()
        self.worker.start_fight(self.worker.epoch, placed, PREP, verify=verify)
        self.assertEqual(len(taps), 1)
        self.assertEqual(self.worker.transition, "fight")
        self.assertEqual(self.worker.capture.call_count, RECOGNITION_ATTEMPTS)
        x, y = BOARD_POINTS[8]
        np.testing.assert_array_equal(portraits.identify.call_args.args[0],
                                      native[(y - 40) * 2:(y + 12) * 2, (x - 25) * 2:(x + 25) * 2])

    @patch("toolbox.mainline.Editor")
    def test_unchanged_guide_board_skips_roster_and_drags_until_a_cell_changes(self, edit):
        guide = lineup(stages=(15, 16, 17))
        self.enterContext(patch("toolbox.mainline.tatafish_guides", return_value=(guide,)))
        self.worker.portraits.load = Mock()
        editor = edit.return_value
        editor.scan.return_value = set(guide.matching_sprites.values())
        empty = self.frame.copy()
        verified = {}
        for cell in range(15):
            board_patch(self.frame, cell)[:] = 30 + cell * 12
            verified[cell] = (board_patch(self.frame, cell).copy(),)
        editor.apply.return_value = lambda frame, native: Editor.complete(empty, verified, frame, 15)
        for stage in (15, 16):
            scene = replace(PREP, stage=(30, stage))
            editor.io.read.return_value = self.frame, scene
            self.worker.fight_with_guide(self.worker.epoch, self.frame, scene)
            self.assertIn(guide.key, self.session.attempt_keys())
        editor.scan.assert_called_once()
        editor.apply.assert_called_once()
        self.worker.portraits.load.assert_called_once()
        guard = self.worker.send.call_args.args[2]
        self.assertTrue(guard(self.frame, scene))
        board_patch(self.frame, 14)[:] = 0
        self.assertFalse(guard(self.frame, scene))

        scene = replace(PREP, stage=(30, 17))
        editor.io.read.return_value = self.frame, scene
        editor.apply.return_value = lambda frame, native: True
        self.worker.fight_with_guide(self.worker.epoch, self.frame, scene)
        self.assertEqual(editor.scan.call_count, 2)
        self.assertEqual(editor.apply.call_count, 2)

    @patch("toolbox.mainline.Editor")
    def test_cached_misses_cannot_rule_out_every_guide_without_rechecking(self, edit):
        guide = lineup()
        families = {unit.family for unit in guide.units}
        missing = {guide.units[0].family, guide.units[1].family}
        self.enterContext(patch("toolbox.mainline.tatafish_guides", return_value=(guide,)))
        self.worker.portraits.load = Mock()
        editor = edit.return_value
        editor.cached_missing = missing
        editor.verify_all = False
        editor.scan.side_effect = (families - missing, families)
        editor.io.read.return_value = self.frame, PREP
        editor.apply.return_value = lambda frame, native: True
        self.worker.fight_with_guide(self.worker.epoch, self.frame, PREP)
        self.assertEqual(editor.scan.call_count, 2)
        self.assertTrue(editor.verify_all)
        self.assertFalse(self.session.unrecognized)
        editor.apply.assert_called_once_with(guide, guide.matching_sprites)
        self.worker.send.assert_called_once()

    @patch("toolbox.mainline.Editor")
    def test_stale_roster_rescans_and_pauses_if_a_guide_unit_is_missing(self, edit):
        guide = lineup()
        families = {unit.family for unit in guide.units}
        lost = {guide.units[-1].family}
        self.enterContext(patch("toolbox.mainline.tatafish_guides", return_value=(guide,)))
        self.enterContext(patch("toolbox.mainline.clashofcritters_guides", return_value=()))
        self.worker.portraits.load = Mock()
        editor = edit.return_value
        editor.scan.side_effect = (families, families - lost)
        editor.apply.side_effect = (RosterChanged(lost), lambda frame, native: True)
        editor.io.read.side_effect = ((self.frame, replace(PREP, count=4, full=False)),
                                      (self.frame, replace(PREP, count=14, full=False)))
        self.worker.fight_with_guide(self.worker.epoch, self.frame, PREP)
        self.assertEqual(editor.scan.call_count, 2)
        self.assertIs(editor.verify_all, True)
        editor.apply.assert_called_once()
        self.assertFalse(self.worker.enabled.is_set())
        self.assertIn(guide.units[-1].family, self.session.unrecognized)
        self.worker.send.assert_not_called()

    @patch("toolbox.mainline.Editor")
    @patch("toolbox.mainline.tatafish_guides")
    def test_no_verified_lineup_skips_placement_and_lists_missing_units(self, fetch, editor):
        fetch.return_value = (lineup(),)
        self.enterContext(patch("toolbox.mainline.clashofcritters_guides", return_value=()))
        self.session.stage = self.session.failed = PREP.stage
        self.worker.portraits.load = Mock()
        edit = editor.return_value
        edit.scan.return_value = {unit.sprite for unit in lineup().units[:-2]}
        self.observe(PREP)
        self.assertFalse(self.worker.enabled.is_set())
        self.assertIn("塔塔 14", self.worker.status.message)
        self.assertEqual(self.worker.status.guide_url, lineup().url)
        edit.apply.assert_not_called()
        self.worker.send.assert_not_called()

    def test_pause_or_disconnect_during_fresh_drag_guard_prevents_dispatch(self):
        for paused in (True, False):
            with self.subTest(paused=paused):
                gate = InputGate()
                gate.set(True)
                runtime = Runtime(Mock(gate=gate))
                runtime.size = (1080, 2400)
                runtime.begin()
                epoch = runtime.epoch

                def capture():
                    if paused:
                        runtime.pause()
                        runtime.begin()
                    else:
                        gate.disconnect()
                    return self.frame, PREP

                runtime.capture = capture
                runtime.device.swipe.side_effect = lambda start, end, cancelled, guard: guard() and not cancelled()
                operator = BoardInput(runtime, epoch, PREP.stage)
                with self.assertRaises(Cancelled):
                    operator.swipe((120, 700), (220, 420), guard=lambda frame, scene: True)
                self.assertFalse(runtime.live(epoch))

    def test_lift_drag_moves_up_before_crossing_to_the_target(self):
        self.worker.send = Runtime.send.__get__(self.worker)
        self.worker.size = SIZE
        self.worker.touch = Mock()
        self.worker.capture = Mock(return_value=(self.frame, PREP))
        with patch.object(self.worker.stop, "wait", return_value=False):
            self.assertTrue(self.worker.send(self.worker.epoch, (355, 784),
                                            lambda frame, scene: scene == PREP, (102, 579), lift=True))
        self.assertEqual([call.args[0] for call in self.worker.touch.aim.call_args_list],
                         [(355, 784), (355, 759), (355, 625), (102, 579)])
        self.worker.touch.release.assert_called_once_with(wait=True)
        self.device.swipe.assert_not_called()

        def pause_on_pickup(point, cancelled, *, move_only=False):
            if move_only:
                self.worker.pause()
            return True

        self.worker.touch.reset_mock()
        self.worker.touch.aim.side_effect = pause_on_pickup
        with patch.object(self.worker.stop, "wait", return_value=False):
            self.assertFalse(self.worker.send(self.worker.epoch, (355, 784),
                                             lambda frame, scene: scene == PREP, (102, 579), lift=True))
        self.assertEqual([call.args[0] for call in self.worker.touch.aim.call_args_list],
                         [(355, 784), (355, 759)])
        self.worker.touch.release.assert_called_once_with(wait=True)

    def test_bulk_clear_rechecks_the_right_button_and_deployed_count(self):
        self.worker.detector = Detector(Mock())
        frame = read_image(ASSETS / "mainline-formation.jpg")
        operator = BoardInput(self.worker, self.worker.epoch, PREP.stage)
        operator.clear(frame, 15)
        _, point, check, _ = self.worker.send.call_args.args
        self.assertEqual(point, (401, 548))
        self.assertTrue(check(frame, PREP))
        self.assertFalse(check(frame, replace(PREP, full=False, count=14)))
        self.assertFalse(check(np.zeros_like(frame), PREP))

    def test_board_read_retries_an_unknown_frame_but_f9_cancels_the_retry(self):
        self.worker.capture = Mock(side_effect=((self.frame, Scene()), (self.frame, PREP)))
        operator = BoardInput(self.worker, self.worker.epoch, PREP.stage)
        self.assertEqual(operator.read()[1], PREP)
        self.assertEqual(self.worker.capture.call_count, 2)

        self.worker.capture = Mock(return_value=(self.frame, Scene()))
        self.worker.retry_recognition = Mock(side_effect=lambda *_: self.worker.pause())
        with self.assertRaises(Cancelled):
            operator.read()
        self.worker.capture.assert_called_once()
        self.worker.send.assert_not_called()

    def test_missing_or_swapped_cell_cannot_pass_final_board_check(self):
        complete = self.frame.copy()
        verified = {}
        for cell in range(15):
            board_patch(complete, cell)[:] = 25 + cell * 12
            verified[cell] = [board_patch(complete, cell).copy()]
        self.assertTrue(Editor.complete(self.frame, verified, complete, 15))
        verified[12].insert(0, np.full_like(verified[12][0], 255))
        self.assertTrue(Editor.complete(self.frame, verified, complete, 15))
        board_patch(complete, 12)[:] = 0
        self.assertFalse(Editor.complete(self.frame, verified, complete, 15))
        board_patch(complete, 12)[:] = 52
        self.assertFalse(Editor.complete(self.frame, verified, complete, 15))


class ScreenTests(unittest.TestCase):
    def test_templates_read_real_formation_and_battle_badges_without_ocr(self):
        detector = Detector(Mock(read=Mock(return_value=["", "", ""])))
        for sample, expected in (("formation", (30, 15)), ("boss-formation", (30, 60)),
                                 ("battle", (30, 15)), ("boss", (30, 20)), ("report-entry", (37, 70))):
            with self.subTest(sample=sample):
                scene = detector.read(read_image(ASSETS / f"mainline-{sample}.jpg"))
                self.assertEqual(scene.stage, expected)
                self.assertEqual(scene.reading.template, expected)
                self.assertIsNone(scene.reading.ocr)
        gray = np.zeros((960, 432), np.uint8)
        gray[7:39, 163:243] = cv2.cvtColor(read_image(ASSETS / "mainline-stage-49-5.png"), cv2.COLOR_BGR2GRAY)
        detector.ocr.read.return_value = ["49_5"] * 3
        self.assertEqual(detector.stage(gray, fight=True), (49, 5))
        gray[16:30, 180:190] = 0
        self.assertIsNone(detector.stage(gray, fight=True))
        detector.ocr.read.return_value = ["9-5"] * 3
        self.assertIsNone(detector.stage(gray, fight=True))

    def test_ocr_fallback_requires_consensus_and_valid_stage_number(self):
        detector = Detector(Mock())
        gray = cv2.cvtColor(read_image(ASSETS / "mainline-formation.jpg"), cv2.COLOR_BGR2GRAY)
        detector.templates.pop("stage-digits")
        for votes, expected in ((["30-15", "30-15", ""], (30, 15)), (["30-15", "30-16", ""], None),
                                (["30-81"] * 3, None), (["30-0"] * 3, None)):
            with self.subTest(votes=votes):
                detector.ocr.read.return_value = votes
                self.assertEqual(detector.stage(gray), expected)

    def test_report_entry_exists_on_formation_and_not_the_statistics_button_on_defeat(self):
        ocr = Mock(read=Mock(side_effect=[["37-70"] * 3, ["15/15"] * 2]))
        detector = Detector(ocr)
        entry = detector.read(read_image(ASSETS / "mainline-report-entry.jpg"))
        self.assertEqual((entry.kind, entry.stage, entry.report_point), ("formation", (37, 70), (40, 586)))
        self.assertEqual(detector.read(read_image(ASSETS / "mainline-defeat.jpg")), DEFEAT)
        self.assertEqual(detector.read(read_image(ASSETS / "mainline-report-timeout.jpg")),
                         Scene("defeat-report", point=(215, 931)))

    def test_failure_report_checks_header_board_close_and_red_column_stripes(self):
        detector = Detector(Mock())
        screen = read_image(ASSETS / "mainline-defeat-report.jpg")
        scene = detector.read(screen)
        self.assertEqual(scene, Scene("defeat-report", point=(215, 931), failed_columns=(4,)))
        multiple = screen.copy()
        multiple[308:613, 116:176] = screen[308:613, 323:383]
        self.assertEqual(detector.read(multiple).failed_columns, (1, 4))
        unconfirmed = screen.copy()
        unconfirmed[308:613, 324:330] = 225
        self.assertEqual(detector.read(unconfirmed).kind, "defeat-report")
        self.assertEqual(detector.read(unconfirmed).failed_columns, ())
        for area in (np.s_[198:250, 120:311], np.s_[917:946, 202:228], np.s_[302:615, 34:39]):
            obscured = screen.copy()
            obscured[area] = 0
            self.assertNotEqual(detector.read(obscured).kind, "defeat-report")

    def test_stage_checks_the_sloping_seven_even_when_both_gray_crops_read_one(self):
        # Thresholded 37-6 badge from the 432 x 960 MuMu frame.
        rows = (
            ".#####...########............####.",
            ".######..########..........#######",
            ".....##......####..........###....",
            ".....##......###..........###.....",
            "....###......###..........###.##..",
            "..####......###...........########",
            "..#####.....###...........####.###",
            ".....###....##.....#####..###...##",
            ".....###...###............###...##",
            ".....###...###............###..###",
            "#######...###..............#######",
            ".#####....###...............#####.",
        )
        badge = np.array([[255 if c == "#" else 0 for c in row] for row in rows], np.uint8)
        detector = Detector(Mock())
        for fight, left in ((False, 151), (True, 165)):
            with self.subTest(fight=fight):
                gray = np.zeros((960, 432), np.uint8)
                gray[17:29, left + 19:left + 19 + badge.shape[1]] = badge
                detector.ocr.read.return_value = ["31-6", "37-6", "31-6"]
                self.assertEqual(detector.stage(gray, fight=fight), (37, 6))
                detector.ocr.read.return_value = ["31-6"] * 3
                self.assertEqual(detector.stage(gray, fight=fight), (37, 6))

    def test_stage_preserves_a_vertical_one_in_the_stage_number(self):
        gray = cv2.cvtColor(read_image(ASSETS / "mainline-formation.jpg"), cv2.COLOR_BGR2GRAY)
        detector = Detector(Mock(read=Mock(return_value=["30-75", "30-15", "30-75"])))
        self.assertEqual(detector.stage(gray), (30, 15))

    def test_stage_needs_two_matching_crops_and_distinguishes_seven_from_one(self):
        gray = np.zeros((960, 432), np.uint8)
        gray[15:26, 188:193] = 220
        detector = Detector(Mock())
        for readings, expected in ((["31-3", "37-3", "37–3"], (37, 3)),
                                   (["46—75", "46-75", "46—75"], (46, 75)),
                                   (["46－75", "46‐75", ""], (46, 75)),
                                   (["46—75", "46-15", ""], None),
                                   (["46/75", "46-75", "46/75"], None),
                                   (["31-3", "37-3", "31-3"], (31, 3)),
                                   (["31-3", "37-3", ""], None),
                                   (["37-3", "", ""], None)):
            with self.subTest(readings=readings):
                detector.ocr.read.return_value = readings
                self.assertEqual(detector.stage(gray), expected)
        original, binary, padded = [crop for _, crop in detector.ocr.read.call_args.args[0]]
        self.assertEqual(original.shape, (28, 76))
        self.assertEqual(set(np.unique(binary)), {0, 255})
        self.assertEqual(padded.shape, (32, 80))

    def test_stage_recovers_a_missing_dash_only_when_all_three_crops_agree(self):
        # MuMu 44-25: only the binary crop retained the dash in Windows OCR.
        gray = np.zeros((960, 432), np.uint8)
        detector = Detector(Mock())
        for readings, expected in ((["44 25", "44-25", "44 25"], (44, 25)),
                                   (["49-5", "49_5", "49 _ 5"], (49, 5)),
                                   (["49_5", "49-5", "49 5"], (49, 5)),
                                   (["49_5", "49_5", "49_5"], None),
                                   (["49-4", "49_5", "49_5"], None),
                                   (["49-5", "49_5", ""], None),
                                   (["44 25", "44 25", "44 25"], None),
                                   (["44 25", "44-25", "44 26"], None),
                                   (["44 25", "44-25", "44-26"], None),
                                   (["4425", "44-25", "4425"], None),
                                   (["44 25", "44-25", ""], None)):
            with self.subTest(readings=readings):
                detector.ocr.read.return_value = readings
                self.assertEqual(detector.stage(gray), expected)

    def test_uses_both_home_controls_to_recognize_the_battle_entry(self):
        detector = Detector(Mock())
        frame = read_image(ASSETS / "mainline-home.jpg")
        self.assertEqual(detector.read(frame), Scene("home", point=(44, 921)))
        frame[865:960, 76:184] = 0
        self.assertEqual(detector.read(frame), Scene())

    def test_distinguishes_boss_formation_from_ordinary_formation(self):
        detector = Detector(Mock(read=Mock(side_effect=[["30-60"] * 3, ["14/15", ""],
                                                        ["30-15"] * 3, ["15/15", ""]])))
        boss = detector.read(read_image(ASSETS / "mainline-boss-formation.jpg"))
        self.assertEqual(boss, Scene("formation", (30, 60), (339, 914), count=14, boss=True))
        self.assertEqual(detector.read(read_image(ASSETS / "mainline-formation.jpg")), PREP)

    def test_map_recognizes_the_retry_button(self):
        detector = Detector(Mock())
        frame = read_image(ASSETS / "mainline-map-retry.jpg")
        self.assertEqual(detector.read(frame), Scene("map", point=(215, 868), map_retry=True))

    def test_final_stage_map_without_reward_heading_uses_label_and_close(self):
        detector = Detector(Mock())
        for file, point, retry in (("map-retry", (215, 868), True), ("map", (214, 868), False),
                                   ("map-after-milestone", (213, 869), False)):
            with self.subTest(file=file):
                frame = read_image(ASSETS / f"mainline-{file}.jpg")
                # At 34-80 the rewards sit by the boss and the map art changes behind the icon.
                frame[40:78, 148:286] = 0
                frame[737:799, 330:430] = 255
                self.assertEqual(detector.read(frame), Scene("map", point=point, map_retry=retry))
                for region in (np.s_[908:955, 190:242], np.s_[799:830, 330:430]):
                    hidden = frame.copy()
                    hidden[region] = 0
                    self.assertEqual(detector.read(hidden), Scene())
                frame[839:895, 141:290] = 0
                self.assertEqual(detector.read(frame), Scene("map"))

    def test_short_lineup_prompt_confirms_only_one_missing_critter(self):
        frame = read_image(ASSETS / "mainline-short-lineup.jpg")
        ocr = Mock(read=Mock(return_value=["还可以上阵 1 只塔塔 是否仍要继续？"]))
        detector = Detector(ocr)
        self.assertEqual(detector.read(frame), SHORT_LINEUP)
        ocr.read.return_value = ["还可以上阵 2 只塔塔 是否仍要继续？"]
        self.assertEqual(detector.read(frame), Scene())

    def test_mainline_screens_from_mumu_capture(self):
        detector = Detector(Mock(read=Mock(side_effect=lambda crops: ["30-15"] * 3 if len(crops) == 3
                                           else ["15/15", ""])))
        for name, kind in (("formation", "formation"), ("battle", "battle"), ("boss", "battle"),
                           ("map", "map"), ("defeat", "defeat")):
            with self.subTest(name=name):
                image = read_image(ASSETS / f"mainline-{name}.jpg")
                self.assertEqual(image.shape[1::-1], SIZE)
                self.assertEqual(detector.read(image).kind, kind)
        self.assertTrue(detector.read(read_image(ASSETS / "mainline-formation.jpg")).full)
        detector.ocr.read.side_effect = [["30-20"] * 3, ["14/15", ""]]
        partial = detector.read(read_image(ASSETS / "mainline-partial.jpg"))
        self.assertEqual(partial.count, 14)
        self.assertFalse(partial.full)
        self.assertEqual(detector.read(np.zeros((960, 432, 3), np.uint8)).kind, "unknown")

    def test_deployed_count_uses_digits_and_rejects_conflicting_reads(self):
        frame = read_image(ASSETS / "mainline-formation.jpg")
        detector = Detector(Mock())
        detector.ocr.read.side_effect = [["30-15"] * 3, ["13/15", ""]]
        scene = detector.read(frame)
        self.assertEqual(scene.count, 13)
        self.assertFalse(scene.full)
        detector.ocr.read.side_effect = [["30-15"] * 3, ["13/15", "15/15"]]
        scene = detector.read(frame)
        self.assertIsNone(scene.count)
        self.assertFalse(scene.full)

    def test_victory_requires_both_title_and_next_stage_control(self):
        image = np.zeros((960, 432, 3), np.uint8)
        ocr = Mock()
        detector = Detector(ocr)
        ocr.read_lines.return_value = [[("挑战成功", (0, 0, 80, 20))], [("下一关", (80, 60, 50, 20))]]
        self.assertEqual(detector.victory(image), Scene("victory", point=(156, 865)))
        ocr.read_lines.return_value[1][0] = ("去升级", (80, 60, 50, 20))
        self.assertEqual(detector.victory(image), Scene())

    def test_boss_victory_requires_the_right_continue_button(self):
        frame = read_image(ASSETS / "mainline-boss-victory.jpg")
        detector = Detector(Mock(read_lines=Mock(return_value=([], []))))
        self.assertEqual(detector.victory(frame), Scene("victory", point=(339, 906)))
        frame[879:934, 297:381] = 0
        self.assertEqual(detector.victory(frame), Scene())

    def test_milestone_distinguishes_unlock_reward_animation_and_close(self):
        detector = Detector(Mock(read=Mock(return_value=["解 锁 ！", ""])))
        def screen(name):
            return read_image(ASSETS / f"mainline-{name}.jpg")

        waiting = screen("milestone")
        self.assertEqual(detector.read(waiting), Scene("unlock", point=(331, 648)))
        self.assertEqual(detector.read(screen("milestone-animation")), Scene())
        self.assertEqual(detector.read(screen("milestone-unlocked")), Scene("milestone", point=(215, 931)))
        self.assertEqual(detector.read(screen("map-after-milestone")), Scene("map", point=(213, 869)))
        detector.ocr.read.return_value = ["即将解锁", ""]
        self.assertEqual(detector.read(waiting), Scene())


class FormationTests(unittest.TestCase):
    @patch("toolbox.mainline_formation.family_by_sprite", return_value={"one": "one", "two": "two"})
    def test_first_scan_indexes_later_pages_for_a_different_guide(self, catalog):
        first = read_image(ASSETS / "mainline-formation.jpg")
        second = np.roll(first, -100, axis=1)
        moved = second.copy()
        one = Card("one", (114, 705), False)
        two = Card("two", (185, 705), False)
        io = Mock(native_frame=None)
        io.read.return_value = first, replace(PREP, count=0)
        portraits = Mock()
        portraits.cards.side_effect = ({"one": one}, {"two": two})
        editor = Editor(io, portraits)
        editor.scroll = Mock(side_effect=[first, second, second])
        self.assertEqual(editor.scan({"one": "one"}), {"one"})
        portraits.load.assert_called_once_with(catalog.return_value, cached_only=True)
        self.assertEqual(editor.roster.pages[1].cards["two"][0].point, two.point)

        guide = replace(lineup(), board=(Unit("two", "第二只", "T3"),) + (None,) * 24)
        next_stage = replace(PREP, stage=(30, 16), count=0)
        io.read.return_value = first, next_stage
        editor = Editor(io, portraits, editor.roster)
        editor.scroll = Mock(side_effect=[first, first, second])
        editor.place = Mock(return_value=(second, []))
        editor.complete = Mock(return_value=True)
        portraits.cards.reset_mock(side_effect=True)
        self.assertEqual(editor.scan(guide.matching_sprites), {"two"})
        editor.apply(guide, guide.matching_sprites)
        self.assertEqual(editor.place.call_args.args[1], two)
        portraits.cards.assert_not_called()

        card_patch(moved, two.point)[:] = 255 - card_patch(moved, two.point)
        latest = Card("two", (256, 705), False)
        editor.scroll = Mock(side_effect=[first, first, moved])
        portraits.cards.return_value = {"two": latest}
        editor.apply(guide, guide.matching_sprites)
        self.assertEqual(editor.place.call_args.args[1], latest)
        self.assertEqual(portraits.cards.call_count, 1)

    def test_final_recheck_recognizes_only_the_uncertain_cell_in_a_fresh_native_frame(self):
        guide = lineup()
        empty = np.zeros((960, 432, 3), np.uint8)
        frame = empty.copy()
        verified = {}
        for cell in range(15):
            board_patch(frame, cell)[:] = (50, 120, 210)
            verified[cell] = [board_patch(frame, cell).copy()]
        cell = 8
        verified[cell][0][:] = (200, 100, 0)
        native = np.repeat(np.repeat(frame, 2, axis=0), 2, axis=1)
        io = Mock(native_frame=native)
        io.read.return_value = frame, PREP
        portraits = Mock()
        portraits.identify.side_effect = (None, (guide.board[cell].family, 23))
        editor = Editor(io, portraits)
        self.assertFalse(editor.complete(empty, verified, frame, 15))
        editor.recheck_board(empty, verified, guide, guide.matching_sprites)
        self.assertTrue(editor.complete(empty, verified, frame, 15))
        self.assertEqual(io.read.call_count, 2)
        self.assertEqual(portraits.identify.call_count, 2)
        x, y = BOARD_POINTS[cell]
        np.testing.assert_array_equal(portraits.identify.call_args.args[0],
                                      native[(y - 40) * 2:(y + 12) * 2, (x - 25) * 2:(x + 25) * 2])
        io.swipe.assert_not_called()

        verified[cell].pop()
        portraits.identify.side_effect = None
        portraits.identify.return_value = (guide.board[0].family, 40)
        with self.assertRaisesRegex(FormationError, "2行4列"):
            editor.recheck_board(empty, verified, guide, guide.matching_sprites)
        self.assertFalse(editor.complete(empty, verified, frame, 15))
        io.read.return_value = frame, replace(PREP, count=14, full=False)
        portraits.identify.reset_mock()
        with self.assertRaisesRegex(FormationError, "15/15"):
            editor.recheck_board(empty, verified, guide, guide.matching_sprites)
        portraits.identify.assert_not_called()

    def test_complete_scan_reuses_a_miss_until_its_reference_or_roster_changes(self):
        frame = read_image(ASSETS / "mainline-formation.jpg")
        io = Mock(native_frame=None)
        io.read.return_value = frame, replace(PREP, count=0)
        portraits = Portraits()
        portraits.cards = Mock(return_value={"one": Card("one", (43, 705), False)})
        sprites = {"one": "one", "two": "two"}
        editor = Editor(io, portraits)
        editor.scroll = Mock(return_value=frame)
        self.assertEqual(editor.scan(sprites), {"one"})
        for _ in range(2):
            editor = Editor(io, portraits, editor.roster)
            editor.scroll = Mock(return_value=frame)
            self.assertEqual(editor.scan(sprites), {"one"})
            editor.scroll.assert_not_called()
        self.assertEqual(portraits.cards.call_count, 2)
        self.assertIn("缓存", io.report.call_args.args[-1])

        portraits.references["two"] = (None, object())
        self.assertEqual(editor.scan(sprites), {"one"})
        self.assertEqual(portraits.cards.call_count, 3)
        changed = np.roll(frame, 71, axis=1)
        changed[:, :83] = frame[:, :83]
        io.read.return_value = changed, replace(PREP, count=0)
        editor.scroll.return_value = changed
        portraits.cards.return_value = {**portraits.cards.return_value, "two": Card("two", (114, 705), False)}
        self.assertEqual(editor.scan(sprites), {"one", "two"})
        self.assertEqual(portraits.cards.call_count, 4)

    def test_cached_short_lineup_is_reconsidered_if_the_omitted_card_appears(self):
        guide = lineup()
        short = replace(guide, board=(None,) + guide.board[1:])
        missing = guide.board[0].family
        frame = read_image(ASSETS / "mainline-formation.jpg")
        io = Mock(native_frame=None)
        io.read.return_value = frame, replace(PREP, count=0)
        portraits = Portraits()
        portraits.cards = Mock(return_value={missing: Card(missing, (43, 705), False)})
        sprites = guide.matching_sprites
        roster = RosterCache(frame, {u.family for u in short.units}, {portraits.query_key(sprites): {missing}})
        editor = Editor(io, portraits, roster)
        self.assertEqual(editor.scan(sprites), {u.family for u in short.units})
        with self.assertRaises(RosterChanged):
            editor.apply(short, sprites)
        self.assertEqual([call.args for call in io.swipe.call_args_list], [LEFT, LEFT])
        self.assertFalse(roster.missing_by_query)

    def test_next_stage_skips_roster_scan_and_refreshes_if_a_hidden_unit_disappeared(self):
        guide = lineup()
        sprites = guide.matching_sprites
        families = set(sprites.values())
        first = read_image(ASSETS / "mainline-formation.jpg")
        second = np.roll(first, 142, axis=1)
        io = Mock(native_frame=None)
        io.read.return_value = first, replace(PREP, count=0, full=False)
        portraits = Mock()
        last = guide.units[-1].family
        front = {family: Card(family, (43, 705), False) for family in families - {last}}
        portraits.cards.side_effect = [front, front, {last: Card(last, (114, 705), False)}]
        roster = RosterCache()
        editor = Editor(io, portraits, roster)
        editor.scroll = Mock(side_effect=[first, second, second])
        self.assertEqual(editor.scan(sprites), families)

        fresh = first.copy()
        board_patch(fresh, 0)[:] = 0
        io.read.return_value = fresh, replace(PREP, stage=(30, 16), count=0, full=False)
        editor = Editor(io, portraits, roster)
        editor.scroll = Mock(return_value=fresh)
        portraits.cards.reset_mock(side_effect=True)
        self.assertEqual(editor.scan(sprites), families)
        portraits.cards.assert_not_called()
        editor.scroll.assert_not_called()

        portraits.cards.return_value = {}
        editor.place = Mock(return_value=(fresh, []))
        with self.assertRaises(RosterChanged):
            editor.apply(guide, sprites)
        self.assertEqual(editor.place.call_count, len(families) - 1)
        portraits.cards.return_value = front
        self.assertEqual(editor.scan(sprites), families - {last})
        self.assertFalse(editor.reused_roster)

    def test_changed_start_of_roster_invalidates_previous_families(self):
        first = read_image(ASSETS / "mainline-formation.jpg")
        changed = np.roll(first, 71, axis=1)
        changed[:, :83] = first[:, :83]
        roster = RosterCache(first, {"old"})
        io = Mock(native_frame=None)
        io.read.return_value = changed, replace(PREP, count=0, full=False)
        portraits = Mock()
        portraits.cards.return_value = {}
        editor = Editor(io, portraits, roster)
        editor.scroll = Mock(return_value=changed)
        self.assertEqual(editor.scan({"old": "old"}), set())
        self.assertEqual(portraits.cards.call_count, 2)
        self.assertFalse(roster.families)

    def test_changed_guide_stops_preflight_as_soon_as_its_new_unit_is_found(self):
        frame = read_image(ASSETS / "mainline-formation.jpg")
        roster = RosterCache(frame.copy(), {"known"})
        io = Mock(native_frame=None)
        io.read.return_value = frame, replace(PREP, count=0, full=False)
        portraits = Mock()
        portraits.cards.return_value = {"new": Card("new", (43, 705), False)}
        editor = Editor(io, portraits, roster)
        editor.scroll = Mock()
        self.assertEqual(editor.scan({"one": "known", "two": "new"}), {"known", "new"})
        self.assertTrue(editor.reused_roster)
        portraits.cards.assert_called_once()
        editor.scroll.assert_not_called()

    def test_unchanged_roster_reuses_matches_and_only_rechecks_a_changed_native_portrait(self):
        frame = read_image(ASSETS / "mainline-formation.jpg")
        native = np.repeat(np.repeat(frame, 3, axis=0), 3, axis=1)
        first = native[681 * 3:731 * 3, 16 * 3:72 * 3]
        portraits = Portraits()
        portraits.references["first"] = portraits.features(cv2.cvtColor(first, cv2.COLOR_BGR2GRAY))
        sprites = {"first": "first"}
        with patch.object(portraits, "score_sprites", wraps=portraits.score_sprites) as match:
            cards = portraits.cards(frame, sprites, native)
            self.assertEqual(cards["first"].point, (43, 705))
            initial_calls = match.call_count
            self.assertGreater(initial_calls, 1)

            board_patch(frame, 0)[:] = 0
            self.assertEqual(portraits.cards(frame, sprites, native.copy()), cards)
            self.assertEqual(match.call_count, initial_calls)

            first[:] = 0
            self.assertEqual(portraits.cards(frame, sprites, native), {})
            self.assertEqual(match.call_count, initial_calls + 1)

    def test_same_portrait_checks_newly_loaded_sprites_and_ranks_only_the_requested_ones(self):
        image = np.random.default_rng(21).integers(0, 256, (120, 120, 3), dtype=np.uint8)
        portraits = Portraits()
        reference = portraits.features(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        portraits.references["one"] = reference
        with patch.object(portraits, "score_sprites", wraps=portraits.score_sprites) as match:
            first, = portraits.matches(image, ("one", "two"))
            self.assertEqual(first[1], "one")
            portraits.references["two"] = reference
            rival = (first[0], "two")
            self.assertEqual(portraits.matches(image, ("one", "two")), [rival, first])
            self.assertEqual(portraits.matches(image, ("two",)), [rival])
            self.assertEqual([call.args[1] for call in match.call_args_list], [["one"], ["two"]])

    def test_dark_line_inside_card_uses_neighbor_to_confirm_borders(self):
        frame = read_image(ASSETS / "mainline-formation.jpg")
        frame[753:816, 101:103] = 0
        portrait = frame[760:810, 87:143].copy()
        portraits = Portraits()
        portraits.matches = Mock(side_effect=lambda crop, sprites: [(24, "bubbit")]
                                  if np.array_equal(crop, portrait) else [])
        for neighbors in (True, False):
            with self.subTest(neighbors=neighbors):
                if not neighbors:
                    frame[746:825, :83] = 255
                    frame[746:825, 147:] = 255
                card = portraits.cards(frame, {"bubbit": "droppit"}).get("droppit")
                self.assertEqual(card.point if card else None, (114, 784) if neighbors else None)

    def test_last_full_card_at_right_stop_is_included_before_the_fade(self):
        # 50-20: the last card (Wobbler) spans x=337..399. The second row adds an internal line.
        for right in (398, 399, 400):
            with self.subTest(right=right):
                gray = np.full((960, 432), 255, np.uint8)
                gray[674:816, [265, 327, 337, right]] = 0
                gray[753:816, 365] = 0
                expected = [(265, 327)]
                if right <= 399:
                    expected.append((337, right))
                self.assertEqual(rack_card_spans(gray, 667), expected)
                self.assertEqual(rack_card_spans(gray, 746), expected)

    def test_faded_edge_card_is_read_on_the_overlapping_page(self):
        frame = read_image(ASSETS / "mainline-formation.jpg")
        first_card = frame[681:731, 16:72]
        faded = frame.copy()
        faded[674:737, :16] = 255
        shifted = np.roll(frame, 71, axis=1)
        portraits = Portraits()
        portraits.matches = Mock(side_effect=lambda crop, sprites: [(24, "surgehoof")]
                                 if np.array_equal(crop, first_card) else [])
        sprites = {"surgehoof": "zapuni"}
        io = Mock(native_frame=None)
        io.read.return_value = faded, replace(PREP, count=0, full=False)
        editor = Editor(io, portraits)
        editor.first_page = Mock(return_value=faded)
        editor.scroll = Mock(return_value=shifted)
        self.assertEqual(editor.scan(sprites), {"zapuni"})
        self.assertEqual([call.args for call in editor.scroll.call_args_list], [(RIGHT,), (RIGHT,)])
        io.clear.assert_not_called()

    def test_placement_rewinds_even_with_cached_first_page_and_checks_alignment(self):
        first = read_image(ASSETS / "mainline-formation.jpg")
        for shift in (0, -6, -14):
            with self.subTest(shift=shift):
                start = np.roll(first, shift, axis=1)
                editor = Editor(Mock(), Mock(), RosterCache(start.copy()))
                frames = [first, first] if shift == 0 else [start, first, first, first]
                editor.scroll = Mock(side_effect=frames)
                self.assertIs(editor.first_page(start, for_placement=True), first)
                self.assertEqual([c.args for c in editor.scroll.call_args_list], [(LEFT,)] * len(frames))

        io, portraits = Mock(), Mock()
        io.read.return_value = start, replace(PREP, count=0)
        editor = Editor(io, portraits, RosterCache(start.copy()))
        editor.scroll = Mock(return_value=start)
        with self.assertRaisesRegex(FormationError, "最左端"):
            editor.apply(lineup(), lineup().matching_sprites)
        portraits.cards.assert_not_called()
        io.swipe.assert_not_called()

    def test_placement_revisits_first_page_once_to_fill_last_two_cells(self):
        first = read_image(ASSETS / "mainline-formation.jpg")
        last = np.roll(first, -100, axis=1)
        guide = lineup()
        io, portraits = Mock(), Mock()
        io.read.return_value = first, replace(PREP, count=0)
        editor = Editor(io, portraits)
        editor.scroll = Mock(side_effect=[first, first, last, last, first, first, first])
        placed = []

        def cards(frame, sprites, native):
            if frame is first:
                units = guide.units[:2] if len(placed) >= 13 else ()
            else:
                units = guide.units[2:]
            return {u.family: Card(u.family, (43, 705), False) for u in units}

        def place(frame, card, cell, count, sprites):
            self.assertEqual(count, len(placed))
            self.assertEqual(card.family, guide.board[cell].family)
            placed.append(cell)
            return frame, []

        portraits.cards.side_effect = cards
        editor.place = place
        editor.complete = Mock(return_value=True)
        editor.apply(guide, guide.matching_sprites)
        self.assertEqual(placed, [*range(2, 15), 0, 1])
        self.assertEqual([c.args[0] for c in editor.scroll.call_args_list],
                         [LEFT, LEFT, RIGHT, RIGHT, LEFT, LEFT, LEFT])
        io.clear.assert_not_called()

    def test_aligned_page_with_different_cards_cannot_start_placement(self):
        first = read_image(ASSETS / "mainline-formation.jpg")
        other = first.copy()
        other[692:728, 18:70] = 255 - first[692:728, 18:70]
        io, portraits = Mock(), Mock()
        io.read.return_value = other, replace(PREP, count=0)
        editor = Editor(io, portraits, RosterCache(first))
        editor.scroll = Mock(return_value=other)
        with self.assertRaisesRegex(FormationError, "首屏"):
            editor.apply(lineup(), lineup().matching_sprites)
        portraits.cards.assert_not_called()
        io.swipe.assert_not_called()
        self.assertIsNone(editor.roster.first)

    def test_scroll_waits_for_the_roster_to_stop(self):
        frame = read_image(ASSETS / "mainline-formation.jpg")
        moving = np.roll(frame, 33, axis=1)
        io = Mock()
        editor = Editor(io, Mock())
        io.read.side_effect = [(moving, PREP), (frame, PREP), (frame, PREP)]
        self.assertIs(editor.scroll(RIGHT), frame)
        self.assertEqual(io.read.call_count, 3)
        io.swipe.assert_called_once()

    def test_close_scores_for_one_family_keep_the_card_but_another_family_is_ambiguous(self):
        frame = read_image(ASSETS / "mainline-formation.jpg")
        portraits = Portraits()
        sprites = {"solaflora": "buddi", "heliabloom": "buddi", "charflutter": "ashlarva"}
        portraits.matches = Mock(return_value=[(24, "heliabloom"), (23, "solaflora"), (15, "charflutter")])
        self.assertEqual(set(portraits.cards(frame, sprites)), {"buddi"})
        portraits.matches.return_value = [(24, "heliabloom"), (23, "solaflora"), (22, "charflutter")]
        self.assertEqual(portraits.cards(frame, sprites), {})

    @patch("toolbox.mainline_formation.card_selected", return_value=True)
    def test_places_the_guide_size_and_checks_each_target(self, selected):
        for size, wrong_target in product((14, 15), (False, True)):
            with self.subTest(size=size, wrong_target=wrong_target):
                selected.side_effect = cycle((False, True, True))
                grass = (108, 200, 163)
                frame = np.empty((960, 432, 3), np.uint8)
                frame[:] = grass
                frame[667:825] = read_image(ASSETS / "mainline-formation.jpg")[667:825]
                count = 15
                deployed = set(range(10, 25))
                for cell in deployed:
                    board_patch(frame, cell)[:] = 60 + cell * 5
                io = Mock()
                portraits = Mock()
                portraits.cards.side_effect = lambda image, sprites, native: {
                    family: Card(family, (155, 705), False) for family in guide.matching_sprites.values()
                    if family not in placed}
                placed = set()

                def read():
                    return frame.copy(), replace(PREP, count=count, full=count == 15)

                def clear(image, previous_count):
                    nonlocal count
                    self.assertEqual(previous_count, 15)
                    np.testing.assert_array_equal(image, frame)
                    for cell in deployed:
                        board_patch(frame, cell)[:] = grass
                    deployed.clear()
                    count = 0

                def swipe(start, end, *, guard):
                    nonlocal count
                    image, scene = read()
                    self.assertTrue(guard(image, scene))
                    if end in BOARD_POINTS:
                        target = BOARD_POINTS.index(end) + int(wrong_target)
                        board_patch(frame, target)[:] = 50 + count * 10
                        placed.add(f"unit-{count}")
                        count += 1

                io.read.side_effect = read
                io.clear.side_effect = clear
                io.swipe.side_effect = swipe
                editor = Editor(io, portraits)
                guide = lineup(count=size)
                self.assertEqual(editor.scan(guide.matching_sprites), set(guide.matching_sprites.values()))
                self.assertEqual(count, 0)
                if wrong_target:
                    with self.assertRaises(FormationError):
                        editor.apply(guide, guide.matching_sprites)
                    self.assertEqual(count, 1)
                else:
                    verify = editor.apply(guide, guide.matching_sprites)
                    self.assertEqual(count, size)
                    self.assertTrue(verify(frame.copy()))
                    self.assertFalse(deployed)
                    self.assertGreaterEqual(selected.call_count, size)
                    for cell in range(size, 25):
                        self.assertTrue(np.all(board_patch(frame, cell) == grass))
                io.clear.assert_called_once()

    def test_scan_waits_for_zero_before_swiping_or_matching_cards(self):
        frame = np.zeros((960, 432, 3), np.uint8)
        io = Mock()
        io.read.side_effect = [(frame, PREP)] + [(frame, replace(PREP, full=False, count=1))] * RECOGNITION_ATTEMPTS
        portraits = Mock()
        with self.assertRaisesRegex(FormationError, "0/15"):
            Editor(io, portraits).scan(lineup().matching_sprites)
        io.clear.assert_called_once()
        io.swipe.assert_not_called()
        portraits.cards.assert_not_called()

    @patch("toolbox.mainline_formation.card_selected", return_value=True)
    def test_placed_unit_is_reread_without_resending_the_drag(self, selected):
        empty = np.zeros((960, 432, 3), np.uint8)
        placed = empty.copy()
        board_patch(placed, 0)[:] = 180
        before = replace(PREP, count=0, full=False)
        after = replace(PREP, count=1, full=False)
        io = Mock()
        io.read.side_effect = ((empty, before), (placed, after), (placed, replace(after, count=None)),
                               (placed, after))
        editor = Editor(io, Mock())
        frame, samples = editor.place(empty, Card("one", (43, 705), False), 0, 0, {"one": "one"})
        self.assertIs(frame, placed)
        self.assertEqual(len(samples), 2)
        self.assertEqual(io.retry_recognition.call_count, 2)
        io.swipe.assert_called_once()

    @patch("toolbox.mainline_formation.card_selected", return_value=False)
    def test_drag_confirmation_uses_the_board_if_the_source_check_is_gone(self, selected):
        before = np.zeros((960, 432, 3), np.uint8)
        after = before.copy()
        cell = 8
        board_patch(after, cell)[:] = 180
        native = np.repeat(np.repeat(after, 2, axis=0), 2, axis=1)
        io = Mock(native_frame=native)
        portraits = Mock()
        editor = Editor(io, portraits)
        card = Card("one", (43, 705), False)
        sprites = {"one": "one", "two": "two"}
        scene = replace(PREP, count=7, full=False)
        io.read.return_value = after, scene
        portraits.identify.return_value = card.family, 30

        self.assertIs(editor.place(before, card, cell, 6, sprites)[0], after)
        io.swipe.assert_called_once()
        io.retry_recognition.assert_not_called()
        x, y = BOARD_POINTS[cell]
        patch, requested = portraits.identify.call_args.args
        self.assertEqual(requested, sprites)
        np.testing.assert_array_equal(patch, native[(y - 40) * 2:(y + 12) * 2, (x - 25) * 2:(x + 25) * 2])

        io.swipe.reset_mock()
        portraits.identify.return_value = "two", 30
        with self.assertRaisesRegex(FormationError, "第 2 行第 4 列"):
            editor.place(before, card, cell, 6, sprites)
        io.swipe.assert_called_once()
        io.lift_drag.assert_not_called()

    @patch("toolbox.mainline_formation.card_selected", return_value=False)
    def test_unapplied_drag_relocates_the_card_and_tries_once_with_a_lift(self, selected):
        before = np.zeros((960, 432, 3), np.uint8)
        moved = before.copy()
        moved[667:825] = 45
        placed = moved.copy()
        cell = 20
        board_patch(placed, cell)[:] = 180
        io = Mock(native_frame=placed)
        portraits = Mock()
        editor = Editor(io, portraits)
        old_card = Card("taptail", (355, 784), False)
        new_card = Card("taptail", (212, 784), False)
        expected = replace(PREP, count=8, full=False)
        stopped = replace(expected, count=7)
        io.read.side_effect = [(moved, stopped)] * RECOGNITION_ATTEMPTS + [(placed, expected)] * 2
        portraits.cards.side_effect = ({}, {"taptail": new_card})
        portraits.identify.return_value = ("taptail", 30)
        editor.first_page = Mock(return_value=moved)

        fresh, _ = editor.place(before, old_card, cell, 7, {"taptail": "taptail"})
        self.assertIs(fresh, placed)
        io.swipe.assert_called_once()
        io.lift_drag.assert_called_once()
        self.assertEqual(io.lift_drag.call_args.args, (new_card.point, BOARD_POINTS[cell]))
        self.assertFalse(io.lift_drag.call_args.kwargs["guard"](placed, expected))
        self.assertTrue(io.lift_drag.call_args.kwargs["guard"](moved, stopped))
        io.clear.assert_not_called()

    def test_scan_requires_all_filter_and_known_count_before_clearing(self):
        for all_selected, count in ((False, 15), (True, None)):
            with self.subTest(all_selected=all_selected, count=count):
                io = Mock()
                io.read.return_value = Mock(), replace(PREP, count=count)
                io.all_selected.return_value = all_selected
                with self.assertRaises(FormationError):
                    Editor(io, Mock()).scan(lineup().matching_sprites)
                io.clear.assert_not_called()
                io.swipe.assert_not_called()

    def test_placement_stops_if_board_changed_after_scan(self):
        io = Mock()
        io.read.return_value = Mock(), replace(PREP, count=1, full=False)
        guide = lineup()
        with self.assertRaisesRegex(FormationError, "0/15"):
            Editor(io, Mock()).apply(guide, guide.matching_sprites)
        io.clear.assert_not_called()
        io.swipe.assert_not_called()
