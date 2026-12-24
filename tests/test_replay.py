from dataclasses import replace
from datetime import datetime, timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
import unittest
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from hunt.diagnostics import HuntLog
from hunt.runtime import Controller
from hunt.session import ACTION_TIMEOUT, TOTAL_BUDGET_BLOCK, Ledger, Pending, Scene, Session
from hunt.touch import HeldTouch
from hunt.vision import Reading
from hunt.worker import PortraitWatch, Worker
from toolbox.android import InputGate


ROOM_1 = Scene("arena", 1, 90000, 4, 1)
ROOM_200 = Scene("arena", 200, 90000, 4, 200, shaman=True,
                 lock_active=True, lock_on_shaman=True, lock_target_readable=True, auto_stop_margin=400)
READY_200 = replace(ROOM_200, lock_active=False, lock_on_shaman=False, shaman_lock_ready=True)
READY_500 = replace(READY_200, multiplier=500, cost=500, auto_spend_rate=1500,
                    auto_stop_margin=1500, auto_total_margin=6500, reticle_mode=True)
ROOM_500 = replace(READY_500, locks=3, lock_active=True, lock_on_shaman=True,
                   shaman_lock_ready=False, reticle_point=(130, 310), reticle_stable=True)
LOBBY = Scene("lobby", locks=5)
SWEEP = ((15, 60), (85, 60))


class Replay(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "session.json"
        self.clicks = []
        self.controller = Controller(Ledger(self.path), Session("local-pixel"))

    @property
    def session(self):
        return self.controller.session

    def reload(self):
        ledger = Ledger(self.path)
        self.controller = Controller(ledger, ledger.load())

    def feed(self, scene, allowed=True, fresh=None, buttons=None, tap=None):
        if scene.screen == "arena":
            controls = {"shot": (10, 10), "lock": (20, 20), "exit": (30, 30),
                        "sweep": SWEEP, "rage": (25, 25)}
        elif scene.screen == "lobby":
            controls = {"enter_1": (40, 40), "enter_200": (50, 50), "enter_500": (60, 60),
                        "select_lower": (41, 41), "select_higher": (51, 51)}
        elif scene.screen == "reward":
            controls = {"reward": (60, 60)}
        else:
            controls = {}
        if buttons is not None:
            controls = buttons
        current = Reading(scene, controls, scene.screen, balance_captured_at=perf_counter())

        def refresh():
            frame = scene if fresh is None else fresh
            return Reading(frame, controls, frame.screen, balance_captured_at=perf_counter())

        self.controller.update(current)
        self.controller.update(replace(current, balance_captured_at=perf_counter()))
        return self.controller.step(refresh, tap or self.tap, lambda: allowed)

    def tap(self, point):
        self.clicks.append(point)
        persisted = Ledger(self.path).load()
        self.assertEqual(persisted.pending, self.session.pending)
        return True

    def in_200(self, **kwargs):
        self.controller.session = Session("local-pixel", target=200, room=200, **kwargs)

    def test_stock_four_then_five_and_locked_room(self):
        self.feed(ROOM_1)
        self.assertEqual(self.clicks, [SWEEP])
        self.feed(replace(ROOM_1, coins=89999, locks=5))
        self.assertEqual(self.clicks[-1], (30, 30))
        self.assertEqual(self.session.spent, 0)
        self.assertIn("解锁", self.feed(replace(LOBBY, room_200_locked=True)))
        self.assertEqual(self.clicks, [SWEEP, (30, 30)])
        self.feed(LOBBY)
        self.assertEqual(self.clicks[-1], (50, 50))
        self.assertTrue(self.session.lobby_seen)
        self.feed(replace(ROOM_200, locks=5, shaman=False))
        self.assertFalse(self.session.lobby_seen)
        self.assertEqual(self.session.spent, 0)

    def test_stale_sweep_reservation_does_not_block_recovery_after_missing_frames(self):
        self.session.room = 1
        self.session.pending = Pending("sweep", sent_at=100)
        self.session.reconcile(Scene(), 111)
        self.assertIsNone(self.session.pending)
        self.assertIsNone(self.session.last_sweep_at)
        self.assertEqual(self.session.decision(ROOM_1, 112)[0], "sweep")

    def test_1x_attempts_rage_every_20_seconds_without_count_or_debit(self):
        arena = replace(ROOM_1, coins=None, cost=None, coins_abbreviated="46.19万")
        self.feed(arena, allowed=False)
        self.assertEqual(self.clicks, [])
        with patch("hunt.runtime.time", return_value=100):
            self.feed(arena)
        with patch("hunt.runtime.time", return_value=103):
            self.feed(arena)
        self.assertEqual(self.clicks, [SWEEP, (25, 25)])
        self.assertIsNone(self.session.pending)
        self.reload()
        with patch("hunt.runtime.time", return_value=104):
            self.feed(replace(arena, locks=None))
        self.assertEqual(self.clicks, [SWEEP, (25, 25)])
        with patch("hunt.runtime.time", return_value=106):
            self.feed(arena)
        self.assertEqual(self.session.rage_until, 123)
        with patch("hunt.runtime.time", return_value=122.99):
            self.feed(arena)
        with patch("hunt.runtime.time", return_value=123):
            self.feed(arena, allowed=False)
            self.assertEqual(self.clicks, [SWEEP, (25, 25), SWEEP, SWEEP])
            self.feed(arena)
        with patch("hunt.runtime.time", return_value=143):
            self.feed(replace(arena, locks=5))
        self.assertEqual(self.clicks, [SWEEP, (25, 25), SWEEP, SWEEP, (25, 25), (30, 30)])
        self.assertEqual((self.session.spent, self.session.pending.reserved),
                         (0, 0))

    def test_1x_legacy_rage_reservation_recovers_without_a_second_click(self):
        session = self.session
        session.room = 1
        session.last_sweep_at = 98
        session.pending = Pending("rage", sent_at=100)
        self.controller.ledger.save(session)
        legacy = json.loads(self.path.read_text(encoding="utf-8"))
        legacy["rage_used"] = False
        legacy["pending"]["opening_rage"] = 2
        self.path.write_text(json.dumps(legacy), encoding="utf-8")
        self.reload()
        with patch("hunt.runtime.time", return_value=119):
            self.feed(ROOM_1)
        self.assertEqual(self.clicks, [SWEEP])
        self.assertEqual(self.session.rage_until, 120)

    def test_resume_keeps_first_deadline_and_new_room_gets_its_own_timer(self):
        self.in_200()
        with patch("hunt.runtime.time", return_value=100):
            self.feed(READY_200)
        active = replace(ROOM_200, locks=3, coins=89800)
        with patch("hunt.runtime.time", return_value=101):
            self.feed(active)
        self.reload()
        self.assertEqual(self.session.auto_started_at, 100)
        with patch("hunt.runtime.time", return_value=108):
            self.feed(active, allowed=False)
            self.feed(Scene())
        self.assertEqual(self.clicks, [(20, 20)])
        with patch("hunt.runtime.time", return_value=109):
            self.feed(active)
        self.assertEqual(self.clicks, [(20, 20), (30, 30)])
        self.feed(replace(LOBBY, coins=89800))
        with patch("hunt.runtime.time", return_value=115):
            self.feed(replace(READY_200, locks=3, coins=89800))
        self.assertEqual(self.clicks, [(20, 20), (30, 30), (50, 50), (20, 20)])
        self.assertEqual(self.session.auto_started_at, 115)

    def test_1x_sweep_directions_follow_fresh_targets_and_rage_waits_for_one(self):
        old_aim = Reading(ROOM_1, {"sweep": SWEEP}, "arena")
        new_path = ((30, 90), (55, 90))
        new_aim = Reading(ROOM_1, {"sweep": new_path}, "arena")
        self.controller.update(old_aim)
        self.controller.update(old_aim)
        self.controller.step(lambda: Reading(ROOM_1, {}, "arena"), self.tap, lambda: True)
        self.assertEqual(self.clicks, [])
        self.controller.update(old_aim)
        self.controller.update(old_aim)
        self.controller.step(lambda: new_aim, self.tap, lambda: True)
        self.assertEqual(self.clicks, [new_path])
        reason = self.feed(ROOM_1, buttons={"rage": (25, 25)})
        self.assertIn("臭臭目标", reason)
        self.assertEqual(self.clicks, [new_path])

    def test_1x_rage_button_disappearing_and_coin_ocr_changes_do_not_block_sweep(self):
        self.session.room = 1
        self.session.last_sweep_at = 98
        current = Reading(ROOM_1, {"sweep": SWEEP, "rage": (25, 25)}, "arena")
        fresh = Reading(replace(ROOM_1, coins=89999, locks=3), {"sweep": SWEEP}, "arena")
        self.controller.update(current)
        self.controller.update(current)
        self.controller.step(lambda: fresh, self.tap, lambda: True)
        self.assertEqual(self.clicks, [SWEEP])
        self.assertEqual(self.session.rage_until, 0)
        for latest in (replace(ROOM_1, coins=0), replace(ROOM_1, locks=5), replace(ROOM_1, locks=None)):
            self.feed(ROOM_1, fresh=latest)
        self.assertEqual(self.clicks, [SWEEP])

    def test_1x_continuous_aim_uses_latest_frame_and_releases_before_exit(self):
        worker = Worker(Mock(), self.path.parent)
        worker.touch = Mock(holding=True)
        worker.controller = self.controller
        worker.profile = Mock(verified_1x=True, size=(2, 3))
        worker.ocr = Mock()
        worker.device.screenshot.return_value.shape = (3, 2, 3)
        worker.begin(20000, 5, False)
        worker.active = worker.request
        worker.touch.reset_mock()
        worker.touch.aim.return_value = True
        worker.device.tap.return_value = True
        reading = Reading(ROOM_1, {"sweep": SWEEP, "exit": (30, 30)}, "arena")
        updated = Reading(ROOM_1, {"sweep": ((30, 90), (56, 90)), "exit": (30, 30)}, "arena")
        refresh = Mock(return_value=reading)
        send = lambda points: worker.send(worker.device, points)
        self.controller.update(reading)
        self.controller.update(reading)
        self.controller.step(refresh, send, worker.allowed)
        self.controller.update(updated)
        self.controller.step(refresh, send, worker.allowed, holding_aim=True)
        self.assertEqual(refresh.call_count, 1)
        self.assertEqual([args[0] for args, _ in worker.touch.aim.call_args_list], [(50, 60), (43, 90)])

        reached = replace(updated, scene=replace(ROOM_1, locks=6))
        worker.profile.read.return_value = reached
        worker.reading(worker.device)
        worker.touch.release.assert_called_once_with()
        self.controller.update(reached)
        self.controller.update(reached)
        snapshots = []
        worker.device.tap.side_effect = lambda *args: snapshots.append(worker.touch.release.call_args) or True
        self.controller.step(lambda: reached, send, worker.allowed, holding_aim=False)
        self.assertEqual(snapshots, [call(wait=True)])
        self.assertEqual(worker.device.tap.call_args.args[0], (30, 30))
        self.assertEqual(worker.touch.aim.call_count, 2)

    def test_1x_one_inventory_miss_only_keeps_the_existing_touch_briefly(self):
        self.session.room = 1
        worker = Worker(Mock(), self.path.parent)
        worker.touch = Mock(holding=True)
        worker.controller = self.controller
        worker.profile = Mock(verified_1x=True, size=(2, 3), sweep_floors={})
        worker.ocr = Mock()
        worker.device.screenshot.return_value.shape = (3, 2, 3)
        worker.begin(20000, 5, False)
        worker.active = worker.request
        worker.touch.reset_mock()
        normal = Reading(ROOM_1, {"sweep": SWEEP, "rage": (25, 25)}, "arena", balance_captured_at=100.)
        missing = replace(normal, scene=replace(ROOM_1, locks=None))
        worker.profile.read.return_value = missing
        with patch("hunt.worker.perf_counter", return_value=101.):
            worker.update_sweep_video(worker.device, normal)
            reading, _ = worker.reading(worker.device)
            worker.update_sweep_video(worker.device, reading)
            self.controller.update(reading)
            self.controller.update(reading)
            result = self.controller.step(lambda: reading, self.tap, worker.allowed, holding_aim=True)
        self.assertIn("等待读取锁定库存", result)
        self.assertEqual(self.clicks, [])
        worker.touch.release.assert_not_called()
        with patch("hunt.worker.perf_counter", return_value=103.):
            worker.reading(worker.device)
        worker.touch.release.assert_called_once_with()

    def test_1x_pause_focus_loss_and_missing_target_release_the_touch(self):
        worker = Worker(Mock(), self.path.parent)
        worker.touch = Mock(holding=True)
        worker.controller = self.controller
        worker.profile = Mock(verified_1x=True, size=(2, 3))
        worker.ocr = Mock()
        worker.device.screenshot.return_value.shape = (3, 2, 3)
        worker.profile.read.return_value = Reading(ROOM_1, {}, "arena")
        worker.begin(20000, 5, False)
        worker.active = worker.request
        worker.touch.reset_mock()
        worker.reading(worker.device)
        worker.device.foreground.return_value = False
        worker.reading(worker.device)
        worker.pause()
        self.assertEqual(worker.touch.release.call_args_list, [call(), call(), call()])
        self.assertFalse(worker.allowed())

    def test_1x_video_overrides_slow_aim_but_releases_touch_at_stock_goal(self):
        worker = Worker(Mock(), self.path.parent)
        worker.touch = Mock(holding=True)
        worker.controller = self.controller
        worker.profile = Mock(verified_1x=True, size=(2, 3))
        worker.ocr = Mock()
        worker.device.screenshot.return_value.shape = (3, 2, 3)
        native = Reading(ROOM_1, {"sweep": SWEEP}, "arena")
        worker.profile.read.return_value = native
        worker.begin(20000, 5, False)
        worker.active = worker.request
        worker.touch.reset_mock()
        watch = worker.sweep_monitor = Mock(screen="arena", deadline=150.)
        watch.current.return_value = (100., (33, 44))
        self.assertEqual(worker.reading(worker.device)[0].controls["sweep"], ((33, 44), (33, 44)))
        worker.touch.release.assert_not_called()
        worker.profile.read.return_value = replace(native, scene=replace(ROOM_1, locks=5))
        worker.reading(worker.device)
        self.assertEqual(watch.deadline, 0.)
        worker.touch.release.assert_called_once_with()

    def test_video_steering_does_not_repeat_sweep_reservations_or_block_other_actions(self):
        worker = Worker(Mock(), self.path.parent)
        worker.profile = Mock(verified=True)
        worker.controller = self.controller
        worker.touch = Mock(holding=True)
        worker.sweep_monitor = Mock()
        worker.sweep_monitor.current.return_value = (100., (33, 44))
        self.session.room = 1
        self.session.last_sweep_at = 95.
        self.session.rage_until = 110.
        self.controller.ledger.save(self.session)
        arena = Reading(ROOM_1, {"sweep": SWEEP, "rage": (25, 25), "exit": (30, 30)}, "arena")

        def step(frame, now):
            self.controller.update(frame)
            self.controller.update(frame)
            with patch("hunt.runtime.time", return_value=now):
                return self.controller.step(lambda: frame, self.tap, lambda: True, worker.action_block,
                                            holding_aim=True)

        with patch("hunt.session.write_json") as write:
            for now in (100, 101, 102):
                self.assertIn("射击", step(arena, now))
            write.assert_not_called()
        self.assertIsNone(self.session.pending)
        self.assertEqual(self.clicks, [])
        step(arena, 110)
        self.assertEqual(self.clicks, [(25, 25)])
        worker.sweep_monitor.current.return_value = None
        step(arena, 111)
        self.assertEqual(self.clicks[-1], SWEEP)
        worker.sweep_monitor.current.return_value = (112., (33, 44))
        step(replace(arena, scene=replace(ROOM_1, locks=5)), 112)
        self.assertEqual(self.clicks[-1], (30, 30))

    def test_1x_limited_balance_sampling_keeps_a_confirmed_zero_until_a_positive_read(self):
        worker = Worker(Mock(), self.path.parent)
        worker.controller = self.controller
        worker.touch = Mock(holding=True)
        worker.profile = Mock(verified_1x=True, size=(2, 3))
        worker.ocr = Mock()
        worker.device.screenshot.return_value.shape = (3, 2, 3)
        worker.begin(20000, 5, False)
        worker.active = worker.request
        worker.touch.reset_mock()
        for now, observed, should_read, expected in (
                (100., 0, True, 0), (101., None, False, 0), (103., None, True, 0),
                (106., 500, True, 500), (107., None, False, 500)):
            with self.subTest(now=now), patch("hunt.worker.perf_counter", return_value=now):
                worker.profile.read.return_value = Reading(replace(ROOM_1, coins=observed), {"sweep": SWEEP}, "arena")
                reading, _ = worker.reading(worker.device)
                self.assertEqual(worker.profile.read.call_args.kwargs["read_farm_coins"], should_read)
                self.assertEqual(reading.scene.coins, expected)
                self.assertEqual(worker.can_sweep(reading.scene), expected != 0)
        self.assertEqual(worker.touch.release.call_count, 3)

    def test_lobby_balance_is_requested_for_preview_and_settlement_but_not_travel(self):
        self.in_200()
        worker = Worker(Mock(), self.path.parent)
        worker.controller = self.controller
        worker.touch = Mock(holding=False)
        worker.profile = Mock(size=(2, 3))
        worker.ocr = Mock()
        worker.device.screenshot.return_value.shape = (3, 2, 3)
        worker.profile.read.return_value = Reading(LOBBY, {}, "lobby")
        worker.reading(worker.device)
        self.assertTrue(worker.profile.read.call_args.kwargs["read_lobby_coins"])
        worker.begin(20000, 5, False)
        worker.active = worker.request
        worker.reading(worker.device)
        self.assertFalse(worker.profile.read.call_args.kwargs["read_lobby_coins"])
        self.session.auto_balance = 90000
        worker.reading(worker.device)
        self.assertTrue(worker.profile.read.call_args.kwargs["read_lobby_coins"])

    def test_game_exit_preserves_a_pending_200x_lock_and_real_debits(self):
        self.in_200(spent=800, auto_balance=90000,
                    pending=Pending("lock", opening_locks=4, opening_coins=90200, sent_at=99))
        worker = Worker(Mock(), self.path.parent)
        worker.controller = self.controller
        worker.game_exited(100)
        restored = Ledger(self.path).load()
        self.assertEqual((restored.spent, restored.auto_balance), (800, 90000))
        self.assertEqual(restored.pending, self.session.pending)

    def test_held_touch_can_tap_with_a_second_finger_without_releasing_sweep(self):
        device = Mock(gate=InputGate(), target=["adb.exe", "-t", "2"])
        touch = HeldTouch(device)
        process = Mock(returncode=0)
        process.poll.return_value = None
        process.stdin.closed = False
        process.stdin.close.side_effect = lambda: setattr(process.stdin, "closed", True)
        with patch("hunt.touch.subprocess.Popen", return_value=process) as popen:
            self.assertFalse(touch.aim((11, 22), lambda: False))
            device.reset_mock()
            device.gate.set(True)
            self.assertFalse(touch.aim((11, 22), lambda: False, move_only=True))
            popen.assert_not_called()
            self.assertTrue(touch.aim((11, 22), lambda: False))
            device.verify_instance.assert_called_once_with()
            device.foreground.assert_called_once_with()
            self.assertTrue(touch.aim((33, 44), lambda: False, move_only=True))
            device.verify_instance.assert_called_once_with()
            device.foreground.assert_called_once_with()
            self.assertTrue(touch.tap_secondary((80, 90), lambda: False))
            self.assertTrue(touch.holding)
            self.assertTrue(touch.aim((34, 44), lambda: False, move_only=True))
            device.gate.set(False)
            self.assertFalse(touch.aim((55, 66), lambda: False, move_only=True))
            self.assertFalse(touch.tap_secondary((80, 90), lambda: False))
            device.gate.set(True)
            self.assertEqual(process.stdin.write.call_args_list, [call(b"DOWN 11 22\n"), call(b"MOVE 33 44\n"),
                                                                  call(b"TAP 80 90\n"), call(b"MOVE 34 44\n")])
            touch.release()
            self.assertFalse(touch.holding)
            self.assertFalse(touch.aim((55, 66), lambda: False, move_only=True))
            self.assertFalse(touch.aim((55, 66), lambda: False))
            touch.release(wait=True)
            self.assertIsNone(touch.process)
            popen.assert_called_once()

    def test_sweep_rechecks_video_after_preparing_the_first_touch(self):
        device = Mock(gate=None, target=["adb.exe", "-t", "2"])
        worker = Worker(device, self.path.parent)
        worker.controller = self.controller
        self.session.pending = Pending("sweep")
        worker.allowed = lambda: True
        watch = worker.sweep_monitor = Mock()
        watch.current.return_value = (100., (40, 55))

        def verify():
            watch.current.return_value = (100.1, None)

        device.verify_instance.side_effect = verify
        with patch("hunt.touch.subprocess.Popen") as popen:
            self.assertFalse(worker.send(device, SWEEP))
            popen.assert_not_called()
            device.verify_instance.side_effect = None
            watch.current.side_effect = [(101., (40, 55)), (101.1, (70, 91))]
            popen.return_value.stdin.closed = False
            self.assertTrue(worker.send(device, SWEEP))
            popen.return_value.stdin.write.assert_called_once_with(b"DOWN 70 91\n")

    def test_worker_uses_secondary_finger_for_rage_during_sweep(self):
        worker = Worker(Mock(), self.path.parent)
        worker.controller = self.controller
        worker.touch = Mock(holding=True)
        worker.touch.tap_secondary.return_value = True
        self.session.pending = Pending("rage")
        self.assertTrue(worker.send(worker.device, (25, 25)))
        worker.touch.tap_secondary.assert_called_once()
        self.assertEqual(worker.touch.tap_secondary.call_args.args[0], (25, 25))
        worker.touch.release.assert_not_called()
        worker.device.tap.assert_not_called()

    def test_only_1x_calibrated_cannot_send_high_room_actions(self):
        worker = Worker(Mock(), self.path.parent)
        worker.profile = Mock(verified=False, verified_1x=True)
        self.in_200()
        reading = Reading(READY_200, {"lock": (20, 20)}, "arena")
        self.controller.update(reading)
        self.controller.update(reading)
        reason = self.controller.step(lambda: reading, self.tap, lambda: True, worker.action_block)
        self.assertIn("200 倍", reason)
        self.assertEqual(self.clicks, [])
        self.assertIsNone(self.session.pending)
        self.assertIsNotNone(worker.action_block("enter_200", Scene("lobby", 200)))
        self.assertIsNone(worker.action_block("select_lower", Scene("lobby", 200)))

    def test_carousel_confirms_changes_before_entering_and_preserves_total_spend(self):
        self.in_200(spent=750)
        high = Scene("lobby", 200, locks=0)
        self.feed(high)
        self.reload()
        self.feed(high)
        self.assertEqual(self.clicks, [(41, 41)])
        self.assertEqual(self.session.pending.opening_multiplier, 200)
        self.feed(Scene("lobby", 100))
        self.feed(Scene("lobby", 1))
        self.assertEqual(self.clicks, [(41, 41), (41, 41), (40, 40)])
        self.assertEqual(self.session.spent, 750)
        self.feed(replace(ROOM_1, coins=None, coins_abbreviated="46.19万", locks=0))
        self.assertEqual(self.session.spent, 750)
        self.assertEqual(self.clicks[-1], SWEEP)

    def test_carousel_switches_toward_200_without_entering_the_wrong_room(self):
        self.feed(Scene("lobby", 1, locks=5))
        self.feed(Scene("lobby", 2))
        self.assertIn("解锁", self.feed(Scene("lobby", 200, room_200_locked=True)))
        self.assertEqual(self.clicks, [(51, 51), (51, 51)])
        self.feed(Scene("lobby", 200))
        self.assertEqual(self.clicks[-1], (50, 50))

    def test_200_selection_steps_left_from_500_and_waits_for_confirmed_200_after_restart(self):
        self.in_200(spent=1200)
        highest = Scene("lobby", 500)
        self.feed(highest, fresh=Scene("lobby", 200))
        self.assertEqual(self.clicks, [])
        self.feed(highest)
        self.reload()
        self.assertEqual(self.session.pending.opening_multiplier, 500)
        self.feed(highest)
        self.assertEqual(self.clicks, [(41, 41)])
        self.feed(Scene("lobby", 200))
        self.assertEqual(self.clicks, [(41, 41), (50, 50)])
        self.assertEqual(self.session.spent, 1200)

    def test_500_lobby_cannot_enter_when_farming_or_when_left_arrow_is_missing(self):
        highest = Scene("lobby", 500)
        self.feed(highest, buttons={"enter_1": (40, 40), "enter_200": (50, 50)})
        self.assertEqual(self.clicks, [])
        self.feed(highest)
        self.feed(Scene("lobby", 200))
        self.assertEqual(self.clicks, [(41, 41), (41, 41)])
        self.assertEqual(self.session.target, 1)

    def test_500_selection_farms_at_one_passes_200_and_returns_to_farm_after_lock(self):
        self.session.select_multiplier(500)
        self.feed(ROOM_1)
        self.feed(replace(ROOM_1, locks=5))
        self.reload()
        self.assertEqual(self.session.hunt_multiplier, 500)
        self.feed(Scene("lobby", 200))
        self.feed(Scene("lobby", 500, room_500_locked=True))
        self.feed(Scene("lobby", 500), fresh=Scene("lobby", 500, room_500_locked=True))
        self.assertEqual(self.clicks, [SWEEP, (30, 30), (51, 51)])
        self.feed(Scene("lobby", 500))
        self.reload()
        self.assertEqual(self.session.pending.action, "enter_500")
        self.feed(READY_500)
        self.assertEqual(self.clicks[-2:], [(60, 60), (20, 20)])
        self.reload()
        self.feed(replace(ROOM_500, coins=89500, locks=0))
        self.assertEqual((self.session.target, self.session.spent), (1, 500))
        self.feed(replace(ROOM_500, coins=88500, locks=0, lock_on_shaman=False, lock_active=False))
        self.feed(Scene("lobby", 500, coins=88000))
        self.assertEqual(self.clicks[-2:], [(30, 30), (41, 41)])
        self.assertEqual((self.session.spent, self.session.hunt_multiplier), (2000, 500))

    def test_500_debits_follow_the_active_room_across_selection_changes(self):
        self.controller.session = Session("local-pixel", room=500, target=500, hunt_multiplier=500, spent=200)
        self.feed(READY_500)
        self.feed(replace(ROOM_500, coins=89500))
        self.assertEqual(self.session.spent, 700)
        self.session.select_multiplier(200)
        self.feed(replace(ROOM_500, coins=89000, other_shaman=True))
        self.assertEqual(self.clicks, [(20, 20), (30, 30)])
        self.reload()
        self.assertEqual((self.session.room, self.session.target), (500, 200))
        self.assertIn("每发 500", self.feed(Scene("lobby", 200, coins=88800)))
        self.assertEqual(self.session.spent, 1200)
        self.feed(Scene("lobby", 200, coins=88500))
        self.assertEqual((self.session.spent, self.clicks[-1]), (1700, (50, 50)))
        self.feed(READY_200)
        self.feed(replace(ROOM_200, locks=3, coins=89800))
        self.assertEqual(self.session.spent, 1900)

    def test_500_uses_the_higher_reserve_and_rate_even_when_another_target_is_present(self):
        self.controller.session = Session("local-pixel", room=500, target=500, hunt_multiplier=500, budget=6500)
        self.assertEqual(self.feed(READY_500), TOTAL_BUDGET_BLOCK)
        self.session.budget = 20000
        self.feed(replace(READY_500, coins=6400))
        self.assertEqual(self.clicks, [])
        with patch("hunt.runtime.time", return_value=100):
            self.feed(READY_500)
        active = replace(ROOM_500, other_shaman=True, coins=None)
        self.assertIsNone(self.session.decision(active, 108.99)[0])
        self.assertEqual(self.session.decision(active, 109), ("exit", "总预算剩余达到退场预留"))
        self.assertEqual(self.session.decision(replace(active, other_shaman=False), 108),
                         ("exit", "本次开锁已满 8 秒，退出 500 倍场"))

    def test_500_does_not_lock_or_confirm_a_charge_in_a_different_room(self):
        self.controller.session = Session("local-pixel", room=500, target=500, hunt_multiplier=500)
        self.feed(READY_500, fresh=READY_200)
        self.assertEqual(self.clicks, [])
        self.feed(READY_500)
        self.session.reconcile(replace(ROOM_200, coins=88000))
        self.assertEqual((self.session.spent, self.session.auto_balance), (0, 90000))
        self.assertEqual(self.session.pending.action, "lock")

    def test_500_live_debit_trace_includes_last_shots_on_the_way_out(self):
        self.controller.session = Session("local-pixel", room=500, target=500, hunt_multiplier=500)
        ready = replace(READY_500, coins=None, coins_quantized=916200, locks=7)
        with patch("hunt.runtime.time", return_value=100):
            self.feed(ready)
        active = replace(ROOM_500, coins=None, locks=6)
        for when, balance in ((101.5, 915200), (102.4, 914200), (103, 913200)):
            self.session.reconcile(replace(active, coins_quantized=balance), when)
            self.assertEqual(self.session.spent, 916200 - balance)
        self.assertIsNone(self.session.pending)
        self.session.reserve("exit", active, 104.4)
        self.controller.ledger.save(self.session)
        self.reload()
        self.session.reconcile(Scene("lobby", 500, coins_quantized=909700), 108.3)
        self.assertEqual(self.session.spent, 6500)
        self.assertIsNone(self.session.auto_balance)
        self.assertIsNone(self.session.pending)

    def test_500_switch_restarts_timer_only_on_second_reticle_confirmation(self):
        self.controller.session = Session("local-pixel", budget=50000, room=500, target=500, hunt_multiplier=500,
                                          auto_started_at=100, auto_balance=78000, spent=12000)
        other = replace(ROOM_500, other_shaman=True, shaman_body=(340, 330), coins=78000)
        self.assertEqual(self.session.decision(other, 108)[0], "retarget")
        self.session.reserve("retarget", other, 108)
        self.controller.ledger.save(self.session)
        self.reload()
        near = replace(ROOM_500, reticle_point=(338, 331), other_shaman=False, coins=77500)
        self.session.reconcile(near, 108.2)
        self.assertIsNone(self.session.target_started_at)
        self.session.reconcile(replace(near, reticle_point=(339, 328)), 108.5)
        self.assertEqual((self.session.target_started_at, self.session.auto_started_at), (108.5, 100))
        self.assertEqual(self.session.outstanding_timed_spend(near, 109), 1000)
        self.assertIsNone(self.session.decision(near, 116.49)[0])
        self.assertEqual(self.session.decision(near, 116.5), ("exit", "切换目标后已满 8 秒，退出 500 倍场"))

    def test_500_resume_settles_legacy_200_debit_before_navigating(self):
        self.in_200(spent=1200, pending=Pending("exit"), auto_balance=90200, auto_balance_step=100)
        self.controller.ledger.save(self.session)
        data = json.loads(self.path.read_text(encoding="utf-8"))
        del data["hunt_multiplier"]
        self.path.write_text(json.dumps(data), encoding="utf-8")
        self.reload()
        self.assertEqual(self.session.hunt_multiplier, 200)
        worker = Worker(Mock(), self.path.parent)
        worker.profile = Mock(verified=True, verified_500=True)
        worker.controller = self.controller
        worker.begin(20000, 5, False, multiplier=500)
        self.assertIsNone(worker.begin_request(worker.command.get_nowait(), "local-pixel"))
        self.reload()
        self.assertEqual((self.session.room, self.session.target, self.session.pending.action), (200, 500, "exit"))
        self.assertIn("每发 200", self.feed(Scene("lobby", 200, coins_quantized=89700)))
        self.assertEqual(self.clicks, [])
        self.feed(Scene("lobby", 200, coins_quantized=89600))
        self.assertEqual((self.session.spent, self.clicks), (1800, [(51, 51)]))
        self.feed(Scene("lobby", 500))
        self.feed(READY_500)
        self.assertEqual((self.session.room, self.clicks[-1]), (500, (20, 20)))

    def test_500_fails_closed_without_full_calibration_before_navigation(self):
        device = Mock(serial="emulator-5554")
        device.instance_name.return_value = "Pixel"
        worker = Worker(device, self.path.parent)
        worker.load = Mock(return_value=None)
        worker.profile = Mock(verified=True, verified_500=False)
        worker.reading = Mock(return_value=(Reading(Scene(), {}), True))
        worker.navigator.step = Mock()
        worker.image = np.zeros((5, 5, 3), np.uint8)
        worker.begin(20000, 5, False, multiplier=500)
        with patch.object(worker.stop, "wait", side_effect=lambda _: worker.stop.set()):
            worker.run()
        self.assertIn("不支持 500 倍", worker.status.reason)
        self.assertFalse(worker.status.running)
        self.assertFalse(self.path.exists())
        worker.navigator.step.assert_not_called()
        device.tap.assert_not_called()
        for action, scene in (("enter_500", Scene("lobby", 500)), ("select_higher", Scene("lobby", 200)),
                              ("lock", READY_500)):
            self.assertIn("不支持 500 倍", worker.action_block(action, scene))
        self.assertIsNone(worker.action_block("select_lower", Scene("lobby", 500)))
        self.assertIsNone(worker.action_block("enter_200", Scene("lobby", 200)))

    def test_500_wrong_entry_exits_instead_of_waiting_or_firing(self):
        self.session.select_multiplier(500)
        self.feed(Scene("lobby", 500, locks=5))
        self.assertEqual(self.session.pending.action, "enter_500")
        self.feed(READY_200)
        self.assertEqual(self.clicks, [(60, 60), (30, 30)])
        self.assertEqual(self.session.spent, 0)
        self.feed(Scene("lobby", 200))
        self.assertEqual(self.clicks[-1], (51, 51))

    def test_limited_budget_changes_rooms_without_opening_until_balance_recovers(self):
        self.in_200()
        abbreviated = replace(READY_200, coins=None, coins_abbreviated="9.00万", shaman=False)
        self.feed(abbreviated)
        self.assertEqual(self.clicks, [(30, 30)])
        self.assertIsNone(self.session.auto_started_at)
        self.assertFalse(self.session.spend_incomplete)
        self.feed(abbreviated)
        self.reload()
        self.feed(LOBBY)
        self.feed(READY_200)
        self.assertEqual(self.clicks, [(30, 30), (50, 50), (20, 20)])
        self.feed(replace(ROOM_200, coins=None, coins_abbreviated="9.00万"))
        self.assertEqual(self.session.spent, 0)
        self.assertEqual(self.session.auto_balance, 90000)
        self.assertEqual(self.clicks[-1], (30, 30))

    def test_unexpected_debit_exits_without_inventing_a_charge(self):
        self.in_200()
        self.feed(READY_200)
        self.feed(replace(ROOM_200, coins=89900))
        self.assertEqual(self.clicks, [(20, 20), (30, 30)])
        self.assertEqual((self.session.spent, self.session.auto_balance), (0, 90000))

    def test_lock_requires_confirmed_shaman_target_and_exits_on_wrong_lock(self):
        self.in_200()
        opponent = replace(READY_200, shaman=False)
        self.feed(opponent)
        self.assertEqual(self.clicks, [])
        self.feed(replace(READY_200, shaman_lock_ready=False))
        self.assertEqual(self.clicks, [])
        self.feed(READY_200)
        self.assertEqual(self.clicks, [(20, 20)])
        self.feed(replace(ROOM_200, locks=3, lock_on_shaman=False, coins=89800))
        self.assertEqual(self.clicks, [(20, 20), (30, 30)])
        self.assertEqual(self.session.spent, 200)

    def test_auto_fire_does_not_send_shot_or_lock_taps_while_active(self):
        self.in_200()
        self.feed(READY_200)
        self.feed(READY_200)
        self.feed(replace(ROOM_200, locks=3, coins=89600))
        self.feed(replace(ROOM_200, locks=3, coins=89400))
        self.assertEqual(self.clicks, [(20, 20)])
        self.assertEqual(self.session.spent, 600)

    def test_kill_during_auto_fire_exits_and_preserves_final_spend(self):
        self.in_200()
        self.feed(READY_200)
        self.feed(replace(ROOM_200, coins=89800))
        defeated = replace(ROOM_200, coins=89600, shaman=False, shaman_outcome="kill",
                           lock_on_shaman=False)
        self.feed(defeated, fresh=replace(defeated, coins=89400))
        self.assertEqual(self.clicks, [(20, 20), (30, 30)])
        self.assertEqual(self.session.spent, 600)

    def test_kill_waits_for_other_shaman_and_rechecks_before_exiting(self):
        self.in_200()
        self.feed(READY_200)
        self.feed(replace(ROOM_200, coins=89800))
        more = replace(ROOM_200, coins=89600, shaman_outcome="kill", lock_on_shaman=False)
        self.feed(more)
        self.assertEqual(self.clicks, [(20, 20)])
        self.reload()
        absent = replace(more, coins=89400, shaman=False, shaman_outcome=None)
        self.feed(absent, fresh=replace(more, coins=89200))
        self.assertEqual(self.clicks, [(20, 20)])
        self.assertEqual(self.session.spent, 800)
        self.feed(replace(absent, coins=89000))
        self.assertEqual(self.clicks, [(20, 20), (30, 30)])

    def test_clipped_own_score_needs_a_recent_300000_point_increase(self):
        self.in_200()
        scene = replace(READY_200, player_score=3329)
        with patch("hunt.runtime.time", return_value=100):
            self.feed(scene, buttons={})
        with patch("hunt.runtime.time", return_value=101):
            self.feed(replace(scene, player_score=203300, shaman_score_edge=True), buttons={})
        self.assertFalse(self.session.rotate)
        with patch("hunt.runtime.time", return_value=102):
            self.feed(replace(scene, player_score=503300), buttons={})
        self.reload()
        with patch("hunt.runtime.time", return_value=103):
            self.feed(replace(scene, player_score=503300, shaman_score_edge=True), buttons={})
        self.assertEqual(self.session.shaman_kill_by, "self")
        self.assertEqual(self.clicks, [])
        self.feed(replace(scene, shaman=False, player_score=503300))
        self.assertEqual(self.clicks, [(30, 30)])

    def test_gray_score_kill_is_seen_in_one_frame_and_waits_for_other_shaman(self):
        self.in_200()
        current = Reading(ROOM_200, {}, "arena")
        popup = replace(current, scene=replace(ROOM_200, shaman_outcome="kill", shaman_kill_by="other"))
        self.controller.update(current)
        stable = self.controller.update(popup)
        self.session.reconcile(stable.scene)
        self.assertEqual(self.session.shaman_kill_by, "other")
        self.assertNotEqual(self.session.decision(stable.scene)[0], "exit")
        self.feed(replace(ROOM_200, locks=0, lock_active=False, lock_on_shaman=False))
        self.assertEqual(self.clicks, [])
        self.feed(replace(ROOM_200, shaman=False, lock_on_shaman=False))
        self.assertEqual(self.clicks, [(30, 30)])

    def test_verified_shaman_lock_and_score_jump_survive_clipped_popup(self):
        self.in_200()
        self.feed(replace(READY_200, player_score=303300))
        self.feed(replace(ROOM_200, lock_active=True, locks=3, coins=89800, player_score=303300))
        self.assertIsNotNone(self.session.shaman_locked_at)
        self.reload()
        killed = replace(ROOM_200, coins=89600, shaman=False, lock_on_shaman=False, player_score=603300)
        self.feed(killed)
        self.assertEqual(self.session.shaman_kill_by, "self")
        self.assertEqual(self.clicks, [(20, 20), (30, 30)])

    def test_score_jump_needs_a_recent_shaman_lock_or_a_clipped_popup(self):
        self.in_200()
        with patch("hunt.runtime.time", return_value=100):
            self.feed(replace(READY_200, player_score=303300))
        with patch("hunt.runtime.time", return_value=101):
            self.feed(replace(ROOM_200, locks=3, coins=89800, player_score=303300))
        changed = replace(ROOM_200, coins=89400, shaman=True, lock_on_shaman=False, player_score=603300)
        with patch("hunt.runtime.time", return_value=105):
            self.feed(changed, buttons={})
        self.assertIsNone(self.session.shaman_kill_by)

    def test_reticle_switch_needs_a_prior_lock_and_two_frames_on_the_new_target(self):
        self.in_200(auto_balance=90000)
        shaman = replace(ROOM_200, reticle_mode=True, reticle_point=(400, 650))
        self.session.reconcile(shaman, 100)
        self.session.reconcile(replace(shaman, reticle_point=(390, 645)), 101)
        self.assertFalse(self.session.rotate)
        switched = replace(shaman, reticle_point=(214, 295), lock_on_shaman=False, shaman=False)
        self.session.reconcile(switched, 102)
        self.assertFalse(self.session.rotate)
        self.session.reconcile(switched, 102)
        self.assertFalse(self.session.rotate)
        still_another_shaman = replace(switched, shaman=True, reticle_point=(208, 298))
        self.session.reconcile(still_another_shaman, 102.5)
        self.assertEqual(self.session.shaman_kill_by, "reticle")
        self.assertIsNone(self.session.decision(still_another_shaman, 102.5)[0])
        self.assertEqual(self.session.decision(switched, 103)[0], "exit")

    def test_disappearing_reticle_and_score_popup_do_not_count_as_a_switch(self):
        self.in_200(auto_balance=90000)
        shaman = replace(ROOM_200, reticle_mode=True, reticle_point=(400, 650))
        self.session.reconcile(shaman, 100)
        gone = replace(shaman, reticle_point=None, lock_on_shaman=False, shaman=False,
                       shaman_outcome="kill", shaman_kill_by="other")
        self.session.reconcile(gone, 101)
        self.assertFalse(self.session.rotate)
        left = replace(gone, reticle_point=(210, 300), shaman_outcome="left")
        self.session.reconcile(left, 101.5)
        self.session.reconcile(replace(left, shaman_outcome=None), 102)
        self.assertFalse(self.session.rotate)

    def test_unconfirmed_lock_waits_for_two_frames_on_another_target(self):
        self.in_200(auto_balance=90000, auto_started_at=100)
        frame = replace(ROOM_200, shaman=False, lock_on_shaman=False, reticle_mode=True,
                        reticle_point=(320, 300), auto_spend_rate=600)
        self.assertIsNone(self.session.decision(replace(frame, reticle_stable=True), 102)[0])
        self.assertIsNone(self.session.decision(frame, 104)[0])
        self.assertIsNone(self.session.decision(replace(frame, reticle_stable=True, shaman=True), 104)[0])
        self.assertIn("连续读到准星", self.session.decision(replace(frame, reticle_stable=True), 104)[1])

    def test_exit_deadline_defers_only_for_another_shaman(self):
        self.in_200(auto_balance=90000, auto_started_at=100)
        for rate in (None, 200, 700):
            for other in (None, False, True):
                with self.subTest(rate=rate, other=other):
                    scene = replace(ROOM_200, auto_spend_rate=rate, other_shaman=other)
                    self.assertIsNone(self.session.decision(scene, 107.99)[0])
                    if other:
                        self.assertIsNone(self.session.decision(scene, 108)[0])
                    else:
                        self.assertEqual(self.session.decision(scene, 108), ("exit", "本次开锁已满 8 秒，退出 200 倍场"))
        self.assertEqual(self.session.spent, 0)

    def test_edited_timeout_on_resume_uses_the_original_lock_time(self):
        self.in_200(auto_balance=90000, auto_started_at=100)
        worker = Worker(Mock(), self.path.parent)
        worker.controller = self.controller
        for seconds in (13, 4.5):
            with self.subTest(seconds=seconds):
                worker.begin_session(object(), None, 5, False, self.session.device, exit_seconds=seconds)
                saved = Ledger(self.path).load()
                self.assertEqual(saved.auto_started_at, 100)
                self.assertIsNone(saved.decision(ROOM_200, 100 + seconds - 0.01)[0])
                self.assertEqual(saved.decision(ROOM_200, 100 + seconds),
                                 ("exit", f"本次开锁已满 {seconds} 秒，退出 200 倍场"))

    def test_timer_starts_when_the_first_lock_tap_is_sent(self):
        self.in_200()
        with patch("hunt.runtime.time", return_value=100) as clock:
            def tap(point):
                clock.return_value = 101
                return self.tap(point)

            self.feed(READY_200, tap=tap)
            self.reload()
            active = replace(ROOM_200, locks=3)
            clock.return_value = 108.9
            self.feed(active)
            self.assertEqual(self.clicks, [(20, 20)])
            clock.return_value = 109
            self.feed(active)
        self.assertEqual(self.clicks, [(20, 20), (30, 30)])

    def test_canceled_lock_does_not_start_the_retreat_timer(self):
        self.in_200()
        ready = replace(READY_200, reticle_mode=True, auto_spend_rate=700, auto_stop_margin=2600)
        with patch("hunt.runtime.time", return_value=100):
            self.feed(ready, tap=lambda _: False)
        self.reload()
        self.assertIsNone(self.session.auto_started_at)
        self.assertIsNone(self.session.auto_balance)
        self.assertIsNone(self.session.pending)

    def test_edge_portrait_can_disappear_before_the_timed_exit(self):
        self.in_200()
        ready = replace(READY_200, reticle_mode=True, auto_spend_rate=700, auto_stop_margin=2600)
        with patch("hunt.runtime.time", return_value=100):
            self.feed(ready)
        hidden = replace(ready, coins=89000, locks=3, lock_active=None,
                         shaman=False, shaman_lock_ready=False)
        with patch("hunt.runtime.time", return_value=102.5):
            self.assertIn("正在复核萨满准星", self.feed(hidden))
        self.assertEqual(self.clicks, [(20, 20)])
        with patch("hunt.runtime.time", return_value=108):
            self.assertIn("本次开锁已满 8 秒", self.session.decision(hidden, 108)[1])
            self.feed(hidden)
        self.assertEqual(self.clicks, [(20, 20), (30, 30)])

    def test_edge_portrait_needs_only_one_fresh_confirmation_on_a_stable_arena(self):
        self.in_200()
        ready = replace(READY_200, reticle_mode=True)
        absent = Reading(replace(ready, shaman=False, shaman_lock_ready=False), {"lock": (20, 20)}, "arena")
        visible = replace(absent, scene=ready)
        self.controller.update(absent)
        self.controller.update(visible)
        self.controller.step(lambda: absent, self.tap, lambda: True)
        self.assertEqual(self.clicks, [])
        self.controller.update(visible)
        self.controller.step(lambda: visible, self.tap, lambda: True)
        self.assertEqual(self.clicks, [(20, 20)])

    def test_video_portrait_needs_its_own_verified_screenshot_before_locking(self):
        self.in_200()
        ready = replace(READY_200, reticle_mode=True)
        absent = Reading(replace(ready, shaman=False, shaman_lock_ready=False), {"lock": (20, 20)}, "arena")
        self.controller.update(absent)
        self.controller.update(absent)
        refresh = Mock(side_effect=AssertionError("unexpected second screenshot"))
        self.controller.step(refresh, self.tap, lambda: True)
        self.assertEqual(self.clicks, [])
        prepared = replace(absent, balance_captured_at=100.)
        self.controller.update(prepared)
        self.controller.update(replace(prepared, scene=ready, lock_from_video=True))
        self.controller.step(refresh, self.tap, lambda: True)
        self.assertEqual(self.clicks, [(20, 20)])

    def test_cached_lock_requires_a_fresh_video_frame_and_unchanged_preparation(self):
        watch = PortraitWatch.__new__(PortraitWatch)
        ready = Reading(READY_200, {"lock": (20, 20)}, "arena")
        watch.active, watch.used_frame = True, 0
        watch.sighting = (100, 12, ready, (1040, 1700))
        watch.prepared = (99.5, replace(ready, scene=replace(READY_200, locks=3)), ())
        self.assertIsNone(watch.consume(100.1))
        watch.prepared = (99.5, ready, ())
        self.assertIsNone(watch.consume(100.3))
        self.assertEqual(watch.consume(100.1), (100, 12, ready))
        self.assertIsNone(watch.consume(100.2))

    def test_video_budget_exit_uses_confirmed_button_without_requesting_another_original(self):
        self.in_200(budget=8000, auto_balance=90000, auto_started_at=100)
        scene = replace(ROOM_200, shaman=False, lock_on_shaman=False, reticle_mode=True,
                        auto_spend_rate=700, auto_stop_margin=2600)
        log = self.path.parent / "hunt.jsonl"
        self.controller.diagnostics = HuntLog(log)
        self.addCleanup(self.controller.diagnostics.close)
        image = np.full((12, 8, 3), 29, np.uint8)
        self.controller.update(Reading(scene, {"exit": (30, 30)}, "arena", exit_from_video=True, exit_image=image))
        refresh = Mock(side_effect=AssertionError("unexpected native capture"))
        with patch("hunt.runtime.time", return_value=108):
            self.controller.step(refresh, self.tap, lambda: True, refresh_exit=refresh)
        self.assertEqual(self.clicks, [(30, 30)])
        entry = json.loads(log.read_text(encoding="utf-8"))
        self.assertEqual(entry["复核画面"], "视频")
        saved = cv2.imdecode(np.frombuffer((log.parent / entry["截图"]).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        np.testing.assert_array_equal(saved, image)

    def test_timed_native_exit_can_recheck_without_another_balance_ocr(self):
        self.in_200(auto_balance=253100, auto_started_at=100, auto_balance_step=100)
        scene = replace(ROOM_200, shaman=False, lock_on_shaman=False, reticle_mode=True,
                        coins=None, coins_quantized=251300, auto_spend_rate=600,
                        auto_stop_margin=500, auto_total_margin=2600)
        with patch("hunt.runtime.time", return_value=108.23):
            self.feed(scene, fresh=replace(scene, coins_quantized=None, locks=None))
        self.assertEqual(self.clicks, [(30, 30)])
        self.assertEqual(self.session.spent, 1800)

    def test_older_video_balance_does_not_trigger_early_exit(self):
        self.in_200(auto_balance=307800, auto_balance_step=100, auto_started_at=100)
        scene = replace(ROOM_200, coins=None, coins_quantized=306800, reticle_mode=True,
                        auto_spend_rate=600, auto_stop_margin=500, auto_total_margin=2600)
        fresh = Reading(scene, {"exit": (30, 30)}, "arena", balance_captured_at=102.5)
        self.controller.update(fresh)
        self.controller.update(fresh)
        refresh = Mock(side_effect=AssertionError("unexpected second screenshot"))
        with patch("hunt.runtime.time", return_value=102.6):
            self.controller.step(refresh, self.tap, lambda: True)
        self.assertEqual((self.session.spent, self.session.auto_balance), (1000, 306800))
        older = replace(fresh, scene=replace(scene, coins_quantized=307000),
                        exit_from_video=True, balance_captured_at=102.2)
        self.assertIsNone(self.controller.update(older).scene.coins_quantized)
        with patch("hunt.runtime.time", return_value=102.9):
            self.controller.step(refresh, self.tap, lambda: True)
        self.assertEqual(self.clicks, [])
        self.assertEqual((self.session.spent, self.session.auto_balance), (1000, 306800))
        self.controller.update(replace(older, balance_captured_at=103))
        reread = Mock(return_value=replace(older, balance_captured_at=103.05, exit_from_video=False))
        with patch("hunt.runtime.time", return_value=103.1):
            self.controller.step(reread, self.tap, lambda: True)
        self.assertEqual(self.clicks, [(30, 30)])

    def test_missing_reticle_during_auto_fire_waits_until_fixed_deadline(self):
        self.in_200(auto_balance=88600, auto_started_at=100, spent=1400, auto_start_spent=1400)
        pending = replace(ROOM_200, coins=88600, shaman=True, lock_on_shaman=False, reticle_mode=True,
                          auto_spend_rate=700, auto_stop_margin=2600)
        for other in (None, False):
            scene = replace(pending, other_shaman=other)
            self.assertEqual(self.session.decision(scene, 107.9), (None, "正在复核萨满准星"))
            self.assertEqual(self.session.decision(scene, 108)[0], "exit")
        self.assertIsNone(self.session.decision(replace(pending, other_shaman=True), 108)[0])

    def test_total_budget_can_trigger_a_protective_exit_before_deadline(self):
        self.in_200(budget=6600, auto_balance=90000, auto_started_at=100)
        scene = replace(ROOM_200, auto_spend_rate=600, auto_stop_margin=500, auto_total_margin=2600)
        self.assertIsNone(self.session.decision(scene, 106.6)[0])
        self.assertEqual(self.session.decision(scene, 106.7), ("exit", "总预算剩余达到退场预留"))

    def test_another_shaman_defers_timer_but_never_the_total_budget_guard(self):
        self.in_200(budget=20000, auto_balance=90000, auto_started_at=100)
        scene = replace(ROOM_200, other_shaman=True, reticle_mode=True,
                        auto_spend_rate=600, auto_stop_margin=500, auto_total_margin=2600)
        self.assertIsNone(self.session.decision(scene, 107.6)[0])
        self.assertIsNone(self.session.decision(scene, 108.1)[0])
        self.assertEqual(self.session.decision(scene, 129), ("exit", "总预算剩余达到退场预留"))

    def test_retarget_tracks_fresh_body_and_only_restarts_timer_after_reticle_confirmation(self):
        self.in_200(auto_balance=90000, auto_started_at=100, lock_until=130, opening_portrait=(44, 700))
        scene = replace(ROOM_200, reticle_mode=True, reticle_stable=True, reticle_point=(150, 320),
                        other_shaman=True, shaman_body=(380, 295), coins=85600, auto_spend_rate=600)
        controls = {"exit": (30, 30), "retarget": (950, 738)}
        first = Reading(scene, controls, "arena", exit_from_video=True)
        second = replace(first, scene=replace(scene, shaman_body=(370, 289), coins=85400),
                         controls={**controls, "retarget": (925, 722)})
        with patch("hunt.runtime.time", return_value=108) as clock:
            self.session.reconcile(scene, 107.99)
            self.assertIsNone(self.session.decision(scene, 107.99)[0])
            self.controller.update(first)
            self.controller.step(Mock(), self.tap, lambda: True, refresh_exit=lambda: second)
            self.assertEqual(self.clicks, [(925, 722)])
            self.reload()
            self.assertEqual(self.session.pending.body, (370, 289))
            self.assertTrue(self.session.lock_time_elapsed(108.1))
            self.assertEqual(self.session.spent, 4600)
            without_body = replace(scene, coins=85200, other_shaman=None, shaman=False,
                                   shaman_body=None, lock_on_shaman=False)
            self.session.reconcile(without_body, 108.2)
            self.assertIsNone(self.session.target_started_at)
            near = replace(without_body, reticle_point=(356, 303), reticle_stable=False)
            self.session.reconcile(near, 108.3)
            self.assertIsNone(self.session.target_started_at)
            landed = replace(near, reticle_stable=True, reticle_point=(355, 305))
            clock.return_value = 108.4
            self.feed(landed)
            self.reload()
            self.assertIsNone(self.session.pending)
            self.assertIsNone(self.session.opening_portrait)
            self.assertFalse(self.session.rotate)
            self.assertEqual(self.session.shaman_reticle, (355, 305))
            self.assertEqual(self.session.target_started_at, 108.4)
            self.assertEqual((self.session.auto_started_at, self.session.lock_until), (100, 130))
            self.assertEqual(self.session.spent, 4800)
            self.assertEqual(self.session.outstanding_timed_spend(landed, 109), 600)
            self.assertFalse(self.session.lock_time_elapsed(116.39))
            self.assertEqual(self.session.decision(landed, 116.4), ("exit", "切换目标后已满 8 秒，退出 200 倍场"))
            self.assertEqual(self.clicks, [(925, 722)])

    def test_pickup_during_opening_does_not_turn_a_confirmed_lock_into_a_timeout(self):
        self.in_200()
        self.session.reserve("lock", READY_200, 100)
        active = replace(ROOM_200, locks=7, other_shaman=True)
        self.session.reconcile(active, 101)
        self.assertIsNotNone(self.session.pending)
        active = replace(active, coins=89600)
        self.session.reconcile(active, 101.5)
        self.assertIsNone(self.session.pending)
        self.assertEqual(self.session.spent, 400)
        self.assertIsNone(self.session.decision(active, 111)[0])
        self.assertIsNone(self.session.retry_action(active, 111))

    def test_retarget_before_deadline_requires_live_separate_body_and_a_stable_distant_reticle(self):
        self.in_200(auto_balance=90000, auto_started_at=100)
        scene = replace(ROOM_200, reticle_mode=True, reticle_point=(160, 320), reticle_stable=True,
                        other_shaman=True, shaman_body=(385, 295), lock_on_shaman=False, locks=0)
        self.assertEqual(self.session.decision(scene, 102)[0], "retarget")
        for changes in (dict(other_shaman=None), dict(shaman_body=None), dict(lock_active=None),
                        dict(lock_on_shaman=True), dict(reticle_stable=False), dict(reticle_point=None),
                        dict(shaman_body=(184, 329)), dict(shaman=False), dict(lock_active=False)):
            with self.subTest(changes=changes):
                self.assertNotEqual(self.session.decision(replace(scene, **changes), 102)[0], "retarget")
        buttons = {"exit": (30, 30), "retarget": (963, 738)}
        with patch("hunt.runtime.time", return_value=102):
            for second in (replace(scene, shaman_body=(280, 500)), replace(scene, shaman_body=None),
                           replace(scene, lock_active=None), replace(scene, reticle_point=(385, 296))):
                self.feed(scene, buttons=buttons, fresh=second)
                self.assertIsNone(self.session.pending)
            self.feed(scene, buttons=buttons, tap=lambda _: False)
            self.reload()
            self.assertIsNone(self.session.last_retarget_at)
            self.assertIsNone(self.session.pending)
        self.assertEqual(self.clicks, [])

    def test_failed_switch_expires_without_making_up_a_deadline_or_repeating_a_stale_tap(self):
        self.in_200(auto_started_at=100, auto_balance=90000)
        scene = replace(ROOM_200, other_shaman=True, reticle_mode=True, reticle_point=(155, 320),
                        reticle_stable=True, shaman_body=(385, 295))
        self.session.reserve("retarget", scene, 108)
        self.assertIsNone(self.session.decision(scene, 109)[0])
        self.session.reconcile(scene, 109.7)
        self.assertIsNone(self.session.pending)
        self.assertIsNone(self.session.target_started_at)
        self.assertIsNone(self.session.decision(scene, 109.8)[0])
        self.assertEqual(self.session.decision(replace(scene, other_shaman=False), 110)[0], "exit")
        self.assertEqual(self.session.decision(scene, 110)[0], "retarget")
        self.session.reserve("retarget", scene, 110)
        ended = replace(READY_200, other_shaman=True)
        self.session.reconcile(ended, 110.2)
        self.assertIsNone(self.session.pending)
        self.assertEqual(self.session.decision(ended, 110.2)[0], "lock")
        self.session.reserve("lock", ended, 110.3)
        self.assertIsNone(self.session.last_retarget_at)
        self.assertEqual(self.session.auto_started_at, 110.3)

    def test_switch_requires_two_post_tap_sightings_near_the_clicked_body(self):
        self.in_200(auto_started_at=100, auto_balance=90000, reticle_candidate=(380, 296, 107.9))
        old = replace(ROOM_200, reticle_mode=True, reticle_stable=True, reticle_point=(160, 320),
                      other_shaman=True, shaman_body=(380, 295))
        self.session.reserve("retarget", old, 108)
        self.assertIsNone(self.session.reticle_candidate)
        near = replace(old, reticle_point=(336, 292), shaman_body=None)
        far = replace(near, reticle_point=(292, 292))
        # A reticle moving through the radius can already be marked stable
        # because its last position is less than 50 pixels away.
        for n, frame in enumerate((near, far, near, replace(near, lock_active=None), near), 1):
            self.session.reconcile(frame, 108 + .1 * n)
            self.assertIsNone(self.session.target_started_at)
            self.assertIsNotNone(self.session.pending)
        self.session.reconcile(replace(near, reticle_point=(354, 295)), 108.6)
        self.assertIsNone(self.session.pending)
        self.assertIsNone(self.session.reticle_candidate)
        self.assertEqual(self.session.target_started_at, 108.6)
        self.assertFalse(self.session.lock_time_elapsed(116.59))
        self.assertTrue(self.session.lock_time_elapsed(116.6))

    def test_switch_discards_the_last_frame_and_queued_pre_tap_video(self):
        self.in_200(auto_started_at=100, auto_balance=90000)
        self.session.reserve("retarget", replace(ROOM_200, shaman_body=(380, 295)), 108)
        watch = PortraitWatch.__new__(PortraitWatch)
        watch.tracking_lock = Lock()
        watch.exit_sighting = (10., 12, Mock())
        watch.track_session(self.session, 10.3)
        self.assertIsNone(watch.exit_sighting)
        self.assertEqual(watch.opening_reticle, (10.3, (380, 295)))
        watch.firing = watch.active = True
        watch.error = None
        watch.video = Mock(error=None)
        fresh = Mock(number=14, received_at=10.4)
        queued = iter((Mock(number=13, received_at=10.25), fresh))

        def finished():
            watch.video.latest = next(queued, None)
            return watch.video.latest is None

        watch.stop = Mock()
        watch.stop.is_set.side_effect = finished
        watch.observe_exit = Mock()
        watch.run()
        watch.observe_exit.assert_called_once_with(fresh)

    def test_retarget_recheck_and_pending_switch_cannot_override_budget(self):
        self.in_200(auto_started_at=100, auto_balance=90000, budget=500)
        scene = replace(ROOM_200, other_shaman=True, reticle_mode=True, reticle_point=(155, 320),
                        reticle_stable=True, shaman_body=(385, 295))
        debit = replace(scene, coins=89800)
        buttons = {"exit": (30, 30), "retarget": (963, 738)}
        with patch("hunt.runtime.time", return_value=108):
            self.feed(scene, fresh=debit, buttons=buttons)
        self.assertEqual(self.clicks, [(30, 30)])
        self.assertEqual(self.session.spent, 200)
        self.assertEqual(self.session.room_exit_reason, "总预算剩余达到退场预留")
        self.in_200(auto_started_at=100, auto_balance=90000, budget=500)
        self.session.reserve("retarget", scene, 108)
        self.session.reconcile(debit, 108.5)
        self.assertEqual(self.session.decision(debit, 108.5), ("exit", "总预算剩余达到退场预留"))

    def test_relock_in_same_room_restarts_timer_but_keeps_ledger_across_restart(self):
        self.in_200()
        first = replace(READY_200, reticle_mode=True, shaman_portrait=(45, 705), auto_spend_rate=600)
        active = replace(first, lock_active=True, lock_on_shaman=True, locks=3, shaman_lock_ready=False,
                         reticle_point=(24, 280), coins=89200)
        moved = replace(active, lock_on_shaman=False, reticle_point=(236, 520),
                        other_shaman=True, coins=88400)
        next_target = replace(first, shaman_portrait=(998, 1672), other_shaman=True, locks=3, coins=84400)
        with patch("hunt.runtime.time", return_value=100) as clock:
            self.feed(first)
            clock.return_value = 101
            self.feed(active)
            clock.return_value = 102
            self.feed(moved)
            self.assertTrue(self.session.rotate)
            self.reload()
            clock.return_value = 108.2
            self.feed(replace(moved, coins=85200))
            self.assertEqual(self.clicks, [(20, 20)])
            self.assertEqual(self.session.opening_portrait, (45, 705))
            clock.return_value = 110
            self.feed(next_target)
            self.assertEqual(self.clicks, [(20, 20), (20, 20)])
            self.reload()
            self.assertEqual((self.session.spent, self.session.auto_start_spent), (5600, 5600))
            self.assertEqual(self.session.auto_started_at, 110)
            self.assertEqual(self.session.opening_portrait, (998, 1672))
            self.assertFalse(self.session.rotate)
            self.assertIsNone(self.session.shaman_kill_by)
            self.assertIsNone(self.session.shaman_reticle)
            self.assertIsNone(self.session.other_shaman_at)
            clock.return_value = 111
            self.feed(replace(active, coins=83800, locks=2))
            clock.return_value = 117.99
            self.feed(replace(active, coins=80000, locks=2))
            self.assertEqual(len(self.clicks), 2)
            clock.return_value = 118
            self.feed(replace(active, coins=79800, locks=2))
            self.assertEqual(self.clicks[-1], (30, 30))
            self.assertIn("本次开锁已满 8 秒", self.session.room_exit_reason)
            self.feed(replace(LOBBY, coins=79600), buttons={})
            self.assertEqual(self.session.spent, 10400)
            self.assertIsNone(self.session.opening_portrait)

    def test_relock_needs_fresh_available_button_target_and_stock(self):
        self.in_200(auto_started_at=100, auto_balance=90000)
        ready = replace(READY_200, locks=3, other_shaman=True, coins=89400, reticle_mode=True)
        with patch("hunt.runtime.time", return_value=102):
            for frame in (replace(ready, lock_active=None), replace(ready, lock_on_shaman=True),
                          replace(ready, shaman_lock_ready=False), replace(ready, locks=None),
                          replace(ready, lock_target_readable=False)):
                self.feed(frame)
                self.assertEqual(self.clicks, [])
            self.feed(ready, fresh=replace(ready, lock_active=True))
            self.feed(ready, fresh=replace(ready, shaman=False, other_shaman=None))
            self.feed(ready, buttons={})
            self.assertEqual(self.clicks, [])
            self.feed(replace(ready, locks=0))
        self.assertEqual(self.clicks, [(30, 30)])
        self.assertEqual(self.session.target, 1)

    def test_cancelled_relock_keeps_the_old_target_and_debit_then_retries(self):
        self.in_200(auto_started_at=100, auto_balance=90000, rotate=True, shaman_kill_by="reticle",
                    opening_portrait=(42, 712), lock_until=130)
        alternate = replace(READY_200, coins=89400, locks=3, other_shaman=True, shaman_portrait=(999, 715))
        with patch("hunt.runtime.time", return_value=104):
            result = self.feed(alternate, tap=lambda _: False)
            self.assertIn("操作取消", result)
            self.reload()
            self.assertEqual((self.session.auto_started_at, self.session.spent), (100, 600))
            self.assertEqual(self.session.opening_portrait, (42, 712))
            self.assertEqual(self.session.shaman_kill_by, "reticle")
            self.assertTrue(self.session.rotate)
            self.assertEqual(self.session.lock_end_balance, 89400)
            self.feed(replace(alternate, coins=89200))
        self.assertEqual(self.clicks, [(20, 20)])
        self.assertEqual((self.session.auto_started_at, self.session.spent), (104, 800))

    def test_reticle_switch_or_remembered_portrait_alone_cannot_fund_a_new_lock(self):
        self.in_200(auto_started_at=100, auto_balance=90000, lock_end_balance=90000,
                    rotate=True, other_shaman_at=110, opening_portrait=(45, 705))
        uncertain = replace(READY_200, reticle_mode=True, shaman_portrait=(45, 705))
        self.assertIsNone(self.session.decision(uncertain, 110.2)[0])
        self.assertEqual(self.session.decision(replace(uncertain, other_shaman=False), 110.3)[0], "exit")
        other = replace(uncertain, other_shaman=True, shaman_portrait=(998, 715))
        self.assertEqual(self.session.decision(other, 110.4)[0], "lock")

    def test_last_debit_or_unreadable_wallet_can_block_relock_even_with_a_second_shaman(self):
        for amount in (89200, None, 89500):
            with self.subTest(amount=amount), patch("hunt.runtime.time", return_value=104):
                self.clicks.clear()
                self.in_200(budget=1100, auto_balance=90000, auto_started_at=100)
                alternate = replace(READY_200, coins=89400, locks=3, other_shaman=True)
                self.feed(alternate, buttons={})
                self.reload()
                self.feed(replace(alternate, coins=amount))
                self.assertEqual(self.clicks, [(30, 30)])
                self.assertEqual(self.session.spent, 800 if amount == 89200 else 600)

    def test_exit_after_last_lock_rereads_stock_and_final_debit_with_another_shaman(self):
        self.in_200(auto_balance=90000, auto_started_at=100)
        worker = Worker(Mock(), self.path.parent)
        worker.controller = self.controller
        ready = replace(READY_200, locks=0, coins=89400, other_shaman=True,
                        reticle_mode=True, auto_spend_rate=600)
        frame = Reading(ready, {"exit": (30, 30)}, "arena", balance_captured_at=11.)
        self.controller.update(replace(frame, balance_captured_at=10.5))
        self.controller.update(frame)
        after = replace(frame, scene=replace(ready, coins=89200), balance_captured_at=11.5)
        worker.reading = Mock(return_value=(after, True))
        with patch("hunt.runtime.time", return_value=104):
            self.controller.step(Mock(), self.tap, lambda: True, refresh_exit=lambda: worker.refresh_exit(worker.device))
        worker.reading.assert_called_once_with(worker.device)
        self.assertEqual(self.clicks, [(30, 30)])
        self.reload()
        self.assertEqual((self.session.target, self.session.spent), (1, 800))

    def test_video_timeout_rechecks_new_shaman_and_survives_brief_occlusion(self):
        self.in_200(auto_balance=90000, auto_started_at=100)
        scene = replace(ROOM_200, reticle_mode=True, shaman=False, lock_on_shaman=False, auto_spend_rate=600)
        video = Reading(scene, {"exit": (30, 30)}, "arena", exit_from_video=True, balance_captured_at=10.)
        self.controller.update(video)
        second = replace(scene, shaman=True, other_shaman=True, shaman_lock_ready=True)
        fresh = replace(video, scene=second, exit_from_video=False, balance_captured_at=10.4)
        refresh = Mock(return_value=fresh)
        with patch("hunt.runtime.time", return_value=108):
            self.controller.step(Mock(), self.tap, lambda: True, refresh_exit=refresh)
        refresh.assert_called_once()
        self.assertEqual(self.clicks, [])
        self.reload()
        self.assertIsNone(self.session.decision(scene, 108.5)[0])
        self.assertEqual(self.session.decision(scene, 110)[0], "exit")
        self.assertEqual(self.session.decision(replace(scene, other_shaman=False), 108.5)[0], "exit")

    def test_video_balance_spike_with_a_second_shaman_rechecks_at_deadline(self):
        self.in_200(auto_balance=44100, auto_balance_step=100, auto_started_at=100)
        scene = replace(ROOM_200, coins=None, coins_quantized=4390000, other_shaman=True,
                        reticle_mode=True, auto_spend_rate=600)
        video = Reading(scene, {"exit": (30, 30)}, "arena", exit_from_video=True, balance_captured_at=10.)
        self.controller.update(video)
        raw = replace(video, scene=replace(scene, coins_quantized=43900), exit_from_video=False,
                      balance_captured_at=10.3)
        with patch("hunt.runtime.time", return_value=108):
            self.controller.step(lambda: raw, self.tap, lambda: True)
        self.assertEqual(self.clicks, [])
        self.assertEqual(self.session.spent, 200)

    def test_one_unknown_video_frame_keeps_first_clear_observation(self):
        watch = PortraitWatch.__new__(PortraitWatch)
        watch.exit_prepared = (100, Reading(ROOM_200, {"exit": (30, 30)}, "arena"), ())
        watch.size, watch.screen, watch.blockers = (120, 220), "arena", ()
        watch.absent_at = watch.exit_sighting = None
        watch.opening_portrait = watch.opening_body = watch.only_opening_at = None
        watch.opening_reticle = None
        watch.alternate_portrait = watch.alternate_reticle = None
        watch.profile, watch.ready = Mock(), Mock()
        watch.profile.video_shaman.return_value = False, False, None, None
        watch.hud_matches = Mock(side_effect=[True, False, True])
        with patch("hunt.worker.cv2.resize"), patch("hunt.worker.perf_counter", side_effect=[100.2, 100.2, 100.4, 100.4, 100.6, 100.6]):
            watch.observe_exit(Mock(received_at=100.2, number=1))
            self.assertIsNone(watch.exit_sighting[2].scene.shaman)
            watch.observe_exit(Mock(received_at=100.4, number=2))
            self.assertEqual(watch.exit_sighting[1], 1)
            watch.observe_exit(Mock(received_at=100.6, number=3))
        self.assertFalse(watch.exit_sighting[2].scene.shaman)

    def test_exit_recheck_skips_inflight_frame_and_falls_back_when_icon_changes(self):
        watch = PortraitWatch.__new__(PortraitWatch)
        watch.active = watch.firing = True
        watch.video = Mock(error=None)
        watch.error = None
        watch.stop, watch.ready = Mock(), Mock()
        watch.stop.is_set.return_value = False
        watch.used_exit_frame = 10
        video = Reading(ROOM_200, {"exit": (30, 30)}, "arena", exit_from_video=True)
        watch.exit_prepared = (99.8, video, ())
        second = replace(video, scene=replace(ROOM_200, other_shaman=True))
        frames = iter(((99.91, 11, video), (100.06, 12, second)))
        watch.ready.wait.side_effect = lambda _: setattr(watch, "exit_sighting", next(frames))
        with patch("hunt.worker.perf_counter", return_value=100.1) as now:
            now.side_effect = [100., 100.05, 100.1]
            self.assertEqual(watch.confirm_exit(), second)
        self.assertEqual(watch.used_exit_frame, 12)
        watch.ready.wait.side_effect = None
        watch.exit_prepared = (100.1, replace(video, scene=READY_200), ())
        self.assertIsNone(watch.confirm_exit())

    def test_new_native_or_resumed_lock_drops_old_video_and_tracks_another_portrait(self):
        watch = PortraitWatch.__new__(PortraitWatch)
        watch.exit_prepared = (100, Reading(ROOM_200, {"exit": (30, 30)}, "arena"), ())
        watch.size, watch.screen, watch.blockers = (1080, 2400), "arena", ()
        watch.opening_reticle = (99.5, (20, 285))
        watch.exit_sighting = (99.6, 13, Mock())
        watch.profile, watch.ready = Mock(), Mock()
        watch.profile.video_shaman.return_value = True, False, None, (1002, 1656)
        watch.profile.video_other_shaman.return_value = False, True
        watch.profile.reticles = {"arena": Mock()}
        watch.profile.reticles["arena"].near_position.return_value = None
        watch.hud_matches = Mock(return_value=True)
        with patch("hunt.worker.cv2.resize"), patch("hunt.worker.perf_counter", return_value=100.2):
            watch.begin_tracking((44, 712), age=6)
            self.assertIsNone(watch.exit_sighting)
            self.assertIsNone(watch.opening_reticle)
            watch.observe_exit(Mock(received_at=100.1, number=14))
        self.assertEqual(watch.profile.video_other_shaman.call_args.args[2], (44, 712))
        self.assertTrue(watch.exit_sighting[2].scene.other_shaman)
        self.assertEqual(watch.alternate_portrait, (100.1, (1002, 1656)))

    def test_game_can_lock_an_existing_body_instead_of_the_opening_portrait(self):
        self.in_200()
        first = replace(READY_200, shaman_portrait=(47, 711), shaman_body=(325, 533), reticle_mode=True)
        with patch("hunt.runtime.time", return_value=100):
            self.feed(first)
        self.reload()
        self.assertEqual(self.session.opening_body, (325, 533))
        watch = PortraitWatch.__new__(PortraitWatch)
        watch.size, watch.screen, watch.blockers = (1080, 2400), "arena", ()
        watch.profile, watch.ready = Mock(), Mock()
        watch.profile.reticles = {"arena": Mock(scale=.4)}
        watch.profile.reticles["arena"].near_position.return_value = None
        watch.profile.reticles["arena"].covered_position.return_value = None
        watch.profile.with_shaman_body.side_effect = lambda r, _, **kwargs: r
        watch.hud_matches = Mock(return_value=True)
        active = replace(ROOM_200, reticle_mode=True, locks=3, coins=89600)
        with patch("hunt.worker.cv2.resize"), patch("hunt.worker.perf_counter", return_value=100.) as clock:
            watch.begin_tracking(self.session.opening_portrait, 0, body=self.session.opening_body)
            for n, point in enumerate(((297, 540), (294, 541), (285, 547), (270, 556), (260, 560))):
                now = clock.return_value = 100.6 + n * .45
                watch.exit_prepared = now, Reading(active, {"exit": (30, 30)}, "arena"), ()
                portrait = (47, 711) if n < 3 else None
                watch.profile.video_shaman.return_value = bool(portrait), False, point, portrait
                watch.profile.video_other_shaman.return_value = True, n in (1, 2)
                watch.observe_exit(Mock(received_at=now, number=n, image=np.zeros((960, 432, 3), np.uint8)))
                scene = watch.exit_sighting[2].scene
                self.session.reconcile(scene, now)
                self.assertEqual(scene.lock_on_shaman, n >= 1)
                self.assertIsNone(self.session.decision(scene, now)[0])
            self.assertIsNone(self.session.opening_portrait)
            self.assertFalse(self.session.rotate)
            self.assertIsNone(self.session.target_started_at)
            self.assertEqual(self.session.shaman_reticle, (260, 560))
            self.assertEqual(self.session.decision(scene, 108)[0], "exit")

    def test_new_portrait_during_a_reticle_gap_still_defers_exit_after_a_body_switch(self):
        self.in_200(auto_started_at=100, auto_balance=90000, target_started_at=102,
                    shaman_locked_at=109.7, shaman_reticle=(320, 550))
        watch = PortraitWatch.__new__(PortraitWatch)
        watch.size, watch.screen, watch.blockers = (1080, 2400), "arena", ()
        watch.tracking_lock = Lock()
        watch.profile, watch.ready = Mock(), Mock()
        watch.profile.video_shaman.return_value = True, False, None, (45, 715)
        watch.profile.video_other_shaman.return_value = False, True
        watch.profile.reticles = {"arena": Mock()}
        watch.profile.reticles["arena"].near_position.return_value = None
        watch.profile.with_shaman_body.side_effect = lambda r, _, **kwargs: r
        watch.hud_matches = Mock(return_value=True)
        active = replace(ROOM_200, reticle_mode=True, auto_spend_rate=600)
        watch.exit_prepared = (109.8, Reading(active, {"exit": (30, 30)}, "arena"), ())
        with patch("hunt.worker.time", return_value=109.8), patch("hunt.worker.cv2.resize"), \
                patch("hunt.worker.perf_counter", return_value=110.1):
            watch.track_session(self.session, 109.8)
            watch.observe_exit(Mock(received_at=110.1, number=2))
        self.assertEqual(watch.profile.video_other_shaman.call_args.args[2], (800, 1375))
        self.assertEqual(watch.alternate_portrait, (110.1, (45, 715)))
        scene = watch.exit_sighting[2].scene
        self.assertFalse(scene.lock_on_shaman)
        self.assertIsNone(scene.shaman_body)
        self.assertIsNone(self.session.decision(scene, 110.1)[0])

        # The last Shaman track has expired. The new bottom-right portrait
        # is still far from the live reticle, even as the timer expires.
        watch.profile.video_shaman.return_value = True, False, (180, 552), (1005, 1659)
        watch.profile.video_other_shaman.side_effect = lambda _, name, ref, **kw: (
            ref == (1005, 1659), ref != (1005, 1659))
        watch.exit_prepared = (111.1, watch.exit_prepared[1], ())
        with patch("hunt.worker.cv2.resize"), patch("hunt.worker.perf_counter", return_value=111.5):
            for i in (3, 4):
                watch.observe_exit(Mock(received_at=111 + i / 10, number=i, image=np.zeros((960, 432, 3), np.uint8)))
        current = watch.exit_sighting[2]
        self.assertTrue(current.scene.other_shaman)
        self.assertEqual(watch.alternate_portrait, (111.4, (1005, 1659)))
        self.assertNotIn("retarget", current.controls)
        self.assertIsNone(self.session.decision(current.scene, 111.5)[0])

    def test_hidden_second_portrait_needs_two_reticles_in_its_own_entry_lane(self):
        watch = PortraitWatch.__new__(PortraitWatch)
        watch.size = (1080, 2400)
        watch.begin_tracking((47, 715), 0)
        watch.alternate_portrait = (100.7, (1002, 715))
        self.assertIsNone(watch.follow_alternate_reticle(None, (39, 207), 102.1))
        self.assertIsNone(watch.follow_alternate_reticle(None, (401, 251), 106.4))
        self.assertIsNone(watch.follow_alternate_reticle(None, (175, 566), 106.5))
        self.assertIsNone(watch.follow_alternate_reticle(None, (398, 253), 106.6))
        self.assertEqual(watch.follow_alternate_reticle(None, (396, 256), 106.7), (396, 256))
        self.assertIsNone(watch.follow_alternate_reticle(None, (396, 256), 108.1))
        watch.begin_tracking((1002, 715), 0)
        self.assertIsNone(watch.alternate_portrait)
        self.assertIsNone(watch.alternate_reticle)

    def test_clipped_hit_only_bridges_two_observations_at_a_recent_alternate_edge(self):
        watch = PortraitWatch.__new__(PortraitWatch)
        watch.size = (1080, 2400)
        watch.begin_tracking((47, 715), 0)
        watch.alternate_portrait = (100., (1002, 715))
        image = np.zeros((960, 432, 3), np.uint8)
        image[210:264, :50] = (0, 0, 185)
        self.assertFalse(watch.entering_under_fire(Mock(received_at=100.3, image=image)))
        image = cv2.flip(image, 1)
        self.assertFalse(watch.entering_under_fire(Mock(received_at=100.4, image=image)))
        self.assertTrue(watch.entering_under_fire(Mock(received_at=100.6, image=image)))
        self.assertFalse(watch.entering_under_fire(Mock(received_at=102.9, image=image)))
        self.assertFalse(watch.entering_under_fire(Mock(received_at=103.3, image=image)))
        watch.begin_tracking((1002, 715), 0)
        self.assertIsNone(watch.entry_hit_at)

    def test_covered_opening_needs_two_distant_reticles_and_two_clear_frames(self):
        watch = PortraitWatch.__new__(PortraitWatch)
        active = replace(ROOM_200, reticle_mode=True)
        watch.exit_prepared = (100, Reading(active, {"exit": (30, 30)}, "arena"), ())
        watch.size, watch.screen, watch.blockers = (1080, 2400), "arena", ()
        watch.profile, watch.ready = Mock(), Mock()
        watch.profile.with_shaman_body.side_effect = lambda reading, _, **kwargs: reading
        watch.hud_matches = Mock(return_value=True)
        watch.follow_opening_reticle = Mock(return_value=None)
        for point, age, expected in (((97, 440), .4, True), ((20, 649), .4, False),
                                     ((97, 440), 1.2, False)):
            with self.subTest(point=point, age=age), patch("hunt.worker.cv2.resize"), \
                    patch("hunt.worker.perf_counter", return_value=100.2) as now:
                self.in_200(auto_balance=90000, auto_started_at=99)
                watch.begin_tracking((43, 1683), age=1.2)
                watch.opening_portrait = (99., 100.2-age, (43, 1683))
                watch.profile.video_shaman.return_value = False, False, point, None
                for number in (1, 2):
                    now.return_value = 100. + .1 * number
                    watch.observe_exit(Mock(received_at=now.return_value, number=number))
                    scene = watch.exit_sighting[2].scene
                    self.session.reconcile(scene, now.return_value)
                    self.assertEqual(self.session.rotate, expected and number == 2)
                if expected:
                    self.assertEqual(self.session.decision(scene, 100.3)[0], "exit")
                    self.assertIsNone(self.session.decision(replace(scene, other_shaman=True), 100.3)[0])

    def test_clipped_reticle_follows_opening_after_two_nearby_observations(self):
        watch = PortraitWatch.__new__(PortraitWatch)
        watch.size, watch.screen = (1080, 2400), "arena"
        watch.opening_portrait = (100, 100, (50, 1675))
        watch.opening_reticle = None
        detector = Mock(scale=.4)
        detector.near_position.side_effect = [(18, 654), (24, 646), (23, 643), None]
        detector.covered_position.return_value = None
        watch.profile = Mock(reticles={"arena": detector})
        self.assertIsNone(watch.follow_opening_reticle(None, None, 101.6))
        self.assertEqual(watch.follow_opening_reticle(None, None, 102), (24, 646))
        self.assertEqual(watch.follow_opening_reticle(None, (210, 440), 102.3), (23, 643))
        self.assertIsNone(watch.follow_opening_reticle(None, (210, 440), 102.5))

    def test_occluded_reticle_needs_the_same_opening_portrait_and_two_frames(self):
        watch = PortraitWatch.__new__(PortraitWatch)
        watch.size, watch.screen = (1080, 2400), "arena"
        watch.opening_portrait = (100., 100., (1000, 1680))
        watch.opening_reticle = None
        detector = Mock(scale=.4)
        detector.near_position.return_value = None
        detector.covered_position.side_effect = [(416, 702), (414, 700)]
        watch.profile = Mock(reticles={"arena": detector})
        self.assertIsNone(watch.follow_opening_reticle(None, None, 101.4, portrait=(30, 1680)))
        detector.covered_position.assert_not_called()
        self.assertIsNone(watch.follow_opening_reticle(None, None, 101.7, portrait=(1004, 1684)))
        self.assertEqual(watch.follow_opening_reticle(None, None, 102., portrait=(1004, 1684)), (414, 700))
        detector.covered_position.assert_called_with(None, (402, 674), after_portrait=False)

    def test_covered_reticle_follows_recent_portrait_as_shaman_enters_arena(self):
        watch = PortraitWatch.__new__(PortraitWatch)
        watch.size, watch.screen = (1080, 2400), "arena"
        watch.opening_portrait = (100., 103.3, (1000, 715))
        watch.opening_reticle = None
        detector = Mock(scale=.4)
        detector.near_position.return_value = None
        detector.covered_position.side_effect = [(407, 199), (404, 206)]
        watch.profile = Mock(reticles={"arena": detector})
        self.assertIsNone(watch.follow_opening_reticle(None, None, 104.0))
        self.assertEqual(watch.follow_opening_reticle(None, None, 104.5), (404, 206))
        detector.covered_position.assert_called_with(None, (400, 286), after_portrait=True)

    def test_stable_reticle_turn_exits_immediately_if_no_other_shaman(self):
        self.in_200(auto_balance=90000, auto_started_at=100)
        locked = replace(ROOM_200, reticle_mode=True, reticle_point=(415, 699))
        self.session.reconcile(locked, 101)
        turned = replace(locked, lock_on_shaman=False, shaman=False, reticle_point=(395, 595),
                         reticle_stable=True, other_shaman=True)
        self.session.reconcile(turned, 102)
        self.assertTrue(self.session.rotate)
        self.assertIsNone(self.session.decision(turned, 102)[0])
        self.assertEqual(self.session.decision(replace(turned, other_shaman=False), 102.1),
                         ("exit", "准星已切换目标，场内无其他萨满，退出 200 倍场"))

    def test_calibrated_balance_counts_debits_in_the_same_display_units_after_restart(self):
        self.in_200(budget=20000)
        opening = replace(READY_200, coins=None, coins_quantized=456200, auto_stop_margin=2600)
        self.feed(opening)
        self.assertEqual(self.session.auto_balance_step, 100)
        self.assertEqual(self.clicks, [(20, 20)])
        self.reload()
        ongoing = replace(ROOM_200, coins=None, coins_quantized=454000, locks=3, auto_stop_margin=2600)
        self.feed(ongoing)
        self.assertEqual(self.session.spent, 2200)
        self.assertEqual(self.clicks, [(20, 20)])
        self.feed(replace(ongoing, coins_quantized=453800, shaman=False, lock_on_shaman=False))
        self.assertEqual(self.clicks, [(20, 20), (30, 30)])
        self.feed(replace(LOBBY, coins=452500))
        self.assertEqual(self.session.auto_balance, 453800)
        self.feed(replace(LOBBY, coins=None, coins_quantized=452600))
        self.assertIsNone(self.session.auto_balance)
        self.assertEqual(self.session.spent, 3600)

    def test_pending_exit_settles_when_the_lobby_switches_to_integer_coins(self):
        self.in_200(budget=18000, spent=3400, auto_balance=10900, auto_balance_step=100,
                    pending=Pending("exit", sent_at=100), room_exit_reason="总预算剩余达到退场预留")
        self.controller.ledger.save(self.session)
        self.reload()
        self.feed(replace(LOBBY, multiplier=200, coins=7763), allowed=False)
        self.controller.reconcile(self.controller.stable, 111)
        self.assertIsNone(self.session.auto_balance)
        self.assertIsNone(self.session.pending)
        self.assertTrue(self.session.lobby_seen)
        self.assertEqual(self.session.spent, 6600)
        self.controller.reconcile(self.controller.stable, 112)
        self.assertEqual(self.session.spent, 6600)
        self.assertEqual(self.clicks, [])

    def test_200x_debits_continue_after_integer_balance_appears_in_arena(self):
        self.in_200(auto_balance=12000, auto_balance_step=100)
        active = replace(ROOM_200, coins=9856)
        self.session.reconcile(active)
        self.assertEqual(self.session.spent, 2200)
        self.session.reconcile(replace(active, coins=9656))
        self.assertEqual(self.session.spent, 2400)

    def test_bad_arena_balance_followed_by_20_33_wan_in_lobby_settles_after_restart(self):
        self.in_200(budget=None, spent=2400, auto_balance=203900, auto_balance_step=100,
                    pending=Pending("exit"))
        wrong = replace(ROOM_200, coins=None, coins_quantized=103300)
        frame = Reading(wrong, {}, "arena", exit_from_video=True, balance_captured_at=50)
        for _ in range(2):
            self.controller.update(frame)
            self.controller.step(lambda: frame, self.tap, lambda: True)
        saved = Ledger(self.path).load()
        self.assertEqual((saved.spent, saved.auto_balance), (2400, 203900))
        self.assertEqual(saved.pending.action, "exit")
        self.reload()
        lobby = replace(LOBBY, multiplier=200, coins_quantized=203300, coins_abbreviated="20.33万")
        self.feed(lobby, buttons={})
        self.feed(lobby, buttons={})
        self.assertEqual(self.session.spent, 3000)
        self.assertIsNone(self.session.auto_balance)
        self.assertIsNone(self.session.pending)
        self.assertTrue(self.session.lobby_seen)
        self.assertEqual(self.clicks, [])

    def test_unlimited_round_resumes_from_an_old_ledger_with_a_conflicting_lobby_balance(self):
        self.in_200(budget=None, spent=19600, auto_balance=730000, auto_balance_step=100,
                    auto_started_at=100, pending=Pending("exit", sent_at=105))
        self.controller.ledger.save(self.session)
        data = json.loads(self.path.read_text(encoding="utf-8"))
        data.pop("exit_seconds")
        data.update(room_spent=0, room_cap=5700, last_room_debit=2800, last_exit_reason="扣费无法确认")
        self.path.write_text(json.dumps(data), encoding="utf-8")
        self.reload()
        lobby = replace(LOBBY, multiplier=200, coins_quantized=464700)
        self.feed(lobby)
        self.assertEqual(self.clicks, [(50, 50)])
        self.reload()
        self.assertIsNone(self.session.auto_balance)
        self.assertTrue(self.session.spend_incomplete)
        self.assertEqual(self.session.spent, 19600)
        saved = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(saved["exit_seconds"], 8)
        self.assertFalse({"room_spent", "room_cap", "last_room_debit", "last_exit_reason"} & saved.keys())
        worker = Worker(Mock(), self.path.parent)
        worker.controller = self.controller
        self.assertIn("新一轮", worker.begin_session(object(), 20000, 5, False, self.session.device))

    def test_conflicting_lobby_balance_keeps_the_ledger_and_logs_once_per_reading(self):
        self.in_200(budget=40000, spent=19600, auto_balance=730000, auto_balance_step=100,
                    pending=Pending("exit", sent_at=100))
        log = HuntLog(self.path.parent / "hunt.jsonl")
        self.addCleanup(log.close)
        lobby = replace(LOBBY, multiplier=200, coins_quantized=464700)
        for seconds in (12, 13, 535):
            reason = self.feed(lobby, buttons={})
            self.assertIn("上次记录 730,000，大厅 464,700，差额 265,300", reason)
            log.wait(self.session, lobby, f"{reason} · 已连续 {seconds} 秒未确认")
        self.assertEqual((self.session.spent, self.session.pending.action), (19600, "exit"))
        self.assertEqual(self.clicks, [])
        updated = replace(lobby, coins_quantized=464500)
        log.wait(self.session, updated, self.feed(updated, buttons={}))
        records = [json.loads(line) for line in log.path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["游戏余额"] for r in records], [464700, 464500])

    def test_native_reread_after_a_bad_video_balance_avoids_a_spurious_exit(self):
        self.in_200(auto_balance=203900, auto_balance_step=100)
        wrong = replace(ROOM_200, coins=None, coins_quantized=103300)
        video = Reading(wrong, {"exit": (30, 30)}, "arena", exit_from_video=True, balance_captured_at=50)
        self.controller.update(video)
        raw = replace(video, scene=replace(wrong, coins_quantized=203700), exit_from_video=False,
                      balance_captured_at=51)
        reread = Mock(return_value=raw)
        self.controller.step(reread, self.tap, lambda: True)
        reread.assert_called_once()
        self.assertEqual(self.clicks, [])
        self.assertEqual((self.session.spent, self.session.auto_balance), (200, 203700))

    def test_large_lobby_debit_requires_two_distinct_captures_and_is_booked_once(self):
        self.in_200(budget=None, spent=600, auto_balance=303300,
                    auto_balance_step=100, pending=Pending("exit", sent_at=100))
        lobby = Reading(replace(LOBBY, multiplier=200, coins_quantized=203300), {}, "lobby",
                        balance_captured_at=100)

        def step(frame):
            self.controller.update(frame)
            self.controller.step(lambda: frame, self.tap, lambda: True)

        self.controller.update(lobby)
        step(lobby)
        self.assertIsNotNone(self.controller.balance_review)
        step(lobby)
        step(replace(lobby, balance_captured_at=99))
        self.assertEqual(Ledger(self.path).load().auto_balance, 303300)
        self.reload()
        self.controller.update(lobby)
        step(lobby)
        self.assertEqual((self.session.spent, self.session.pending.action), (600, "exit"))
        step(replace(lobby, balance_captured_at=101))
        step(replace(lobby, balance_captured_at=102))
        saved = Ledger(self.path).load()
        self.assertEqual(saved.spent, 100600)
        self.assertIsNone(saved.auto_balance)
        self.assertIsNone(saved.pending)
        self.assertTrue(saved.lobby_seen)
        self.assertEqual(self.clicks, [])

    def test_large_debit_triggers_recheck_and_an_unrelated_balance_cannot_confirm_it(self):
        self.in_200(auto_balance=10000)

        def read(coins, at):
            frame = Reading(replace(ROOM_200, coins=coins), {}, "arena", balance_captured_at=at)
            self.controller.reconcile(frame)

        read(9200, 10)
        self.assertEqual(self.session.spent, 800)
        read(4200, 11)
        read(4000, 12)
        read(None, 13)
        self.assertEqual(self.session.auto_balance, 9200)
        read(4000, 14)
        self.assertEqual(self.session.spent, 800)
        read(4000, 15)
        self.assertEqual(self.session.auto_balance, 4000)

    def test_active_exit_uses_fast_fresh_read_and_waits_if_another_shaman_appears(self):
        self.in_200(spent=5000, auto_balance=90000)
        clear = replace(ROOM_200, shaman=False, lock_on_shaman=False)
        stable = Reading(clear, {"exit": (30, 30)}, "arena")
        self.controller.update(stable)
        self.controller.update(stable)
        full_refresh = Mock(side_effect=AssertionError("full score scan on exit"))
        short_refresh = Mock(return_value=replace(stable, scene=ROOM_200))
        self.controller.step(full_refresh, self.tap, lambda: True, refresh_exit=short_refresh)
        self.assertEqual(self.clicks, [])
        short_refresh.assert_called_once()
        self.controller.update(stable)
        self.controller.update(stable)
        short_refresh.return_value = stable
        self.controller.step(full_refresh, self.tap, lambda: True, refresh_exit=short_refresh)
        self.assertEqual(self.clicks, [(30, 30)])

    def test_auto_fire_drops_without_target_confirmation_exit_even_if_active_icon_is_missing(self):
        self.in_200()
        self.feed(READY_200)
        self.feed(replace(READY_200, coins=89800, lock_active=None))
        self.assertEqual(self.clicks, [(20, 20), (30, 30)])
        self.assertEqual(self.session.spent, 200)

    def test_no_lock_target_evidence(self):
        self.in_200()
        scene = replace(READY_200, lock_target_readable=False)
        self.assertIn("等待确认开启锁定会瞄准萨满", self.feed(scene))
        self.assertEqual(self.clicks, [])

    def test_lock_exhaustion_requires_confirmed_end(self):
        self.in_200()
        empty = replace(ROOM_200, locks=0, cost=None)
        self.feed(empty)
        self.feed(replace(empty, lock_active=None))
        self.assertEqual(self.clicks, [])
        self.feed(replace(empty, lock_active=False))
        self.feed(replace(LOBBY, locks=0))
        self.assertEqual(self.clicks, [(30, 30), (40, 40)])

    def test_last_lock_goes_straight_to_farming_when_lobby_has_no_stock_field(self):
        self.in_200(auto_started_at=100, auto_balance=90000, pending=Pending(
            "lock", opening_locks=1, opening_coins=90000, sent_at=100))
        empty = replace(ROOM_200, locks=0, coins=89600)
        with patch("hunt.runtime.time", return_value=101):
            self.feed(empty)
        self.assertEqual(self.clicks, [])
        self.reload()
        with patch("hunt.runtime.time", return_value=108):
            self.feed(replace(empty, locks=None))
        self.reload()
        self.feed(Scene("lobby", 200, coins=89000))
        self.assertEqual(self.clicks, [(30, 30), (41, 41)])
        self.assertEqual((self.session.target, self.session.spent), (1, 1000))

    def test_empty_lock_does_not_restart_farming_after_budget_is_spent(self):
        self.in_200(budget=1000, auto_started_at=100, auto_balance=90000)
        self.feed(replace(ROOM_200, locks=0, coins=89400))
        reason = self.feed(Scene("lobby", 200, coins=89000))
        self.assertIn("总预算已用完", reason)
        self.assertEqual(self.clicks, [(30, 30)])

    def test_other_boss_waits_and_recognized_outcomes_rotate(self):
        for outcome in ("kill", "left"):
            with self.subTest(outcome=outcome):
                self.clicks.clear()
                self.in_200(spent=500)
                other = replace(ROOM_200, shaman=False, lock_on_shaman=False)
                self.feed(replace(other, shaman_outcome=outcome))
                self.assertEqual(self.clicks, [])
                self.feed(ROOM_200, buttons={})
                self.feed(other)
                self.assertEqual(self.clicks, [])
                self.feed(replace(other, shaman_outcome=outcome))
                if outcome == "left":
                    self.assertEqual(self.clicks, [])
                    continue
                self.assertEqual(self.clicks, [(30, 30)])
                self.feed(Scene())
                self.assertEqual(self.session.spent, 500)
                self.feed(replace(LOBBY, locks=4))
                self.assertEqual(self.clicks[-1], (50, 50))
                self.assertEqual(self.session.spent, 500)
                self.feed(other)
                self.assertFalse(self.session.lobby_seen)
                self.assertEqual(self.session.spent, 500)

    def test_budget_exit_accepts_changing_fresh_balance_and_reconciles_final_debit(self):
        self.in_200(spent=4200)
        self.feed(READY_200)
        absent = replace(ROOM_200, shaman=False, lock_on_shaman=False)
        self.feed(replace(absent, coins=89600), fresh=replace(absent, coins=89400))
        self.assertEqual(self.session.spent, 4800)
        self.assertEqual(self.clicks, [(20, 20), (30, 30)])
        self.reload()
        self.feed(replace(LOBBY, coins_abbreviated="8.92万"))
        self.assertEqual(self.clicks, [(20, 20), (30, 30)])
        self.feed(replace(LOBBY, coins=89200))
        self.assertIsNone(self.session.auto_balance)
        self.assertEqual(self.session.spent, 5000)
        self.feed(replace(ROOM_200, shaman=False, lock_active=False, lock_on_shaman=False))
        self.assertEqual(self.session.spent, 5000)

    def test_lock_requires_headroom_for_exit(self):
        for kwargs, scene, reason in (
            (dict(budget=500, spent=400), READY_200, "总预算"),
            (dict(), replace(READY_200, coins=399), "余额不足"),
            (dict(), replace(READY_200, auto_stop_margin=None), "退场余量"),
        ):
            with self.subTest(reason=reason):
                self.in_200(**kwargs)
                self.assertIn(reason, self.feed(scene))
                self.assertEqual(self.clicks, [])

    def test_prelock_low_balance_uses_one_new_native_read_and_reserves_the_actual_amount(self):
        # A previous farm balance and a prefix are both unsuitable as the lock's opening balance.
        self.feed(replace(ROOM_1, coins=5448), buttons={})
        self.in_200(budget=None)
        prefix = Reading(replace(READY_200, coins=54), {"lock": (20, 20)}, "arena", balance_captured_at=10)
        self.controller.update(prefix)
        self.controller.update(prefix)
        recovered = replace(prefix, scene=replace(READY_200, coins=5421), balance_captured_at=11)
        refresh = Mock(side_effect=AssertionError("native precheck already verified the lock"))
        reread = Mock(return_value=recovered)
        self.controller.step(refresh, self.tap, lambda: True, refresh_balance=reread)
        reread.assert_called_once()
        self.assertEqual(self.clicks, [(20, 20)])
        saved = Ledger(self.path).load()
        self.assertEqual((saved.auto_balance, saved.pending.opening_coins, saved.spent), (5421, 5421, 0))

    def test_true_low_balance_is_rechecked_once_and_never_enables_lock(self):
        self.in_200(budget=None)
        low = Reading(replace(READY_200, coins=54), {"lock": (20, 20)}, "arena", balance_captured_at=10)
        self.controller.update(low)
        self.controller.update(low)
        reread = Mock(return_value=replace(low, balance_captured_at=11))
        for _ in range(2):
            self.assertIn("余额不足", self.controller.step(Mock(), self.tap, lambda: True, refresh_balance=reread))
        reread.assert_called_once()
        self.assertEqual(self.clicks, [])
        self.assertIsNone(self.session.auto_balance)

    def test_readable_native_recheck_opens_in_the_same_room_in_either_budget_mode(self):
        ready = replace(READY_200, coins=None)
        for budget in (20000, None):
            with self.subTest(budget=budget):
                self.clicks.clear()
                self.in_200(budget=budget)
                self.feed(ready, fresh=replace(ready, coins_quantized=467300))
                self.assertEqual(self.clicks, [(20, 20)])
                self.assertEqual(self.session.auto_balance, 467300)
                self.assertFalse(self.session.spend_incomplete)

    def test_unlimited_unreadable_wallet_rereads_once_and_keeps_the_timer_across_restart(self):
        self.in_200(budget=None, spent=600, exit_seconds=6.5)
        log = HuntLog(self.path.parent / "hunt.jsonl")
        self.addCleanup(log.close)
        self.controller.diagnostics = log
        crop = np.full((35, 120, 3), 47, np.uint8)
        ready = replace(READY_200, coins=None)
        incomplete = Reading(ready, {"lock": (20, 20)}, "arena", balance_captured_at=10,
                             balance_crop=crop, balance_texts=(("54",), ("",), ("54",)))
        self.controller.update(incomplete)
        self.controller.update(incomplete)
        reread = Mock(return_value=replace(incomplete, balance_captured_at=11))
        with patch("hunt.runtime.time", return_value=100):
            self.controller.step(Mock(), self.tap, lambda: True, refresh_balance=reread)
        reread.assert_called_once()
        self.assertEqual(self.clicks, [(20, 20)])
        events = [json.loads(line) for line in log.path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([e["事件"] for e in events], ["开锁前余额复读失败", "开锁指令已发送"])
        self.assertEqual(events[0]["各裁图读数"], [["54"], [""], ["54"]])
        saved_crop = np.frombuffer((log.path.parent / events[0]["余额裁图"]).read_bytes(), np.uint8)
        np.testing.assert_array_equal(cv2.imdecode(saved_crop, cv2.IMREAD_COLOR), crop)
        self.reload()
        self.assertTrue(self.session.spend_incomplete)
        self.assertIsNone(self.session.auto_balance)
        self.assertEqual(self.session.auto_started_at, 100)
        active = replace(ROOM_200, coins=None, locks=3)
        with patch("hunt.runtime.time", return_value=106.49):
            self.feed(active)
            self.feed(active)
            self.assertEqual(self.clicks, [(20, 20)])
        with patch("hunt.runtime.time", return_value=106.5):
            self.feed(active)
        self.feed(LOBBY)
        self.assertEqual(self.clicks, [(20, 20), (30, 30), (50, 50)])
        self.assertEqual(self.session.spent, 600)
        self.assertFalse(self.session.auto_firing)

    def test_unlimited_counts_only_confirmed_debits_after_a_missing_opening_balance(self):
        for first, next_read in ((dict(coins=10000), dict(coins=9800)),
                                 (dict(coins=None, coins_quantized=467300), dict(coins=None, coins_quantized=467100))):
            with self.subTest(first=first):
                self.in_200(budget=None, spent=400)
                self.clicks.clear()
                self.feed(replace(READY_200, coins=None))
                self.feed(replace(ROOM_200, locks=3, **first))
                self.assertEqual(self.session.spent, 400)
                self.reload()
                self.feed(replace(ROOM_200, locks=3, **next_read))
                self.feed(replace(ROOM_200, locks=3, **next_read))
                self.assertEqual(self.session.spent, 600)
                self.assertEqual(self.clicks, [(20, 20)])

    def test_missing_balance_never_substitutes_for_a_verified_target_or_a_successful_tap(self):
        self.in_200(budget=None)
        ready = replace(READY_200, coins=None)
        self.feed(ready, fresh=replace(ready, shaman=False, shaman_lock_ready=False))
        self.feed(ready, fresh=Scene("lobby", 200))
        self.feed(ready, fresh=replace(ready, coins=0))
        self.feed(ready, allowed=False)
        self.feed(ready, tap=lambda point: False)
        self.assertEqual(self.clicks, [])
        self.reload()
        self.assertFalse(self.session.spend_incomplete)
        self.assertFalse(self.session.auto_firing)
        self.assertIsNone(self.session.pending)

    def test_unlimited_missing_wallet_still_exits_early_when_lock_ends(self):
        self.in_200(budget=None, exit_seconds=20)
        self.feed(replace(READY_200, coins=None))
        self.feed(replace(ROOM_200, coins=None, locks=3))
        self.feed(replace(READY_200, coins=None, locks=3))
        self.assertEqual(self.clicks, [(20, 20), (30, 30)])
        self.assertEqual(self.session.room_exit_reason, "已确认锁定效果结束，退出 200 倍场")

    def test_reused_prelock_frame_or_new_frame_without_target_cannot_authorize_a_lock(self):
        self.in_200()
        low = Reading(replace(READY_200, coins=54), {"lock": (20, 20)}, "arena", balance_captured_at=10)
        high = replace(low, scene=replace(READY_200, coins=5421))
        for frame in (high, replace(high, balance_captured_at=11, exit_from_video=True),
                      replace(high, balance_captured_at=12, scene=replace(high.scene, shaman=False,
                                                                         shaman_lock_ready=False))):
            self.controller.update(low)
            self.controller.update(low)
            self.controller.step(Mock(), self.tap, lambda: True, refresh_balance=lambda: frame)
            self.assertEqual(self.clicks, [])
            self.assertIsNone(self.session.pending)

    def test_confirmed_end_exits_early_without_starting_another_lock(self):
        self.in_200()
        with patch("hunt.runtime.time", return_value=100):
            self.feed(READY_200)
        with patch("hunt.runtime.time", return_value=102):
            self.feed(replace(ROOM_200, coins=89200, locks=3))
        inactive = replace(READY_200, coins=89200, locks=3)
        with patch("hunt.runtime.time", return_value=103):
            self.feed(inactive)
        self.assertEqual(self.clicks, [(20, 20), (30, 30)])
        self.assertEqual(self.session.room_exit_reason, "已确认锁定效果结束，退出 200 倍场")
        self.assertEqual(self.session.spent, 800)

    def test_total_budget_guard_exits_during_auto_fire_with_shaman_present(self):
        self.in_200(budget=1000)
        self.feed(READY_200)
        self.feed(replace(ROOM_200, coins=89400, locks=3))
        self.assertEqual(self.clicks, [(20, 20), (30, 30)])
        self.assertEqual(self.session.spent, 600)

    def test_unlimited_budget_enters_and_locks_after_passing_old_budget(self):
        self.in_200(budget=None, spent=50000)
        self.assertEqual(self.session.decision(replace(LOBBY, multiplier=200))[0], "enter_200")
        self.feed(READY_200)
        self.assertEqual(self.clicks, [(20, 20)])
        self.reload()
        self.assertIsNone(self.session.budget)
        self.feed(replace(ROOM_200, coins=89400, locks=3))
        self.assertEqual(self.session.spent, 50600)
        self.assertEqual(self.clicks, [(20, 20)])
        self.assertIsNone(self.session.lock_block(READY_200))
        self.assertIn("余额不足", self.session.lock_block(replace(READY_200, coins=400)))

    def test_unlimited_firing_exits_on_deadline_or_low_wallet_and_logs_total(self):
        scene = replace(ROOM_200, other_shaman=True, reticle_mode=True,
                        auto_spend_rate=600, auto_stop_margin=500, auto_total_margin=2600)
        self.in_200(budget=None, spent=50000, auto_start_spent=50000, auto_started_at=100,
                    auto_balance=90000)
        self.assertIsNone(self.session.decision(scene, 108.1)[0])
        self.assertEqual(self.session.decision(replace(scene, other_shaman=False), 108.1),
                         ("exit", "本次开锁已满 8 秒，退出 200 倍场"))
        self.session.auto_balance = 3200
        scene = replace(scene, coins=3200)
        self.assertEqual(self.session.decision(scene, 101), ("exit", "游戏余额达到退场预留"))
        self.assertIsNone(self.session.decision(scene, 100)[0])
        log = HuntLog(self.path.parent / "hunt.jsonl")
        self.addCleanup(log.close)
        with patch("hunt.diagnostics.time", return_value=101):
            log.record("退场指令已发送", self.session, scene)
        event = json.loads(log.path.read_text(encoding="utf-8"))
        self.assertEqual((event["总预算"], event["累计已扣"], event["预计未入账扣费"]), ("无上限", 50000, 600))
        self.assertNotIn("总预算剩余", event)
        self.assertNotIn("扣除预估后总预算剩余", event)

    def test_resume_switches_budget_without_clearing_debits_or_reservations(self):
        pending = Pending("shot", 90000, 200)
        self.in_200(budget=20000, spent=18000, pending=pending)
        worker = Worker(Mock(), self.path.parent)
        worker.controller = self.controller

        def resume(budget):
            return worker.begin_session(object(), budget, 5, False, self.session.device)

        self.assertIsNone(resume(None))
        self.assertIsNone(Ledger(self.path).load().budget)
        self.assertIn("已预留", resume(18199))
        self.assertIsNone(self.session.budget)
        self.assertIsNone(resume(18200))
        saved = Ledger(self.path).load()
        self.assertEqual((saved.budget, saved.spent, saved.pending), (18200, 18000, pending))

    def test_disconnect_reopen_and_delayed_debit_count_exactly_once(self):
        self.in_200(spent=1000)
        self.feed(READY_200)
        self.controller.disconnected()
        self.reload()
        self.feed(ROOM_200, allowed=False)
        self.feed(ROOM_200)
        self.assertEqual(self.session.spent, 1000)
        self.assertEqual(self.clicks, [(20, 20)])
        charged = replace(ROOM_200, coins=89400)
        for _ in range(3):
            self.feed(charged, buttons={})
        self.reload()
        self.assertEqual(self.session.spent, 1600)
        self.assertEqual(self.clicks, [(20, 20)])

    def test_last_shot_after_lock_ends_cannot_fund_another_lock(self):
        self.in_200(budget=1100, auto_balance=90000)
        inactive = replace(READY_200, coins=89400, locks=3)
        self.feed(inactive, buttons={})
        self.reload()
        self.feed(inactive)
        self.assertEqual(self.clicks, [(30, 30)])
        for _ in range(2):
            self.feed(replace(inactive, coins=89200), buttons={})
        self.assertEqual(self.session.spent, 800)
        self.reload()
        self.feed(replace(LOBBY, coins=89200), buttons={})
        self.assertEqual(self.session.spent, 800)
        self.assertIsNone(self.session.auto_balance)

    def test_unreadable_or_inconsistent_balance_cannot_replace_a_finished_lock_baseline(self):
        for coins in (None, 89500, 89600):
            with self.subTest(coins=coins):
                self.clicks.clear()
                self.in_200(auto_balance=90000)
                inactive = replace(READY_200, coins=89400)
                self.feed(inactive, buttons={})
                self.feed(replace(inactive, coins=coins))
                self.assertNotIn((20, 20), self.clicks)
                self.feed(replace(LOBBY, coins=89000), buttons={})
                self.assertEqual(self.session.spent, 1000)

    def test_cancelled_early_exit_keeps_the_final_debit_baseline(self):
        self.in_200(auto_balance=90000)
        inactive = replace(READY_200, coins=89400)
        self.feed(inactive, buttons={})
        cancelled = Mock(return_value=False)
        self.feed(inactive, tap=cancelled)
        cancelled.assert_called_once()
        self.reload()
        self.feed(replace(LOBBY, coins=89200), buttons={})
        self.assertEqual(self.session.spent, 800)

    def test_new_round_discards_an_unconfirmed_final_debit_in_the_same_room(self):
        self.in_200(auto_balance=90000, spent=1200)
        worker = Worker(Mock(), self.path.parent)
        worker.controller = self.controller
        inactive = replace(READY_200, coins=89400)
        self.feed(inactive, buttons={})
        self.assertIsNotNone(self.session.lock_end_balance)
        self.assertIsNone(worker.begin_session(object(), 5000, 5, True, self.session.device, activate=False))
        self.reload()
        self.assertEqual(self.session, Session("local-pixel", 5000, 5))

    def test_native_inactive_lock_is_rechecked_while_exit_video_is_available(self):
        self.in_200(auto_balance=90000, auto_started_at=100)
        worker = Worker(Mock(), self.path.parent)
        worker.controller = self.controller
        worker.allowed = Mock(return_value=True)
        active = Reading(replace(ROOM_200, reticle_mode=True), {}, "arena")
        inactive = replace(active, scene=replace(active.scene, lock_active=False))
        self.controller.update(active)
        watch = worker.portrait_watch = Mock(error=None)
        watch.video.error = None
        watch.consume_exit.return_value = (10., 1, active)
        watch.exit_prepared = (10., active, ())
        self.assertEqual(worker.next_reading(worker.device), (active, True))
        watch.exit_prepared = (11., inactive, ())
        worker.reading = Mock(return_value=(inactive, True))
        self.assertEqual(worker.next_reading(worker.device), (inactive, True))
        worker.reading.assert_called_once_with(worker.device)

    def test_timed_out_lock_leaves_room_without_retrying_lock(self):
        self.in_200()
        with patch("hunt.runtime.time", return_value=100):
            self.feed(READY_200)
        self.reload()
        with patch("hunt.runtime.time", return_value=107.99):
            self.feed(READY_200)
        self.assertEqual(self.clicks, [(20, 20)])
        with patch("hunt.runtime.time", return_value=108):
            self.feed(READY_200)
        self.assertEqual(self.clicks, [(20, 20), (30, 30)])

    def test_worker_resume_uses_new_frames_and_keeps_the_pending_shot(self):
        pending = Pending("shot", 90000, 200)
        initial = Session("emulator-5554/Pixel", spent=1000, room=200, pending=pending)
        Ledger(self.path).save(initial)
        device = Mock(serial="emulator-5554")
        device.instance_name.return_value = "Pixel"
        worker = Worker(device, self.path.parent)
        worker.load = Mock(return_value=None)
        worker.profile = Mock(verified=True)
        worker.reading = Mock(return_value=(Reading(ROOM_200, {"shot": (10, 10)}, "arena"), True))
        statuses = []

        def wait(_):
            statuses.append(worker.status)
            if len(statuses) == 2:
                worker.begin(20000, 5, False, 6.5)
            elif len(statuses) == 4:
                worker.stop.set()

        with patch.object(worker.stop, "wait", side_effect=wait):
            worker.run()
        self.assertFalse(statuses[2].running)
        self.assertTrue(statuses[2].starting)
        self.assertTrue(statuses[3].running)
        self.assertFalse(statuses[3].starting)
        device.tap.assert_not_called()
        self.assertEqual(Ledger(self.path).load().pending, pending)
        self.assertEqual(statuses[3].spent, 1000)
        self.assertEqual(statuses[3].exit_seconds, 6.5)

    def test_paused_worker_reconciles_game_auto_fire_without_input(self):
        initial = Session("emulator-5554/Pixel", room=200, target=200, auto_balance=90000)
        Ledger(self.path).save(initial)
        device = Mock(serial="emulator-5554")
        device.instance_name.return_value = "Pixel"
        worker = Worker(device, self.path.parent)
        worker.load = Mock(return_value=None)
        worker.profile = Mock(verified=True)
        fired = replace(ROOM_200, coins=89600)
        worker.reading = Mock(return_value=(Reading(fired, {"exit": (30, 30)}, "arena"), True))

        def wait(_):
            if worker.status.scene.multiplier == 200:
                worker.stop.set()

        with patch.object(worker.stop, "wait", side_effect=wait):
            worker.run()
        self.assertEqual(Ledger(self.path).load().spent, 400)
        self.assertIn("已暂停输入", worker.status.reason)
        device.tap.assert_not_called()
        device.swipe.assert_not_called()

    def test_paused_worker_rechecks_a_large_final_debit_on_a_new_native_capture(self):
        initial = Session("emulator-5554/Pixel", room=200, auto_balance=10900, auto_balance_step=100,
                          pending=Pending("exit"))
        Ledger(self.path).save(initial)
        device = Mock(serial="emulator-5554")
        device.instance_name.return_value = "Pixel"
        worker = Worker(device, self.path.parent)
        worker.load = Mock(return_value=None)
        worker.profile = Mock(verified=True)
        first = Reading(replace(LOBBY, multiplier=200, coins=903), {}, "lobby", balance_captured_at=20)
        worker.next_reading = Mock(side_effect=[(first, True), (first, True)])

        def reread(_):
            saved = Ledger(self.path).load()
            self.assertEqual((saved.spent, saved.auto_balance, saved.pending.action), (0, 10900, "exit"))
            worker.stop.set()
            return replace(first, balance_captured_at=21), True

        worker.reading = Mock(side_effect=reread)
        with patch.object(worker.stop, "wait"):
            worker.run()
        worker.reading.assert_called_once_with(device)
        saved = Ledger(self.path).load()
        self.assertEqual((saved.spent, saved.pending), (10000, None))
        device.tap.assert_not_called()

    def test_new_round_clears_records_before_recognition_and_keeps_500_selection_paused(self):
        initial = Session("emulator-5554/Pixel", budget=40000, spent=23000,
                          room=200, target=200,
                          pending=Pending("exit", sent_at=100), auto_balance=90000)
        Ledger(self.path).save(initial)
        device = Mock(serial="emulator-5554", instance="Pixel")
        device.instance_name.return_value = "Pixel"
        log = self.path.parent / "hunt.jsonl"
        worker = Worker(device, self.path.parent, log_path=log)
        worker.load = Mock(return_value=None)
        worker.profile = Mock(verified=True)

        expected = Session(initial.device, None, 10, exit_seconds=12, hunt_multiplier=500)

        def read(device):
            self.assertEqual(Ledger(self.path).load(), expected)
            return Reading(Scene(), {}), True

        worker.reading = read
        worker.reset_round(None, 10, 12, 500)
        reset_request = worker.request
        worker.begin(40000, 10, False)
        self.assertIs(worker.request, reset_request)

        def wait(_):
            if not worker.resetting:
                worker.stop.set()

        with patch.object(worker.stop, "wait", side_effect=wait):
            worker.run()
        session = Ledger(self.path).load()
        self.assertEqual(session, expected)
        self.assertEqual(worker.status.hunt_multiplier, 500)
        self.assertFalse(worker.status.running)
        self.assertIn("已清零", worker.status.reason)
        device.tap.assert_not_called()
        entry = json.loads(log.read_text(encoding="utf-8"))
        self.assertEqual((entry["事件"], entry["上轮累计已扣"], entry["累计已扣"]), ("新一轮已清零", 23000, 0))

    def test_explicit_new_round_replaces_unreadable_ledger_even_without_calibration(self):
        self.path.write_text("{", encoding="utf-8")
        device = Mock(serial="emulator-5554", instance="Pixel")
        device.instance_name.side_effect = OSError("offline")
        worker = Worker(device, self.path.parent)
        worker.load = Mock(return_value="等待校准")
        worker.reset_round(10000, 7)
        with patch.object(worker.stop, "wait", side_effect=lambda _: worker.stop.set()):
            worker.run()
        self.assertFalse(worker.resetting)
        self.assertFalse(worker.allowed())
        self.assertEqual(Ledger(self.path).load(), Session("emulator-5554/Pixel", 10000, 7))
        device.tap.assert_not_called()

    def test_lobby_keeps_round_total_and_discards_previous_room_charge_details(self):
        self.in_200(budget=20000, spent=19200, auto_balance=90000)
        log_path = self.path.parent / "hunt.jsonl"
        diagnostics = HuntLog(log_path)
        self.addCleanup(diagnostics.close)
        self.controller.diagnostics = diagnostics
        firing = replace(ROOM_200, auto_total_margin=2600)
        self.feed(firing)
        self.assertEqual(self.clicks, [(30, 30)])
        self.reload()
        self.controller.diagnostics = diagnostics
        self.assertEqual(self.session.room_exit_reason, "总预算剩余达到退场预留")
        lobby = replace(LOBBY, multiplier=200, coins=89200)
        self.feed(lobby)
        self.feed(lobby)
        saved = Ledger(self.path).load()
        self.assertIsNone(saved.room_exit_reason)
        self.assertIsNone(saved.auto_started_at)
        self.assertEqual(saved.auto_start_spent, 0)
        self.assertEqual(saved.spent, 20000)
        entries = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([entry["事件"] for entry in entries], ["退场指令已发送"])
        self.assertEqual((entries[0]["总预算剩余"], entries[0]["总预算退场预留"]), (800, 2600))
        for entry in entries:
            self.assertFalse({"本房已扣", "本房实扣", "单房额度"} & entry.keys())

    def test_budget_block_logs_its_values_without_logging_each_poll(self):
        self.in_200(budget=20000, spent=19200)
        log_path = self.path.parent / "hunt.jsonl"
        log = HuntLog(log_path)
        self.addCleanup(log.close)
        ready = replace(READY_200, auto_total_margin=2600, locks=12)
        for reason in (TOTAL_BUDGET_BLOCK, "等待确认萨满出现", TOTAL_BUDGET_BLOCK):
            log.wait(self.session, ready, reason)
        entry = json.loads(log_path.read_text(encoding="utf-8"))
        self.assertEqual((entry["总预算"], entry["累计已扣"], entry["总预算剩余"], entry["总预算退场预留"],
                          entry["锁定库存"]), (20000, 19200, 800, 2600, 12))

    def test_exit_capture_rotation_keeps_save_order_across_clock_rollback_and_restart(self):
        folder = self.path.parent / "hunt-exits"
        folder.mkdir()
        start = datetime(2026, 11, 19, 14)
        legacy = []
        for index in range(40):
            stamp = (start + timedelta(seconds=index)).strftime("%Y%m%d-%H%M%S-%f")
            path = folder / f"exit-{stamp}.png"
            path.touch()
            legacy.append(path)
        log_path = self.path.parent / "hunt.jsonl"
        reading = Reading(ROOM_200, {}, exit_image=np.zeros((2, 3, 3), np.uint8))
        with patch("hunt.diagnostics.datetime") as clock:
            for index in range(42):
                clock.now.return_value = start - timedelta(hours=index // 2 + 1)
                log = HuntLog(log_path)
                try:
                    log.record_exit(self.session, reading)
                finally:
                    log.close()
                recent = [self.path.parent / json.loads(line)["截图"]
                          for line in log_path.read_text(encoding="utf-8").splitlines()]
                expected = (legacy + recent)[-40:]
                self.assertEqual(set(folder.glob("*.png")), set(expected))
                self.assertEqual(len(set(expected)), 40)

    def test_failed_exit_capture_removes_its_temporary_file_and_can_retry(self):
        log = HuntLog(self.path.parent / "hunt.jsonl")
        self.addCleanup(log.close)
        folder = self.path.parent / "hunt-exits"
        reading = Reading(ROOM_200, {}, exit_image=np.zeros((2, 3, 3), np.uint8))
        log.record_exit(self.session, reading)
        original, = folder.iterdir()
        content = original.read_bytes()
        for operation in ("fsync", "replace"):
            with self.subTest(operation=operation), patch("toolbox.local.os." + operation, side_effect=OSError):
                log.record_exit(self.session, reading)
                self.assertEqual(json.loads(log.path.read_text(encoding="utf-8").splitlines()[-1])["截图"], "保存失败")
                self.assertEqual(list(folder.iterdir()), [original])
                self.assertEqual(original.read_bytes(), content)
        log.record_exit(self.session, reading)
        self.assertEqual(len(list(folder.glob("*.png"))), 2)

    def test_transport_failure_does_not_resend_uncertain_lock(self):
        self.in_200()

        def lost_ack(point):
            self.tap(point)
            raise OSError("connection dropped")

        with self.assertRaises(OSError):
            self.feed(READY_200, tap=lost_ack)
        self.reload()
        with patch("hunt.runtime.time", return_value=10_000):
            self.feed(READY_200)
        self.assertEqual(self.clicks, [(20, 20), (30, 30)])
        self.assertEqual(self.session.auto_balance, 90000)

    def test_repeated_reward_and_legacy_pending_claim_never_send_a_click(self):
        self.in_200(spent=1000)
        reward = Scene("reward", 200, reward="shaman_reward")
        self.assertIn("手动关闭", self.feed(reward))
        self.session.pending = Pending("reward", reward="shaman_reward", sent_at=1)
        self.controller.ledger.save(self.session)
        self.controller.disconnected()
        self.reload()
        self.feed(reward)
        self.feed(Scene())
        self.feed(reward)
        self.assertEqual(self.clicks, [])
        self.feed(replace(ROOM_200, shaman=False))
        self.assertIsNone(self.session.pending)
        self.assertEqual(self.session.spent, 1000)

    def test_pause_observe_missing_control_and_changed_lock_send_nothing(self):
        self.in_200()
        self.feed(READY_200, allowed=False)
        self.feed(READY_200, allowed=False)
        self.assertFalse(self.path.exists())
        self.feed(READY_200, buttons={})
        self.feed(READY_200, fresh=replace(READY_200, shaman_lock_ready=False))
        self.assertEqual(self.clicks, [])

    def test_cancelled_adb_call_releases_reservation(self):
        self.in_200()
        self.feed(READY_200, tap=lambda point: False)
        self.reload()
        self.assertIsNone(self.session.pending)
        self.assertIsNone(self.session.auto_balance)
        self.assertEqual(self.session.spent, 0)
        self.assertEqual(self.clicks, [])

    def test_pause_during_fresh_frame_verification_makes_no_click(self):
        self.in_200()
        reading = Reading(READY_200, {"lock": (20, 20)}, "arena")
        self.controller.update(reading)
        self.controller.update(reading)
        enabled = True

        def pause_and_read():
            nonlocal enabled
            enabled = False
            return reading

        self.controller.step(pause_and_read, self.tap, lambda: enabled)
        self.assertEqual(self.clicks, [])
        self.assertIsNone(Ledger(self.path).load().pending)

    def test_newly_locked_200_button_is_not_clicked(self):
        self.feed(LOBBY, fresh=replace(LOBBY, room_200_locked=True))
        self.assertEqual(self.clicks, [])


if __name__ == "__main__":
    unittest.main()
