from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from hunt.runtime import Controller
from hunt.session import ACTION_TIMEOUT, Ledger, Pending, Scene, Session
from hunt.vision import Reading
from hunt.worker import Worker


ROOM_1 = Scene("arena", 1, 90000, 4, 1)
ROOM_200 = Scene("arena", 200, 90000, 4, 200, shaman=True,
                 lock_active=True, lock_on_shaman=True, lock_target_readable=True)
LOBBY = Scene("lobby", locks=5)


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
            controls = {"shot": (10, 10), "lock": (20, 20), "exit": (30, 30)}
        elif scene.screen == "lobby":
            controls = {"enter_1": (40, 40), "enter_200": (50, 50)}
        elif scene.screen == "reward":
            controls = {"reward": (60, 60)}
        else:
            controls = {}
        if buttons is not None:
            controls = buttons
        current = Reading(scene, controls, scene.screen)
        refresh = current if fresh is None else Reading(fresh, controls, fresh.screen)
        self.controller.update(current)
        self.controller.update(current)
        return self.controller.step(lambda: refresh, tap or self.tap, lambda: allowed)

    def tap(self, point):
        self.clicks.append(point)
        persisted = Ledger(self.path).load()
        self.assertEqual(persisted.pending, self.session.pending)
        return True

    def in_200(self, **kwargs):
        self.controller.session = Session("local-pixel", target=200, room=200, **kwargs)

    def test_stock_four_then_five_and_locked_room(self):
        self.feed(ROOM_1)
        self.assertEqual(self.clicks, [(10, 10)])
        self.feed(replace(ROOM_1, coins=89999, locks=5))
        self.assertEqual(self.clicks[-1], (30, 30))
        self.assertEqual((self.session.spent, self.session.room_spent), (1, 1))
        self.assertIn("解锁", self.feed(replace(LOBBY, room_200_locked=True)))
        self.assertEqual(self.clicks, [(10, 10), (30, 30)])
        self.feed(LOBBY)
        self.assertEqual(self.clicks[-1], (50, 50))
        self.assertEqual(self.session.room_spent, 1)
        self.feed(replace(ROOM_200, locks=5, shaman=False))
        self.assertEqual(self.session.room_spent, 0)
        self.assertEqual(self.session.spent, 1)

    def test_lock_requires_confirmed_shaman_and_specific_lock(self):
        self.in_200()
        opponent = replace(ROOM_200, shaman=False, lock_active=False, lock_on_shaman=False)
        self.feed(opponent)
        self.assertEqual(self.clicks, [])
        candidate = replace(opponent, shaman=True)
        self.feed(candidate)
        self.assertEqual(self.clicks, [(20, 20)])
        wrong_lock = replace(candidate, lock_active=True, locks=3)
        self.assertIn("锁定对象", self.feed(wrong_lock))
        self.assertEqual(self.clicks, [(20, 20)])
        self.feed(replace(wrong_lock, lock_on_shaman=True))
        self.assertEqual(self.clicks, [(20, 20), (10, 10)])

    def test_no_lock_target_evidence(self):
        self.in_200()
        scene = replace(ROOM_200, lock_active=False, lock_on_shaman=False,
                        lock_target_readable=False)
        self.assertIn("无法验证", self.feed(scene))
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

    def test_other_boss_waits_and_recognized_outcomes_rotate(self):
        for outcome in ("kill", "left"):
            with self.subTest(outcome=outcome):
                self.clicks.clear()
                self.in_200(room_spent=400, spent=500)
                other = replace(ROOM_200, shaman=False, lock_on_shaman=False)
                self.feed(replace(other, shaman_outcome=outcome))
                self.assertEqual(self.clicks, [])
                self.feed(ROOM_200, buttons={})
                self.feed(other)
                self.assertEqual(self.clicks, [])
                self.feed(replace(other, shaman_outcome=outcome))
                self.assertEqual(self.clicks, [(30, 30)])
                self.feed(Scene())
                self.assertEqual(self.session.room_spent, 400)
                self.feed(replace(LOBBY, locks=4))
                self.assertEqual(self.clicks[-1], (50, 50))
                self.assertEqual(self.session.room_spent, 400)
                self.feed(other)
                self.assertEqual(self.session.room_spent, 0)
                self.assertEqual(self.session.spent, 500)

    def test_final_room_shot_reaches_cap_then_rotates(self):
        self.in_200(room_spent=4800, spent=4800)
        self.feed(ROOM_200)
        self.feed(replace(ROOM_200, coins=89800))
        self.assertEqual((self.session.spent, self.session.room_spent), (5000, 5000))
        self.assertEqual(self.clicks, [(10, 10), (30, 30)])

    def test_next_shot_over_budget_or_balance_makes_no_click(self):
        for kwargs, scene, reason in (
            (dict(room_spent=4900, spent=4900), ROOM_200, "本房预算"),
            (dict(budget=500, spent=400), ROOM_200, "总预算"),
            (dict(), replace(ROOM_200, coins=199), "余额不足"),
        ):
            with self.subTest(reason=reason):
                self.in_200(**kwargs)
                self.assertIn(reason, self.feed(scene))
                self.assertEqual(self.clicks, [])

    def test_disconnect_reopen_and_delayed_debit_count_exactly_once(self):
        self.in_200(room_spent=800, spent=1000)
        self.feed(ROOM_200)
        self.controller.disconnected()
        self.reload()
        self.feed(ROOM_200, allowed=False)
        self.feed(ROOM_200)
        self.feed(replace(ROOM_200, coins=89900))
        self.assertEqual(self.session.pending.reserved, 200)
        self.assertEqual((self.session.spent, self.session.room_spent), (1000, 800))
        self.assertEqual(self.clicks, [(10, 10)])
        charged = replace(ROOM_200, coins=89800)
        for _ in range(3):
            self.feed(charged, buttons={})
        self.reload()
        self.assertEqual((self.session.spent, self.session.room_spent), (1200, 1000))
        self.assertEqual(self.clicks, [(10, 10)])

    def test_timed_out_shot_rechecks_balance_and_reuses_paid_reservation(self):
        self.in_200(room_spent=800, spent=1000, budget=1200)
        with patch("hunt.runtime.time", return_value=100):
            self.feed(ROOM_200)
        self.reload()
        with patch("hunt.runtime.time", return_value=100 + ACTION_TIMEOUT - 1):
            self.feed(ROOM_200)
        with patch("hunt.runtime.time", return_value=100 + ACTION_TIMEOUT):
            self.feed(ROOM_200, fresh=replace(ROOM_200, coins=89800))
            self.assertEqual(self.clicks, [(10, 10)])
            self.feed(ROOM_200, fresh=replace(ROOM_200, lock_on_shaman=False))
            self.assertEqual(self.clicks, [(10, 10)])
            self.feed(ROOM_200)
        self.assertEqual(self.clicks, [(10, 10), (10, 10)])
        self.assertEqual((self.session.spent, self.session.room_spent, self.session.pending.reserved),
                         (1000, 800, 200))
        charged = replace(ROOM_200, coins=89800)
        self.feed(charged)
        self.feed(charged)
        self.assertEqual((self.session.spent, self.session.room_spent), (1200, 1000))
        self.assertIsNone(self.session.pending)
        self.assertEqual(len(self.clicks), 2)

    def test_worker_resume_uses_new_frames_and_keeps_the_pending_shot(self):
        pending = Pending("shot", 90000, 200)
        initial = Session("emulator-5554/Pixel", spent=1000, room_spent=800, room=200, pending=pending)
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
                worker.begin(20000, 5, False)
            elif len(statuses) == 4:
                worker.stop.set()

        with patch.object(worker.stop, "wait", side_effect=wait):
            worker.run()
        self.assertFalse(statuses[2].running)
        self.assertTrue(statuses[3].running)
        device.tap.assert_not_called()
        self.assertEqual(Ledger(self.path).load().pending, pending)
        self.assertEqual((statuses[3].spent, statuses[3].room_spent), (1000, 800))

    def test_transport_failure_does_not_resend_uncertain_shot(self):
        self.in_200()

        def lost_ack(point):
            self.tap(point)
            raise OSError("connection dropped")

        with self.assertRaises(OSError):
            self.feed(ROOM_200, tap=lost_ack)
        self.reload()
        with patch("hunt.runtime.time", return_value=10_000):
            self.feed(ROOM_200)
        self.assertEqual(self.clicks, [(10, 10)])
        self.assertEqual(self.session.pending, Pending("shot", 90000, 200))

    def test_repeated_reward_after_resume_preserves_counts(self):
        self.in_200(room_spent=800, spent=1000)
        reward = Scene("reward", 200, reward="shaman_reward")
        self.feed(reward)
        self.controller.disconnected()
        self.reload()
        self.feed(reward)
        self.feed(Scene())
        self.feed(reward)
        self.assertEqual(self.clicks, [(60, 60)])
        self.feed(replace(ROOM_200, shaman=False))
        self.assertEqual((self.session.spent, self.session.room_spent), (1000, 800))

    def test_pause_observe_missing_control_and_changed_lock_send_nothing(self):
        self.in_200()
        self.feed(ROOM_200, allowed=False)
        self.feed(ROOM_200, allowed=False)
        self.assertFalse(self.path.exists())
        self.feed(ROOM_200, buttons={})
        self.feed(ROOM_200, fresh=replace(ROOM_200, lock_on_shaman=False))
        self.assertEqual(self.clicks, [])

    def test_cancelled_adb_call_releases_reservation(self):
        self.in_200()
        self.feed(ROOM_200, tap=lambda point: False)
        self.reload()
        self.assertIsNone(self.session.pending)
        self.assertEqual((self.session.spent, self.session.room_spent), (0, 0))
        self.assertEqual(self.clicks, [])

    def test_pause_during_fresh_frame_verification_makes_no_click(self):
        self.in_200()
        reading = Reading(ROOM_200, {"shot": (10, 10)}, "arena")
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
