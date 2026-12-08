# SPDX-License-Identifier: GPL-3.0-only
import sys
from io import BytesIO
from struct import pack
import subprocess
import unittest
from unittest.mock import Mock, patch

import numpy as np
import cv2

from fisher.android import AndroidDetector, Scene
from fisher.android_runtime import AndroidRuntime, android_config
from fisher.config import ROOT
from fisher.controller import Decision
from fisher.vision import Observation
from fixtures import make_frame
from toolbox.android import AdbDevice, emulator_selection, focused_package, PACKAGE
from toolbox.video import VideoFrame, VideoStream


class AndroidLayoutTests(unittest.TestCase):
    def setUp(self):
        self.detector = AndroidDetector(ROOT/"assets/templates")

    def test_tall_phone_keeps_controls_at_original_scale(self):
        for state in ("IDLE", "WAIT", "BITE", "TIMING"):
            with self.subTest(state=state):
                frame = np.concatenate((np.zeros((149, 336, 3), np.uint8), make_frame(state)))
                scene = self.detector.detect(frame)
                self.assertEqual(scene.observation.state, state)
                self.assertEqual(scene.offset, 149)
                self.assertEqual(scene.tap_point("CAST", (1080, 2400)), (534, 2053))

    def test_rod_upgrade_tip_leaves_enough_of_the_cast_button_visible(self):
        from fisher.vision import read_image
        frame = np.zeros((598, 336, 3), np.uint8)
        frame[454:528, 127:205] = read_image(ROOT/"tests/assets/fish-idle-rod-tip.png")
        observation = self.detector.detect(frame).observation
        self.assertEqual(observation.state, "IDLE")
        self.assertLess(observation.scores["idle"], .68)
        self.assertGreaterEqual(observation.scores["idle_lower"], .85)
        self.assertEqual(observation.confidence, observation.scores["idle_lower"])

        strict = AndroidDetector(ROOT/"assets/templates", threshold=.99)
        self.assertEqual(strict.detect(frame).observation.state, "UNKNOWN")

    def test_full_cast_button_matches_first_and_green_alone_is_insufficient(self):
        frame = make_frame("IDLE")
        observation = self.detector.detect(frame).observation
        self.assertEqual(observation.state, "IDLE")
        self.assertNotIn("idle_lower", observation.scores)

        frame[454:528, 127:205] = (50, 210, 50)
        observation = self.detector.detect(frame).observation
        self.assertEqual(observation.state, "UNKNOWN")
        self.assertLess(observation.scores["idle_lower"], .85)

    def test_centered_claim_dialog_uses_its_own_touch_coordinates(self):
        padding = np.zeros((74, 336, 3), np.uint8)
        scene = self.detector.detect(np.concatenate((padding, make_frame("CLAIM"), padding)))
        self.assertEqual(scene.observation.state, "RESULT")
        self.assertEqual(scene.observation.variant, "claim")
        self.assertEqual(scene.offset, 74)
        self.assertEqual(scene.tap_point("CLOSE", (336, 746)), (166, 601))

    def test_wrong_aspect_and_blank_screen_do_not_enable_actions(self):
        self.assertEqual(self.detector.detect(np.zeros((747, 336, 3), np.uint8)).observation.state, "UNKNOWN")
        with self.assertRaises(ValueError):
            self.detector.detect(np.zeros((336, 747, 3), np.uint8))

    def test_centered_idle_is_not_a_fishing_screen(self):
        padding = np.zeros((74, 336, 3), np.uint8)
        self.assertEqual(self.detector.detect(np.concatenate((padding, make_frame("IDLE"), padding))).observation.state, "UNKNOWN")

    def test_offset_record_dialog_is_located_and_still_requires_scene_checks(self):
        for offset in (25, 102, 128):
            frame = np.concatenate((np.zeros((offset, 336, 3), np.uint8), make_frame("RESULT"),
                                    np.zeros((149-offset, 336, 3), np.uint8)))
            scene = self.detector.detect(frame)
            self.assertEqual(scene.observation.state, "RESULT")
            self.assertEqual(scene.tap_point("CLOSE", (336, 747)), (166, offset + 518))
        frame[:] = 0
        # An isolated weight icon on an unrelated screen must not close anything.
        from fisher.vision import read_image
        frame[467:490, 104:122] = read_image(ROOT/"assets/templates/weight.png")
        self.assertEqual(self.detector.detect(frame).observation.state, "UNKNOWN")

    def test_claim_title_and_button_can_have_different_vertical_anchors(self):
        from fisher.vision import read_image
        frame = np.full((747, 336, 3), 15, np.uint8)
        frame[656:697, 96:242] = (30, 210, 135)
        frame[664:688, 130:166] = read_image(ROOT/"assets/templates/claim_button.png")
        frame[178:220, 88:248] = read_image(ROOT/"assets/templates/claim_title.png")
        scene = self.detector.detect(frame)
        self.assertEqual(scene.observation.variant, "claim")
        self.assertEqual(scene.tap_point("CLOSE", (336, 747)), (166, 676))
        frame[178:220, 88:248] = 15
        self.assertEqual(self.detector.detect(frame).observation.state, "UNKNOWN")


class AndroidTransportTests(unittest.TestCase):
    def test_reused_emulator_serial_blocks_input_until_original_avd_returns(self):
        device = AdbDevice(sys.executable, "emulator-5554", instance="Pixel_A")
        with patch.object(device, "run") as run:
            run.return_value = b"Pixel_B\nOK\n"
            self.assertFalse(device.tap((20, 30), lambda: False, lambda: True))
            with self.assertRaisesRegex(OSError, "另一台"):
                device.dimensions()
            with self.assertRaisesRegex(OSError, "另一台"):
                device.screenshot()
            self.assertFalse(device.swipe((1, 2), (3, 4), lambda: False, lambda: True))
            self.assertEqual([row.args for row in run.call_args_list], [("emu", "avd", "name")] * 4)
            run.return_value = b"Pixel_A\nOK\n"
            self.assertTrue(device.tap((20, 30), lambda: False, lambda: True))
            self.assertEqual(run.call_args.args, ("shell", "cmd", "input", "touchscreen", "tap", 20, 30))

    def test_focus_must_be_current_game_window_not_background_activity(self):
        self.assertEqual(focused_package(f"mCurrentFocus=Window{{abcd u0 {PACKAGE}/.MainActivity}}"), PACKAGE)
        self.assertIsNone(focused_package(f"mFocusedApp=ActivityRecord{{abc u0 {PACKAGE}/.Main}}"))
        self.assertNotEqual(focused_package("mCurrentFocus=Window{abc u0 com.android.permissioncontroller/.Grant}"), PACKAGE)
        self.assertIsNone(focused_package("mCurrentFocus=null"))

    def test_mumu_input_focus_uses_the_window_on_the_main_display(self):
        applications = f"  FocusedApplications:\n    displayId=0, name='ActivityRecord{{abc u0 {PACKAGE}/.Main}}'\n"
        self.assertIsNone(focused_package(applications + "  FocusedWindows:\n  FocusRequests:\n"))
        windows = "  FocusedWindows:\n    displayId=1, name='a1 com.example/.Remote'\n"
        self.assertEqual(focused_package(applications + windows + f"    displayId=0, name='b2 {PACKAGE}/.Main'\n"),
                         PACKAGE)
        self.assertIsNone(focused_package(applications + windows + "    displayId=0, name='NotificationShade'\n"))

    def test_avd_replaced_during_screen_recheck_does_not_receive_input(self):
        device = AdbDevice(sys.executable, "emulator-5554", instance="Pixel_A")
        with patch.object(device, "avd_name", return_value="Pixel_A") as name, patch.object(device, "run") as run:
            def recheck():
                name.return_value = "Pixel_B"
                return True

            self.assertFalse(device.tap((20, 30), lambda: False, recheck))
            name.return_value = "Pixel_A"
            self.assertFalse(device.swipe((1, 2), (3, 4), lambda: False, recheck))
            run.assert_not_called()

    def test_only_explicit_emulator_serials_allowed(self):
        for serial in ("", "-d", "emulator-5554;echo", "physicalphone",
                       "192.168.1.2:5555", "127.0.0.1:0", "localhost:65536"):
            with self.subTest(serial=serial), self.assertRaises(ValueError):
                AdbDevice(sys.executable, serial)

    def test_cancel_prevents_touch_and_command_is_scoped_to_device(self):
        device = AdbDevice(sys.executable, "emulator-5554")
        with patch.object(device, "run") as run:
            self.assertFalse(device.tap((20, 30), lambda: True, lambda: True))
            self.assertFalse(device.tap((20, 30), lambda: False, lambda: False))
            run.assert_not_called()
            self.assertTrue(device.tap((20, 30), lambda: False, lambda: True))
            run.assert_called_once_with("shell", "cmd", "input", "touchscreen", "tap", 20, 30, timeout=2)

    @patch("toolbox.android.subprocess.run")
    def test_mumu_disconnect_recovers_transport_without_replaying_the_command(self, run):
        serial = emulator_selection("16384")
        self.assertEqual(serial, "127.0.0.1:16384")
        device = AdbDevice(sys.executable, serial)
        run.side_effect = [
            subprocess.CalledProcessError(1, [], stderr=b"adb: error: device offline"),
            Mock(stdout=b"connected to 127.0.0.1:16384\n"),
            Mock(stdout=b"Physical size: 720x1600\n"),
        ]
        with self.assertRaises(OSError):
            device.dimensions()
        self.assertEqual(run.call_count, 2)
        self.assertEqual(run.call_args.args[0][1:], ["connect", serial])
        self.assertEqual(device.dimensions(), (720, 1600))

    @patch("toolbox.android.subprocess.run")
    def test_mumu_tap_targets_selected_instance_and_stops_if_port_changes_guest(self, run):
        serial = "127.0.0.1:16384"
        run.return_value.stdout = b"1234567890abcdef\n"
        instance = AdbDevice(sys.executable, serial).instance_name()
        device = AdbDevice(sys.executable, serial, instance=instance)
        self.assertTrue(device.tap((20, 30), lambda: False, lambda: True))
        self.assertEqual(run.call_args.args[0][1:],
                         ["-s", serial, "shell", "input", "touchscreen", "tap", "20", "30"])
        run.return_value.stdout = b"123456789abcdef0\n"
        run.reset_mock()
        self.assertFalse(device.tap((20, 30), lambda: False, lambda: True))
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0][-2:], ["secure", "android_id"])
        run.reset_mock()
        with self.assertRaisesRegex(OSError, "另一台"):
            device.screenshot()
        run.assert_called_once()

    def test_mumu_fast_capture_reads_raw_and_falls_back_to_png(self):
        device = AdbDevice(sys.executable, "127.0.0.1:16384")
        raw = pack("<IIII", 1, 1, 1, 1) + bytes((7, 5, 3, 255))
        pixel = np.array([[[3, 5, 7]]], dtype=np.uint8)
        _, png = cv2.imencode(".png", pixel)
        with patch.object(device, "run", side_effect=[raw, b"invalid", png.tobytes(), png.tobytes()]) as run:
            for _ in range(3):
                np.testing.assert_array_equal(device.screenshot(size=(1, 1), fast=True), pixel)
            self.assertEqual([call.args for call in run.call_args_list],
                             [("exec-out", "screencap"), ("exec-out", "screencap"),
                              ("exec-out", "screencap", "-p"), ("exec-out", "screencap", "-p")])

    @patch("toolbox.video.subprocess.Popen")
    @patch("toolbox.video.av.CodecContext")
    @patch("toolbox.video.time.perf_counter", side_effect=[0, 1, 180, 180, 181])
    def test_mumu_video_renews_when_the_legacy_recorder_reaches_its_limit(self, _, codecs, popen):
        stream = VideoStream(AdbDevice(sys.executable, "localhost:7555"), (720, 1600))
        first = Mock(stdout=BytesIO(b"first"))
        first.wait.return_value = 0
        second = Mock(stdout=BytesIO(b"second"))
        popen.side_effect = [first, second]
        frame = Mock()
        frame.to_ndarray.return_value = np.zeros((960, 432, 3), np.uint8)

        def decode(packet):
            if packet == b"second":
                stream.stop.set()
            return [frame]

        codec = codecs.create.return_value
        codec.parse.side_effect = lambda packet: [packet]
        codec.decode.side_effect = decode
        stream._run()
        self.assertIsNone(stream.error)
        self.assertEqual(stream.latest.number, 2)
        self.assertEqual(popen.call_count, 2)
        self.assertIn("--time-limit 180", popen.call_args.args[0][-1])


class FakeDevice:
    def __init__(self):
        self.taps = []

    def tap(self, point, cancelled, guard):
        if cancelled() or not guard():
            return False
        self.taps.append(point)
        return True


class AndroidDispatchTests(unittest.TestCase):
    def runtime(self, state="IDLE", dry=False):
        runtime = AndroidRuntime(FakeDevice(), android_config(dry_run=dry))
        runtime.active = True
        runtime.cancel.clear()
        runtime.focus = (True, 100)
        runtime.size = (1080, 2400)
        image = np.zeros((598, 336, 3), np.uint8)
        runtime.frame = VideoFrame(image, 100, 1)
        runtime.scene = Scene(Observation(state, .99), image, 149, 747)
        runtime.controller.reset(100)
        return runtime

    @patch("fisher.android_runtime.time.perf_counter", return_value=100)
    def test_valid_cast_commits_once(self, _):
        r = self.runtime()
        self.assertTrue(r.dispatch(Decision("CAST")))
        self.assertEqual(r.controller.cast_count, 1)
        self.assertEqual(len(r.device.taps), 1)

    @patch("fisher.android_runtime.time.perf_counter", return_value=100.)
    def test_fishing_input_deadline_is_rechecked_after_device_verification(self, clock):
        r = self.runtime()
        r.device = AdbDevice(sys.executable, "emulator-5554", instance="Pixel_A")

        def verified_name():
            clock.return_value = 100.1
            return "Pixel_A"

        with patch.object(r.device, "avd_name", side_effect=verified_name), patch.object(r.device, "run") as run:
            self.assertFalse(r.dispatch(Decision("CAST", valid_until=100.05)))
            run.assert_not_called()
        self.assertEqual(r.controller.cast_count, 0)

    def test_timed_out_cast_rechecks_two_frames_and_reuses_cast_count(self):
        runtime = self.runtime()
        controller = runtime.controller
        controller.cfg["max_casts"] = 1
        idle = runtime.scene.observation
        controller.step(idle, 100)
        controller.step(idle, 100.1)
        controller.commit("CAST", 101)
        self.assertIsNone(controller.step(idle, 105).action)
        self.assertIsNone(controller.step(idle, 106).action)
        self.assertIsNone(controller.step(idle, 106.1).action)
        retry = controller.step(idle, 106.2)
        self.assertEqual(retry.action, "CAST")
        controller.commit(retry.action, 106.2)
        self.assertEqual(controller.cast_count, 1)
        wait = Observation("WAIT", .99)
        self.assertIsNone(controller.step(wait, 107).action)
        self.assertIsNone(controller.step(wait, 107.1).action)
        self.assertIsNone(controller.pending_ack)

    @patch("fisher.android_runtime.time.perf_counter", return_value=100)
    def test_adb_timeout_does_not_stop_fishing_or_lose_cast_reservation(self, _):
        runtime = self.runtime()

        def timeout(point, cancelled, guard):
            self.assertTrue(guard())
            raise OSError("ADB timeout")

        with patch.object(runtime.device, "tap", side_effect=timeout):
            self.assertFalse(runtime.dispatch(Decision("CAST")))
        self.assertTrue(runtime.active)
        self.assertEqual(runtime.controller.pending_ack, ("IDLE", 100))
        self.assertEqual(runtime.controller.cast_count, 1)

    @patch("fisher.android_runtime.time.perf_counter", return_value=100)
    def test_observation_mode_never_clicks(self, _):
        r = self.runtime(dry=True)
        self.assertFalse(r.dispatch(Decision("CAST")))
        self.assertFalse(r.device.taps)

    @patch("fisher.android_runtime.time.perf_counter", return_value=100)
    def test_pause_disconnect_focus_loss_stale_frame_and_unknown_cancel_plan(self, _):
        for condition in ("pause", "disconnect", "focus", "stale", "unknown", "changed"):
            with self.subTest(condition=condition):
                r = self.runtime("TIMING")
                r.pending = Decision("HIT", send_at=100)
                if condition in ("pause", "disconnect"):
                    r.command(condition)
                elif condition == "focus":
                    r.focus = (False, 100)
                elif condition == "stale":
                    r.frame = VideoFrame(r.frame.image, 99, 1)
                elif condition == "unknown":
                    r.scene.observation = Observation()
                else:
                    r.scene.observation = Observation("IDLE", 1)
                self.assertFalse(r.dispatch(r.pending))
                self.assertIsNone(r.pending)
                self.assertFalse(r.device.taps)

    @patch("fisher.android_runtime.time.perf_counter", return_value=100)
    def test_future_and_expired_hits_do_not_fire(self, _):
        r = self.runtime("TIMING")
        self.assertFalse(r.dispatch(Decision("HIT", send_at=100.2, valid_until=100.3)))
        self.assertIsNotNone(r.pending)
        self.assertFalse(r.dispatch(Decision("HIT", send_at=99.8, valid_until=99.9)))
        self.assertIsNone(r.pending)
        self.assertFalse(r.device.taps)

    @patch("fisher.android_runtime.time.perf_counter", return_value=100)
    def test_stale_focus_check_and_unrecognized_start_fail_closed(self, _):
        r = self.runtime()
        r.focus = (True, 99)
        self.assertFalse(r.dispatch(Decision("CAST")))
        r = self.runtime("UNKNOWN")
        r.command("start")
        r._commands(100)
        self.assertFalse(r.active)
        self.assertTrue(r.cancel.is_set())


if __name__ == "__main__":
    unittest.main()
