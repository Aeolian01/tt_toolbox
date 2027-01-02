# SPDX-License-Identifier: GPL-3.0-only
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from fisher.android import AndroidDetector
from fisher.android_runtime import AndroidRuntime, android_config
from fisher.config import ROOT
from fisher.ruins import Expedition, Scene as RuinsScene, probability
from fisher.ruins_runtime import RuinsRuntime
from fixtures import make_frame
from hunt.session import Scene as HuntScene, Session as HuntSession
from hunt.vision import Reading
from hunt.worker import Worker
from rally.runtime import Runtime as RallyRuntime
from rally.vision import Scene as RallyScene
from toolbox.android import PACKAGE
from toolbox.ocr import WindowsOcr
from toolbox.popup import login_interrupted
from toolbox.recognition import RecognitionWait, RecognitionWatch
from toolbox.video import VideoFrame


class RecognitionTests(unittest.TestCase):
    def check_capture(self, folder, pixels, reason):
        path, = folder.glob("*.png")
        with Image.open(path) as image:
            np.testing.assert_array_equal(np.asarray(image), pixels[:, :, ::-1])
            self.assertIn(reason, image.info["reason"])
            self.assertTrue(image.info["captured"])
        return path.name

    def test_slow_frame_still_starts_a_full_recheck_window(self):
        watch = RecognitionWatch()
        watch.observe("读数", 100)
        self.assertTrue(watch.probe(112.5))
        self.assertTrue(watch.probe(114))
        self.assertFalse(watch.probe(119))
        self.assertTrue(watch.probe(123))

    def test_records_one_lossless_sample_per_episode_and_rearms(self):
        watch = RecognitionWatch()
        blue = np.full((12, 8, 3), (200, 30, 10), np.uint8)
        with TemporaryDirectory() as folder:
            watch.sample_dir = Path(folder) / "fish"
            self.assertIn("截图已保存", watch.observe("页面", 100, blue))
            self.assertFalse(watch.probe(107.9))
            self.assertTrue(watch.probe(108))
            self.assertFalse(watch.probe(110))
            self.assertTrue(watch.probe(116))
            self.assertIn("截图已保存", watch.observe("页面", 108, blue * 0))
            first, = watch.sample_dir.glob("*.png")
            with Image.open(first) as image:
                self.assertEqual(image.getpixel((0, 0)), (10, 30, 200))
                self.assertEqual(image.info["reason"], "页面")
            with patch("toolbox.recognition.write_bytes") as write:
                self.assertIn("30 秒", watch.observe("页面", 130, blue))
                write.assert_not_called()
            self.assertFalse(watch.observe(None, 135))
            self.assertFalse(watch.probe(140))
            watch.observe("按钮", 150, blue)
            watch.observe("按钮", 159, blue)
            first_again, second = sorted(watch.sample_dir.glob("*.png"))
            self.assertEqual(first_again, first)
            with Image.open(second) as image:
                self.assertEqual(image.info["reason"], "按钮")

    def test_rotation_is_per_mode_and_survives_restart(self):
        frame = np.zeros((3, 2, 3), np.uint8)
        with TemporaryDirectory() as folder:
            watch = RecognitionWatch()
            watch.sample_dir = Path(folder) / "fish"
            watch.observe("钓鱼页面", 0, frame)
            for i in range(41):
                watch = RecognitionWatch()
                watch.sample_dir = Path(folder) / "ruins"
                watch.observe(f"遗迹 {i}", i, frame)
            images = sorted(watch.sample_dir.glob("*.png"))
            self.assertEqual(len(images), 40)
            for path, index in zip(images, range(1, 41)):
                with Image.open(path) as image:
                    self.assertEqual(image.info["reason"], f"遗迹 {index}")
            self.assertEqual(len(list((Path(folder) / "fish").glob("*.png"))), 1)

    def test_capture_failure_leaves_monitor_running(self):
        watch = RecognitionWatch()
        watch.sample_dir = Path("unused")
        with patch("toolbox.recognition.write_bytes", side_effect=OSError("disk")) as write:
            for now in (10, 15, 25, 42):
                message = watch.observe("待确认", now, np.zeros((4, 4, 3), np.uint8))
            write.assert_called_once()
        self.assertIn("截图保存失败", message)
        self.assertFalse(watch.observe(None, 50))

    def test_only_current_game_frames_can_be_saved(self):
        watch = RecognitionWatch()
        frame = np.zeros((2, 3, 3), np.uint8)
        with TemporaryDirectory() as folder:
            watch.sample_dir = Path(folder)
            watch.foreground = lambda: False
            self.assertFalse(watch.observe("未知页面", 100, frame))
            watch.foreground = lambda: True
            self.assertFalse(watch.observe("未知页面", 101, None))
            watch.observe(None, 102)
            self.assertFalse(watch.observe("等第二帧", 103, frame, confirming=True))
            watch.observe(None, 104)
            self.assertEqual(list(watch.sample_dir.iterdir()), [])

    def test_fishing_start_captures_rejected_page_and_missing_event_entry(self):
        pixels = np.full((12, 8, 3), (33, 77, 115), np.uint8)
        for destination, active, reason in ((None, False, "请打开游戏主页"), (("wait", None), True, "活动入口")):
            with self.subTest(destination=destination), TemporaryDirectory() as folder:
                runtime = AndroidRuntime(Mock(), android_config())
                runtime.watch.sample_dir = Path(folder)
                runtime.navigator.find = Mock(return_value=destination)
                runtime.frame = VideoFrame(pixels, 100., 1)
                runtime.focus = True, 100.
                runtime.command("start")
                runtime._commands(100.)
                self.assertEqual(runtime.active, active)
                name = self.check_capture(Path(folder), pixels, reason)
                self.assertIn(name, runtime.reason)
                if not active:
                    runtime.command("start")
                    runtime._commands(100.1)
                    self.assertEqual(list(Path(folder).iterdir()), [Path(folder) / name])
                runtime.device.tap.assert_not_called()

    def test_running_fishing_saves_unknown_video_frame_between_normal_waits(self):
        runtime = AndroidRuntime(Mock(), android_config(dry_run=True))
        runtime.active = True
        runtime.cancel.clear()
        runtime.device.dimensions.return_value = (336, 598)
        wait = make_frame("WAIT")
        unknown = make_frame("UNKNOWN")
        frames = [wait, wait, unknown, unknown + 1, wait, wait]
        stream = Mock(error=None)
        now, index = 100., 0

        def next_frame():
            stream.latest = VideoFrame(frames[index], now, index)
            runtime.focus = True, now

        def tick(_):
            nonlocal now, index
            index += 1
            if index == len(frames):
                runtime.stop.set()
            else:
                now += .21
                next_frame()

        next_frame()
        with (TemporaryDirectory() as folder, patch("fisher.android_runtime.VideoStream", return_value=stream),
              patch("fisher.android_runtime.threading.Thread"),
              patch("fisher.android_runtime.time.perf_counter", side_effect=lambda: now),
              patch.object(runtime.stop, "wait", side_effect=tick)):
            runtime.watch.sample_dir = Path(folder)
            runtime.run()
            self.check_capture(Path(folder), unknown, "钓鱼页面待识别")
        runtime.device.tap.assert_not_called()
        runtime.device.screenshot.assert_not_called()

    def test_each_crop_exposes_every_candidate_to_its_field_validator(self):
        image = np.arange(64, dtype=np.uint8).reshape(8, 8)
        crops = [("en-US", image)] * 3 + [("en-US", image * 0)]
        ocr = WindowsOcr.__new__(WindowsOcr)
        ocr.retry_empty = lambda now: True
        ocr._read_crops = Mock(side_effect=[["费用200", "31", "", ""], ["", "", "", "31%", "11", "17"]])
        values = ocr.text_options(crops)
        self.assertEqual(values, [("费用200", ""), ("31", "", "31%"), ("", "11", "17"), ("",)])
        self.assertEqual(probability(*values[1]), (31, 0))
        variants, bounds = ocr._read_crops.call_args.args
        self.assertFalse(bounds)
        self.assertEqual(len(variants), 6)
        self.assertFalse(np.array_equal(variants[0][1], variants[1][1]))
        ocr.retry_empty = lambda now: False
        ocr._read_crops = Mock(return_value=["", "", "", ""])
        self.assertEqual(ocr.read(crops), [""] * 4)
        ocr._read_crops.assert_called_once()

    def test_single_line_result_keeps_its_own_location(self):
        ocr = WindowsOcr.__new__(WindowsOcr)
        ocr.retry_empty = lambda now: True
        crops = [("zh-Hans-CN", np.arange(64, dtype=np.uint8).reshape(8, 8))] * 2
        label = [{"text": "参与", "box": [0, 0, 16, 16]}]
        moved = [{"text": "参与", "box": [16, 16, 32, 32]}]
        ocr._read_crops = Mock(side_effect=[[[], []], [[], moved, label, []]])
        self.assertEqual(ocr.read_lines(crops), [[("参与", (4, 4, 8, 8))], [("参与", (0, 0, 4, 4))]])

    def test_two_tone_contrast_crop_does_not_need_a_distinct_second_variant(self):
        crop = np.full((8, 8), 40, np.uint8)
        crop[3:5, 3:5] = 70
        ocr = WindowsOcr.__new__(WindowsOcr)
        ocr.retry_empty = lambda now: True
        ocr._read_crops = Mock(side_effect=[[""], ["31%"]])
        self.assertEqual(ocr.text_options([("en-US", crop)]), [("", "31%")])
        self.assertEqual(len(ocr._read_crops.call_args.args[0]), 1)

    def test_agreeing_ocr_without_percent_sign_cannot_authorize_combat(self):
        ocr = WindowsOcr.__new__(WindowsOcr)
        ocr.retry_empty = lambda now: True
        ocr._read_crops = Mock(side_effect=[[""], ["31", "31"]])
        text, = ocr.read([("en-US", np.arange(64, dtype=np.uint8).reshape(8, 8))])
        chance, bonus = probability(text)
        self.assertIsNone(chance)
        move, reason = Expedition(10).step(RuinsScene("encounter", base_chance=chance, bonus=bonus), 100)
        self.assertIsNone(move)
        self.assertIn("胜率", reason)

    def test_native_fishing_probe_only_recovers_fresh_static_screens(self):
        device = Mock()
        runtime = AndroidRuntime(device, android_config())
        detector = AndroidDetector(ROOT / "assets/templates")
        for state in ("RESULT", "IDLE", "TIMING", "BITE"):
            with self.subTest(state=state), patch("fisher.android_runtime.time.perf_counter", return_value=10):
                device.screenshot.return_value = make_frame(state)
                frame, scene = runtime.static_probe(detector, 12)
                self.assertIs(frame.image, device.screenshot.return_value)
                self.assertEqual(scene.observation.state if scene else None,
                                 state if state in {"RESULT", "IDLE"} else None)
        device.screenshot.return_value = make_frame("IDLE")
        with patch("fisher.android_runtime.time.perf_counter", side_effect=[10, 10.5, 10.5]):
            self.assertIsNone(runtime.static_probe(detector, 13)[1])
        device.foreground.side_effect = [True, False]
        self.assertEqual(runtime.static_probe(detector, 14), (None, None))
        device.tap.assert_not_called()

    def test_frozen_video_restarts_once_then_reports_failure(self):
        device = Mock()
        runtime = AndroidRuntime(device, android_config())
        first, second = Mock(), Mock()
        first.latest, second.latest = VideoFrame(None, 50, 1), None
        first.error = second.error = None
        first.renewing_until = second.renewing_until = 0
        now = 100.

        def tick(_):
            nonlocal now
            now += 5.

        with (patch("fisher.android_runtime.time.perf_counter", side_effect=lambda: now),
              patch("fisher.android_runtime.VideoStream", side_effect=[first, second]),
              patch("fisher.android_runtime.threading.Thread"),
              patch.object(runtime.stop, "wait", side_effect=tick)):
            runtime.run()
        first.close.assert_called_once()
        second.start.assert_called_once()
        self.assertIn("重开视频后仍未收到新画面", runtime.reason)
        device.tap.assert_not_called()

    def test_ruins_missing_chance_recovers_without_sending_during_wait(self):
        runtime = RuinsRuntime(Mock(), Expedition(10), observe=True)
        runtime.active = True
        runtime.cancel.clear()
        runtime.stream = Mock(error=None, latest=None)
        times = iter([100., 101., 109., 132., 133., 134.])
        now = next(times)
        empty = RuinsScene("encounter")
        ready = RuinsScene("encounter", base_chance=40)
        runtime._read_scene = Mock(side_effect=[empty] * 4 + [ready] * 2)
        pixels = np.full((12, 8, 3), (23, 89, 123), np.uint8)
        runtime._capture = Mock(side_effect=lambda number: VideoFrame(pixels + number, now, number))
        messages = []

        def tick(_):
            nonlocal now
            messages.append(runtime.status.reason)
            now = next(times, None)
            if now is None:
                runtime.stop.set()

        with (TemporaryDirectory() as folder, patch("fisher.ruins_runtime.time.perf_counter", side_effect=lambda: now),
              patch.object(runtime.stop, "wait", side_effect=tick)):
            runtime.watch.sample_dir = Path(folder)
            runtime._monitor(Mock())
            self.assertIn(self.check_capture(Path(folder), pixels, "胜率"), messages[0])
        self.assertIn("胜率", messages[3])
        self.assertIn("32 秒", messages[3])
        self.assertIn("建议打开探险背包", messages[-1])
        self.assertIsNone(runtime.watch.since)
        runtime.device.tap.assert_not_called()

    def test_ruins_saves_wrong_multiplier_before_pausing_and_skips_budget_limit(self):
        frame = np.full((12, 8, 3), (31, 62, 95), np.uint8)
        with TemporaryDirectory() as folder:
            runtime = RuinsRuntime(Mock(), Expedition(1))
            runtime.watch.sample_dir = Path(folder)
            for multiplier in (None, 1):
                runtime.expedition.entered_multiplier = multiplier
                runtime.active = True
                runtime.cancel.clear()
                runtime._progress(RuinsScene("advance", multiplier=2), 100, Mock(), frame)
                self.assertFalse(runtime.active)
                if multiplier is None:
                    self.assertEqual(list(Path(folder).iterdir()), [])
            self.assertIn(self.check_capture(Path(folder), frame, "倍率"), runtime.reason)
            runtime.device.tap.assert_not_called()

    def test_rally_unknown_recovers_to_normal_wait_without_submitting(self):
        device = Mock()
        device.focused_app.return_value = PACKAGE
        runtime = RallyRuntime(device)
        runtime.enabled.set()
        detector = Mock()
        detector.read.side_effect = [RallyScene("unknown")] * 2 + [RallyScene("chat")] * 3
        runtime.capture = Mock(return_value=np.zeros((960, 432, 3), np.uint8))
        messages = []
        now = 100.

        def tick(_):
            nonlocal now
            messages.append(runtime.status.message)
            now += 12.
            if len(messages) == 5:
                runtime.stop.set()

        with (patch("rally.runtime.time.monotonic", side_effect=lambda: now),
              patch.object(runtime.stop, "wait", side_effect=tick)):
            runtime.monitor(detector, (432, 960))
        self.assertIn("12 秒", messages[1])
        self.assertIn("等待势力聊天里的新总攻", messages[-1])
        self.assertIsNone(runtime.watch.since)
        device.tap.assert_not_called()

    def test_rally_saves_frame_that_failed_preclick_recheck(self):
        device = Mock()
        device.focused_app.return_value = PACKAGE
        device.tap.side_effect = lambda point, cancelled, guard: not cancelled() and guard()
        runtime = RallyRuntime(device)
        runtime.enabled.set()
        home = RallyScene("home", action_point=(125, 450))
        detector = Mock()
        detector.read.side_effect = [home, home, RallyScene("unknown")]
        first = np.zeros((80, 36, 3), np.uint8)
        changed = np.full_like(first, (31, 87, 123))
        device.screenshot.side_effect = [first, first, changed]
        messages = []

        def tick(_):
            messages.append(runtime.status.message)
            if len(messages) == 2:
                runtime.stop.set()

        with TemporaryDirectory() as folder, patch.object(runtime.stop, "wait", side_effect=tick):
            runtime.watch.sample_dir = Path(folder)
            runtime.monitor(detector, (36, 80))
            self.assertNotIn("截图", messages[0])
            self.assertIn(self.check_capture(Path(folder), changed, "画面有变化"), messages[1])
        self.assertIsNone(runtime.session.pending)

    def test_hunt_records_first_foreground_failure_after_start_only(self):
        pixels = np.full((8, 6, 3), (11, 51, 91), np.uint8)
        device = Mock(serial="emulator-5554", instance="Pixel")
        device.instance_name.return_value = "Pixel"
        with TemporaryDirectory() as folder:
            worker = Worker(device, folder)
            worker.load = Mock(return_value=None)
            worker.profile = Mock(size=(6, 8), verified=True)
            worker.watch.sample_dir = Path(folder) / "hunt"
            unknown, reward = HuntScene(), HuntScene("reward")
            states = [(unknown, True), (unknown, False), (unknown, True), (unknown, True),
                      (reward, True), (reward, True), (unknown, True)]
            messages = []

            def read(_):
                index = len(messages)
                scene, focused = states[index]
                worker.image = pixels + index
                return Reading(scene, {}, scene.screen, image=worker.image if focused else None), focused

            def tick(_):
                messages.append(worker.status.reason)
                if len(messages) == 1:
                    worker.begin(20000, 5, False)
                if len(messages) == 6:
                    worker.pause()
                if len(messages) == len(states):
                    worker.stop.set()

            worker.next_reading = read
            with patch.object(worker.stop, "wait", side_effect=tick):
                worker.run()
            name = self.check_capture(worker.watch.sample_dir, pixels + 2, "围猎页面待识别")
            self.assertIn(name, messages[2])
            self.assertNotIn("截图", messages[-1])
            device.tap.assert_not_called()

    def test_login_notice_stops_hunt_navigation_without_tapping_restart(self):
        pixels = np.zeros((960, 432, 3), np.uint8)
        ocr = Mock()
        self.assertFalse(login_interrupted(pixels, ocr))
        ocr.read.assert_not_called()
        pixels[411:528, 20:412] = 245
        pixels[439:448, 131:270] = (65, 65, 220)
        ocr.read.return_value = ["请 确 认"]
        self.assertFalse(login_interrupted(pixels, ocr))
        ocr.read.return_value = ["已 在 另 一 台 设 备 登 录 ， 请 重 新 登 录 。"]
        device = Mock(serial="emulator-5554", instance="Pixel")
        device.instance_name.return_value = "Pixel"
        with TemporaryDirectory() as folder:
            worker = Worker(device, folder)
            worker.load = Mock(return_value=None)
            worker.profile = Mock(size=(432, 960), verified=True)
            worker.ocr = ocr
            worker.image = pixels
            worker.next_reading = Mock(return_value=(Reading(HuntScene(), {}, image=pixels), True))
            worker.navigator.step = Mock()
            worker.begin(20000, 5, False)
            with patch.object(worker.stop, "wait", side_effect=lambda _: worker.stop.set()):
                worker.run()
            self.assertIn("另一台设备登录", worker.status.reason)
            worker.navigator.step.assert_not_called()
            device.tap.assert_not_called()

    def test_hunt_rechecks_shaman_without_saving_or_reporting_a_capture(self):
        session = HuntSession("device", room=200)
        scene = HuntScene("arena", 200, coins=99999, locks=5, shaman=None)
        action, shaman = session.decision(scene)
        self.assertIsNone(action)
        _, inventory = session.decision(HuntScene("arena", 200, coins=99999, locks=None))
        pixels = np.zeros((8, 6, 3), np.uint8)
        watch = RecognitionWatch()
        with TemporaryDirectory() as folder:
            watch.sample_dir = Path(folder)
            self.assertFalse(watch.observe(shaman, 100, pixels))
            self.assertTrue(watch.probe(108))
            self.assertIn("30 秒", watch.observe(shaman, 130, pixels))
            self.assertEqual(list(watch.sample_dir.iterdir()), [])
            self.assertIn("截图已保存", watch.observe(inventory, 131, pixels))
            name = self.check_capture(watch.sample_dir, pixels, "等待读取锁定库存")
            hint = watch.observe(shaman, 132, pixels)
            self.assertIn("等待识别萨满状态", hint)
            self.assertNotIn("截图", hint)
            self.assertEqual([file.name for file in watch.sample_dir.iterdir()], [name])

    def test_hunt_distinguishes_unreadable_fields_from_budget_and_spawn_waits(self):
        session = HuntSession("device", room=200)
        for scene, blocked in (
                (HuntScene("arena", 200, coins=99999, locks=None), True),
                (HuntScene("arena", 200, coins=99999, locks=5, shaman=None), True),
                (HuntScene("arena", 200, coins=99999, locks=5, shaman=False), False)):
            with self.subTest(scene=scene):
                action, reason = session.decision(scene)
                self.assertIsNone(action)
                self.assertEqual(isinstance(reason, RecognitionWait), blocked)
        session.spent = session.budget
        _, reason = session.decision(HuntScene("arena", 200))
        self.assertNotIsInstance(reason, RecognitionWait)
