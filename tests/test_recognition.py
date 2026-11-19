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
from rally.runtime import Runtime as RallyRuntime
from rally.vision import Scene as RallyScene
from toolbox.android import PACKAGE
from toolbox.ocr import WindowsOcr
from toolbox.recognition import RecognitionWait, RecognitionWatch
from toolbox.video import VideoFrame


class RecognitionTests(unittest.TestCase):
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
            watch.sample_path = Path(folder) / "fish.png"
            self.assertFalse(watch.observe("页面", 100, blue))
            self.assertFalse(watch.probe(107.9))
            self.assertTrue(watch.probe(108))
            self.assertFalse(watch.probe(110))
            self.assertTrue(watch.probe(116))
            self.assertIn("原图已保存", watch.observe("页面", 108, blue))
            with Image.open(watch.sample_path) as image:
                self.assertEqual(image.getpixel((0, 0)), (10, 30, 200))
                self.assertEqual(image.info["reason"], "页面")
            with patch("toolbox.recognition.write_bytes") as write:
                self.assertIn("30 秒", watch.observe("页面", 130, blue))
                write.assert_not_called()
            self.assertFalse(watch.observe(None, 135))
            self.assertFalse(watch.probe(140))
            watch.observe("按钮", 150, blue)
            watch.observe("按钮", 159, blue)
            with Image.open(watch.sample_path) as image:
                self.assertEqual(image.info["reason"], "按钮")
            self.assertEqual(len(list(Path(folder).iterdir())), 1)

    def test_capture_failure_leaves_monitor_running(self):
        watch = RecognitionWatch()
        watch.sample_path = Path("unused")
        with patch("toolbox.recognition.write_bytes", side_effect=OSError("disk")) as write:
            for now in (10, 15, 25, 42):
                message = watch.observe("待确认", now, np.zeros((4, 4, 3), np.uint8))
            write.assert_called_once()
        self.assertIn("原图保存失败", message)
        self.assertFalse(watch.observe(None, 50))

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
        runtime._capture = Mock(return_value=VideoFrame(None, now, 1))
        messages = []

        def tick(_):
            nonlocal now
            messages.append(runtime.status.reason)
            now = next(times, None)
            if now is None:
                runtime.stop.set()

        with (patch("fisher.ruins_runtime.time.perf_counter", side_effect=lambda: now),
              patch.object(runtime.stop, "wait", side_effect=tick)):
            runtime._monitor(Mock())
        self.assertIn("胜率", messages[3])
        self.assertIn("32 秒", messages[3])
        self.assertIn("建议战斗", messages[-1])
        self.assertIsNone(runtime.watch.since)
        runtime.device.tap.assert_not_called()

    def test_rally_unknown_recovers_to_normal_wait_without_submitting(self):
        device = Mock()
        device.focused_app.return_value = PACKAGE
        runtime = RallyRuntime(device)
        runtime.enabled.set()
        detector = Mock()
        detector.read.side_effect = [RallyScene("unknown")] * 2 + [RallyScene("chat")] * 3
        runtime.capture = Mock()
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
