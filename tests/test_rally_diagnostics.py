# SPDX-License-Identifier: GPL-3.0-only
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from rally.diagnostics import RallyLog
from rally.runtime import Runtime
from rally.session import Action
from rally.vision import Invite, Scene, button_skip_reason
from toolbox.android import AdbUnavailable, PACKAGE


class RallyDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "logs" / "rally.jsonl"
        self.device = Mock()
        self.runtime = Runtime(self.device, log_path=self.path)
        self.addCleanup(self.runtime.diagnostics.close)

    def entries(self, kind):
        records = (json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines())
        return [record for record in records if record["事件"] == kind]

    def test_submit_confirm_and_skip_duplicate_keep_same_rally_id(self):
        self.runtime.enabled.set()
        self.device.foreground.return_value = True
        self.device.tap.side_effect = lambda point, cancelled, guard: not cancelled() and guard()
        self.runtime.capture = Mock()
        detector = Mock()
        invite = Invite("list:one", (336, 420), True)
        detector.read.return_value = Scene("list", (invite,))
        action = Action("select", "list", invite.point, invite)
        with patch("rally.runtime.time.monotonic", return_value=10):
            self.assertTrue(self.runtime.send(action, detector, (1080, 2400)))
        acknowledged = Scene("list", applied=frozenset({invite.key}))
        self.runtime.session.step(acknowledged, 11, self.runtime.log)
        for now in (12, 13, 14):
            self.runtime.session.step(Scene("list", (invite,)), now, self.runtime.log)
        events = self.entries("申请")
        self.assertEqual([entry["结果"] for entry in events], ["已发送，等待游戏确认", "已确认"])
        self.assertEqual([entry["场次"] for entry in events], [invite.key, invite.key])
        self.assertEqual(events[-1]["累计"], 1)
        skipped, = self.entries("跳过")
        self.assertEqual((skipped["场次"], skipped["原因"]), (invite.key, "重复或冷却中"))

    def test_close_failure_popup_logs_the_title(self):
        self.runtime.enabled.set()
        self.device.foreground.return_value = True
        self.device.tap.side_effect = lambda point, cancelled, guard: not cancelled() and guard()
        self.runtime.capture = Mock()
        detector = Mock()
        failure = Scene("rally_failure", close=(216, 629))
        detector.read.return_value = failure
        action, _ = self.runtime.session.step(failure, 1)
        self.assertTrue(self.runtime.send(action, detector, (432, 960)))
        entry, = self.entries("总攻失败弹窗")
        self.assertEqual(entry["标题"], "总攻未完成")
        self.assertEqual(self.runtime.session.count, 0)

    def test_unknown_screen_after_input_records_wait_then_timeout(self):
        invite = Invite("list:second", (336, 420), True)
        self.runtime.session.record(Action("select", "list", invite.point, invite), 1)
        for now in (12, 13, 30):
            self.runtime.session.step(Scene("unknown"), now, self.runtime.log)
        self.assertIsNotNone(self.runtime.session.pending)
        self.runtime.session.step(Scene("list"), 31, self.runtime.log)
        events = self.entries("申请")
        self.assertEqual([entry["结果"] for entry in events], ["仍待确认", "未确认"])
        self.assertEqual([entry["场次"] for entry in events], [invite.key, invite.key])
        self.assertEqual(self.runtime.session.count, 0)

    def test_skip_reasons_for_list_and_read_only_chat(self):
        detector = Mock()
        detector.chat_unavailable_reasons.return_value = (("chat:hash", "已过期或结束"),)
        frame = np.zeros((960, 432, 3), np.uint8)
        self.runtime.note_scene(detector, frame, Scene("list", ignored=(
            ("list:alpha", "按钮显示费用"), ("list:beta", "战斗中"))), 1)
        chat = Scene("chat", unavailable_chat=(("chat:hash", 365),))
        for now in (2, 5, 9):
            self.runtime.note_scene(detector, frame, chat, now)
        detector.chat_unavailable_reasons.assert_called_once()
        self.assertEqual({(entry["场次"], entry["原因"]) for entry in self.entries("跳过")},
                         {("list:alpha", "按钮显示费用"), ("list:beta", "战斗中"),
                          ("chat:hash", "已过期或结束")})
        self.device.tap.assert_not_called()

    def test_noise_from_mask_ocr_does_not_turn_expired_into_fee(self):
        self.assertEqual(button_skip_reason(["已 过 期", "令 令 1"]), "已过期或结束")
        self.assertEqual(button_skip_reason(["参与", "参与 20"]), "按钮疑似有费用")
        self.assertEqual(button_skip_reason(["参与", "消耗 20 饮料"]), "按钮显示费用")
        self.assertEqual(button_skip_reason(["已过期", "已参与"]), "按钮读数不一致")

    def test_frame_size_change_and_reconnect_record_both_sizes(self):
        before, after = (432, 960), (864, 1920)
        self.device.dimensions.side_effect = [
            before, OSError("模拟器连接中断，请重新连接。"), after]
        original = np.zeros((before[1], before[0], 3), np.uint8)
        changed = np.zeros((after[1], after[0], 3), np.uint8)
        self.device.screenshot.side_effect = [original, changed, changed]

        def resumed(frame):
            self.runtime.stop.set()
            return Scene("chat")

        with (patch.object(self.runtime.stop, "wait"),
              patch("rally.runtime.WindowsOcr"),
              patch("rally.runtime.Detector") as detector):
            reads = iter((Scene("map"),))
            detector.return_value.read.side_effect = lambda frame, **_: next(reads, None) or resumed(frame)
            self.runtime.run()

        connection, = self.entries("连接成功")
        change, = self.entries("模拟器分辨率变化")
        disconnect, = self.entries("连接中断")
        waiting, = self.entries("重连等待")
        recovery, = self.entries("重连成功")
        self.assertEqual(connection["像素"], list(before))
        self.assertEqual((change["之前"], change["现在"]), (list(before), list(after)))
        self.assertEqual(waiting["原因"], "模拟器截图无效或尺寸已变化")
        self.assertEqual(disconnect["原因"], "模拟器连接中断")
        self.assertEqual(recovery["像素"], list(after))

    def test_resume_waits_for_two_new_frames_and_preserves_pending_application(self):
        invite = Invite("list:waiting", (336, 420), True)
        action = Action("select", "list", invite.point, invite)
        session = self.runtime.session
        session.count = 3
        session.record(action, 95)
        scene = Scene("list")
        detector = Mock()
        detector.read.return_value = scene
        self.runtime.capture = Mock(return_value=np.zeros((960, 432, 3), np.uint8))
        self.device.focused_app.return_value = PACKAGE
        frames = 0

        def wait(_):
            nonlocal frames
            frames += 1
            if frames == 2:
                self.runtime.begin()
            elif frames == 4:
                self.runtime.stop.set()

        with (patch("rally.runtime.time.monotonic", return_value=100),
              patch.object(self.runtime.stop, "wait", side_effect=wait),
              patch.object(session, "step", wraps=session.step) as step):
            self.runtime.monitor(detector, (432, 960))
        self.assertEqual([call.args[0] for call in step.call_args_list], [Scene("unknown"), scene])
        self.assertEqual((session.count, session.pending), (3, action))
        self.device.tap.assert_not_called()

    def test_mumu_reopens_game_after_a_slow_reboot(self):
        runtime = self.runtime
        runtime.enabled.set()
        runtime.session.count = 3
        self.device.tcp = True
        self.device.dimensions.return_value = (432, 960)
        self.device.launcher_package = "android.home"
        self.device.game_running.return_value = False
        self.device.focused_app.side_effect = [PACKAGE, "com.android.systemui", "android.home", "android.home"]
        frame = np.zeros((960, 432, 3), np.uint8)
        runtime.capture = Mock(side_effect=[frame, AdbUnavailable(), frame, frame, frame])
        now = 100

        def wait(seconds):
            nonlocal now
            now += 25 if seconds == 1 else 2

        def launch(cancelled):
            self.assertFalse(cancelled())
            runtime.stop.set()
            return True

        self.device.launch_game.side_effect = launch
        with (patch("rally.runtime.time.monotonic", side_effect=lambda: now),
              patch.object(runtime.stop, "wait", side_effect=wait),
              patch("rally.runtime.WindowsOcr"),
              patch("rally.runtime.Detector") as detector):
            detector.return_value.read.return_value = Scene("unknown")
            runtime.run()

        self.device.launch_game.assert_called_once()
        self.assertEqual(runtime.session.count, 3)
        self.assertTrue(runtime.game.recovering)

    def test_unwritable_log_does_not_raise(self):
        file_path = self.path.parents[1] / "not-a-directory"
        file_path.touch()
        log = RallyLog(file_path / "rally.jsonl")
        log.write("监听启动")
        log.write("监听停止")
        log.close()
