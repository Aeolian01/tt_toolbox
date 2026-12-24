# SPDX-License-Identifier: GPL-3.0-only
from dataclasses import replace
from io import StringIO
from pathlib import Path
from queue import SimpleQueue
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from fisher.android import Scene
from fisher.android_runtime import AndroidRuntime, FishingProgress, android_config
from fisher.vision import Observation
from hunt.session import Ledger, Pending, Scene as HuntScene, Session
from hunt.worker import Status as HuntStatus
from toolbox.android import AdbDevice, BUNDLED_ADB, find_adb, InputGate, PACKAGE, saved_adb_path
from toolbox.local import DEFAULTS, load_settings, read_json, write_json
from toolbox.mainline_catalog import DEFAULT_BACKUP_CORE, validate_backup_core, validate_backup_rows
from toolbox.connections import ConnectionMonitor, DeviceChoice, snapshots
from toolbox.modes import Coordinator, ModeRuntime, SavedRuns, Status
from toolbox.mumu import MuMuInstance
from toolbox.navigation import HomeNavigator
from toolbox.video import VideoFrame
from toolbox_app import App


class FakeMode:
    def __init__(self, mode, choice, observe, values, saved, data, *, after_restart=False):
        self.mode, self.observe, self.saved = mode, observe, saved
        self.thread = Mock()
        self.thread.is_alive.return_value = True
        self.gate = InputGate(choice.gate)
        self.starts = 0
        self.running = False
        if after_restart:
            self.start(values)

    def can_recover(self):
        return self.running

    def close(self):
        self.pause()

    def status(self):
        return Status()

    def start(self, values):
        self.starts += 1
        self.running = not self.observe
        self.gate.set(not self.observe)

    def pause(self):
        self.running = False
        self.gate.set(False)


class HomeNavigationTests(unittest.TestCase):
    def render(self, navigator, tab, event=None, *, ended=False):
        frame = np.zeros((960, 432, 3), np.uint8)

        def place(name, x, y):
            template = navigator.templates[name]
            h, w = template.shape
            frame[y:y+h, x:x+w] = template[:, :, None]

        for name, x, y in (("play", 109, 923), ("gold", 191, 919), (tab, 355, 925)):
            place(name, x, y)
        if event is not None:
            cv2.rectangle(frame, (355, 220), (423, 298), (250, 250, 250), 2)
            if event != "generic":
                place(event, 367, 230)
            if ended:
                place("ended", 363, 270)
        return frame

    def test_camp_and_shifted_activity_use_current_button_and_native_size(self):
        device = Mock()
        clicks = []

        def tap(point, cancelled, guard):
            if cancelled() or not guard():
                return False
            clicks.append(point)
            return True

        device.tap.side_effect = tap
        size = (1080, 2400)
        navigator = HomeNavigator(device, "hunt")
        home = self.render(navigator, "candy")
        candy = self.render(navigator, "camp", "hunt")
        device.screenshot.return_value = home
        for i, frame in enumerate((home, home, home, candy, candy, candy)):
            device.screenshot.return_value = frame
            navigator.step(frame, size, 100 + i * .5, lambda: True)
        self.assertEqual(clicks, [(975, 2348), (972, 648)])

    def test_navigation_skips_ended_or_other_known_event_and_a_dark_home(self):
        device = Mock()
        fish = HomeNavigator(device, "fish")
        hunt_frame = self.render(fish, "camp", "hunt")
        self.assertEqual(fish.find(hunt_frame), ("wait", None))
        self.assertIsNone(fish.find(hunt_frame // 2))
        self.assertEqual(fish.find(self.render(fish, "camp", "generic")), ("wait", None))
        ruins = HomeNavigator(device, "ruins")
        ended = self.render(ruins, "camp", "ruins", ended=True)
        self.assertEqual(ruins.find(ended), ("wait", None))
        home = self.render(fish, "candy")
        fish.step(home, (432, 960), 1., lambda: False)
        fish.step(home, (432, 960), 2., lambda: False)
        device.tap.assert_not_called()

    def test_fishing_requires_its_live_icon_at_the_time_of_the_tap(self):
        device = Mock()
        navigator = HomeNavigator(device, "fish")
        other = self.render(navigator, "camp", "generic")
        path = Path(__file__).parent / "assets/home-fishing-card.png"
        card = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        for top in (156, 244):
            frame = other.copy()
            frame[top:top + card.shape[0], 350:] = card
            self.assertEqual(navigator.find(frame), ("event", (380, top + 42)))
            ended = frame.copy()
            label = navigator.templates["ended"]
            h, w = label.shape
            ended[top + 79:top + 79 + h, 365:365 + w] = label[:, :, None]
            self.assertEqual(navigator.find(ended), ("wait", None))

        for now in (1, 2):
            navigator.step(other, (432, 960), now, lambda: True)
        device.tap.assert_not_called()
        device.screenshot.return_value = other
        device.tap.side_effect = lambda point, cancelled, guard: self.assertFalse(guard())
        for now in (3, 4):
            navigator.step(frame, (432, 960), now, lambda: True)
        device.tap.assert_called_once()

    def test_ruins_badges_and_neighboring_team_card(self):
        device = Mock()
        ruins = HomeNavigator(device, "ruins")
        hunt = HomeNavigator(device, "hunt")
        fish = HomeNavigator(device, "fish")
        frame = self.render(ruins, "camp")
        path = Path(__file__).parent / "assets/home-ruins-and-team.png"
        frame[185:362, 350:] = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(ruins.find(frame), ("event", (393, 322)))
        self.assertEqual(hunt.find(frame), ("event", (392, 233)))
        self.assertEqual(fish.find(frame), ("wait", None))

        missing_badge = frame.copy()
        missing_badge[268:290, 404:426] = 0
        self.assertEqual(ruins.find(missing_badge), ("wait", None))

        ended = frame.copy()
        label = ruins.templates["ended"]
        h, w = label.shape
        ended[333:333+h, 364:364+w] = label[:, :, None]
        self.assertEqual(ruins.find(ended), ("wait", None))

        # The ruins card disappears between the preview and the guarded tap.
        changed = frame.copy()
        changed[280:362, 350:] = 0
        self.assertEqual(ruins.find(changed), ("wait", None))
        device.screenshot.return_value = changed
        clicks = []

        def tap(point, cancelled, guard):
            if not cancelled() and guard():
                clicks.append(point)
                return True
            return False

        device.tap.side_effect = tap
        for now in (1, 2):
            ruins.step(frame, (432, 960), now, lambda: True)
        self.assertEqual(clicks, [])
        self.assertEqual(ruins.find(self.render(ruins, "camp", "generic")), ("wait", None))

class Switching(unittest.TestCase):
    def test_hunt_pending_start_is_visible_and_running_shows_selected_room(self):
        mode = ModeRuntime.__new__(ModeRuntime)
        mode.mode = "hunt"
        mode.runtime = Mock(status=HuntStatus("等待确认", starting=True), request=object())
        mode.runtime.allowed.return_value = False
        self.assertTrue(mode.status().running)
        self.assertEqual(mode.status().phase, "正在确认围猎画面")
        mode.runtime.request = None
        self.assertFalse(mode.status().running)
        mode.runtime.status = HuntStatus("仅观察", HuntScene("lobby", 500, coins_abbreviated="97.62万"))
        self.assertEqual(mode.status().phase, "围猎大厅")
        self.assertEqual(mode.status().detail, "500 倍 · 金猎币 97.62万")
        mode.runtime.allowed.return_value = True
        self.assertEqual(mode.status().detail, "500 倍 · 金猎币 97.62万 · 目标 200 倍")

    def test_hunt_shows_applied_total_and_exit_time(self):
        mode = ModeRuntime.__new__(ModeRuntime)
        mode.mode = "hunt"
        for budget, expected in ((None, "无上限"), (60000, "60,000")):
            mode.runtime = Mock(status=HuntStatus("", spent=51000,
                                                  budget=budget, resumable=True, exit_seconds=12.5))
            self.assertEqual(mode.status().counts, f"累计 51,000 / {expected} · 每个目标计时 12.5 秒")

    def test_hunt_start_and_new_round_pass_the_edited_timeout_and_multiplier(self):
        mode = ModeRuntime.__new__(ModeRuntime)
        mode.mode, mode.observe = "hunt", False
        mode.gate = Mock()
        mode.runtime = Mock(resetting=False, status=HuntStatus("已暂停"))
        values = dict(budget=None, stock=5, exit_seconds=12.5, multiplier=500)
        mode.runtime.allowed.return_value = False
        mode.start(values)
        mode.runtime.begin.assert_called_once_with(None, 5, False, 12.5, 500)
        mode.new_round(values)
        mode.runtime.reset_round.assert_called_once_with(None, 5, 12.5, 500)

    def setUp(self):
        self.controller = Coordinator(Path("data"), FakeMode)
        self.device = DeviceChoice(sys.executable, "emulator-5554", "Pixel")

    def test_rapid_switch_stops_previous_mode_and_requires_new_start(self):
        controller = self.controller
        controller.select("fish", self.device, False)
        controller.poll(DEFAULTS)
        fish = controller.current
        controller.start({})
        fish.saved.fish.casts = 4
        self.assertTrue(fish.gate.enabled)
        controller.select("ruins", self.device, False)
        self.assertFalse(fish.gate.enabled)
        controller.select("rally", self.device, False)
        controller.poll(DEFAULTS)
        self.assertIsNone(controller.current)
        self.assertIn("未就绪", controller.start({}))
        fish.thread.is_alive.return_value = False
        controller.poll(DEFAULTS)
        self.assertEqual(controller.current.mode, "rally")
        self.assertEqual(controller.current.starts, 0)
        self.assertIs(controller.current.saved, fish.saved)
        self.assertEqual(controller.current.saved.fish.casts, 4)
        controller.start({})
        self.assertTrue(controller.current.gate.enabled)
        controller.pause()
        self.assertFalse(controller.current.gate.enabled)

    def test_observation_never_enables_input_and_devices_have_own_counters(self):
        controller = self.controller
        controller.select("fish", self.device, True)
        controller.poll(DEFAULTS)
        first = controller.current
        controller.start({})
        self.assertFalse(first.gate.enabled)
        first.saved.fish.casts = 3
        first.thread.is_alive.return_value = False
        other = DeviceChoice(sys.executable, "emulator-5554", "Other_Pixel")
        controller.select("fish", other, False)
        controller.poll(DEFAULTS)
        self.assertEqual(controller.current.saved.fish.casts, 0)

    def test_only_interrupted_task_on_same_device_and_boot_resumes(self):
        old = replace(self.device, framework=(b"boot", 842))
        for case in ("restart", "same pid", "other device", "reboot", "unknown", "paused",
                     "F9 offline", "F9 reconnected", "switch mode", "observe", "reload"):
            with self.subTest(case=case):
                controller = Coordinator(Path("data"), FakeMode)
                observe = case == "observe"
                controller.select("rally", old, observe)
                controller.poll(DEFAULTS)
                previous = controller.current
                controller.start({})
                previous.saved.rally.count = 13
                if case == "paused":
                    controller.pause()
                controller.connection_lost()
                if case == "F9 offline":
                    controller.pause()
                fresh = replace(old, framework=(b"boot", 56552), gate=InputGate())
                if case == "same pid":
                    fresh = replace(fresh, framework=old.framework)
                elif case == "other device":
                    fresh = replace(fresh, instance="another")
                elif case == "reboot":
                    fresh = replace(fresh, framework=(b"second boot", 123))
                elif case == "unknown":
                    fresh = replace(fresh, framework=None)
                controller.select("hunt" if case == "switch mode" else "rally", fresh, observe,
                                  force=case == "reload")
                if case == "F9 reconnected":
                    controller.pause()
                controller.poll(DEFAULTS)
                self.assertIsNone(controller.current)
                previous.thread.is_alive.return_value = False
                controller.poll(DEFAULTS)
                controller.poll(DEFAULTS)
                self.assertEqual(controller.current.starts, int(case == "restart"))
                self.assertEqual(controller.current.saved.rally.count, 0 if case == "other device" else 13)

    @patch("threading.Thread.start")
    def test_recovered_modes_start_from_desktop_without_a_previous_game_frame(self, start_thread):
        with TemporaryDirectory() as data:
            for mode in ("fish", "ruins", "rally", "hunt", "mainline"):
                with self.subTest(mode=mode):
                    values = DEFAULTS.get(mode, {})
                    if mode == "hunt":
                        values = {**values, "multiplier": 500}
                    worker = ModeRuntime(mode, self.device, False, values, SavedRuns(), Path(data), after_restart=True)
                    runtime = worker.runtime
                    if mode == "fish":
                        runtime._commands(10)
                        self.assertTrue(runtime.recovery_allowed())
                    elif mode == "ruins":
                        runtime._commands(None)
                        self.assertTrue(runtime.recovery_allowed())
                    elif mode == "rally":
                        self.assertTrue(runtime.live())
                    elif mode == "mainline":
                        self.assertTrue(runtime.live(runtime.epoch))
                    else:
                        self.assertIs(runtime.command.get_nowait(), runtime.request)
                        self.assertEqual(runtime.request.multiplier, 500)
                        self.assertTrue(runtime.request.activate)
                    game = runtime.game
                    game.device = Mock(launcher_package="home")
                    game.device.game_running.return_value = False
                    exited = Mock()
                    allowed = lambda: worker.gate.enabled
                    game.update("home", 10, allowed, exited)
                    game.device.launch_game.assert_not_called()
                    game.update("home", 12, allowed, exited)
                    game.device.launch_game.assert_called_once()
                    exited.assert_called_once_with(10)
                    worker.pause()
                    self.assertTrue(game.device.launch_game.call_args.args[0]())
                    game.update("home", 32, allowed, exited)
                    game.device.launch_game.assert_called_once()

    @patch("threading.Thread.start")
    def test_mainline_recovery_intent_survives_transport_revocation_until_f9(self, start_thread):
        with TemporaryDirectory() as data:
            device = replace(self.device, gate=InputGate())
            worker = ModeRuntime("mainline", device, False, {}, SavedRuns(), Path(data), after_restart=True)
            device.gate.disconnect()
            self.assertFalse(worker.gate.enabled)
            self.assertTrue(worker.can_recover())
            worker.pause()
            self.assertFalse(worker.can_recover())


class ConnectionTests(unittest.TestCase):
    @patch("toolbox.connections.AdbDevice.instance_name", return_value="Pixel")
    def test_framework_restart_with_and_without_transport_loss(self, identity):
        boot_id = b"00000000-0000-4000-8000-000000000001"
        for drops in (False, True):
            with self.subTest(drops=drops):
                pid = b"842"
                windows_ready = False

                def shell(device, *args):
                    if "wm" in args:
                        return b"Physical size: 1080x2400" if windows_ready else b"Can't find service: window"
                    if "resolve-activity" in args:
                        return b"app.home/.Launcher"
                    return b"1" if "getprop" in args else pid + b"\n" + boot_id

                with patch.object(AdbDevice, "run", shell):
                    results = SimpleQueue()
                    monitor = ConnectionMonitor(sys.executable, "emulator-5554", results)
                    monitor.update({"emulator-5554": "1"})
                    monitor.reconcile()
                    previous = results.get_nowait()[3]
                    self.assertEqual(previous.framework, (boot_id, 842))
                    monitor.reopen_gate.set(True)
                    if drops:
                        monitor.update({})
                        monitor.update({"emulator-5554": "2"})
                    pid = b""  # The new system_server is not visible yet.
                    monitor.reconcile()
                    self.assertTrue(previous.gate.disconnected)
                    self.assertIsNone(monitor.choice)
                    pid = b"56552"
                    with self.assertRaises(ValueError):
                        monitor.reconcile()
                    self.assertIsNone(monitor.choice)
                    windows_ready = True
                    monitor.reconcile()
                    self.assertTrue(monitor.choice.framework_restarted_since(previous))
                    self.assertEqual(monitor.choice.transport_id, "2" if drops else "1")

    def test_bundled_adb_moves_with_the_toolbox_and_external_choices_survive(self):
        self.assertEqual(find_adb(), str(BUNDLED_ADB))
        self.assertEqual(saved_adb_path(str(BUNDLED_ADB)), "")
        with TemporaryDirectory() as folder:
            sdk_adb = Path(folder) / "platform-tools" / "adb.exe"
            sdk_adb.parent.mkdir()
            sdk_adb.touch()
            self.assertEqual(saved_adb_path(str(sdk_adb)), str(sdk_adb))
            missing = Path(folder) / "removed" / "adb.exe"
            self.assertEqual(saved_adb_path(str(missing)), "")
            with patch("toolbox.android.BUNDLED_ADB", missing), patch.dict("os.environ", ANDROID_HOME=folder):
                self.assertEqual(find_adb(), str(sdk_adb))

    def test_tracker_frames_include_empty_offline_and_unsupported_devices(self):
        rows = ("emulator-5554 device transport_id:19\nlocalhost:7555 offline transport_id:20\n"
                "usb-device device transport_id:21\n")
        wire = f"0000{len(rows):04x}{rows}0000"
        self.assertEqual(list(snapshots(StringIO(wire))), [{}, {"emulator-5554": "19"}, {}])
        with self.assertRaises(OSError):
            list(snapshots(StringIO("0005abc")))

    @patch("toolbox.connections.MuMuInstance.find", return_value=None)
    @patch("toolbox.android.subprocess.run")
    def test_typed_mumu_port_retries_even_with_studio_online(self, run, find_mumu):
        results = SimpleQueue()
        monitor = ConnectionMonitor(sys.executable, "127.0.0.1:16384", results)
        monitor.update({"emulator-5554": "1"})
        monitor.reconcile()
        self.assertEqual(run.call_args.args[0][1:], ["connect", "127.0.0.1:16384"])
        monitor.reconcile()
        self.assertEqual(run.call_count, 1)
        monitor.update({"emulator-5554": "1", "localhost:16384": "2"})
        run.side_effect = [Mock(stdout=b"1\n"), Mock(stdout=b"1234567890abcdef\n"), Mock(stdout=b"")]
        monitor.reconcile()
        self.assertEqual((monitor.choice.name, monitor.choice.serial), ("MuMu", "localhost:16384"))
        self.assertEqual(run.call_args.args[0][1:3], ["-t", "2"])
        self.assertEqual(find_mumu.call_args.args[0].serial, monitor.choice.serial)

    @patch("toolbox.connections.AdbDevice.run", return_value=b"1")
    @patch("toolbox.connections.AdbDevice.instance_name", return_value="Pixel")
    def test_drop_and_fast_reattach_require_a_new_start_in_all_modes(self, identity, run):
        for mode in ("fish", "ruins", "rally", "hunt"):
            with self.subTest(mode=mode):
                app = Mock(mode=mode, device=None, settings={}, settings_ready=False, import_note="",
                           connection_results=SimpleQueue())
                app.observe.get.return_value = False
                app.closing = False
                app.update_launcher = None
                app.resource_failed = set()
                app.ensure_resources.side_effect = lambda mode: App.ensure_resources(app, mode)
                app.select_mode.side_effect = lambda: App.select_mode(app)
                app.coordinator = Coordinator(Path("data"), FakeMode)
                monitor = app.monitor = ConnectionMonitor(sys.executable, "", app.connection_results)
                app.start.side_effect = lambda: App.start(app)
                app.keys = {0x78: False, 0x77: False}
                key_state = {0x78: 0, 0x77: 0x8000}
                app.key_state.side_effect = key_state.__getitem__
                monitor.update({})
                monitor.reconcile()
                App.apply_connections(app)
                App.hotkeys(app)
                self.assertIsNone(app.coordinator.current)
                monitor.update({"emulator-5554": "1"})
                monitor.reconcile()
                App.apply_connections(app)
                app.coordinator.poll(DEFAULTS)
                first = app.coordinator.current
                App.hotkeys(app)  # F8 held since before the emulator appeared.
                self.assertFalse(first.gate.enabled)
                key_state[0x77] = 0
                App.hotkeys(app)
                key_state[0x77] = 0x8000
                App.hotkeys(app)
                self.assertTrue(first.gate.enabled)
                first.saved.fish.casts = 4
                # Both transitions arrive before the UI or resolver get a turn.
                monitor.update({})
                self.assertFalse(first.gate.enabled)
                monitor.update({"emulator-5554": "2"})
                monitor.reconcile()
                App.apply_connections(app)
                self.assertFalse(first.gate.set(True))
                first.thread.is_alive.return_value = False
                app.coordinator.poll(DEFAULTS)
                fresh = app.coordinator.current
                App.hotkeys(app)
                self.assertEqual(fresh.starts, 0)
                self.assertFalse(fresh.gate.enabled)
                self.assertEqual(fresh.saved.fish.casts, 4)
                key_state[0x77] = 0
                App.hotkeys(app)
                key_state[0x77] = 0x8000
                App.hotkeys(app)
                self.assertTrue(fresh.gate.enabled)
                self.assertFalse(first.gate.enabled)
                monitor.close()
                self.assertFalse(fresh.gate.enabled)

    @patch("toolbox.connections.AdbDevice.run", return_value=b"1")
    @patch("toolbox.connections.AdbDevice.instance_name", return_value="Pixel")
    def test_ambiguous_start_and_other_devices_never_replace_selected_emulator(self, identity, run):
        monitor = ConnectionMonitor(sys.executable, "", SimpleQueue())
        monitor.update({"emulator-5554": "1", "emulator-5556": "2"})
        monitor.reconcile()
        self.assertIsNone(monitor.choice)
        monitor.update({"emulator-5554": "1"})
        monitor.reconcile()
        choice = monitor.choice
        monitor.update({"emulator-5554": "1", "emulator-5556": "2"})
        monitor.reconcile()
        self.assertIs(monitor.choice, choice)
        monitor.update({"emulator-5556": "2"})
        monitor.reconcile()
        self.assertIsNone(monitor.choice)
        self.assertEqual(monitor.serial, "emulator-5554")
        self.assertTrue(choice.gate.disconnected)
        identity.assert_called_once()

    @patch("toolbox.connections.AdbDevice.run", side_effect=[b"0", b"1", b"AVD\nOK\n", b""])
    def test_retries_boot_without_another_device_list_event(self, run):
        monitor = ConnectionMonitor(sys.executable, "", SimpleQueue())
        monitor.update({"emulator-5554": "1"})
        monitor.reconcile()
        self.assertIsNone(monitor.choice)
        monitor.reconcile()
        self.assertEqual(monitor.choice.instance, "AVD")

class MuMuRecoveryTests(unittest.TestCase):
    @patch("toolbox.mumu.info")
    @patch("toolbox.mumu.managers", return_value=[Path(sys.executable)])
    def test_bind_only_the_online_instance_with_the_selected_port(self, _, info):
        row = {"is_android_started": True, "adb_host_ip": "127.0.0.1",
               "adb_port": 16416, "created_timestamp": 123}
        info.return_value = {"0": dict(row, adb_port=16384), "2": row}
        device = Mock(serial="127.0.0.1:16416", adb=sys.executable)
        instance = MuMuInstance.find(device)
        self.assertEqual((instance.index, instance.created), ("2", 123))
        info.return_value["3"] = row
        self.assertIsNone(MuMuInstance.find(device))

    @patch("toolbox.mumu.subprocess.Popen")
    @patch("toolbox.mumu.info")
    def test_reopen_only_the_original_stopped_instance_and_recheck_pause(self, info, popen):
        instance = MuMuInstance(Path(sys.executable), "2", 123)
        gate = InputGate()
        gate.set(True)
        for row in ({"created_timestamp": 124, "is_process_started": False},
                    {"created_timestamp": 123, "is_process_started": True}):
            info.return_value = row
            instance.reopen_if_stopped(gate)
        popen.assert_not_called()

        stopped = {"created_timestamp": 123, "is_process_started": False}

        def paused_during_query(*args):
            gate.set(False)
            return stopped

        info.side_effect = paused_during_query
        instance.reopen_if_stopped(gate)
        popen.assert_not_called()
        info.side_effect = None
        info.return_value = stopped
        gate.set(True)
        instance.reopen_if_stopped(gate)
        popen.assert_called_once()
        self.assertEqual(popen.call_args.args[0][1:], ["control", "-v", "2", "launch"])

    @patch("toolbox.connections.AdbDevice.connect_tcp")
    def test_offline_relaunch_only_while_authorized_and_rate_limited(self, connect):
        monitor = ConnectionMonitor(sys.executable, "127.0.0.1:16384", SimpleQueue())
        monitor.mumu = Mock()
        monitor.update({})
        monitor.reconcile()
        monitor.mumu.reopen_if_stopped.assert_not_called()
        monitor.reopen_gate.set(True)
        monitor.reconcile()
        monitor.reconcile()
        monitor.mumu.reopen_if_stopped.assert_called_once_with(monitor.reopen_gate)
        monitor.next_reopen = 0
        monitor.reopen_gate.set(False)
        monitor.reconcile()
        self.assertEqual(monitor.mumu.reopen_if_stopped.call_count, 1)


class InputSafety(unittest.TestCase):
    @patch("toolbox.android.subprocess.run")
    def test_transport_failure_revokes_the_session_before_the_next_list_update(self, run):
        connection = InputGate()
        gate = InputGate(connection)
        gate.set(True)
        device = AdbDevice(sys.executable, "localhost:16384", gate, transport_id="3")
        run.side_effect = subprocess.CalledProcessError(1, [], stderr=b"device not found")
        with self.assertRaises(OSError):
            device.run("get-state")
        self.assertEqual(run.call_args.args[0][1:], ["-t", "3", "get-state"])
        self.assertTrue(connection.disconnected)
        self.assertFalse(gate.enabled)
        self.assertFalse(gate.set(True))

    @patch("toolbox.android.subprocess.Popen")
    def test_pause_revokes_all_shared_input_methods(self, popen):
        gate = InputGate()
        device = AdbDevice(sys.executable, "emulator-5554", gate)
        device.resolve_activity = Mock(return_value=f"{PACKAGE}/.Main")
        device.focused_app = Mock(return_value="launcher")
        device.launcher_package = "launcher"
        device.game_running = Mock(return_value=False)
        yes, no = (lambda: True), (lambda: False)
        self.assertFalse(device.tap((1, 2), no, yes))
        self.assertFalse(device.swipe((1, 2), (3, 4), no, yes))
        self.assertFalse(device.launch_game(no))
        popen.assert_not_called()
        gate.set(True)
        popen.return_value.wait.return_value = 0
        self.assertTrue(device.tap((1, 2), no, yes))
        self.assertEqual(popen.call_args.args[0][1:3], ["-s", "emulator-5554"])
        gate.set(False)
        self.assertFalse(device.launch_game(no))
        self.assertEqual(popen.call_count, 1)

    @patch("toolbox.android.subprocess.Popen")
    def test_recheck_live_permission_after_frame_guard(self, popen):
        gate = InputGate()
        gate.set(True)
        device = AdbDevice(sys.executable, "emulator-5554", gate)

        def switch_during_frame_check():
            gate.set(False)
            return True

        self.assertFalse(device.tap((1, 2), lambda: False, switch_during_frame_check))
        popen.assert_not_called()


class Migration(unittest.TestCase):
    def test_mainline_candidates_defaults_and_valid_settings_round_trip(self):
        with TemporaryDirectory() as folder:
            data = Path(folder)
            path = data / "settings.json"
            default = DEFAULTS["mainline"]
            write_json(path, {})
            self.assertEqual(load_settings(data, data)[0]["mainline"], default)
            for bad in (["snowcub"], ["snowcub", "zappur"], ["snowcub", "unknown"], "snowcub", [None]):
                with self.subTest(bad=bad):
                    write_json(path, {"mainline": {"backup_candidates": bad}})
                    self.assertEqual(load_settings(data, data)[0]["mainline"], default)
            core = ["gibber", *DEFAULT_BACKUP_CORE[1:]]
            custom = {"backup_candidates": ["gibber", "rubblet", "snowcub", "rubblet", "buddi"],
                      "backup_rows": {"snowcub": 3}, "backup_core": core}
            write_json(path, {"mainline": custom})
            settings, _ = load_settings(data, data)
            self.assertEqual(settings["mainline"]["backup_candidates"], ["rubblet", "snowcub", "buddi"])
            self.assertEqual(settings["mainline"]["backup_rows"], {"snowcub": 3})
            self.assertEqual(settings["mainline"]["backup_core"], core)
            self.assertEqual(settings["mainline"]["backup_priority"], [])
            custom["backup_priority"] = ["snowcub", "gibber", "snowcub", "unknown", {}, "rubblet"]
            write_json(path, {"mainline": custom})
            settings, _ = load_settings(data, data)
            self.assertEqual(settings["mainline"]["backup_priority"], ["rubblet", "snowcub"])
            write_json(path, settings)
            self.assertEqual(load_settings(data, data)[0], settings)

    def test_old_mainline_center_and_sunflower_become_unrestricted_once(self):
        with TemporaryDirectory() as folder:
            data = Path(folder)
            old = ["zappur", "manteeny", "pyropup", "funglet", "punchimp", "buddi", "ashlarva",
                   "sparkit", "cheerling", "blueflick", "dewgrub", "droppit", "dolphie"]
            for center in ("sparkit", "flameow"):
                old[7] = center
                other = "sparkit" if center == "flameow" else "flameow"
                write_json(data / "settings.json", {"mainline": {
                    "backup_core": old, "backup_candidates": ["rubblet", "snowcub", other],
                    "backup_rows": {"snowcub": 3, "rubblet": 2}}})
                migrated = load_settings(data, data)[0]["mainline"]
                self.assertEqual(migrated["backup_core"], list(DEFAULT_BACKUP_CORE))
                self.assertEqual(migrated["backup_candidates"], ["rubblet", "snowcub", "sparkit", "buddi"])
                self.assertEqual(migrated["backup_rows"], {"snowcub": 3, "rubblet": 2})
                migrated["backup_candidates"].remove("buddi")
                write_json(data / "settings.json", {"mainline": migrated})
                self.assertEqual(load_settings(data, data)[0]["mainline"], migrated)

    def test_twelve_slot_layout_preserves_custom_picks_in_left_yellow_cells(self):
        with TemporaryDirectory() as folder:
            data = Path(folder)
            old = ["zappur", "rubblet", "pyropup", "funglet", "punchimp", "snowcub",
                   "ashlarva", "cheerling", "blueflick", "dewgrub", "droppit", "dolphie"]
            write_json(data / "settings.json", {"mainline": {
                "backup_core": old, "backup_candidates": ["sparkit", "buddi", "frostnip"],
                "backup_rows": {"buddi": 3, "frostnip": 2}}})
            migrated = load_settings(data, data)[0]["mainline"]
            self.assertEqual([f for f in migrated["backup_core"] if f], old)
            self.assertEqual(migrated["backup_core"].count(None), 3)
            self.assertEqual(migrated["backup_rows"], {"buddi": 3, "frostnip": 2})
            self.assertEqual(migrated["backup_candidates"], ["sparkit", "buddi", "frostnip"])

    def test_mainline_rejects_duplicate_fixed_units_and_impossible_rows(self):
        with self.assertRaisesRegex(ValueError, "只能上阵一次"):
            validate_backup_core([DEFAULT_BACKUP_CORE[1], *DEFAULT_BACKUP_CORE[1:]])
        with self.assertRaisesRegex(ValueError, "后排 2 只"):
            validate_backup_rows(["rubblet", "snowcub", "sparkit"], {"rubblet": 2, "snowcub": 2})

    def test_ruins_s_threshold_defaults_in_existing_settings_and_round_trips(self):
        with TemporaryDirectory() as folder:
            data = Path(folder)
            write_json(data / "settings.json", {"ruins": {"budget": 10, "retreat_below": 35}})
            app = App.__new__(App)
            app.data, app.settings_ready = data, True
            app.settings, _ = load_settings(data, data)
            self.assertEqual(app.settings["ruins"]["s_retreat_below"], 60)
            app.tabs = Mock()
            app.tab_modes = {app.tabs.select.return_value: "ruins"}
            fields = {key: Mock() for key in (*app.settings["ruins"], "unlimited")}
            app.inputs = {"ruins": fields}
            fields["budget"].get.return_value = "10"
            fields["unlimited"].get.return_value = False
            fields["retreat_below"].get.return_value = "35"
            fields["s_retreat_below"].get.return_value = "75"
            app.save()
            saved, _ = load_settings(data, data)
            self.assertEqual(saved["ruins"], {"budget": 10, "retreat_below": 35, "s_retreat_below": 75})
            fields["s_retreat_below"].get.return_value = "101"
            with self.assertRaisesRegex(ValueError, "撤退胜率"):
                app.values()

    def test_hunt_room_choice_saves_only_the_multiplier_and_rolls_back_on_error(self):
        with TemporaryDirectory() as folder:
            app = App.__new__(App)
            app.data, app.settings_ready = Path(folder), True
            app.settings, _ = load_settings(app.data, app.data)
            app.tabs, app.note = Mock(), Mock()
            app.tab_modes = {app.tabs.select.return_value: "hunt"}
            choice = Mock()
            app.inputs = {"hunt": {"multiplier": choice, "budget": Mock()}}
            choice.get.return_value = "500"
            app.update_hunt_multiplier()
            saved, _ = load_settings(app.data, app.data)
            self.assertEqual(saved["hunt"], {**DEFAULTS["hunt"], "multiplier": 500})
            app.inputs["hunt"]["budget"].get.assert_not_called()
            choice.get.return_value = "200"
            with patch("toolbox_app.write_json", side_effect=OSError("保存失败")):
                app.update_hunt_multiplier()
            choice.set.assert_called_once_with("500")
            app.note.set.assert_called_once_with("保存失败")
            self.assertEqual(app.settings["hunt"], saved["hunt"])

    def test_hunt_unlimited_setting_round_trips_and_only_skips_total_input(self):
        with TemporaryDirectory() as folder:
            data = Path(folder)
            app = App.__new__(App)
            app.data, app.settings_ready = data, True
            app.settings, _ = load_settings(data, data)
            app.tabs = Mock()
            app.tab_modes = {app.tabs.select.return_value: "hunt"}
            fields = {key: Mock() for key in ("budget", "stock", "exit_seconds", "unlimited", "multiplier")}
            app.inputs = {"hunt": fields}
            self.assertEqual(app.settings["hunt"]["multiplier"], 200)
            fields["multiplier"].get.return_value = "500"
            fields["exit_seconds"].get.return_value = "6.5"
            fields["budget"].get.return_value = "25000"
            fields["stock"].get.return_value = "5"
            fields["unlimited"].get.return_value = False
            self.assertEqual(app.settings["hunt"]["budget"], 20000)
            self.assertEqual(app.values()["budget"], 25000)
            fields["unlimited"].get.return_value = True
            fields["budget"].get.return_value = ""
            app.save()
            saved, _ = load_settings(data, data)
            self.assertEqual(saved["hunt"], {"budget": None, "stock": 5, "exit_seconds": 6.5, "multiplier": 500})
            for invalid in ("0", "1", "300", "500.5", "2000"):
                fields["multiplier"].get.return_value = invalid
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    app.values()
            fields["multiplier"].get.return_value = "500"
            for invalid in ("0", "-1", "nan", "inf", "", "几秒"):
                fields["exit_seconds"].get.return_value = invalid
                with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "退场时间"):
                    app.values()
            fields["exit_seconds"].get.return_value = "6.5"
            fields["stock"].get.return_value = "0"
            with self.assertRaises(ValueError):
                app.values()
            fields["stock"].get.return_value = "5"
            fields["unlimited"].get.return_value = False
            with self.assertRaisesRegex(ValueError, "总预算"):
                app.values()

    def test_imports_settings_and_paid_reservation_once(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            old = root / "tt_hunt/data"
            target = root / "local"
            write_json(root / "tt_fish/data/android-settings.json",
                       {"adb": sys.executable, "serial": "emulator-5554", "max_casts": 44,
                        "video_delay": 72, "token": "ignore me"})
            write_json(root / "tt_fish/data/ruins-settings.json",
                       {"budget": None, "retreat_below": 35})
            write_json(old / "settings.json", {"budget": "1200", "stock": "6"})
            ledger = Session("emulator-5554/Pixel", budget=1200, stock_goal=6,
                             spent=200, room=200,
                             pending=Pending("shot", 10000, 200))
            Ledger(old / "session.json").save(ledger)
            before = (old / "session.json").read_bytes()
            (old / "templates").mkdir()
            (old / "templates/button.png").write_bytes(b"local template")
            (old / "templates/floor.png").write_bytes(b"local floor template")
            (old / "private.png").write_bytes(b"local screenshot")
            write_json(old / "profile.json",
                       {"templates": {"button": {"file": "templates/button.png"}},
                        "screens": {"arena1": {"sweep": {"floor": "templates/floor.png"}}}})
            settings, notices = load_settings(target, root)
            self.assertFalse(notices)
            self.assertEqual(settings["fish"]["max_casts"], 44)
            self.assertNotIn("token", settings["fish"])
            self.assertEqual(settings["ruins"], {"budget": None, "retreat_below": 35, "s_retreat_below": 60})
            self.assertEqual(settings["hunt"], {"budget": 1200, "stock": 6, "exit_seconds": 8, "multiplier": 200})
            self.assertEqual(Ledger(target / "hunt/session.json").load(), ledger)
            self.assertEqual((target / "hunt/templates/button.png").read_bytes(), b"local template")
            self.assertEqual((target / "hunt/templates/floor.png").read_bytes(), b"local floor template")
            self.assertFalse((target / "hunt/private.png").exists())
            ledger.pending = None
            ledger.spent = 400
            Ledger(target / "hunt/session.json").save(ledger)
            load_settings(target, root)
            self.assertEqual(Ledger(target / "hunt/session.json").load().spent, 400)
            self.assertEqual((old / "session.json").read_bytes(), before)
            self.assertEqual(read_json(target / "settings.json"), settings)

    def test_profile_import_rejects_template_outside_legacy_data(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            old = root / "tt_hunt/data"
            write_json(old / "profile.json", {"templates": {"external": {"file": "../secret.png"}}})
            (old.parent / "secret.png").write_bytes(b"outside")
            _, notices = load_settings(root / "local", root, bundled_hunt=None)
            self.assertTrue(notices)
            self.assertFalse((root / "local/hunt/profile.json").exists())


class BundledHuntCalibration(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.data = self.root / "local"
        self.source = self.root / "extras/hunt"
        self.target = self.data / "hunt"
        self.profile = self.target / "profile.json"
        (self.source / "templates").mkdir(parents=True)
        image = np.arange(192, dtype=np.uint8).reshape(8, 8, 3)
        self.png = cv2.imencode(".png", image)[1].tobytes()
        templates = {}
        for name in ("first", "second"):
            filename = f"templates/{name}.png"
            (self.source / filename).write_bytes(self.png)
            templates[name] = {"file": filename, "region": [0, 0, 8, 8]}
        write_json(self.source / "profile.json", {"size": [1080, 2400], "templates": templates, "screens": {}})

    def start(self):
        return load_settings(self.data, self.root, self.source)

    def test_install_with_existing_settings_preserves_budget_ledger_and_captures(self):
        settings = self.data / "settings.json"
        write_json(settings, {"hunt": {"budget": 1600}})
        original = settings.read_bytes()
        write_json(self.target / "session.json", {"spent": 200})
        (self.source / "session.json").write_bytes(b"unrelated")
        (self.source / "capture.png").write_bytes(b"unrelated")
        capture = self.data / "captures/keep.png"
        capture.parent.mkdir()
        capture.write_bytes(b"player screenshot")
        saved, _ = self.start()
        self.assertEqual(saved["hunt"]["budget"], 1600)
        self.assertEqual(settings.read_bytes(), original)
        self.assertEqual(read_json(self.target / "session.json"), {"spent": 200})
        self.assertEqual(capture.read_bytes(), b"player screenshot")
        self.assertFalse((self.target / "capture.png").exists())
        self.assertEqual(self.profile.read_bytes(), (self.source / "profile.json").read_bytes())
        template = self.target / "templates/first.png"
        self.assertEqual(template.read_bytes(), self.png)
        self.profile.write_bytes(b"custom profile")
        template.write_bytes(b"custom image")
        self.start()
        self.assertEqual(self.profile.read_bytes(), b"custom profile")
        self.assertEqual(template.read_bytes(), b"custom image")

    def test_legacy_profile_has_priority_over_bundle(self):
        old = self.root / "tt_hunt/data"
        write_json(old / "profile.json", {"templates": {}})
        self.start()
        self.assertEqual(self.profile.read_bytes(), (old / "profile.json").read_bytes())
        self.assertFalse((self.target / "templates").exists())

    def test_conflict_preflight_prevents_partial_install(self):
        conflict = self.target / "templates/second.png"
        conflict.parent.mkdir(parents=True)
        conflict.write_bytes(b"custom")
        _, notices = self.start()
        self.assertIn("second.png", " ".join(notices))
        self.assertFalse((conflict.parent / "first.png").exists())
        self.assertFalse(self.profile.exists())
        self.assertEqual(conflict.read_bytes(), b"custom")

    def test_retry_after_interruption_reuses_identical_template(self):
        from toolbox.local import write_bytes
        def interrupt(path, content, **options):
            if path.name == "second.png":
                raise OSError("disk full")
            write_bytes(path, content, **options)
        first = self.target / "templates/first.png"
        with patch("toolbox.local.write_bytes", side_effect=interrupt):
            _, notices = self.start()
        self.assertIn("disk full", " ".join(notices))
        self.assertFalse(self.profile.exists())
        modified = first.stat().st_mtime_ns
        self.start()
        self.assertEqual(first.stat().st_mtime_ns, modified)
        self.assertEqual(self.profile.read_bytes(), (self.source / "profile.json").read_bytes())

    def test_damaged_builtin_keeps_hunt_in_observe(self):
        (self.source / "templates/second.png").write_bytes(b"broken png")
        _, notices = self.start()
        self.assertIn("仅观察", " ".join(notices))
        self.assertFalse(self.target.exists())


class FishResume(unittest.TestCase):
    def test_resumes_budget_and_active_time_with_fresh_scene(self):
        progress = FishingProgress(casts=4, results=3, rounds=2, elapsed=54)
        runtime = AndroidRuntime(Mock(), android_config(), progress=progress)
        screen = np.zeros((30, 30, 3), np.uint8)
        runtime.scene = Scene(Observation("IDLE", .99), screen, 0, 598)
        runtime.frame = VideoFrame(screen, 100, 1)
        runtime.focus = (True, 100)
        runtime.command("start")
        runtime._commands(100)
        self.assertTrue(runtime.active)
        self.assertIsNone(runtime.scene)
        self.assertIsNone(runtime.frame)
        self.assertEqual(runtime.read_after, 100)
        self.assertEqual(runtime.controller.cast_count, 4)
        self.assertEqual(runtime.controller.started, 46)
        self.assertEqual(runtime.completed_rounds, 2)
        with patch("fisher.android_runtime.time.perf_counter", return_value=110):
            runtime.pause("paused")
        self.assertEqual(progress.elapsed, 64)
        runtime.command("new")
        runtime._commands(111)
        self.assertEqual(progress, FishingProgress())

    def test_resume_keeps_an_already_counted_result_and_open_round(self):
        progress = FishingProgress(casts=4, results=3, rounds=2, result_open=True, open_round=True)
        runtime = AndroidRuntime(Mock(), android_config(), progress=progress)
        screen = np.zeros((30, 30, 3), np.uint8)
        result = Observation("RESULT", .99)
        runtime.scene = Scene(result, screen, 0, 598)
        runtime.frame = VideoFrame(screen, 100, 1)
        runtime.focus = (True, 100)
        runtime.command("start")
        runtime._commands(100)
        runtime.controller.step(result, 100.1)
        runtime.controller.step(result, 100.2)
        self.assertEqual(runtime.controller.result_count, 3)
        self.assertTrue(runtime.open_round)
