# SPDX-License-Identifier: GPL-3.0-only
from pathlib import Path
from queue import SimpleQueue
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from fisher.android import Scene
from fisher.android_runtime import AndroidRuntime, FishingProgress, android_config
from fisher.vision import Observation
from hunt.session import Ledger, Pending, Session
from hunt.worker import Status as HuntStatus
from toolbox.android import AdbDevice, BUNDLED_ADB, find_adb, InputGate, PACKAGE, saved_adb_path
from toolbox.local import DEFAULTS, load_settings, read_json, write_json
from toolbox.modes import Coordinator, DeviceChoice, ModeRuntime, Status
from toolbox.mumu import MuMuInstance, MuMuRecovery
from toolbox.navigation import HomeNavigator
from toolbox.video import VideoFrame
from toolbox_app import App


class FakeMode:
    def __init__(self, mode, choice, observe, values, saved, data):
        self.mode, self.observe, self.saved = mode, observe, saved
        self.thread = Mock()
        self.thread.is_alive.return_value = True
        self.gate = InputGate()
        self.starts = 0

    def close(self):
        self.pause()

    def status(self):
        return Status()

    def start(self, values):
        self.starts += 1
        self.gate.set(not self.observe)

    def pause(self):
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
        self.assertEqual(fish.find(self.render(fish, "camp", "generic")), ("event", (389, 259)))
        ruins = HomeNavigator(device, "ruins")
        ended = self.render(ruins, "camp", "ruins", ended=True)
        self.assertEqual(ruins.find(ended), ("wait", None))
        home = self.render(fish, "candy")
        fish.step(home, (432, 960), 1., lambda: False)
        fish.step(home, (432, 960), 2., lambda: False)
        device.tap.assert_not_called()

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
    def test_hunt_shows_applied_total_and_room_limits(self):
        mode = ModeRuntime.__new__(ModeRuntime)
        mode.mode = "hunt"
        for budget, expected in ((None, "无上限"), (60000, "60,000")):
            mode.runtime = Mock(status=HuntStatus("", spent=51000, room=200, room_spent=600,
                                                  budget=budget, resumable=True))
            self.assertEqual(mode.status().counts, f"累计 51,000 / {expected} · 本房 600 / 5,000")

    def test_hunt_shows_previous_exit_under_current_status_in_the_next_room(self):
        mode = ModeRuntime.__new__(ModeRuntime)
        mode.mode = "hunt"
        mode.runtime = Mock(status=HuntStatus("等待确认萨满出现", room=200, last_room_debit=3800,
                                             last_exit_reason="总预算剩余达到退场预留"))
        reason = mode.status().reason
        self.assertEqual(reason.splitlines(), ["等待确认萨满出现", "上房退场 · 总预算剩余达到退场预留 · 实扣 3,800 金猎币"])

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


class ConnectionTests(unittest.TestCase):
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

    @patch("toolbox_app.MuMuInstance.find", return_value=None)
    @patch("toolbox_app.threading.Thread", side_effect=lambda **kwargs: Mock(start=kwargs["target"]))
    @patch("toolbox.android.subprocess.run")
    def test_toolbox_connects_the_typed_mumu_port_even_with_studio_online(self, run, _, find_mumu):
        studio = b"List of devices attached\nemulator-5554\tdevice\nusb-serial\tdevice\n"
        run.side_effect = [
            Mock(stdout=studio),
            Mock(stdout=b"connected to 127.0.0.1:16384\n"),
            Mock(stdout=studio + b"127.0.0.1:16384\tdevice\nlocalhost:7555\toffline\n"),
            Mock(stdout=b"1234567890abcdef\n"),
        ]
        app = Mock(connection_results=SimpleQueue())
        app.adb.get.return_value = sys.executable
        app.serial.get.return_value = "16384"
        App.connect(app)
        token, _, options, device, error = app.connection_results.get_nowait()
        self.assertIs(token, app.connect_token)
        self.assertEqual(options, ["emulator-5554", "127.0.0.1:16384"])
        self.assertEqual(error, "")
        self.assertEqual((device.name, device.serial), ("MuMu", "127.0.0.1:16384"))
        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual(commands[1][1:], ["connect", device.serial])
        self.assertEqual(commands[3][1:3], ["-s", device.serial])
        self.assertEqual(find_mumu.call_args.args[0].serial, device.serial)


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

    def test_retry_after_two_failed_probes_and_verify_id_before_restoring(self):
        device = Mock(gate=InputGate())
        device.gate.set(True)
        device.run.side_effect = [OSError(), OSError(), OSError(), b"device", b"device"]
        device.verify_instance.side_effect = [OSError("Android is still starting"), None]
        instance = Mock()
        recovery = MuMuRecovery(instance, device)

        def wait(_):
            if device.run.call_count == 1:
                instance.reopen_if_stopped.assert_not_called()
            if device.run.call_count == 4:
                self.assertFalse(recovery.restored.is_set())
            if device.run.call_count == 5:
                recovery.stop.set()

        with patch.object(recovery.stop, "wait", side_effect=wait):
            recovery.run()
        instance.reopen_if_stopped.assert_called_once_with(device.gate)
        self.assertTrue(recovery.restored.is_set())

    def test_fishing_restores_preview_without_starting_a_new_run(self):
        controller = Coordinator(Path("data"), FakeMode)
        choice = DeviceChoice(sys.executable, "127.0.0.1:16384", "MuMu-id", Mock())
        controller.select("fish", choice, False)
        controller.poll(DEFAULTS)
        old = controller.current
        old.saved.fish.casts = 4
        old.thread.is_alive.return_value = False
        old.recovery = Mock()
        old.recovery.restored.is_set.return_value = True
        controller.poll(DEFAULTS)
        self.assertIsNot(old, controller.current)
        self.assertEqual(controller.current.saved.fish.casts, 4)
        self.assertEqual(controller.current.starts, 0)
        self.assertFalse(controller.current.gate.enabled)


class InputSafety(unittest.TestCase):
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

    def test_hunt_unlimited_setting_round_trips_and_only_skips_total_input(self):
        with TemporaryDirectory() as folder:
            data = Path(folder)
            app = App.__new__(App)
            app.data, app.settings_ready = data, True
            app.settings, _ = load_settings(data, data)
            app.tabs = Mock()
            app.tab_modes = {app.tabs.select.return_value: "hunt"}
            fields = {key: Mock() for key in ("budget", "room_cap", "stock", "unlimited")}
            app.inputs = {"hunt": fields}
            fields["budget"].get.return_value = "25000"
            fields["room_cap"].get.return_value = "3000"
            fields["stock"].get.return_value = "5"
            fields["unlimited"].get.return_value = False
            self.assertEqual(app.settings["hunt"]["budget"], 20000)
            self.assertEqual(app.values()["budget"], 25000)
            fields["unlimited"].get.return_value = True
            fields["budget"].get.return_value = ""
            app.save()
            saved, _ = load_settings(data, data)
            self.assertEqual(saved["hunt"], {"budget": None, "room_cap": 3000, "stock": 5})
            fields["room_cap"].get.return_value = "0"
            with self.assertRaises(ValueError):
                app.values()
            fields["room_cap"].get.return_value = "3000"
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
                             spent=200, room=200, room_spent=200,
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
            self.assertEqual(settings["hunt"], {"budget": 1200, "stock": 6, "room_cap": 5000})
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
            _, notices = load_settings(root / "local", root)
            self.assertTrue(notices)
            self.assertFalse((root / "local/hunt/profile.json").exists())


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
