# SPDX-License-Identifier: GPL-3.0-only
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import tkinter as tk
from tkinter import ttk
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from fisher.vision import read_image
from toolbox.android import InputGate
from toolbox.local import MAINLINE_CLEAR_DIRECTORY, load_settings
from toolbox.mainline import Runtime
from toolbox.mainline_guides import tatafish_guide
from toolbox.mainline_clears import read_player_level, write_clear_png
from toolbox.mainline_vision import Detector, Scene
from toolbox_app import App


ASSETS = Path(__file__).with_name("assets")


class ClearReplayTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.directory = Path(folder.name) / MAINLINE_CLEAR_DIRECTORY
        gate = InputGate()
        gate.set(True)
        device = Mock(gate=gate)
        device.tap.side_effect = lambda point, cancelled, guard: not cancelled() and guard()
        self.worker = Runtime(device, clear_screenshot_dir=self.directory)
        self.worker.size = (864, 1920)
        self.worker.capture = self.capture
        # Exercise capture and transitions with a confirmed formation at each staged opening.
        self.guide = tatafish_guide(42, 8)
        self.enterContext(patch("toolbox.mainline.tatafish_guide", return_value=self.guide))
        self.enterContext(patch.object(self.worker, "arrange_guide", side_effect=self.arrange_guide))
        self.worker.begin()

        self.formation = read_image(ASSETS / "mainline-formation.jpg")
        self.boss = read_image(ASSETS / "mainline-boss-formation.jpg")
        ocr = Mock(read=Mock(side_effect=[["30-15"] * 3, ["15/15", ""], ["30-60"] * 3, ["14/15", ""]]))
        detector = Detector(ocr)
        self.ordinary_prep = detector.read(self.formation)
        self.boss_prep = detector.read(self.boss)
        self.victory_image = read_image(ASSETS / "mainline-boss-victory.jpg")
        self.victory = detector.victory(self.victory_image)
        self.battle_image = read_image(ASSETS / "mainline-battle.jpg")
        detector.ocr.read.side_effect = None
        detector.ocr.read.return_value = ["30-15"] * 3
        self.battle = detector.read(self.battle_image)
        self.defeat_image = read_image(ASSETS / "mainline-defeat.jpg")
        self.defeat = detector.read(self.defeat_image)

    def arrange_guide(self, epoch, editor, frame, scene, guide):
        def verify(*_):
            return True

        self.worker.verified_board = (guide.key, verify)
        self.worker.start_fight(epoch, frame, scene, verify=verify, attempt=(guide, guide.key))

    def prepare(self, scene, frame):
        self.scene = scene
        self.frame = frame
        self.native = np.repeat(np.repeat(frame, 2, axis=0), 2, axis=1)

    def capture(self):
        self.worker.native_frame = self.native
        return self.frame, self.scene

    def replay(self, scene, frame, *, now=None):
        self.prepare(scene, frame)
        timestamp = time.monotonic() if now is None else now
        for _ in range(2):
            frame, scene = self.capture()
            self.worker.step(self.worker.epoch, frame, scene, timestamp)

    def assert_board(self, path, original):
        expected = np.repeat(np.repeat(original[200:662], 2, axis=0), 2, axis=1)
        saved = read_image(path)
        self.assertGreater(saved.shape[0], expected.shape[0])
        pixels = saved[-len(expected):]
        self.assertEqual(pixels.shape, expected.shape)
        self.assertLess(cv2.absdiff(pixels, expected).mean(), 4)

    def test_auto_battle_writes_completed_stages_and_refreshes_on_new_formation(self):
        self.worker.configure_clear_screenshots(True, "")
        self.replay(self.ordinary_prep, self.formation)
        self.replay(self.battle, self.battle_image)
        self.assertFalse(self.directory.exists())
        self.replay(Scene("map"), read_image(ASSETS / "mainline-map.jpg"))
        self.replay(replace(self.battle, stage=(30, 16)), self.battle_image)
        self.assert_board(self.directory / "30-15.png", self.formation)
        self.assertFalse((self.directory / "30-16.png").exists())
        changed_board = self.formation.copy()
        changed_board[342:370, 80:120] = 0
        self.replay(replace(self.ordinary_prep, stage=(30, 17)), changed_board)
        self.assertFalse((self.directory / "30-16.png").exists())
        self.assertEqual(self.worker.clear_screenshots.group.levels[-1][0], (30, 16))
        self.replay(replace(self.battle, stage=(30, 17)), self.battle_image)
        self.replay(replace(self.battle, stage=(30, 18)), self.battle_image)
        self.assert_board(self.directory / "30-17.png", changed_board)

    def test_same_formation_through_five_stages_saves_one_image_with_level_ranges(self):
        self.worker.configure_clear_screenshots(True, "")
        self.worker.clear_player_level = Mock(side_effect=[831, 832])
        opening = replace(self.ordinary_prep, stage=(34, 35))
        with patch("toolbox.mainline_clears.cv2.putText", wraps=cv2.putText) as draw:
            self.replay(opening, self.formation)
            for stage in range(35, 38):
                self.replay(replace(self.battle, stage=(34, stage)), self.battle_image)
            # A fresh, slightly different frame of the same formation must still extend the record.
            animated = cv2.convertScaleAbs(self.formation, alpha=.97)
            self.replay(replace(opening, stage=(34, 38)), animated)
            for stage in range(38, 41):
                self.replay(replace(self.battle, stage=(34, stage)), self.battle_image)
        self.assertEqual([name.name for name in self.directory.glob("*.png")], ["34-35.png"])
        saved = self.directory / "34-35.png"
        self.assert_board(saved, self.formation)
        ok, full_color = cv2.imencode(".png", self.worker.clear_screenshots.group.captioned_board())
        self.assertTrue(ok)
        self.assertLess(saved.stat().st_size, full_color.nbytes / 2)
        self.assertEqual([call.args[1] for call in draw.call_args_list[-2:]],
                         ["34-35 ~ 34-37    Lv.831", "34-38 ~ 34-39    Lv.832"])

    def test_reads_level_again_if_roster_is_showing_favourites_before_opening(self):
        self.worker.configure_clear_screenshots(True, "")
        self.worker.detector = Mock()
        with patch("toolbox.mainline.read_player_level", side_effect=[None, 831]) as read:
            self.replay(self.ordinary_prep, self.formation)
        self.assertEqual(read.call_count, 2)
        self.replay(self.victory, self.victory_image)
        self.assertEqual(self.worker.clear_screenshots.group.levels, (((30, 15), 831),))

    def test_short_boss_confirmation_saves_the_formation_once_in_selected_folder(self):
        self.worker.configure_clear_screenshots(True, "")
        self.prepare(self.boss_prep, self.boss)
        self.worker.start_fight(self.worker.epoch, self.boss, self.boss_prep)
        self.assertFalse(self.directory.exists())
        prompt = read_image(ASSETS / "mainline-short-lineup.jpg")
        detector = Detector(Mock(read=Mock(return_value=["还可以上阵 1 只塔塔 是否仍要继续？"])))
        self.replay(detector.read(prompt), prompt)
        selected = self.directory.parent / "通关 阵容"
        self.worker.configure_clear_screenshots(True, str(selected))
        self.replay(replace(self.battle, stage=(30, 60)), self.battle_image)
        with patch("toolbox.mainline_clears.write_clear_png", wraps=write_clear_png) as write:
            self.replay(self.victory, self.victory_image)
            self.replay(self.victory, self.victory_image)
        write.assert_called_once()
        self.assertFalse(self.directory.exists())
        self.assert_board(selected / "30-60.png", self.boss)

    def test_defeat_and_opening_retry_only_save_the_final_guarded_formation(self):
        self.worker.configure_clear_screenshots(True, "")
        self.replay(self.ordinary_prep, self.formation)
        self.replay(self.battle, self.battle_image)
        self.replay(self.defeat, self.defeat_image)
        self.assertFalse(self.directory.exists())
        self.prepare(self.ordinary_prep, self.formation)
        self.worker.start_fight(self.worker.epoch, self.formation, self.ordinary_prep)
        changed_board = self.formation.copy()
        changed_board[350:370, 80:120] = 0
        self.replay(self.ordinary_prep, changed_board, now=self.worker.deadline + 1)
        self.replay(self.battle, self.battle_image)
        self.replay(self.victory, self.victory_image)
        self.assert_board(self.directory / "30-15.png", changed_board)

    def test_default_and_disabling_mid_battle_leave_no_screenshots(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                self.worker.reset_transitions()
                self.worker.configure_clear_screenshots(enabled, "")
                self.replay(self.ordinary_prep, self.formation)
                self.replay(self.battle, self.battle_image)
                if enabled:
                    self.worker.configure_clear_screenshots(False, "")
                    self.worker.configure_clear_screenshots(True, "")
                self.replay(self.victory, self.victory_image)
                self.assertFalse(self.directory.exists())

    def test_stage_gap_drops_the_unconfirmed_result(self):
        self.worker.configure_clear_screenshots(True, "")
        self.replay(self.ordinary_prep, self.formation)
        self.replay(self.battle, self.battle_image)
        self.replay(replace(self.battle, stage=(30, 18)), self.battle_image)
        self.replay(self.victory, self.victory_image)
        self.assertFalse(self.directory.exists())

    def test_pausing_drops_the_in_progress_screenshot(self):
        self.worker.configure_clear_screenshots(True, "")
        self.replay(self.ordinary_prep, self.formation)
        self.replay(self.battle, self.battle_image)
        self.worker.pause()
        self.worker.begin()
        self.worker.reset_transitions()
        self.replay(self.victory, self.victory_image)
        self.assertFalse(self.directory.exists())

    def test_next_chapter_records_only_after_the_last_stage(self):
        self.worker.configure_clear_screenshots(True, "")
        for previous in (79, 80):
            with self.subTest(previous=previous):
                self.worker.begin()
                self.worker.reset_transitions()
                opening = replace(self.ordinary_prep, stage=(30, previous))
                self.prepare(opening, self.formation)
                self.worker.start_fight(self.worker.epoch, self.formation, opening)
                self.replay(replace(self.battle, stage=opening.stage), self.battle_image)
                self.replay(replace(self.battle, stage=(31, 1)), self.battle_image)
                self.assertEqual((self.directory / f"30-{previous}.png").exists(), previous == 80)

    def test_write_error_is_visible_and_next_stage_runs(self):
        folder = self.directory.parent / "unavailable"
        folder.write_text("File in place of directory", encoding="utf-8")
        self.worker.configure_clear_screenshots(True, str(folder))
        self.replay(self.ordinary_prep, self.formation)
        self.replay(self.battle, self.battle_image)
        self.replay(replace(self.battle, stage=(30, 16)), self.battle_image)
        self.assertTrue(self.worker.live(self.worker.epoch))
        self.assertEqual(self.worker.session.stage, (30, 16))
        self.assertIn("保存通关阵容截图失败", self.worker.status.message)
        self.assertIn(str(folder / "30-15.png"), self.worker.status.message)
        self.worker.configure_clear_screenshots(True, "")
        self.replay(replace(self.battle, stage=(30, 17)), self.battle_image)
        self.assert_board(self.directory / "30-16.png", self.formation)
        self.assertNotIn("保存通关阵容截图失败", self.worker.status.message)


class PlayerLevelTests(unittest.TestCase):
    def test_requires_a_majority_of_labelled_card_reads(self):
        frame = read_image(ASSETS / "mainline-partial.jpg")
        ocr = Mock()
        for readings, expected in (
            ([") Lvi 810", "Lv.810", "LVI 810", "Lv.818", "999"], 810),
            (["Lv.810", "Lv.810", "Lv.818", "Lv.818"], None),
            (["", "Lv.810", "810"], None),
        ):
            with self.subTest(readings=readings):
                ocr.read.return_value = readings
                self.assertEqual(read_player_level(frame, frame, ocr), expected)


class ClearSettingsTests(unittest.TestCase):
    def test_checkbox_and_folder_picker_round_trip(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk unavailable: {exc}")
        root.withdraw()
        self.addCleanup(root.destroy)
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        app = App.__new__(App)
        app.root, app.data = root, Path(folder.name)
        app.tabs = ttk.Notebook(root)
        tab = ttk.Frame(app.tabs)
        app.tabs.add(tab)
        app.tab_modes = {str(tab): "mainline"}
        app.inputs, app.settings_ready = {}, True
        app.settings, _ = load_settings(app.data, app.data)
        app.coordinator = Mock()
        app.coordinator.current.mode = "mainline"
        app.note = Mock()
        app.add_options(tab, "mainline")
        widgets = (widget for row in tab.winfo_children() if isinstance(row, ttk.Frame)
                   for widget in row.winfo_children())
        controls = {widget["text"]: widget for widget in widgets if isinstance(widget, (ttk.Button, ttk.Checkbutton))}
        self.assertFalse(app.save_clear_screenshots.get())
        self.assertEqual(app.clear_screenshot_path, app.data / MAINLINE_CLEAR_DIRECTORY)
        self.assertFalse(app.clear_screenshot_path.exists())

        controls["保存通关阵容截图"].invoke()
        custom = app.data / "自选截图"
        custom.mkdir()
        with patch("toolbox_app.filedialog.askdirectory", side_effect=[str(custom), ""]):
            controls["选择保存文件夹"].invoke()
            controls["选择保存文件夹"].invoke()
        with patch("toolbox_app.os.startfile", create=True) as open_folder:
            controls["打开保存文件夹"].invoke()
        open_folder.assert_called_once_with(custom)
        self.assertEqual(app.clear_screenshot_folder.get(), str(custom))
        saved, _ = load_settings(app.data, app.data)
        self.assertTrue(saved["mainline"]["save_clear_screenshots"])
        self.assertEqual(saved["mainline"]["clear_screenshot_folder"], str(custom))
        app.coordinator.current.runtime.configure_clear_screenshots.assert_called_with(True, str(custom))

        controls["保存通关阵容截图"].invoke()
        saved, _ = load_settings(app.data, app.data)
        self.assertFalse(saved["mainline"]["save_clear_screenshots"])
        self.assertEqual(saved["mainline"]["clear_screenshot_folder"], str(custom))
