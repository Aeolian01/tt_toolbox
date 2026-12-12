# SPDX-License-Identifier: GPL-3.0-only
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

import numpy as np

from toolbox_app import App, channel_label, preview_image


class DisplayTests(unittest.TestCase):
    def test_preview_fits_without_upscaling_or_modifying_input(self):
        for width, height, size in ((432, 960, (270, 600)), (1080, 2400, (270, 600)),
                                    (720, 1280, (270, 480)), (200, 800, (150, 600)), (99, 32, (99, 32))):
            with self.subTest(size=(width, height)):
                frame = np.full((height, width, 3), (15, 33, 171), dtype=np.uint8)
                original = frame.copy()
                image = preview_image(frame)
                self.assertEqual(image.size, size)
                self.assertEqual(image.getpixel((0, 0)), (171, 33, 15))
                np.testing.assert_array_equal(original, frame)

    def test_build_number_comes_from_installed_candidate_and_only_on_test_channel(self):
        version = "v2026.12.11.2"
        with patch.dict(os.environ, TATA_TOOLBOX_INSTALL_KEY=version + "-15.1", TATA_TOOLBOX_TEST_CHANNEL="1"):
            self.assertEqual(channel_label(version), "测试构建 15.1")
            self.assertEqual(channel_label("v2026.12.12.1"), "测试")
            os.environ["TATA_TOOLBOX_TEST_CHANNEL"] = "0"
            self.assertEqual(channel_label(version), "")


class ResourceTests(unittest.TestCase):
    def setUp(self):
        app = self.app = App.__new__(App)
        app.root, app.tabs, app.note, app.select_mode = Mock(), Mock(), Mock(), Mock()
        app.tab_modes = {app.tabs.select.return_value: "mainline"}
        app.closing, app.update_launcher, app.update_version = False, None, "v2026.12.11.2"
        app.resource_processes, app.resource_jobs = {}, {}
        app.resources_ready, app.resource_failed = set(), set()
        app.data = Path(self.enterContext(TemporaryDirectory()))
        app.resource_pool = self.enterContext(ThreadPoolExecutor(max_workers=1))

    def test_slow_install_does_not_block_tk_or_restart_after_changing_tabs(self):
        app = self.app
        done = Event()
        self.addCleanup(done.set)
        with patch("toolbox_app.install_mainline_cache", side_effect=lambda _: done.wait(3)) as install:
            self.assertFalse(app.ensure_resources("mainline"))
            job = app.resource_jobs["mainline"]
            self.assertFalse(app.ensure_resources("mainline"))
            app.finish_resources("mainline")
            self.assertFalse(job.done())
            self.assertIs(job, app.resource_jobs["mainline"])
            app.tab_modes.clear()
            done.set()
            job.result(timeout=3)
            app.finish_resources("mainline")
            install.assert_called_once()
        app.select_mode.assert_not_called()
        self.assertTrue(app.ensure_resources("mainline"))

    @patch("toolbox_app.subprocess.Popen")
    def test_download_and_install_retry_use_test_key_and_gate_cache_reset(self, launch):
        app = self.app
        app.update_launcher = "launcher.exe"
        app.update_process = app.release_notes_window = None
        launch.return_value.poll.return_value = 0
        key = app.update_version + "-15.1"
        with patch.dict(os.environ, TATA_TOOLBOX_INSTALL_KEY=key):
            self.assertFalse(app.ensure_resources("mainline"))
            launch.assert_called_once_with(["launcher.exe", "--resource", key, "mainline"])
        with patch("toolbox_app.install_mainline_cache", side_effect=OSError("failed")):
            app.finish_download("mainline")
            self.assertIsInstance(app.resource_jobs["mainline"].exception(timeout=3), OSError)
            with patch("toolbox_app.messagebox.showinfo") as info:
                app.reset_update_cache()
                info.assert_called_once()
            app.finish_resources("mainline")
        self.assertIn("mainline", app.resource_failed)
        app.select_mode.assert_not_called()
        app.resource_failed.clear()
        with patch("toolbox_app.install_mainline_cache"):
            self.assertFalse(app.ensure_resources("mainline"))
            app.finish_download("mainline")
            app.resource_jobs["mainline"].result(timeout=3)
            app.finish_resources("mainline")
        app.select_mode.assert_called_once()
        self.assertTrue(app.ensure_resources("mainline"))

    def test_closing_does_not_reactivate_mode_when_install_finishes(self):
        app = self.app
        app.coordinator, app.monitor = Mock(), Mock()
        with patch("toolbox_app.install_mainline_cache"):
            app.begin_install("mainline")
            app.close()
            app.resource_jobs["mainline"].result(timeout=3)
            app.finish_resources("mainline")
        app.select_mode.assert_not_called()
