# SPDX-License-Identifier: GPL-3.0-only
"""Exercise the read-only MuMu adapter without a Windows installation."""
import ctypes
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from toolbox.mumu import MuMuInstance
from toolbox.mumu_capture import MuMuCapture, _renderer


class MuMuCaptureTests(unittest.TestCase):
    def test_unknown_renderer_is_never_loaded(self):
        with TemporaryDirectory() as root, patch("toolbox.mumu_capture.c.CDLL") as load:
            path = Path(root) / "external_renderer_ipc.dll"
            path.write_bytes(b"untested SDK")
            self.assertIsNone(_renderer(path))
            load.assert_not_called()

    @patch("toolbox.mumu_capture.sys.platform", "win32")
    @patch("toolbox.mumu_capture._renderer")
    @patch("toolbox.mumu_capture.MuMuInstance.find")
    def test_recheck_instance_before_loading_and_handle_connection_failure(self, find, renderer):
        manager = Path("nx_main/MuMuManager.exe")
        instance = MuMuInstance(manager, "2", 123)
        device = Mock(tcp=True)
        find.return_value = MuMuInstance(manager, "2", 124)
        self.assertIsNone(MuMuCapture.open(device, instance, (1, 2)))
        renderer.assert_not_called()
        find.return_value = instance
        renderer.return_value.nemu_connect.return_value = -1
        self.assertIsNone(MuMuCapture.open(device, instance, (1, 2)))
        renderer.return_value.nemu_connect.assert_called_once_with(str(manager.resolve().parent.parent), 2)
        renderer.side_effect = OSError("no SDK")
        self.assertIsNone(MuMuCapture.open(device, instance, (1, 2)))

    def test_primary_display_bottom_up_rgba_and_independent_frames(self):
        sdk = Mock()
        sdk.nemu_get_display_id.return_value = 0
        reader = MuMuCapture(sdk, 42, (1, 2))
        pixels = bytes([1, 2, 3, 255, 4, 5, 6, 255])

        def capture(handle, display, size, width, height, data):
            self.assertEqual((handle, display), (42, 0))
            ctypes.cast(width, ctypes.POINTER(ctypes.c_int))[0] = 1
            ctypes.cast(height, ctypes.POINTER(ctypes.c_int))[0] = 2
            if size:
                self.assertEqual(size, len(pixels))
                ctypes.memmove(data, pixels, size)
            return 0

        sdk.nemu_capture_display.side_effect = capture
        first = reader.capture()
        pixels = bytes(8)
        self.assertFalse(reader.capture().any())
        self.assertEqual(first.tolist(), [[[6, 5, 4]], [[3, 2, 1]]])
        sdk.nemu_get_display_id.return_value = 1
        self.assertIsNone(reader.capture())
        self.assertEqual(sdk.nemu_capture_display.call_count, 3)
        sdk.nemu_get_display_id.return_value = 0
        sdk.nemu_capture_display.side_effect = OSError("renderer stopped")
        self.assertIsNone(reader.capture())
        reader.close()
        reader.close()
        sdk.nemu_disconnect.assert_called_once_with(42)

    def test_wrong_screen_size_is_rejected_before_reading_pixels(self):
        sdk = Mock()
        sdk.nemu_get_display_id.return_value = 0
        sdk.nemu_capture_display.return_value = 0
        self.assertIsNone(MuMuCapture(sdk, 42, (1080, 2400)).capture())
        sdk.nemu_capture_display.assert_called_once()
