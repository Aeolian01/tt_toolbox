# SPDX-License-Identifier: GPL-3.0-only
"""Optional, read-only access to the primary display of a verified MuMu instance."""
import ctypes as c
import hashlib
import sys

import cv2
import numpy as np

from .android import PACKAGE
from .mumu import MuMuInstance


# Only load the tested x64 renderer from the installation, never a bundled copy
# or a DLL found on PATH. Unknown SDK versions continue to use ADB.
RENDERER_SHA256 = "9090fea898a402925073216faac64465b3f17cce5ea1dec9bca6ad43186a4dc7"


def _renderer(path):
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != RENDERER_SHA256:
            return None
    sdk = c.CDLL(str(path), winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32 for dependencies.
    sdk.nemu_connect.argtypes = [c.c_wchar_p, c.c_int]
    sdk.nemu_disconnect.argtypes = [c.c_int]
    sdk.nemu_disconnect.restype = None
    sdk.nemu_get_display_id.argtypes = [c.c_int, c.c_char_p, c.c_int]
    sdk.nemu_capture_display.argtypes = [c.c_int, c.c_uint, c.c_int, c.POINTER(c.c_int),
                                         c.POINTER(c.c_int), c.c_void_p]
    return sdk


class MuMuCapture:
    def __init__(self, sdk, handle, size):
        self.sdk, self.handle = sdk, handle
        self.size = size
        self.buffer = None

    @classmethod
    def open(cls, device, instance, size):
        if instance is None or sys.platform != "win32" or not device.tcp:
            return None
        try:
            # A reconnect may reuse the port for a different emulator.
            if MuMuInstance.find(device) != instance:
                return None
            main = instance.manager.resolve().parent
            sdk = _renderer(main / "sdk" / "external_renderer_ipc.dll")
            if sdk is None:
                return None
            handle = sdk.nemu_connect(str(main.parent), int(instance.index))
            return cls(sdk, handle, size) if handle > 0 else None
        except (OSError, AttributeError, ValueError, c.ArgumentError):
            return None

    def capture(self):
        width, height = c.c_int(), c.c_int()
        try:
            # A keep-alive display need not be the one ADB taps.
            if self.sdk.nemu_get_display_id(self.handle, PACKAGE.encode(), 0) != 0:
                return None
            if self.buffer is None:
                if (self.sdk.nemu_capture_display(self.handle, 0, 0, c.byref(width), c.byref(height), None)
                        or (width.value, height.value) != self.size):
                    return None
                self.buffer = np.empty((height.value, width.value, 4), np.uint8)
            if (self.sdk.nemu_capture_display(self.handle, 0, self.buffer.nbytes, c.byref(width),
                                              c.byref(height), self.buffer.ctypes.data)
                    or (width.value, height.value) != self.size):
                return None
        except (OSError, c.ArgumentError):
            return None
        # MuMu returns bottom-up RGBA. Never expose the reusable buffer to the UI.
        return cv2.flip(cv2.cvtColor(self.buffer, cv2.COLOR_RGBA2BGR), 0)

    def close(self):
        if self.handle:
            try:
                self.sdk.nemu_disconnect(self.handle)
            except OSError:
                pass
            self.handle = 0
            self.buffer = None
