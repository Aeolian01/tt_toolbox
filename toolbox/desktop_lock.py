# SPDX-License-Identifier: GPL-3.0-only
"""Prevent desktop assistants from competing for the same emulator."""
import ctypes
from ctypes import wintypes


class SingleInstance:
    def __init__(self, name="Local\\tt-fish-android-studio"):
        self.name = name

    def __enter__(self):
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
        self.kernel.CreateMutexW.restype = wintypes.HANDLE
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.handle = self.kernel.CreateMutexW(None, False, self.name)
        error = ctypes.get_last_error()
        if not self.handle:
            raise OSError("无法创建应用实例锁。")
        return error != 183

    def __exit__(self, *args):
        self.kernel.CloseHandle(self.handle)
