# SPDX-License-Identifier: GPL-3.0-only
"""Windows窗口坐标、前台检查和空格输入；不访问游戏进程内存。"""
import ctypes as C
import sys

def enable_dpi_awareness():
    if sys.platform != "win32":
        return
    try:
        C.windll.user32.SetProcessDpiAwarenessContext(C.c_void_p(-4))
    except (AttributeError, OSError):
        try:
            C.windll.shcore.SetProcessDpiAwareness(2)
        except (AttributeError, OSError):
            C.windll.user32.SetProcessDPIAware()
