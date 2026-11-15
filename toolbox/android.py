# SPDX-License-Identifier: GPL-3.0-only
"""Android Studio transport and aspect-ratio adapter. Local ADB only."""
from functools import cached_property
from pathlib import Path
import os
import re
import subprocess
import threading

import cv2
import numpy as np


PACKAGE = "com.lilithgame.pgame.android.cn"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def find_adb():
    roots = [os.environ.get("ANDROID_HOME"), os.environ.get("ANDROID_SDK_ROOT"),
             str(Path.home()/"AppData/Local/Android/Sdk")]
    for root in roots:
        if root and (path := Path(root)/"platform-tools/adb.exe").is_file():
            return str(path)
    raise OSError("未找到模拟器连接程序，请选择 Android SDK 中的 adb.exe。")


def focused_package(text):
    # The focused window, not the resumed activity: system dialogs must block input.
    match = re.search(r"mCurrentFocus=Window\{[^\n]*?\bu\d+\s+([\w.]+)/", text)
    return match.group(1) if match else None


class AdbDevice:
    def __init__(self, adb, serial, gate=None):
        self.adb = str(Path(adb).resolve())
        if not Path(self.adb).is_file():
            raise ValueError("模拟器连接程序不存在。")
        if not re.fullmatch(r"emulator-\d+", serial):
            raise ValueError("请选择 Android Studio 模拟器。")
        self.serial = serial
        self.gate = gate

    @staticmethod
    def devices(adb):
        result = subprocess.run([str(adb), "devices"], capture_output=True, timeout=5,
                                creationflags=NO_WINDOW, check=True)
        return [line.split()[0] for line in result.stdout.decode().splitlines()
                if re.fullmatch(r"emulator-\d+\s+device", line.strip())]

    def run(self, *args, timeout=3):
        command = [self.adb, "-s", self.serial, *map(str, args)]
        try:
            result = subprocess.run(command, capture_output=True, timeout=timeout,
                                    creationflags=NO_WINDOW, check=True)
        except subprocess.TimeoutExpired as exc:
            raise OSError("模拟器响应超时，已停止操作。") from exc
        except subprocess.CalledProcessError as exc:
            raise OSError("模拟器连接中断，请重新连接。") from exc
        return result.stdout

    def screenshot(self, size=None):
        data = self.run("exec-out", "screencap", "-p", timeout=3)
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None or (size is not None and image.shape[1::-1] != size):
            raise OSError("模拟器截图无效或尺寸已变化，正在重连。")
        return image

    def avd_name(self):
        lines = [line.strip() for line in self.run("emu", "avd", "name")
                 .decode(errors="replace").splitlines() if line.strip()]
        if len(lines) != 2 or lines[1] != "OK":
            raise OSError("无法读取模拟器名称。")
        return lines[0]

    def foreground(self):
        return self.focused_app() == PACKAGE

    def focused_app(self):
        text = self.run("shell", "dumpsys", "window").decode(errors="replace")
        return focused_package(text)

    def resolve_activity(self, category, package=None):
        intent = ("-a", "android.intent.action.MAIN", "-c", f"android.intent.category.{category}")
        target = (package,) if package else ()
        output = self.run("shell", "cmd", "package", "resolve-activity", "--brief", *intent,
                          *target).decode(errors="replace")
        match = re.search(r"^([\w.]+/[\w.$]+)\s*$", output, re.MULTILINE)
        if not match or (package and match[1].split("/", 1)[0] != package):
            raise OSError("模拟器未能找到游戏或安卓桌面入口。")
        return match[1]

    @cached_property
    def launcher_package(self):
        return self.resolve_activity("HOME").split("/", 1)[0]

    def game_running(self):
        return bool(self.run("shell", "pidof", PACKAGE, "||", "true").strip())

    def launch_game(self, cancelled):
        if cancelled():
            return False
        component = self.resolve_activity("LAUNCHER", PACKAGE)
        if self.focused_app() != self.launcher_package or self.game_running() or cancelled():
            return False
        return self._input(("shell", "am", "start", "-a", "android.intent.action.MAIN",
                            "-c", "android.intent.category.LAUNCHER", "-n", component),
                           cancelled, 8)

    def dimensions(self):
        text = self.run("shell", "wm", "size").decode()
        matches = re.findall(r"(?:Physical|Override) size:\s*(\d+)x(\d+)", text)
        if not matches:
            raise ValueError("无法读取模拟器分辨率。")
        w, h = map(int, matches[-1])
        if not .4 <= w/h <= .6:
            raise ValueError("请使用竖屏模拟器，再重新连接。")
        return w, h

    def tap(self, point, cancelled, guard):
        if cancelled():
            return False
        try:
            ready = guard()
        except OSError:
            # The input subprocess has not started.
            return False
        if not ready:
            return False
        return self._input(("shell", "cmd", "input", "touchscreen", "tap", *point), cancelled, 2)

    def swipe(self, start, end, cancelled, guard):
        if cancelled() or not guard():
            return False
        return self._input(("shell", "cmd", "input", "touchscreen", "swipe", *start, *end, 425),
                           cancelled, 2)

    def _input(self, args, cancelled, timeout):
        if self.gate is None:
            if cancelled():
                return False
            self.run(*args, timeout=timeout)
            return True
        command = [self.adb, "-s", self.serial, *map(str, args)]
        with self.gate.lock:
            if not self.gate.enabled or cancelled():
                return False
            process = subprocess.Popen(command, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)
        try:
            if process.wait(timeout=timeout):
                raise OSError("模拟器未确认操作，正在重新核对画面。")
        except subprocess.TimeoutExpired as exc:
            process.kill()
            process.wait()
            raise OSError("模拟器操作超时，正在重新核对画面。") from exc
        return True


class InputGate:
    """Serialize the permission change and the start of an ADB input command."""
    def __init__(self):
        self.lock = threading.Lock()
        self.enabled = False

    def set(self, enabled):
        with self.lock:
            self.enabled = enabled
