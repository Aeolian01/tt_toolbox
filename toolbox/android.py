# SPDX-License-Identifier: GPL-3.0-only
"""Local ADB transport for Android Studio and MuMu emulators."""
from functools import cached_property
from hashlib import blake2s
from pathlib import Path
import os
import re
import shutil
from struct import unpack_from
import subprocess
import threading

import cv2
import numpy as np


PACKAGE = "com.lilithgame.pgame.android.cn"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
BUNDLED_ADB = Path(__file__).resolve().parents[1] / "vendor" / "adb" / "adb.exe"


def loopback_port(serial):
    match = re.fullmatch(r"(?:127\.0\.0\.1|localhost):([0-9]{1,5})", serial)
    port = int(match[1]) if match else 0
    return port if 1 <= port <= 65535 else None


def supported_serial(serial):
    return re.fullmatch(r"emulator-[0-9]+", serial) is not None or loopback_port(serial) is not None


def emulator_selection(value):
    if re.fullmatch(r"[0-9]{1,5}", value):
        value = f"127.0.0.1:{int(value)}"
    if value and not supported_serial(value):
        raise ValueError("请选择 Android Studio 模拟器，或输入 MuMu 的本机 ADB 端口。")
    if (port := loopback_port(value)) is not None:
        return f"127.0.0.1:{port}"
    return value


def saved_adb_path(path):
    """Keep external choices, and rediscover the bundled copy after an upgrade."""
    if isinstance(path, str) and path and Path(path) != BUNDLED_ADB and Path(path).is_file():
        return path
    return ""


def find_adb():
    if BUNDLED_ADB.is_file():
        return str(BUNDLED_ADB)
    roots = [os.environ.get("ANDROID_HOME"), os.environ.get("ANDROID_SDK_ROOT"),
             str(Path.home()/"AppData/Local/Android/Sdk")]
    for root in roots:
        if root and (path := Path(root)/"platform-tools/adb.exe").is_file():
            return str(path)
    if path := shutil.which("adb.exe"):
        return path
    raise OSError("未找到 ADB，请选择 adb.exe 或 MuMu 自带的 adb_server.exe。")


def focused_package(text):
    # The focused window, not the resumed activity: system dialogs must block input.
    match = re.search(r"mCurrentFocus=Window\{[^\n]*?\bu\d+\s+([\w.]+)/", text)
    if match is None:
        focused = re.search(r"(?m)^\s*FocusedWindows:[ \t]*\r?\n((?:[ \t]+displayId=[^\n]*\n?)*)", text)
        if focused:
            match = re.search(r"(?m)^\s*displayId=0, name='(?:[0-9a-f]+ )?([\w.]+)/", focused[1])
    return match.group(1) if match else None


class AdbUnavailable(OSError):
    """The emulator transport is offline or unresponsive."""


class AdbDevice:
    def __init__(self, adb, serial, gate=None, *, instance=None, transport_id=None):
        self.adb = str(Path(adb).resolve())
        if not Path(self.adb).is_file():
            raise ValueError("模拟器连接程序不存在。")
        if not supported_serial(serial):
            raise ValueError("请选择 Android Studio 模拟器，或输入 MuMu 的本机 ADB 端口。")
        self.serial = serial
        self.target = [self.adb, "-t", transport_id] if transport_id else [self.adb, "-s", serial]
        self.gate = gate
        self.tcp = loopback_port(serial) is not None
        self.instance = instance
        self.raw_screenshot_supported = self.tcp

    @staticmethod
    def devices(adb):
        result = subprocess.run([str(adb), "devices"], capture_output=True, timeout=5,
                                creationflags=NO_WINDOW, check=True)
        rows = (line.split() for line in result.stdout.decode(errors="replace").splitlines())
        return [serial for serial, state in (row for row in rows if len(row) == 2)
                if state == "device" and supported_serial(serial)]

    def connect_tcp(self):
        if self.tcp:
            try:
                subprocess.run([self.adb, "connect", self.serial], capture_output=True, timeout=5,
                               creationflags=NO_WINDOW, check=True)
            except subprocess.SubprocessError as exc:
                raise OSError("MuMu ADB 连不上，请核对模拟器端口。") from exc

    def run(self, *args, timeout=3):
        # The emulator console selects its port by serial, independently of adbd.
        target = [self.adb, "-s", self.serial] if args[0] == "emu" else self.target
        command = [*target, *map(str, args)]
        try:
            return subprocess.run(command, capture_output=True, timeout=timeout,
                                  creationflags=NO_WINDOW, check=True).stdout
        except subprocess.TimeoutExpired as exc:
            if self.gate:
                self.gate.disconnect()
            raise AdbUnavailable("模拟器响应超时，已停止操作。") from exc
        except subprocess.CalledProcessError as exc:
            error = (exc.stderr or b"").lower()
            if (b"device offline" in error or b"device unauthorized" in error or b"no devices" in error
                    or b"not found" in error and (b"device " in error or b"transport" in error)):
                if self.gate:
                    self.gate.disconnect()
                elif self.tcp:
                    try:
                        self.connect_tcp()
                    except OSError:
                        pass
                raise AdbUnavailable("模拟器连接中断，请重新连接。") from exc
            raise OSError("模拟器连接中断，请重新连接。") from exc

    def screenshot(self, size=None, *, fast=False):
        self.verify_instance()
        image = None
        if fast and self.raw_screenshot_supported:
            image = self.raw_screenshot()
            self.raw_screenshot_supported = image is not None
        if image is None:
            data = self.run("exec-out", "screencap", "-p", timeout=3)
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None or (size is not None and image.shape[1::-1] != size):
            raise OSError("模拟器截图无效或尺寸已变化，正在重连。")
        return image

    def raw_screenshot(self):
        try:
            data = self.run("exec-out", "screencap", timeout=3)
        except AdbUnavailable:
            raise
        except OSError:
            return None
        if len(data) < 12:
            return None
        width, height, format_id = unpack_from("<III", data)
        offset = len(data) - width * height * 4
        if not width or not height or format_id not in (1, 2) or offset not in (12, 16):
            return None
        rgba = np.frombuffer(data, np.uint8, offset=offset).reshape(height, width, 4)
        return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)

    def avd_name(self):
        lines = [line.strip() for line in self.run("emu", "avd", "name")
                 .decode(errors="replace").splitlines() if line.strip()]
        if len(lines) != 2 or lines[1] != "OK":
            raise OSError("无法读取模拟器名称。")
        return lines[0]

    def instance_name(self):
        if self.tcp:
            android_id = self.run("shell", "settings", "get", "secure", "android_id").strip().lower()
            if not re.fullmatch(rb"[0-9a-f]{1,16}", android_id):
                raise OSError("无法读取 MuMu 实例标识，请等待安卓启动完成后重新连接。")
            name = "MuMu-" + blake2s(android_id.zfill(16), digest_size=8).hexdigest()
        else:
            name = self.avd_name()
        if self.instance is not None and self.instance != name:
            if self.gate:
                self.gate.disconnect()
            raise OSError("该 ADB 序列号已对应另一台模拟器，请重新连接。")
        return name

    def verify_instance(self):
        if self.instance is not None:
            self.instance_name()

    def foreground(self):
        return self.focused_app() == PACKAGE

    def framework_process(self):
        # A new system_server in the same kernel boot identifies a framework restart.
        query = "pidof system_server; cat /proc/sys/kernel/random/boot_id 2>/dev/null || true"
        fields = self.run("shell", query).split()
        if len(fields) == 2 and fields[0].isdigit() and re.fullmatch(rb"[0-9a-f-]{36}", fields[1]):
            return fields[1], int(fields[0])
        return None

    def focused_app(self):
        # Dumping MuMu's window hierarchy can crash system_server while its tasks change.
        service = "input" if self.tcp else "window"
        text = self.run("shell", "dumpsys", service).decode(errors="replace")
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
        self.verify_instance()
        component = self.resolve_activity("LAUNCHER", PACKAGE)
        if self.focused_app() != self.launcher_package or self.game_running() or cancelled():
            return False
        return self._input(("shell", "am", "start", "-a", "android.intent.action.MAIN",
                            "-c", "android.intent.category.LAUNCHER", "-n", component),
                           cancelled, 8)

    def dimensions(self):
        self.verify_instance()
        text = self.run("shell", "wm", "size").decode()
        matches = re.findall(r"(?:Physical|Override) size:\s*(\d+)x(\d+)", text)
        if not matches:
            raise ValueError("无法读取模拟器分辨率。")
        w, h = map(int, matches[-1])
        if not h or not .4 <= w/h <= .6:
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
        command = ("shell", "input") if self.tcp else ("shell", "cmd", "input")
        return self._input((*command, "touchscreen", "tap", *point), cancelled, 2)

    def swipe(self, start, end, cancelled, guard):
        if cancelled():
            return False
        if not guard():
            return False
        command = ("shell", "input") if self.tcp else ("shell", "cmd", "input")
        return self._input((*command, "touchscreen", "swipe", *start, *end, 425), cancelled, 2)

    def type_uid(self, uid, cancelled, guard):
        if not re.fullmatch(r"[0-9]+", uid):
            raise ValueError("玩家 UID 须为纯数字。")
        if cancelled() or not guard():
            return False
        command = ("shell", "input") if self.tcp else ("shell", "cmd", "input")
        return self._input((*command, "text", uid), cancelled, 2)

    def clear_uid(self, cancelled, guard):
        if cancelled() or not guard():
            return False
        command = ("shell", "input") if self.tcp else ("shell", "cmd", "input")
        # The editor shows a placeholder once empty. Clear in batches without
        # depending on an OCR reading of the previous player's digits.
        delete_digits = ("KEYCODE_DEL",) * 12
        return self._input((*command, "keyevent", "KEYCODE_MOVE_END", *delete_digits), cancelled, 2)

    def press_back(self, cancelled, guard):
        if cancelled() or not guard():
            return False
        command = ("shell", "input") if self.tcp else ("shell", "cmd", "input")
        return self._input((*command, "keyevent", "KEYCODE_BACK"), cancelled, 2)

    def _input(self, args, cancelled, timeout):
        # The serial can be reassigned while the caller is rechecking the screen.
        try:
            self.verify_instance()
        except OSError:
            return False
        if self.gate is None:
            if cancelled():
                return False
            self.run(*args, timeout=timeout)
            return True
        command = [*self.target, *map(str, args)]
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
    def __init__(self, connection=None):
        self.connection = connection
        self.lock = connection.lock if connection else threading.Lock()
        self._enabled = False
        self._disconnected = False

    @property
    def disconnected(self):
        return self.connection.disconnected if self.connection else self._disconnected

    @property
    def enabled(self):
        return self._enabled and not self.disconnected

    @property
    def requested(self):
        """Remember the user's input request even after the transport was revoked."""
        return self._enabled

    def set(self, enabled):
        with self.lock:
            self._enabled = enabled and not self.disconnected
            return not self.disconnected

    def disconnect(self):
        if self.connection:
            self.connection.disconnect()
            return
        with self.lock:
            self._disconnected = True
