# SPDX-License-Identifier: GPL-3.0-only
"""Reopen the verified MuMu instance when its Windows process stops."""
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys

from .android import NO_WINDOW, loopback_port


def managers(adb):
    yield Path(adb).with_name("MuMuManager.exe")
    if sys.platform == "win32":
        import winreg

        key = r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\MuMuPlayer"
        for root, view in ((winreg.HKEY_LOCAL_MACHINE, winreg.KEY_WOW64_64KEY),
                           (winreg.HKEY_LOCAL_MACHINE, winreg.KEY_WOW64_32KEY),
                           (winreg.HKEY_CURRENT_USER, 0)):
            try:
                with winreg.OpenKey(root, key, 0, winreg.KEY_READ | view) as entry:
                    install, _ = winreg.QueryValueEx(entry, "InstallLocation")
            except OSError:
                continue
            yield Path(install) / "nx_main" / "MuMuManager.exe"
            yield Path(install) / "shell" / "MuMuManager.exe"


def info(manager, index):
    result = subprocess.run([str(manager), "info", "-v", index], capture_output=True,
                            timeout=5, creationflags=NO_WINDOW, check=True)
    return json.loads(result.stdout)


@dataclass(frozen=True)
class MuMuInstance:
    manager: Path
    index: str
    created: int

    @classmethod
    def find(cls, device):
        port = loopback_port(device.serial)
        for manager in dict.fromkeys(managers(device.adb)):
            if not manager.is_file():
                continue
            try:
                instances = info(manager, "all")
            except (OSError, ValueError, subprocess.SubprocessError):
                continue
            if not isinstance(instances, dict):
                continue
            matches = [(index, row) for index, row in instances.items()
                       if index.isascii() and index.isdecimal() and isinstance(row, dict)
                       and row.get("is_android_started") is True and row.get("adb_port") == port
                       and row.get("adb_host_ip") in {"127.0.0.1", "localhost"}
                       and type(row.get("created_timestamp")) is int]
            if len(matches) == 1:
                index, row = matches[0]
                return cls(manager, index, row["created_timestamp"])
        return None

    def reopen_if_stopped(self, gate):
        row = info(self.manager, self.index)
        if (not isinstance(row, dict) or row.get("created_timestamp") != self.created
                or row.get("is_process_started") is not False):
            return
        command = [str(self.manager), "control", "-v", self.index, "launch"]
        with gate.lock:
            if not gate.enabled:
                return
            process = subprocess.Popen(command, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
