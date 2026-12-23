# SPDX-License-Identifier: GPL-3.0-only
"""Hold one Android touch while fresh 1x aim updates arrive."""
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
import subprocess
import threading

from toolbox.android import NO_WINDOW


TOUCH_JAR = Path(__file__).with_name("hunt-touch.jar")


class HeldTouch:
    def __init__(self, device):
        self.device = device
        self.lock = threading.Lock()
        self.process = None
        self.remote = None

    @property
    def holding(self):
        with self.lock:
            process = self.process
            return process is not None and not process.stdin.closed and process.poll() is None

    def aim(self, point, cancelled, *, move_only=False, refresh_aim=None):
        device = self.device
        gate = device.gate
        if cancelled() or (gate and not gate.enabled) or move_only and not self.holding:
            return False
        # Video steering can only move the existing stream. Its caller checks
        # the latest arena frame and the worker's native foreground deadline.
        if not move_only:
            device.verify_instance()
            if not device.foreground():
                self.release()
                return False
            if self.remote is None:
                digest = sha256(TOUCH_JAR.read_bytes()).hexdigest()[:12]
                remote = f"/data/local/tmp/tata-hunt-touch-{digest}.jar"
                device.run("push", TOUCH_JAR, remote, timeout=4)
                self.remote = remote
        with self.lock, (gate.lock if gate else nullcontext()):
            if cancelled() or (gate and not gate.enabled):
                return False
            # The target can move or disappear during foreground checks or
            # the initial upload. Never start a touch on an invalidated aim.
            if refresh_aim is not None:
                point = refresh_aim()
                if point is None:
                    return False
            process = self.process
            if process is not None and process.poll() is not None:
                self._reap(process)
                process = None
            action = "MOVE"
            if process is None:
                if move_only:
                    return False
                process = subprocess.Popen(
                    [*device.target, "shell", "-T",
                     f"CLASSPATH={self.remote} app_process /system/bin TataHuntTouch"],
                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    bufsize=0, creationflags=NO_WINDOW)
                self.process = process
                action = "DOWN"
            if process.stdin.closed:
                return False
            x, y = point
            process.stdin.write(f"{action} {x} {y}\n".encode("ascii"))
            return True

    def tap_secondary(self, point, cancelled):
        if cancelled() or not self.holding:
            return False
        device = self.device
        device.verify_instance()
        if not device.foreground():
            self.release()
            return False
        gate = device.gate
        with self.lock, (gate.lock if gate else nullcontext()):
            process = self.process
            if (cancelled() or (gate and not gate.enabled) or process is None
                    or process.stdin.closed or process.poll() is not None):
                return False
            x, y = point
            process.stdin.write(f"TAP {x} {y}\n".encode("ascii"))
            return True

    def release(self, *, wait=False):
        with self.lock:
            process = self.process
            if process is not None and not process.stdin.closed:
                process.stdin.close()
        if wait and process is not None:
            process.wait(timeout=4)
            with self.lock:
                self._reap(process)

    def _reap(self, process):
        process.stdin.close()
        if self.process is process:
            self.process = None
        if process.returncode:
            self.remote = None
            raise OSError("模拟器持续触摸中断，正在重新核对画面。")
