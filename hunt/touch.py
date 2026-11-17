# SPDX-License-Identifier: GPL-3.0-only
"""Hold one Android touch while fresh 1x aim updates arrive."""
from contextlib import nullcontext
import shlex
import subprocess
import threading

from toolbox.android import NO_WINDOW


# The emulator releases the touch even if the host stops sending updates.
_TOUCH_SCRIPT = """
held=0
motion() { timeout 1 input touchscreen motionevent "$@"; }
release() {
    if [ "$held" = 1 ]; then
        motion UP "$x" "$y" || motion CANCEL "$x" "$y" || exit 2
    fi
}
trap release EXIT
trap 'exit 1' HUP INT TERM
while read -r -t 2 action px py; do
    case "$action:$held" in
        DOWN:0) held=1 ;;
        MOVE:1) ;;
        *) exit 1 ;;
    esac
    x=$px
    y=$py
    motion "$action" "$x" "$y" || exit 1
done
"""


class HeldTouch:
    def __init__(self, device):
        self.device = device
        self.lock = threading.Lock()
        self.process = None

    @property
    def holding(self):
        with self.lock:
            process = self.process
            return process is not None and not process.stdin.closed and process.poll() is None

    def aim(self, point, cancelled, *, move_only=False):
        if cancelled() or move_only and not self.holding:
            return False
        device = self.device
        # Video steering can only move the existing stream. Its caller checks
        # the latest arena frame and the worker's native foreground deadline.
        if not move_only:
            device.verify_instance()
            if not device.foreground():
                self.release()
                return False
        gate = device.gate
        with self.lock, (gate.lock if gate else nullcontext()):
            if cancelled() or (gate and not gate.enabled):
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
                    [device.adb, "-s", device.serial, "shell", "-T", "sh", "-c", shlex.quote(_TOUCH_SCRIPT)],
                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    bufsize=0, creationflags=NO_WINDOW)
                self.process = process
                action = "DOWN"
            if process.stdin.closed:
                return False
            x, y = point
            process.stdin.write(f"{action} {x} {y}\n".encode("ascii"))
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
            raise OSError("模拟器持续触摸中断，正在重新核对画面。")
