# SPDX-License-Identifier: GPL-3.0-only
"""Shared emulator video preview."""
from dataclasses import dataclass
import subprocess
import threading
import time
import uuid

import av
import numpy as np

from .android import NO_WINDOW


@dataclass(frozen=True)
class VideoFrame:
    image: np.ndarray
    received_at: float
    number: int


class VideoStream:
    """Decode continuously, retain only the latest frame, never write game video."""
    def __init__(self, device, size):
        self.device, self.size = device, size
        self.stop = threading.Event()
        self.latest = None
        self.error = None
        self.process = None
        self.pid = None
        self.pidfile = f"/data/local/tmp/tt-fish-{uuid.uuid4().hex}.pid"
        self.thread = threading.Thread(target=self._run, name="fishing-video", daemon=True)

    def start(self):
        self.thread.start()

    def _run(self):
        try:
            width = 432
            height = round(self.size[1]*width/self.size[0]/2)*2
            script = (f"echo $$ > {self.pidfile}; exec screenrecord --output-format=h264 "
                      f"--size {width}x{height} --bit-rate 2000000 --time-limit 0 -")
            self.process = subprocess.Popen(
                [self.device.adb, "-s", self.device.serial, "exec-out", "sh", "-c", script],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)
            codec = av.CodecContext.create("h264", "r")
            codec.thread_count = 1
            number, converted_at = 0, 0.0
            while not self.stop.is_set():
                chunk = self.process.stdout.read1(65536)
                if not chunk:
                    if not self.stop.is_set():
                        raise OSError("模拟器画面传输已结束，请重新连接。")
                    break
                for packet in codec.parse(chunk):
                    for frame in codec.decode(packet):
                        now = time.perf_counter()
                        # Decode all packets to avoid a backlog; convert at most 30 fps.
                        if now-converted_at >= .025:
                            number += 1
                            self.latest = VideoFrame(frame.to_ndarray(format="bgr24"), now, number)
                            converted_at = now
            self.process.stdout.close()
        except Exception as exc:
            if not self.stop.is_set():
                self.error = str(exc)

    def close(self):
        self.stop.set()
        try:
            raw = self.device.run("shell", "cat", self.pidfile, timeout=1).decode().strip()
            if raw.isdigit():
                command = self.device.run("shell", "cat", f"/proc/{raw}/cmdline", timeout=1)
                if command.split(b"\0")[0].split(b"/")[-1] == b"screenrecord":
                    self.device.run("shell", "kill", "-2", raw, timeout=1)
        except OSError:
            pass
        finally:
            if self.process is not None and self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    self.process.kill()
            self.thread.join(timeout=2)
            try:
                self.device.run("shell", "rm", "-f", self.pidfile, timeout=1)
            except OSError:
                pass
