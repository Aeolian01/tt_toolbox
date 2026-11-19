# SPDX-License-Identifier: GPL-3.0-only
"""Track unresolved observations on the worker's clock, across all game modes."""
from datetime import datetime
from io import BytesIO

import cv2
from PIL import Image, PngImagePlugin

from .local import write_bytes


class RecognitionWait(str):
    """A decision blocked on visual evidence, displayed as its normal status text."""


class RecognitionWatch:
    RETRY_AFTER = 8.
    PROBE_WINDOW = 2.

    def __init__(self):
        self.sample_path = None
        self.reset()

    def reset(self):
        self.since = None
        self.last_probe = None
        self.sample_note = None

    def probe(self, now):
        if self.since is None or now - self.since < self.RETRY_AFTER:
            return False
        if self.last_probe is None or now - self.last_probe >= self.RETRY_AFTER:
            self.last_probe = now
        return now - self.last_probe < self.PROBE_WINDOW

    def observe(self, issue, now, frame=None):
        if not issue:
            self.reset()
            return ""
        if self.since is None:
            self.since = now
        elapsed = now - self.since
        if elapsed < self.RETRY_AFTER:
            return ""
        if frame is not None and self.sample_note is None and self.sample_path is not None:
            try:
                info = PngImagePlugin.PngInfo()
                info.add_itxt("reason", str(issue))
                info.add_text("captured", datetime.now().astimezone().isoformat(timespec="seconds"))
                output = BytesIO()
                Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).save(
                    output, format="PNG", pnginfo=info, compress_level=1)
                write_bytes(self.sample_path, output.getvalue())
                self.sample_note = f"原图已保存到 {self.sample_path.name}"
            except (OSError, ValueError, cv2.error):
                self.sample_note = "原图保存失败"
        hint = f"{issue} · 已连续 {int(elapsed)} 秒未确认"
        if elapsed >= 30:
            hint += " · 请检查游戏内是否有遮挡，恢复后会自动复核"
        if self.sample_note:
            hint += f" · {self.sample_note}"
        return hint
