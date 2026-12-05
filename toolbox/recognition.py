# SPDX-License-Identifier: GPL-3.0-only
"""Track unresolved observations on the worker's clock, across all game modes."""
from datetime import datetime
from io import BytesIO
import re

import cv2
from PIL import Image, PngImagePlugin

from .local import write_bytes


class RecognitionWait(str):
    """A decision blocked on visual evidence, displayed as its normal status text."""

    def __new__(cls, reason, *, frame=None, save_sample=True):
        wait = super().__new__(cls, reason)
        wait.frame = frame
        wait.save_sample = save_sample
        return wait


class RecognitionWatch:
    RETRY_AFTER = 8.
    PROBE_WINDOW = 2.

    def __init__(self):
        self.sample_dir = None
        self.foreground = None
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

    def _save(self, issue, frame):
        previous = sorted((int(match[1]), path) for path in self.sample_dir.glob("sample-*.png")
                          if (match := re.fullmatch(r"sample-([0-9]+)_[0-9]{8}-[0-9]{6}-[0-9]{6}", path.stem)))
        sequence = previous[-1][0] + 1 if previous else 1
        captured = datetime.now().astimezone()
        path = self.sample_dir / f"sample-{sequence:08d}_{captured:%Y%m%d-%H%M%S-%f}.png"
        info = PngImagePlugin.PngInfo()
        info.add_itxt("reason", str(issue))
        info.add_text("captured", captured.isoformat(timespec="milliseconds"))
        output = BytesIO()
        Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).save(
            output, format="PNG", pnginfo=info, compress_level=1)
        write_bytes(path, output.getvalue())
        self.sample_note = f"截图已保存到 {path.name}"
        for _, old in previous[:-39]:
            old.unlink(missing_ok=True)

    def observe(self, issue, now, frame=None, *, confirming=False):
        if not issue:
            self.reset()
            return ""
        if self.since is None:
            self.since = now
        elapsed = now - self.since
        if confirming and elapsed < self.RETRY_AFTER:
            return ""
        if isinstance(issue, RecognitionWait):
            if not issue.save_sample:
                frame = None
                self.sample_note = None
            elif issue.frame is not None:
                frame = issue.frame
        if frame is not None and self.sample_note is None and self.sample_dir is not None:
            try:
                if self.foreground is not None and not self.foreground():
                    self.reset()
                    return ""
                self._save(issue, frame)
            except (OSError, ValueError, cv2.error):
                self.sample_note = (f"{self.sample_note} · 旧截图清理失败" if self.sample_note else "截图保存失败")
        if elapsed < self.RETRY_AFTER and not self.sample_note:
            return ""
        hint = str(issue)
        if elapsed >= self.RETRY_AFTER:
            hint += f" · 已连续 {int(elapsed)} 秒未确认"
        if elapsed >= 30:
            hint += " · 请检查游戏内是否有遮挡，恢复后会自动复核"
        if self.sample_note:
            hint += f" · {self.sample_note}"
        return hint
