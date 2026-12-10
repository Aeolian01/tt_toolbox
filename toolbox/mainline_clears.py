# SPDX-License-Identifier: GPL-3.0-only
"""Keep the pre-battle formation until the result is known."""
from dataclasses import dataclass, replace
import threading

import cv2
import numpy as np

from .local import write_png
from .mainline_vision import SIZE


@dataclass(frozen=True)
class ClearAttempt:
    stage: tuple[int, int]
    board: np.ndarray
    started: bool
    cleared: bool = False


class ClearScreenshots:
    def __init__(self):
        self.lock = threading.Lock()
        self.folder = None
        self.attempt = None
        self.error = ""

    def configure(self, folder):
        with self.lock:
            if folder != self.folder:
                self.error = ""
            self.folder = folder
            if folder is None:
                self.attempt = None

    def discard(self):
        with self.lock:
            self.attempt = None

    def opening(self, scene, native, *, awaiting_confirmation):
        with self.lock:
            if self.folder is None:
                return
            if scene.kind == "formation":
                self.attempt = None
                if native is not None:
                    height = native.shape[0]
                    # Include the entire board and the deployed count, below the stage badge.
                    top, bottom = (round(y * height / SIZE[1]) for y in (200, 662))
                    self.attempt = ClearAttempt(scene.stage, native[top:bottom].copy(), not awaiting_confirmation)
            elif scene.kind == "confirm-short" and self.attempt is not None:
                self.attempt = replace(self.attempt, started=True)

    def observe(self, scene, transition, active_stage):
        with self.lock:
            folder, attempt = self.folder, self.attempt
            if folder is None or attempt is None:
                return
            if scene.kind == "victory":
                if not attempt.started or attempt.stage != active_stage:
                    self.attempt = None
                    return
                self.attempt = replace(attempt, cleared=True)
            elif scene.kind in {"battle", "formation"}:
                if scene.stage is None:
                    return
                if scene.stage == attempt.stage:
                    if scene.kind == "battle" and not attempt.cleared:
                        self.attempt = replace(attempt, started=True)
                    elif scene.kind != "formation" or transition not in {"fight", "confirm-short"}:
                        self.attempt = None
                    return
                chapter, level = attempt.stage
                next_stage = (chapter + 1, 1) if level == 80 else (chapter, level + 1)
                self.attempt = None
                if not attempt.started or scene.stage != next_stage:
                    return
                if scene.kind == "battle":
                    self.attempt = replace(attempt, stage=scene.stage, cleared=False)
            else:
                if scene.kind in {"defeat", "home"} or scene.map_retry:
                    self.attempt = None
                return
            if attempt.cleared:
                return
        chapter, level = attempt.stage
        path = folder / f"{chapter}-{level}.png"
        try:
            write_png(path, attempt.board)
            error = ""
        except (OSError, ValueError, cv2.error) as exc:
            error = f"保存通关阵容截图失败 · {path} · {exc}"
        with self.lock:
            if self.folder == folder:
                self.error = error
