# SPDX-License-Identifier: GPL-3.0-only
"""Keep the pre-battle formation until the result is known."""
from collections import Counter
from dataclasses import dataclass, replace
from io import BytesIO
from itertools import groupby
import re
import threading

import cv2
import numpy as np
from PIL import Image

from .local import write_bytes
from .mainline_formation import board_patch, rack_card_spans, same_placement
from .mainline_vision import BOARD_POINTS, SIZE


LEVEL_LABEL = re.compile(r"\blv[.il!|:]*\s*([1-9][0-9]{0,4})(?![0-9])", re.IGNORECASE)


def write_clear_png(path, frame):
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).quantize(colors=256)
    output = BytesIO()
    image.save(output, format="PNG", optimize=True)
    write_bytes(path, output.getvalue())


def read_player_level(frame, native, ocr):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    source = frame if native is None else native
    sy, sx = (n / s for n, s in zip(source.shape[:2], frame.shape[:2], strict=True))
    crops = [
        ("en-US", source[round((y + 2) * sy):round((y + 21) * sy), round((left + 14) * sx):round((right - 1) * sx)])
        for y in (667, 746) for left, right in rack_card_spans(gray, y)
    ]
    if not crops:
        return None
    votes = Counter(int(match[1]) for text in ocr.read(crops) if (match := LEVEL_LABEL.search(text)))
    if votes:
        level, count = votes.most_common(1)[0]
        if count >= 2 and count > sum(votes.values()) - count:
            return level
    return None


def next_mainline_stage(stage):
    chapter, number = stage
    return (chapter + 1, 1) if number == 80 else (chapter, number + 1)


def stage_range(first, last):
    start = f"{first[0]}-{first[1]}"
    return start if first == last else f"{start} ~ {last[0]}-{last[1]}"


@dataclass(frozen=True)
class ClearAttempt:
    stage: tuple[int, int]
    board: np.ndarray
    patches: tuple[np.ndarray, ...]
    count: int
    player_level: int | None
    started: bool
    cleared: bool = False


@dataclass(frozen=True)
class ClearGroup:
    first: ClearAttempt
    levels: tuple[tuple[tuple[int, int], int | None], ...]

    def extend(self, attempt):
        if (attempt.stage == next_mainline_stage(self.levels[-1][0]) and attempt.count == self.first.count
                and (attempt.patches is self.first.patches
                     or all(same_placement(first, current)
                            for first, current in zip(self.first.patches, attempt.patches, strict=True)))):
            return replace(self, levels=(*self.levels, (attempt.stage, attempt.player_level)))
        return ClearGroup(attempt, ((attempt.stage, attempt.player_level),))

    def captioned_board(self):
        lines = []
        for level, entries in groupby(self.levels, key=lambda entry: entry[1]):
            stages = [stage for stage, _ in entries]
            label = "?" if level is None else str(level)
            lines.append(f"{stage_range(stages[0], stages[-1])}    Lv.{label}")
        board = self.first.board
        scale = board.shape[1] / SIZE[0]
        header = np.full((round(scale * (16 + 28 * len(lines))), board.shape[1], 3), (38, 30, 22), dtype=np.uint8)
        for index, text in enumerate(lines):
            cv2.putText(header, text, (round(12 * scale), round((28 + 28 * index) * scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, .62 * scale, (255, 255, 255), max(1, round(scale)), cv2.LINE_AA)
        return np.vstack((header, board))


class ClearScreenshots:
    def __init__(self):
        self.lock = threading.Lock()
        self.folder = None
        self.attempt = None
        self.group = None
        self.error = ""

    def configure(self, folder):
        with self.lock:
            if folder != self.folder:
                self.error = ""
                self.group = None
            self.folder = folder
            if folder is None:
                self.attempt = None

    def discard(self):
        with self.lock:
            self.attempt = None

    def opening(self, scene, native, *, level, awaiting_confirmation):
        with self.lock:
            if self.folder is None:
                return
            if scene.kind == "formation":
                self.attempt = None
                if native is not None:
                    height = native.shape[0]
                    # Include the entire board and the deployed count, below the stage badge.
                    top, bottom = (round(y * height / SIZE[1]) for y in (200, 662))
                    frame = cv2.resize(native, SIZE, interpolation=cv2.INTER_AREA)
                    patches = tuple(board_patch(frame, cell).copy() for cell in range(len(BOARD_POINTS)))
                    self.attempt = ClearAttempt(scene.stage, native[top:bottom].copy(), patches,
                                                scene.count, level, not awaiting_confirmation)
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
                self.attempt = None
                if not attempt.started or scene.stage != next_mainline_stage(attempt.stage):
                    return
                if scene.kind == "battle":
                    self.attempt = replace(attempt, stage=scene.stage, cleared=False)
            else:
                if scene.kind in {"defeat", "home"} or scene.map_retry:
                    self.attempt = None
                return
            if attempt.cleared:
                return
            group = (self.group.extend(attempt) if self.group is not None
                     else ClearGroup(attempt, ((attempt.stage, attempt.player_level),)))
        path = folder / f"{stage_range(group.first.stage, group.first.stage)}.png"
        try:
            write_clear_png(path, group.captioned_board())
            error = ""
        except (OSError, ValueError, cv2.error) as exc:
            error = f"保存通关阵容截图失败 · {path} · {exc}"
        with self.lock:
            if self.folder == folder:
                self.error = error
                if not error:
                    self.group = group
