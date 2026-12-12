# SPDX-License-Identifier: GPL-3.0-only
"""Read UI text and line positions with a single local Windows OCR process."""
import base64
from collections import Counter
import json
from itertools import chain
from pathlib import Path
import queue
import subprocess
import threading
from time import perf_counter

import cv2
import numpy as np

from .android import NO_WINDOW


OCR_SCALE = 4


def contrast_crop(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    low, high = int(gray.min()), int(gray.max())
    if high - low < 8:
        return None
    normalized = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    return 255 - normalized if np.median(normalized) < 128 else normalized


def text_options(ocr, crops):
    """Group alternative readings by crop, including for simple read-only OCR adapters."""
    if isinstance(ocr, WindowsOcr):
        return ocr.text_options(crops)
    return [(text,) for text in ocr.read(crops)]


def read_texts(ocr, crops):
    return list(chain.from_iterable(text_options(ocr, crops)))


def crop_consensus(groups):
    """Count each crop once. Contrast retries of the same crop are not independent votes."""
    votes = Counter()
    readable = 0
    for group in groups:
        choices = set(group) - {None}
        if choices:
            readable += 1
            if len(choices) == 1:
                votes.update(choices)
    if votes:
        value, count = votes.most_common(1)[0]
        if count * 2 > readable:
            return value
    return None


def line_options(ocr, crops):
    if isinstance(ocr, WindowsOcr):
        return ocr.line_options(crops)
    return [(lines,) for lines in ocr.read_lines(crops)]


class WindowsOcr:
    def __init__(self, retry_empty=None):
        self.retry_empty = retry_empty
        script = Path(__file__).with_suffix(".ps1")
        self.process = subprocess.Popen(
            ["powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive", "-File", str(script)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            encoding="utf-8", bufsize=1, creationflags=NO_WINDOW,
        )
        self.replies = queue.Queue()
        self.reader = threading.Thread(target=self._read, name="game-ocr", daemon=True)
        self.reader.start()
        try:
            if self._reply(5) != "ready":
                raise OSError("无法启动 Windows OCR，请检查简体中文和英文文字识别组件。")
        except OSError:
            self.close()
            raise

    def _read(self):
        try:
            for line in self.process.stdout:
                self.replies.put(line.rstrip("\r\n"))
        finally:
            self.replies.put(None)

    def _reply(self, timeout):
        try:
            reply = self.replies.get(timeout=timeout)
        except queue.Empty as exc:
            raise OSError("Windows OCR 响应超时，请重新连接。") from exc
        if reply is None:
            raise OSError("Windows OCR 已退出，请检查简体中文和英文文字识别组件。")
        return reply

    def read(self, crops):
        return [next((text for text in group if text.strip()), "") for group in self.text_options(crops)]

    def text_options(self, crops):
        groups = self._read_with_retry(crops, with_bounds=False)
        if not all(isinstance(text, str) for group in groups for text in group):
            raise OSError("Windows OCR 返回的读数格式异常。")
        return [tuple(dict.fromkeys(group)) for group in groups]

    def read_lines(self, crops):
        return [list(dict.fromkeys(chain.from_iterable(group))) for group in self.line_options(crops)]

    def line_options(self, crops):
        results = self._read_with_retry(crops, with_bounds=True)
        readings = []
        try:
            for group in results:
                options = []
                for lines in group:
                    batch = []
                    for line in lines:
                        text, box = line["text"], line["box"]
                        if not isinstance(text, str) or len(box) != 4:
                            raise ValueError("Malformed OCR line")
                        batch.append((text, tuple(round(coord / OCR_SCALE) for coord in box)))
                    options.append(batch)
                readings.append(options)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise OSError("Windows OCR 返回的文字位置格式异常。") from exc
        return readings

    def _read_with_retry(self, crops, with_bounds):
        results = [[reading] for reading in self._read_crops(crops, with_bounds)]
        if not self.retry_empty or not self.retry_empty(perf_counter()):
            return results
        indices, variants = [], []
        for i, (language, image) in enumerate(crops):
            variant = contrast_crop(image)
            if variant is None:
                continue
            _, binary = cv2.threshold(variant, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            for candidate in (variant,) if np.array_equal(binary, variant) else (variant, binary):
                if np.array_equal(candidate, image):
                    continue
                indices.append(i)
                variants.append((language, candidate))
        if variants:
            for i, reading in zip(indices, self._read_crops(variants, with_bounds), strict=True):
                results[i].append(reading)
        return results

    def _read_crops(self, crops, with_bounds):
        payload = []
        for language, image in crops:
            enlarged = cv2.resize(image, None, fx=OCR_SCALE, fy=OCR_SCALE, interpolation=cv2.INTER_CUBIC)
            encoded = base64.b64encode(cv2.imencode(".png", enlarged)[1]).decode("ascii")
            payload.append({"lang": language, "png": encoded})
        try:
            self.process.stdin.write(json.dumps({"crops": payload, "with_bounds": with_bounds}) + "\n")
            self.process.stdin.flush()
            texts = json.loads(self._reply(1.5))
        except (BrokenPipeError, ValueError) as exc:
            raise OSError("Windows OCR 连接异常，请重新连接。") from exc
        if not isinstance(texts, list) or len(texts) != len(crops):
            raise OSError("Windows OCR 返回的读数格式异常。")
        return texts

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
        self.process.wait(timeout=2)
        self.reader.join(timeout=1)
        self.process.stdin.close()
        self.process.stdout.close()
