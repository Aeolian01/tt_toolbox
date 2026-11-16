# SPDX-License-Identifier: GPL-3.0-only
"""Read UI text and line positions with a single local Windows OCR process."""
import base64
import json
from pathlib import Path
import queue
import subprocess
import threading

import cv2

from .android import NO_WINDOW


OCR_SCALE = 4


class WindowsOcr:
    def __init__(self):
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
        texts = self._read_crops(crops, with_bounds=False)
        if not all(isinstance(text, str) for text in texts):
            raise OSError("Windows OCR 返回的读数格式异常。")
        return texts

    def read_lines(self, crops):
        results = self._read_crops(crops, with_bounds=True)
        readings = []
        try:
            for lines in results:
                batch = []
                for line in lines:
                    text, box = line["text"], line["box"]
                    if not isinstance(text, str) or len(box) != 4:
                        raise ValueError("Malformed OCR line")
                    batch.append((text, tuple(round(coord / OCR_SCALE) for coord in box)))
                readings.append(batch)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise OSError("Windows OCR 返回的文字位置格式异常。") from exc
        return readings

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
