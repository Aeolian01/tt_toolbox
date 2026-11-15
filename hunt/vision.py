# SPDX-License-Identifier: GPL-3.0-only
"""Match calibrated controls and OCR crops in original framebuffer coordinates."""
from dataclasses import dataclass, replace
import json
from pathlib import Path
import re

import cv2
import numpy as np

from .session import Scene


FIELDS = {"coins", "locks", "cost", "multiplier"}
ACTIONS = {"enter_1", "enter_200", "exit", "lock", "shot", "reward"}
SIGNALS = {"room_200_locked", "shaman", "shaman_killed", "shaman_left",
           "lock_active", "lock_inactive", "lock_on_shaman"}


def read_number(text):
    text = text.strip().replace("\u00a0", " ")
    if not re.fullmatch(r"[0-9]{1,9}|[0-9]{1,3}(?:[,， ][0-9]{3}){1,2}", text):
        return None
    return int(re.sub(r"[,， ]", "", text))


@dataclass(frozen=True)
class Reading:
    scene: Scene
    controls: dict
    screen_name: str = ""

    def stable_with(self, previous):
        scene = self.scene
        if (previous is None or previous.screen_name != self.screen_name
                or previous.scene.multiplier != scene.multiplier):
            return Reading(Scene(), {})
        changes = {}
        for label, value in vars(scene).items():
            if value != getattr(previous.scene, label):
                changes[label] = getattr(Scene(), label)
        # A changing lock overlay is unknown. It cannot be treated as inactive.
        controls = {name: point for name, point in self.controls.items()
                    if previous.controls.get(name) == point}
        return Reading(replace(scene, **changes), controls, self.screen_name)


@dataclass(frozen=True)
class Template:
    region: tuple
    pixels: np.ndarray
    threshold: float

    def match(self, image):
        x, y, w, h = self.region
        scores = cv2.matchTemplate(image[y:y+h, x:x+w], self.pixels, cv2.TM_CCOEFF_NORMED)
        _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
        if score >= self.threshold:
            height, width = self.pixels.shape[:2]
            return (x + dx + width // 2, y + dy + height // 2)
        return None


class Profile:
    def __init__(self, path):
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        self.size = tuple(data["size"])
        if (len(self.size) != 2 or any(type(n) is not int or n < 1 for n in self.size)):
            raise ValueError("校准分辨率无效")
        self.templates = {}
        for name, spec in data["templates"].items():
            region = self.rect(spec["region"])
            file = (path.parent / spec["file"]).resolve()
            if not file.is_relative_to(path.parent.resolve()):
                raise ValueError("模板文件须位于校准目录下")
            pixels = cv2.imdecode(np.frombuffer(file.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            threshold = spec.get("threshold", .93)
            if (pixels is None or pixels.shape[0] > region[3] or pixels.shape[1] > region[2]
                    or min(pixels.shape[:2]) < 8 or np.max(pixels.std(axis=(0, 1))) < 3
                    or not .85 <= threshold <= 1):
                raise ValueError(f"模板尺寸、对比度或阈值无效 {name}")
            self.templates[name] = Template(region, pixels, threshold)
        self.screens = data["screens"]
        self.verified = data.get("verified") is True
        for name, spec in self.screens.items():
            self.validate_screen(name, spec)
        if self.verified:
            self.validate_for_input()

    def rect(self, rect):
        x, y, w, h = rect
        if (any(type(n) is not int for n in rect) or min(x, y) < 0 or min(w, h) < 1
                or x + w > self.size[0] or y + h > self.size[1]):
            raise ValueError(f"校准区域超出原始截图 {rect}")
        return x, y, w, h

    def validate_screen(self, name, spec):
        kind = spec["screen"]
        anchors = spec["anchors"]
        controls = spec.get("controls", {})
        signals = spec.get("signals", {})
        fields = spec.get("fields", {})
        if (kind not in {"arena", "lobby", "reward"} or not isinstance(anchors, list)
                or len(set(anchors)) < 2 or fields.keys() - FIELDS
                or controls.keys() - ACTIONS or signals.keys() - SIGNALS):
            raise ValueError(f"画面或控件配置无效 {name}")
        if kind in {"arena", "reward"} and spec.get("multiplier") not in {1, 200}:
            raise ValueError(f"缺少倍率模板对应的倍率 {name}")
        allowed = {"arena": {"shot", "lock", "exit"}, "lobby": {"enter_1", "enter_200"},
                   "reward": {"reward"}}
        if controls.keys() - allowed[kind]:
            raise ValueError(f"画面包含无关控件 {name}")
        for field in fields.values():
            self.rect(field["region"])
            if field["region"][2] > 1000 or field["region"][3] > 1000:
                raise ValueError(f"OCR 区域过大 {name}")
        if "multiplier" in fields and fields["multiplier"].get("expected") != spec.get("multiplier"):
            raise ValueError(f"倍率 OCR 的预期数值与画面倍率不符 {name}")
        used = set(anchors) | set(controls.values()) | set(signals.values())
        used |= {field["anchor"] for field in fields.values()}
        if used - self.templates.keys():
            raise ValueError(f"缺少画面引用的模板 {name} {sorted(used - self.templates.keys())}")
        if "shot" in controls:
            expected = fields.get("cost", {}).get("expected")
            if type(expected) is not int or expected < 1:
                raise ValueError(f"开火画面须配置经实测确认的单发费用 {name}")

    def validate_for_input(self):
        required = {"arena1", "arena200", "lobby", "reward"}
        found = set()
        for name, spec in self.screens.items():
            kind = spec["screen"]
            controls = spec.get("controls", {})
            signals = spec.get("signals", {})
            fields = spec.get("fields", {})
            if (kind == "lobby" and {"enter_1", "enter_200"} <= controls.keys()
                    and "room_200_locked" in signals):
                found.add("lobby")
            if kind == "reward" and "reward" in controls:
                found.add("reward")
            if kind != "arena" or not {"exit", "shot"} <= controls.keys() or fields.keys() != FIELDS:
                continue
            if spec["multiplier"] == 1:
                found.add("arena1")
            elif ("lock" in controls
                  and SIGNALS - {"room_200_locked", "lock_on_shaman"} <= signals.keys()
                  and len(set(signals.values())) == len(signals)):
                found.add("arena200")
        if found != required:
            raise ValueError("校准缺少两种倍率、围猎大厅、领奖或萨满/锁定/离场的控件模板")

    def read(self, image, ocr):
        if image.shape[:2][::-1] != self.size:
            return Reading(Scene(), {})
        matches = {name: template.match(image) for name, template in self.templates.items()}
        screens = [(name, spec) for name, spec in self.screens.items()
                   if all(matches[anchor] is not None for anchor in spec["anchors"])]
        if len(screens) != 1:
            return Reading(Scene(), {})
        name, spec = screens[0]
        controls = {action: matches[anchor] for action, anchor in spec.get("controls", {}).items()
                    if matches[anchor] is not None}
        signals = {signal for signal, anchor in spec.get("signals", {}).items()
                   if matches[anchor] is not None}
        active = "lock_active" in signals
        inactive = "lock_inactive" in signals
        killed = "shaman_killed" in signals
        left = "shaman_left" in signals
        scene = Scene(
            screen=spec["screen"], multiplier=spec.get("multiplier"),
            room_200_locked="room_200_locked" in signals, shaman="shaman" in signals,
            shaman_outcome=("kill" if killed else "left") if killed != left else None,
            lock_active=active if active != inactive else None,
            lock_on_shaman="lock_on_shaman" in signals,
            lock_target_readable="lock_on_shaman" in spec.get("signals", {}),
            reward=name if spec["screen"] == "reward" else None,
        )
        fields = {}
        crops = []
        for field, config in spec.get("fields", {}).items():
            if matches[config["anchor"]] is None:
                continue
            x, y, w, h = config["region"]
            original = image[y:y+h, x:x+w]
            gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
            fields[field] = config.get("expected")
            crops.extend([("en-US", original), ("en-US", cv2.equalizeHist(gray))])
        values = {}
        if crops:
            texts = ocr.read(crops)
            for index, (field, expected) in enumerate(fields.items()):
                original, adjusted = map(read_number, texts[index * 2:index * 2 + 2])
                if original is not None and original == adjusted and expected in {None, original}:
                    values[field] = original
        if "multiplier" in spec.get("fields", {}) and values.get("multiplier") != scene.multiplier:
            return Reading(Scene(), {})
        return Reading(replace(scene, **values), controls, name)
