# SPDX-License-Identifier: GPL-3.0-only
"""Collect and check local original screenshots. This command never taps."""
from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np

from toolbox.android import AdbDevice, emulator_selection, find_adb, saved_adb_path
from toolbox.local import DATA as APP_DATA, read_json, write_png
from toolbox.ocr import WindowsOcr
from hunt.vision import Profile


DATA = APP_DATA / "hunt"


def local_png(path):
    path = (DATA / path).resolve()
    if not path.is_relative_to(DATA.resolve()) or path.suffix.lower() != ".png":
        raise ValueError("PNG 路径必须位于 TataToolbox/hunt 目录下")
    return path


def load(path):
    image = cv2.imdecode(np.frombuffer(local_png(path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("无法读取 PNG 截图")
    return image


def save(path, image):
    path = local_png(path)
    write_png(path, image)
    print(path)


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    capture = commands.add_parser("capture", help="保存原始国服游戏截图")
    capture.add_argument("output")
    capture.add_argument("--adb")
    capture.add_argument("--serial")
    crop = commands.add_parser("crop", help="裁剪模板")
    crop.add_argument("source")
    crop.add_argument("output")
    crop.add_argument("rectangle", type=int, nargs=4, metavar="N")
    check = commands.add_parser("check", help="回放截图并显示识别结果与按钮坐标")
    check.add_argument("source", nargs="+")
    args = parser.parse_args()
    try:
        if args.action == "capture":
            path = APP_DATA / "settings.json"
            prefs = read_json(path).get("device", {}) if path.is_file() else {}
            adb = args.adb or saved_adb_path(prefs.get("adb")) or find_adb()
            serial = emulator_selection(args.serial or prefs.get("serial") or "")
            if not serial:
                devices = AdbDevice.devices(adb)
                if len(devices) != 1:
                    raise ValueError("请通过 --serial 选择模拟器或指定 MuMu ADB 端口")
                serial = devices[0]
            device = AdbDevice(adb, serial)
            device.connect_tcp()
            if not device.foreground():
                raise ValueError("请先把国服游戏切到前台")
            save(args.output, device.screenshot())
        elif args.action == "crop":
            image = load(args.source)
            x, y, w, h = args.rectangle
            if min(x, y) < 0 or min(w, h) < 8 or x + w > image.shape[1] or y + h > image.shape[0]:
                raise ValueError("裁剪区域必须在截图内且至少 8×8 像素")
            save(args.output, image[y:y+h, x:x+w])
        else:
            profile = Profile(DATA / "profile.json")
            ocr = WindowsOcr()
            try:
                for source in args.source:
                    reading = profile.read(load(source), ocr)
                    print(json.dumps({"source": source, "profile_verified": profile.verified,
                                      "layout": reading.screen_name, **asdict(reading)},
                                     ensure_ascii=False))
            finally:
                ocr.close()
    except (OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
