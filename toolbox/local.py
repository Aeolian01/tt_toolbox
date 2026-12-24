# SPDX-License-Identifier: GPL-3.0-only
"""Settings and one-time migration. Player data stays outside the source tree."""
from copy import deepcopy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from shutil import rmtree
from tempfile import NamedTemporaryFile

import cv2

from hunt import DEFAULT_HUNT_MULTIPLIER, HUNT_MULTIPLIERS
from .android import supported_serial
from .mainline_catalog import (BACKUP_POOL, DEFAULT_BACKUP_CORE, migrate_backup, normalize_backup_priority,
                               validate_backup_candidates, validate_backup_core, validate_backup_rows)


ROOT = Path(__file__).resolve().parents[1]
LOCAL_APP_DATA = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
if os.environ.get("TATA_TOOLBOX_TEST_CHANNEL") == "1":
    LOCAL_APP_DATA /= "TataToolboxTest"
DATA = LOCAL_APP_DATA / "TataToolbox"
BUNDLED_HUNT = ROOT / "extras/hunt" if (ROOT / "runtime/python.exe").is_file() else None
DEFAULT_HUNT_EXIT_SECONDS = 8
MAINLINE_CLEAR_DIRECTORY = "mainline-clears"
DEFAULTS = {
    "device": {"adb": "", "serial": ""},
    "fish": {"continuous": False, "auto_bait": False, "bait_below": 8,
             "require_cast_luck": False, "min_cast_luck": 8,
             "max_casts": 20, "latency": 60, "video_delay": 60},
    "ruins": {"budget": 20, "retreat_below": 30, "s_retreat_below": 60},
    "rally": {"wave": False},
    "mainline": {"backup_candidates": list(BACKUP_POOL), "backup_rows": {}, "backup_core": list(DEFAULT_BACKUP_CORE),
                 "backup_priority": [], "save_clear_screenshots": False, "clear_screenshot_folder": ""},
    "mvp": {"uids": []},
    "hunt": {"multiplier": DEFAULT_HUNT_MULTIPLIER, "budget": 20000, "stock": 5,
             "exit_seconds": DEFAULT_HUNT_EXIT_SECONDS},
}


def parse_mvp_uids(text):
    uids = re.split(r"[\s,，]+", text.strip()) if text.strip() else []
    if any(not re.fullmatch(r"[0-9]+", uid) for uid in uids):
        raise ValueError("玩家 UID 须为纯数字，用换行、空格或逗号分隔。")
    return list(dict.fromkeys(uids))


def write_bytes(path, content, *, overwrite=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False)
    try:
        with temporary as output:
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
        if overwrite:
            os.replace(temporary.name, path)
        elif os.name == "nt":
            os.rename(temporary.name, path)  # On Windows, an existing destination wins.
        else:
            os.link(temporary.name, path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def write_json(path, data):
    write_bytes(path, json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"))


def cache_history(source):
    path = source.parent / "mainline-portrait-history.json"
    if not path.exists():
        return {}
    history = read_json(path)
    if any(not isinstance(values, list) or not values or
           any(not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value) for value in values)
           for values in history.values()):
        raise ValueError("主线识别图标校验记录格式无效")
    return history


def install_mainline_cache(target, source=ROOT / "extras/mainline-cache"):
    target = target.resolve()
    for name in ("critter-formations", "monsaba"):
        legacy = target / name
        try:
            if legacy.is_symlink():
                legacy.unlink()
            elif legacy.is_junction():
                legacy.rmdir()
            elif legacy.is_dir() and legacy.resolve().parent == target:
                rmtree(legacy)
            elif legacy.is_file():
                legacy.unlink()
        except FileNotFoundError:
            pass  # Another instance already cleaned the old cache.
    try:
        history = cache_history(source)
    except (OSError, ValueError):
        history = {}  # Missing files can still be installed without a trusted upgrade history.
    for shipped in (source / "sprites").glob("*.png"):
        if not shipped.is_file():
            continue
        relative = shipped.relative_to(source)
        destination = target / relative
        if not destination.exists():
            try:
                write_bytes(destination, shipped.read_bytes(), overwrite=False)
            except FileExistsError:
                pass  # Another instance installed the same portrait.
        elif len(versions := history.get(relative.as_posix(), ())) > 1 and destination.is_file():
            # The final digest is the shipped revision. Never overwrite an unknown local edit.
            if sha256(destination.read_bytes()).hexdigest() in versions[:-1]:
                data = shipped.read_bytes()
                if sha256(data).hexdigest() == versions[-1]:
                    write_bytes(destination, data)


def write_png(path, image):
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise OSError("无法编码画面。")
    write_bytes(path, data.tobytes())


def read_json(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("设置须为 JSON 对象。")
    return data


def parse_exit_seconds(value):
    try:
        seconds = float(value) if type(value) in (str, int, float) else 0
    except (ValueError, OverflowError):
        seconds = 0
    if seconds <= 0 or not math.isfinite(seconds):
        raise ValueError("退场时间须填写大于 0 的秒数，可填小数。")
    return int(seconds) if seconds.is_integer() else seconds


def setting_values(group, source):
    result = deepcopy(DEFAULTS[group])
    if group == "mainline":
        save = source.get("save_clear_screenshots")
        folder = source.get("clear_screenshot_folder")
        if type(save) is bool:
            result["save_clear_screenshots"] = save
        if isinstance(folder, str) and "\0" not in folder and Path(folder).is_absolute():
            result["clear_screenshot_folder"] = folder
        try:
            core, candidates, rows = migrate_backup(source.get("backup_core", result["backup_core"]),
                                                    source.get("backup_candidates", result["backup_candidates"]),
                                                    source.get("backup_rows", {}))
            core = validate_backup_core(core)
            candidates = validate_backup_candidates(candidates, core)
        except ValueError:
            return result
        result.update(backup_core=core, backup_candidates=candidates,
                      backup_priority=normalize_backup_priority(candidates, source.get("backup_priority")))
        try:
            result["backup_rows"] = validate_backup_rows(candidates, rows, core)
        except ValueError:
            pass
        return result
    ranges = {
        "max_casts": (1, 10000), "bait_below": (1, 99), "min_cast_luck": (1, 99),
        "latency": (0, 250), "video_delay": (0, 250),
        "budget": (1, 999999999 if group == "hunt" else 99999999),
        "retreat_below": (0, 100), "s_retreat_below": (0, 100),
        "stock": (1, 999),
    }
    for key, default in DEFAULTS[group].items():
        value = source.get(key, default)
        if group == "device":
            if isinstance(value, str):
                result[key] = value.strip()
        elif group == "mvp":
            if isinstance(value, list) and all(isinstance(uid, str) and re.fullmatch(r"[0-9]+", uid)
                                               for uid in value):
                result[key] = list(dict.fromkeys(value))
        elif type(default) is bool:
            if type(value) is bool:
                result[key] = value
        elif key == "budget" and value is None:
            result[key] = None
        elif key == "exit_seconds":
            try:
                result[key] = parse_exit_seconds(value)
            except ValueError:
                continue
        elif type(value) in {str, int}:
            try:
                number = int(value)
            except ValueError:
                continue
            if key == "multiplier":
                if number in HUNT_MULTIPLIERS:
                    result[key] = number
                continue
            low, high = ranges[key]
            if low <= number <= high:
                result[key] = number
    return result


def first_json(paths, notices):
    for path in paths:
        if path.is_file():
            try:
                return read_json(path)
            except (OSError, ValueError):
                notices.append(f"旧设置无法读取 · {path.parent.parent.name}")
    return {}


def copy_hunt_profile(source, target, *, bundled=False):
    profile = source / "profile.json"
    data = read_json(profile)
    filenames = [spec["file"] for spec in data["templates"].values()]
    for screen in data.get("screens", {}).values():
        if floor := screen.get("sweep", {}).get("floor"):
            filenames.append(floor)

    missing = {}
    source_root, target_root = source.resolve(), target.resolve()
    for filename in dict.fromkeys(filenames):
        relative = Path(filename)
        if bundled and relative.parent != Path("templates"):
            raise ValueError(f"内置模板必须位于 templates 目录 · {filename}")
        src = (source / relative).resolve()
        relative = src.relative_to(source_root)
        dest = target / relative
        if relative.suffix.lower() != ".png" or not dest.resolve().is_relative_to(target_root):
            raise ValueError(f"模板路径超出校准目录 · {filename}")
        content = src.read_bytes()
        if os.path.lexists(dest):
            if not dest.is_file() or dest.read_bytes() != content:
                raise ValueError(f"同名模板内容不同 · {filename}")
        else:
            missing[dest] = content

    if bundled:
        from hunt.vision import Profile
        Profile(profile)  # Validate the shipped images and configuration before installing.
    for dest, content in missing.items():
        try:
            write_bytes(dest, content, overwrite=False)
        except FileExistsError:
            if dest.read_bytes() != content:
                raise ValueError(f"同名模板内容不同 · {dest.name}")
    # A profile is visible to the worker only after its last template is in place.
    try:
        write_bytes(target / "profile.json", profile.read_bytes(), overwrite=False)
    except FileExistsError:
        pass


def import_hunt(source, target, notices):
    journal = target / "session.json"
    if (source / "session.json").is_file() and not journal.exists():
        # Keep the complete ledger, including an outstanding reservation.
        write_bytes(journal, (source / "session.json").read_bytes())
    profile = source / "profile.json"
    if not profile.is_file() or os.path.lexists(target / "profile.json"):
        return
    try:
        copy_hunt_profile(source, target)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        notices.append(f"旧围猎校准未能导入 · {exc}")


def load_settings(data=DATA, siblings=ROOT.parent, bundled_hunt=BUNDLED_HUNT):
    settings, notices = _load_settings(data, siblings)
    if bundled_hunt is not None:
        notice = install_bundled_hunt(data, bundled_hunt)
        if notice:
            notices.append(notice)
    return settings, notices


def install_bundled_hunt(data, source):
    target = data / "hunt"
    if os.path.lexists(target / "profile.json"):
        return ""
    try:
        copy_hunt_profile(source, target, bundled=True)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, cv2.error) as exc:
        return f"内置围猎校准未能安装，围猎保持仅观察 · {exc}"
    return "已安装内置围猎校准 r3（1080×2400）。"


def _load_settings(data, siblings):
    path = data / "settings.json"
    if path.is_file():
        raw = read_json(path)
        groups = {group: value if isinstance(value, dict) else {}
                  for group, value in raw.items()}
        return {group: setting_values(group, groups.get(group, {})) for group in DEFAULTS}, []
    notices = []
    fish = first_json([siblings / "tt_fish/data/android-settings.json"], notices)
    ruins = first_json([siblings / "tt_ruins/data/ruins-settings.json",
                        siblings / "tt_fish/data/ruins-settings.json"], notices)
    rally = first_json([siblings / "tt_rally/data/settings.json"], notices)
    hunt_dir = siblings / "tt_hunt/data"
    hunt = first_json([hunt_dir / "settings.json"], notices)
    settings = {group: setting_values(group, source)
                for group, source in (("fish", fish), ("ruins", ruins), ("rally", rally), ("hunt", hunt))}
    settings["device"] = deepcopy(DEFAULTS["device"])
    settings["mainline"] = deepcopy(DEFAULTS["mainline"])
    settings["mvp"] = deepcopy(DEFAULTS["mvp"])
    for source in (fish, ruins, rally, hunt):
        device = setting_values("device", source)
        if device["adb"] and Path(device["adb"]).is_file() and supported_serial(device["serial"]):
            settings["device"] = device
            break
    import_hunt(hunt_dir, data / "hunt", notices)
    write_json(path, settings)
    return settings, notices
