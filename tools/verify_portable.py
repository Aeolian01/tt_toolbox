# SPDX-License-Identifier: GPL-3.0-only
"""Exercise both release assets under a disposable Windows user-data path."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
import _winapi
from zipfile import ZipFile


def wait_for_probe_exit(pid):
    try:
        handle = _winapi.OpenProcess(_winapi.SYNCHRONIZE, False, pid)
    except OSError as exc:
        if exc.winerror == 87:  # ERROR_INVALID_PARAMETER: the process already exited.
            return
        raise
    try:
        if _winapi.WaitForSingleObject(handle, 30_000) != _winapi.WAIT_OBJECT_0:
            raise TimeoutError("The toolbox probe did not exit")
    finally:
        _winapi.CloseHandle(handle)


def check_gui_launch(root, data, env, command):
    # Probe the real window in a disposable copy, without connecting an emulator.
    entry = root / "toolbox_app.py"
    entry.rename(root / "packaged_app.py")
    entry.write_text(
        "import os\n"
        "from base64 import b64decode\n"
        "from av import CodecContext\n"
        "import tkinter as tk\n"
        "from pathlib import Path\n"
        "from unittest.mock import patch\n"
        "from packaged_app import App, TITLE\n"
        "from hunt.vision import Profile\n"
        "from toolbox.local import DATA\n"
        "from toolbox.mainline_formation import Portraits\n"
        "from toolbox.mainline_guides import fetch_chapter\n"
        "from toolbox.mainline_monsaba import CACHE_FILE, fetch_monsaba, parse_monsaba_cache\n"
        "root = tk.Tk()\n"
        "root.withdraw()\n"
        "with patch('packaged_app.ConnectionMonitor.start'):\n"
        "    app = App(root, key_state=lambda key: 0)\n"
        "root.update_idletasks()\n"
        "assert root.title() == TITLE and app.observe.get()\n"
        # Decode a 32x32 grey H.264 frame using the same path as the emulator preview.
        "codec = CodecContext.create('h264', 'r')\n"
        "sample = b64decode('AAAAAWdkAAqs2UloQAAAAwBAAAAMg8SJZYAAAAABaOvjyyLAAAAAAWWIhAAr//7Y5/MhHNA1VLNWIX8=')\n"
        "frames = [f for p in codec.parse(sample) + codec.parse(b'') for f in codec.decode(p)] + codec.decode(None)\n"
        "assert len(frames) == 1 and frames[0].to_ndarray(format='bgr24').shape == (32, 32, 3)\n"
        "profile = Profile(DATA / 'hunt/profile.json')\n"
        "assert profile.size == (1080, 2400) and profile.verified and profile.verified_1x\n"
        "cache = DATA / 'mainline-cache'\n"
        "monsaba_snapshot = parse_monsaba_cache((Path('extras/mainline-cache') / CACHE_FILE).read_bytes())\n"
        "expected_monsaba = {(g.chapter, g.stages[0], g.key) for g in monsaba_snapshot}\n"
        "with patch('urllib.request.OpenerDirector.open', side_effect=OSError('offline')):\n"
        "    assert any(g.cached and 50 in g.stages for g in fetch_chapter(35, cache_dir=cache))\n"
        "    cached_monsaba = {(chapter, stage, g.key) for (chapter, stage), guides in fetch_monsaba(cache).items()\n"
        "                      for g in guides if g.cached}\n"
        "    assert cached_monsaba == expected_monsaba\n"
        "    portraits = Portraits(cache)\n"
        "    portraits.load(['nekoflare', 'surgehoof', 'bubbit'], cached_only=True)\n"
        "    assert all(portraits.references[s][1] is not None for s in ('nekoflare', 'surgehoof', 'bubbit'))\n"
        "app.close()\n"
        "root.mainloop()\n"
        "Path('launch-ok.tmp').write_text(str(os.getpid()), encoding='ascii')\n"
        "Path('launch-ok.tmp').replace('launch-ok')\n", encoding="utf-8")

    def launch():
        marker = root / "launch-ok"
        marker.unlink(missing_ok=True)
        subprocess.run(command, cwd=root, env=env, check=True, timeout=30)
        deadline = time.monotonic() + 30
        while not marker.exists():
            if time.monotonic() >= deadline:
                raise RuntimeError("The packaged window or installed calibration failed verification")
            time.sleep(.1)
        wait_for_probe_exit(int(marker.read_text(encoding="ascii")))

    launch()
    defaults = root / "extras/hunt"
    target = data / "hunt"
    templates = list((defaults / "templates").glob("*.png"))
    if len(templates) != 37:
        raise ValueError("Incomplete r3 calibration")
    for shipped in [defaults / "profile.json", *templates]:
        if shipped.read_bytes() != (target / shipped.relative_to(defaults)).read_bytes():
            raise ValueError(f"Installed calibration differs: {shipped.name}")
    profile = target / "profile.json"
    custom = profile.read_bytes() + b"\n"
    profile.write_bytes(custom)
    snapshot = Path(__file__).resolve().parents[1] / "extras/mainline-cache"
    cache = data / "mainline-cache"
    history = snapshot.parent / "mainline-cache-history.json"
    hashes = None
    if history.exists():
        if (root / "extras" / history.name).read_bytes() != history.read_bytes():
            raise ValueError("The cache upgrade history differs from the release snapshot")
        hashes = json.loads(history.read_bytes())
        for directory in (snapshot, root / "extras/mainline-cache", cache):
            if {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()} != hashes.keys():
                raise ValueError(f"Unexpected or missing mainline cache files in {directory}")
    for source in snapshot.glob("*/*"):
        relative = source.relative_to(snapshot)
        expected = source.read_bytes()
        if hashes is not None and hashes[relative.as_posix()][-1] != hashlib.sha256(expected).hexdigest():
            raise ValueError(f"Stale cache upgrade history: {relative}")
        shipped = root / "extras/mainline-cache" / relative
        if shipped.read_bytes() != expected or (cache / relative).read_bytes() != expected:
            raise ValueError(f"Mainline cache differs from the release snapshot: {relative}")
    chapter = cache / "critter-formations/35.html"
    updated = chapter.read_bytes() + b"\n"
    chapter.write_bytes(updated)
    missing = cache / "sprites/bubbit.png"
    missing.unlink()
    launch()
    if profile.read_bytes() != custom:
        raise ValueError("Relaunch replaced the user profile")
    if chapter.read_bytes() != updated or missing.read_bytes() != (snapshot / "sprites/bubbit.png").read_bytes():
        raise ValueError("Relaunch failed to preserve or refill the mainline cache")


def verify_zip(archive):
    with TemporaryDirectory(prefix="Tata ZIP 验证 ") as folder:
        stage = Path(folder)
        with ZipFile(archive) as bundle:
            bundle.extractall(stage)
        root = stage / "tt_toolbox"
        user = stage / "user"
        env = dict(os.environ, LOCALAPPDATA=str(user))
        check_gui_launch(root, user / "TataToolbox", env, ["cmd.exe", "/d", "/c", "start-toolbox.bat"])
        print("Verified ZIP startup, installed r3 for both multipliers and preserved the custom profile.")


def verify(exe, archive, version):
    exe = exe.resolve()
    with archive.open("rb") as payload:
        digest = hashlib.file_digest(payload, "sha256").hexdigest().upper()
    with TemporaryDirectory(prefix="Tata 验证 ") as folder:
        data = Path(folder) / "TataToolbox"
        env = dict(os.environ, LOCALAPPDATA=folder)
        ledger = data / "hunt/session.json"
        ledger.parent.mkdir(parents=True)
        ledger.write_bytes(b'{"spent":1234}')
        root = data / "app" / version
        stamp = root / ".portable-sha256"
        command = [exe, "--extract-only"]
        with subprocess.Popen(command, env=env) as first:
            subprocess.run(command, env=env, check=True)
            if first.wait(timeout=120):
                raise RuntimeError("Concurrent installation failed")
        if stamp.read_text() != digest:
            raise ValueError("The EXE payload does not match the release ZIP")
        os.utime(stamp, (1_700_000_000, 1_700_000_000))
        original_mtime = stamp.stat().st_mtime_ns
        subprocess.run(command, env=env, check=True)
        if stamp.stat().st_mtime_ns != original_mtime or ledger.read_bytes() != b'{"spent":1234}':
            raise RuntimeError("The cached installation or user data was replaced")
        subprocess.run([root / "runtime/python.exe", "-B", "-m", "unittest", "discover", "-s", "tests"],
                       cwd=root, env=env, check=True)

        check_gui_launch(root, data, env, [exe])
        if ledger.read_bytes() != b'{"spent":1234}':
            raise RuntimeError("Installing the calibration replaced the ledger")
        print("Verified EXE payload, concurrent extraction, cache reuse, r3 installation and user data.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--version")
    args = parser.parse_args()
    if bool(args.exe) != bool(args.version):
        parser.error("--exe and --version must be supplied together")
    verify_zip(args.zip)
    if args.exe:
        verify(args.exe, args.zip, args.version)
