# SPDX-License-Identifier: GPL-3.0-only
"""Exercise both release assets under a disposable Windows user-data path."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
import _winapi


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

        # Probe a normal double-click launch in this disposable copy. Exercise the actual
        # toolbox window without taking over a connected emulator or the desktop hotkeys.
        entry = root / "toolbox_app.py"
        entry.rename(root / "packaged_app.py")
        entry.write_text(
            "import os\n"
            "import tkinter as tk\n"
            "from pathlib import Path\n"
            "from unittest.mock import patch\n"
            "from packaged_app import App, TITLE\n"
            "root = tk.Tk()\n"
            "root.withdraw()\n"
            "with patch('packaged_app.ConnectionMonitor.start'):\n"
            "    app = App(root, key_state=lambda key: 0)\n"
            "root.update_idletasks()\n"
            "assert root.title() == TITLE\n"
            "app.close()\n"
            "root.mainloop()\n"
            "Path('launch-ok.tmp').write_text(str(os.getpid()), encoding='ascii')\n"
            "Path('launch-ok.tmp').replace('launch-ok')\n", encoding="utf-8")
        subprocess.run([exe], env=env, check=True, timeout=30)
        deadline = time.monotonic() + 30
        marker = root / "launch-ok"
        while not marker.exists():
            if time.monotonic() >= deadline:
                raise RuntimeError("The launcher did not open the packaged toolbox window")
            time.sleep(.1)
        # pythonw can still hold runtime DLLs after the Tk window and its main loop close.
        wait_for_probe_exit(int(marker.read_text(encoding="ascii")))
        print("Verified ZIP identity, concurrent first launch, cache reuse, user data and Tk startup.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    verify(args.exe, args.zip, args.version)
