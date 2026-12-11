# SPDX-License-Identifier: GPL-3.0-only
"""Verify release assets and exercise the Windows launcher against local mirrors."""
import argparse
from copy import deepcopy
from hashlib import file_digest
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path, PurePosixPath
from shutil import copyfile, copyfileobj
import subprocess
from tempfile import SpooledTemporaryFile, TemporaryDirectory
from threading import Thread
import time
from zipfile import ZipFile

from build_sfx import build as compile_launcher
from build_update import COMPONENTS, PART_SIZE, component_for, split_component


def audit(assets, portable=None):
    manifest = json.loads((assets / "manifest.json").read_bytes())
    if tuple(manifest["components"]) != COMPONENTS or manifest["format"] != 1:
        raise ValueError("更新组件或清单版本不完整。")
    expected_parts = set()
    for name, component in manifest["components"].items():
        with SpooledTemporaryFile(max_size=PART_SIZE) as combined:
            for index, part in enumerate(component["parts"], 1):
                filename = f"tt-{component['sha256']}-{index:03d}.part"
                path = assets / filename
                with path.open("rb") as stream:
                    if (part["name"] != filename or path.stat().st_size != part["size"]
                            or not 0 < part["size"] <= PART_SIZE
                            or file_digest(stream, "sha256").hexdigest() != part["sha256"]):
                        raise ValueError(f"{name} 更新分片校验失败。")
                    stream.seek(0)
                    copyfileobj(stream, combined)
                expected_parts.add(filename)
            size = combined.tell()
            combined.seek(0)
            if size != component["size"] or file_digest(combined, "sha256").hexdigest() != component["sha256"]:
                raise ValueError(f"{name} 更新包校验失败。")
            if portable:
                with ZipFile(portable) as source, ZipFile(combined) as component_zip:
                    original = {
                        entry.filename.removeprefix("tt_toolbox/"): entry
                        for entry in source.infolist()
                        if not entry.is_dir()
                        and component_for(PurePosixPath(entry.filename).relative_to("tt_toolbox")) == name
                    }
                    if set(component_zip.namelist()) != set(original):
                        raise ValueError(f"{name} 更新包内容与已审核便携 ZIP 不符。")
                    for filename, entry in original.items():
                        with source.open(entry) as original_file, component_zip.open(filename) as component_file:
                            if file_digest(original_file, "sha256").digest() != file_digest(component_file, "sha256").digest():
                                raise ValueError(f"{filename} 文件内容与已审核便携 ZIP 不符。")
    if {path.name for path in assets.glob("*.part")} != expected_parts:
        raise ValueError("分片文件列表与清单不一致。")
    return manifest


def exercise(assets, manifest):
    with TemporaryDirectory(prefix="TataUpdate-") as folder:
        site = Path(folder)
        local = site / "profile"
        data = local / "TataToolbox"
        state = data / "update"
        journal = data / "hunt/session.json"
        journal.parent.mkdir(parents=True)
        journal.write_text('{"spent":1234}', encoding="utf-8")
        requests = []

        class Mirror(SimpleHTTPRequestHandler):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, directory=folder, **kwargs)

            def do_GET(self):
                requests.append(self.path)
                super().do_GET()

            def log_message(self, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Mirror) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                fixture(site, state, journal, server, assets, manifest, requests)
            finally:
                server.shutdown()
                thread.join()


def fixture(site, state, journal, server, assets, manifest, requests):
    versions = ("v2026.1.1.1", "v2026.1.1.2", "v2026.1.1.3")
    primary = site / "primary"
    fallback = site / "fallback"
    (primary / "latest").mkdir(parents=True)
    (fallback / "latest").mkdir(parents=True)
    probe = (
        "import os\n"
        "from pathlib import Path\n"
        "import time\n"
        "import av, cv2, numpy, tkinter\n"
        "from PIL import ImageTk\n"
        "from unittest.mock import patch\n"
        "from packaged_app import App, TITLE\n"
        "with patch('packaged_app.ConnectionMonitor.start'), patch.object(App, 'check_update'):\n"
        "    root = tkinter.Tk()\n"
        "    root.withdraw()\n"
        "    app = App(root, key_state=lambda _: 0)\n"
        "    root.update_idletasks()\n"
        "    assert root.title().startswith(TITLE) and app.observe.get()\n"
        "    assert Path('vendor/adb/adb.exe').is_file()\n"
        "    app.show_release_notes()\n"
        "    assert app.release_notes_window.winfo_exists()\n"
        "    app.release_notes_window.destroy()\n"
        "    Path(os.environ['TATA_TOOLBOX_READY']).touch()\n"
        "    if os.environ.get('TATA_FIXTURE_FEATURES'):\n"
        "        for mode in ('mainline', 'hunt'):\n"
        "            app.tabs.select(next(tab for tab in app.tab_modes if app.tab_modes[tab] == mode))\n"
        "            deadline = time.monotonic() + 30\n"
        "            while mode not in app.resources_ready and time.monotonic() < deadline:\n"
        "                root.update()\n"
        "                time.sleep(.05)\n"
        "            assert mode in app.resources_ready, app.note.get()\n"
        "        from toolbox.mainline_guides import clashofcritters_guides, tatafish_guide\n"
        "        with patch('urllib.request.OpenerDirector.open', side_effect=OSError('offline')):\n"
        "            assert tatafish_guide(42, 8).key[8] == 'goonbug'\n"
        "            assert clashofcritters_guides(54, 10)[0].url == 'https://clashofcritters.cc/stages/54/10/'\n"
        "    root.destroy()\n"
        "    Path('.fixture-exited').touch()\n"
    )
    for index, version in enumerate(versions):
        result = deepcopy(manifest)
        result["version"] = version
        target = fallback / version
        target.mkdir()
        for name in ("runtime", "mainline", "hunt"):
            for part in result["components"][name]["parts"]:
                try:
                    os.link(assets / part["name"], target / part["name"])
                except OSError:
                    copyfile(assets / part["name"], target / part["name"])
        with TemporaryDirectory(dir=site) as work, SpooledTemporaryFile(max_size=PART_SIZE) as original:
            work = Path(work)
            for part in manifest["components"]["app"]["parts"]:
                with (assets / part["name"]).open("rb") as source:
                    copyfileobj(source, original)
            with ZipFile(original) as source, ZipFile(work / "probe.zip", "w") as bundle:
                for member in source.infolist():
                    name = "packaged_app.py" if member.filename == "toolbox_app.py" else member.filename
                    bundle.writestr(name, source.read(member))
                body = f"# {version}\n" + (probe if index < 2 else "raise SystemExit(9)\n")
                bundle.writestr("toolbox_app.py", body)
            with ZipFile(work / "probe.zip") as bundle:
                members = [(PurePosixPath(member.filename), member)
                           for member in sorted(bundle.infolist(), key=lambda item: item.filename)]
                result["components"]["app"] = split_component(bundle, members, target, work)
        (target / "manifest.json").write_text(json.dumps(result), encoding="utf-8")
    sign = """
        $ErrorActionPreference='Stop'
        $rsa=[System.Security.Cryptography.RSA]::Create(2048)
        try {
            $env:UPDATE_PUBLIC_KEY=$rsa.ToXmlString($false)
            $env:UPDATE_PRIVATE_KEY=$rsa.ToXmlString($true)
            Get-ChildItem -LiteralPath $env:TATA_FIXTURE_RELEASES -Directory |
                Where-Object Name -like 'v*' |
                ForEach-Object { & $env:TATA_FIXTURE_SIGN -Directory $_.FullName }
            [Console]::Write($env:UPDATE_PUBLIC_KEY)
        } finally { $rsa.Dispose() }
    """
    public_key = subprocess.check_output(["pwsh", "-NoProfile", "-Command", sign], text=True,
                                         env=dict(os.environ, TATA_FIXTURE_RELEASES=str(fallback),
                                                  TATA_FIXTURE_SIGN=str(Path(__file__).with_name("sign_update.ps1").resolve())))
    exe = site / "tt_toolbox.exe"
    compile_launcher(public_key, "", "Aeolian01/tt_toolbox", exe, fixture=f"http://127.0.0.1:{server.server_port}/")
    env = dict(os.environ, LOCALAPPDATA=str(journal.parents[2]))

    def launch(*args, expected=0):
        command = subprocess.run([exe, *args], env=env, timeout=90)
        if command.returncode != expected:
            log = journal.parents[1] / "logs/update.log"
            detail = log.read_text(encoding="utf-8") if log.is_file() else ""
            raise RuntimeError(f"启动器验收退出码 {command.returncode}，预期 {expected} · {args}\n{detail}\n{requests}")

    def latest(version):
        copyfile(fallback / version / "tt-update.json", fallback / "latest/tt-update.json")

    def current(version):
        assert (state / "current.txt").read_text() == version
        assert (state / "versions" / version / "toolbox_app.py").is_file()

    def wait_for_window_close(version):
        marker = state / "versions" / version / ".fixture-exited"
        deadline = time.monotonic() + 70
        while not marker.is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError("验收窗口未正常完成。")
            time.sleep(.1)
        marker.unlink()

    first, second, broken = versions
    latest(first)
    (primary / "latest/tt-update.json").write_text('{"payload":"e30=","signature":"AA=="}', encoding="utf-8")
    first_manifest = json.loads((fallback / first / "manifest.json").read_bytes())
    app_piece = first_manifest["components"]["app"]["parts"][0]["name"]
    (primary / first).mkdir()
    (primary / first / app_piece).write_bytes(b"corrupted")
    runtime_parts = first_manifest["components"]["runtime"]["parts"]
    last_part = fallback / first / runtime_parts[-1]["name"]
    withheld = last_part.with_suffix(".hold")
    last_part.rename(withheld)
    launch("--stage-fixture", expected=1)
    requests.clear()
    withheld.rename(last_part)
    launch("--stage-fixture")
    assert all(not any(request.endswith(item["name"]) for request in requests) for item in runtime_parts[:-1])
    assert not (state / "current.txt").exists()
    launch()
    current(first)
    wait_for_window_close(first)
    installed = state / "versions" / first
    assert not (installed / "extras").exists()
    env["TATA_FIXTURE_FEATURES"] = "1"
    launch()
    wait_for_window_close(first)
    del env["TATA_FIXTURE_FEATURES"]
    assert list((installed / "extras/mainline-cache/sprites").glob("*.png"))
    assert (installed / "extras/hunt/profile.json").is_file()
    assert journal.with_name("profile.json").is_file()
    assert list((installed / "assets/mainline/tatafish").glob("*.json"))
    assert (installed / "assets/mainline/clashofcritters/lineups.json").is_file()
    latest(second)
    requests.clear()
    launch("--stage-fixture")
    current(first)
    assert all(not any(request.endswith(item["name"]) for request in requests) for item in runtime_parts)
    requests.clear()
    launch()
    current(second)
    wait_for_window_close(second)
    assert not requests
    latest(broken)
    launch("--stage-fixture")
    launch()
    current(second)
    wait_for_window_close(second)
    assert (state / "rejected.txt").read_text() == broken
    assert journal.read_text(encoding="utf-8") == '{"spent":1234}'
    print("Verified Windows bootstrap, signature and part fallback, resume, runtime reuse, lazy resources and rollback.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--zip", type=Path)
    parser.add_argument("--exercise", action="store_true")
    args = parser.parse_args()
    verified = audit(args.directory, args.zip)
    if args.exercise:
        exercise(args.directory.resolve(), verified)
