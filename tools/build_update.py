# SPDX-License-Identifier: GPL-3.0-only
"""Build reproducible update components from the reviewed portable layout."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path, PurePosixPath
import re
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


PART_SIZE = 23 * 1024 * 1024
VERSION = re.compile(r"v[0-9]{1,4}\.[0-9]{1,2}\.[0-9]{1,2}\.[0-9]{1,9}\Z")
TEST_BUILD = re.compile(r"[1-9][0-9]{0,8}\.[1-9][0-9]{0,8}\Z")
COMPONENTS = ("app", "runtime", "mainline", "hunt")


def component_for(path):
    root = path.parts[0]
    if root in {"runtime", "vendor"}:
        return "runtime"
    if path.is_relative_to("extras/hunt"):
        return "hunt"
    if root == "extras" or path.parts[:3] in {("assets", "mainline", "tatafish"),
                                              ("assets", "mainline", "wandongri"),
                                              ("assets", "mainline", "clashofcritters")}:
        return "mainline"
    if root in {"assets", "fisher", "hunt", "rally", "toolbox", "toolbox_app.py",
                "release-notes", "LICENSE", "NOTICE.md", "README.md", "HUNT-CALIBRATION.md"}:
        return "app"
    return None


def split_component(source, members, output, directory):
    archive = directory / "component.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=9) as bundle:
        for relative, member in members:
            # Fixed ZIP metadata keeps an unchanged runtime reusable across builds.
            info = ZipInfo(relative.as_posix())
            info.compress_type = ZIP_DEFLATED
            info.compress_level = 9
            with source.open(member) as origin, bundle.open(info, "w") as target:
                copyfileobj(origin, target)
    with archive.open("rb") as payload:
        digest = file_digest(payload, "sha256").hexdigest()
    parts = []
    with archive.open("rb") as payload:
        while data := payload.read(PART_SIZE):
            name = f"tt-{digest}-{len(parts) + 1:03d}.part"
            (output / name).write_bytes(data)
            parts.append({"name": name, "size": len(data), "sha256": sha256(data).hexdigest()})
    return {"sha256": digest, "size": archive.stat().st_size, "parts": parts}


def build(archive, version, output, runtime_descriptor=None, test_build=None):
    if not VERSION.fullmatch(version):
        raise ValueError("热更新版本号须为 v年.月.日.构建号。")
    if test_build is not None and (runtime_descriptor is None or not TEST_BUILD.fullmatch(test_build)):
        raise ValueError("测试构建标识需要有效编号及独立运行库。")
    output.mkdir(parents=True, exist_ok=True)
    grouped = {name: [] for name in COMPONENTS if name != "runtime" or runtime_descriptor is None}
    with ZipFile(archive) as source, TemporaryDirectory(dir=output) as directory:
        for member in sorted(source.infolist(), key=lambda item: item.filename):
            if member.is_dir():
                continue
            relative = PurePosixPath(member.filename).relative_to("tt_toolbox")
            key = component_for(relative)
            if key in grouped:
                grouped[key].append((relative, member))
        if not all(grouped.values()):
            raise ValueError("完整便携包缺少更新组件。")
        components = {}
        for key in COMPONENTS:
            if key == "runtime" and runtime_descriptor is not None:
                components[key] = runtime_descriptor["runtime"]
            else:
                components[key] = split_component(source, grouped[key], output, Path(directory))
        manifest = {"format": 2 if runtime_descriptor is not None else 1, "version": version,
                    "components": components}
        if test_build is not None:
            manifest["test_build"] = test_build
    (output / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", required=True, type=Path)
    parser.add_argument("--version", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--runtime-descriptor", type=Path)
    parser.add_argument("--test-build")
    args = parser.parse_args()
    runtime = json.loads(args.runtime_descriptor.read_bytes()) if args.runtime_descriptor else None
    build(args.zip, args.version, args.output, runtime, args.test_build)
