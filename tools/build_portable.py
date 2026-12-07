# SPDX-License-Identifier: GPL-3.0-only
"""Build tt_toolbox.zip from the committed tree and the Windows x64 runtime."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
PREFIX = "tt_toolbox/"
PYTHON_SHA256 = "b26ca4b4ee51e157836049934d2b8eabd55939be296f3130254251b6df96ec2f"
R3_SHA256 = "37d38c56fbe2b5246925340ae1311c5e4dda73e7f17da6e29ad551d18f464ea3"


def check_digest(path, expected):
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {path.name}")


def include_runtime(name):
    if name.startswith(("Lib/site-packages/", "Lib/ensurepip/", "Lib/test/")):
        return False
    return (name.startswith(("Lib/", "DLLs/", "tcl/"))
            or name in {"python.exe", "pythonw.exe", "LICENSE.txt"}
            or "/" not in name and name.endswith(".dll"))


def include_package(relative):
    if relative.parts[0] in {"Scripts", "bin"}:
        return False
    # VideoStream decodes H.264 through PyAV. Vision uses template matching and SIFT.
    if relative.match("cv2/opencv_videoio_ffmpeg*.dll") or relative.match("cv2/data/*.xml"):
        return False
    if relative.match("PIL/_avif.*.pyd"):
        return False
    return not (relative.parts[0] == "numpy" and "tests" in relative.parts)


def seven_zip():
    return shutil.which("7z") or str(Path(os.environ["ProgramFiles"]) / "7-Zip/7z.exe")


def add_calibration(bundle, calibration):
    with ZipFile(calibration) as source:
        for member in source.infolist():
            name = member.filename
            if name != "hunt/profile.json" and not re.fullmatch(r"hunt/templates/[\w-]+\.png", name):
                raise ValueError(f"Unexpected r3 calibration file: {name}")
            bundle.writestr(PREFIX + "extras/" + name, source.read(member))


def build(args):
    if sysconfig.get_platform() != "win-amd64" or sys.version_info[:2] != (3, 13):
        raise SystemExit("Build with Windows x64 Python 3.13.")
    check_digest(args.runtime, PYTHON_SHA256)
    check_digest(args.calibration, R3_SHA256)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as folder:
        stage = Path(folder)
        archive = stage / "tt_toolbox.zip"
        subprocess.run(["git", "archive", "-9", "--format=zip", "--prefix=" + PREFIX,
                        "--output=" + str(archive.resolve()), "HEAD"], cwd=ROOT, check=True)
        with ZipFile(archive, "a", compression=ZIP_DEFLATED, compresslevel=9) as bundle:
            requirements = stage / "requirements.txt"
            requirements.write_bytes(bundle.read(PREFIX + "requirements.txt"))
            packages = stage / "packages"
            index = (["--no-index", "--find-links", str(args.wheels.resolve())] if args.wheels
                     else ["--index-url", "https://pypi.org/simple"])
            subprocess.run([sys.executable, "-I", "-m", "pip", "--isolated", "install",
                            "--disable-pip-version-check", "--only-binary=:all:", "--no-compile",
                            "--target", str(packages), *index, "-r", str(requirements)], check=True)
            runtime = PREFIX + "runtime/"
            with ZipFile(args.runtime) as python:
                for item in python.infolist():
                    if not item.is_dir() and include_runtime(item.filename):
                        bundle.writestr(runtime + item.filename, python.read(item))
            # Paths are relative to python313.dll, even after moving the extracted folder.
            bundle.writestr(runtime + "python313._pth", "..\nLib\nDLLs\nLib/site-packages\n.\n")
            for file in sorted(packages.rglob("*")):
                relative = file.relative_to(packages)
                if file.is_file() and include_package(relative):
                    bundle.write(file, runtime + "Lib/site-packages/" + relative.as_posix())
            add_calibration(bundle, args.calibration)
        if args.compact:
            unpacked = stage / "unpacked"
            with ZipFile(archive) as bundle:
                bundle.extractall(unpacked)
            compact = stage / "tt_toolbox.7z"
            subprocess.run([seven_zip(), "a", "-t7z", "-mx=9", "-md=64m", "-mmt=2", "-ms=on",
                            str(compact.resolve()), PREFIX.rstrip("/")], cwd=unpacked, check=True)
            args.compact.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(compact, args.compact)
        archive.replace(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", required=True, type=Path, help="python-3.13.17-amd64.zip")
    parser.add_argument("--calibration", required=True, type=Path, help="1080x2400 r3 calibration ZIP")
    parser.add_argument("--output", required=True, type=Path, help="destination for the finished ZIP")
    parser.add_argument("--compact", type=Path, help="also create a solid 7z of the same directory")
    parser.add_argument("--wheels", type=Path, help="optional local directory of Windows x64 wheels")
    build(parser.parse_args())
