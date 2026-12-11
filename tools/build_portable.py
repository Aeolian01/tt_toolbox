# SPDX-License-Identifier: GPL-3.0-only
"""Build tt_toolbox.zip from the committed tree and the Windows x64 runtime."""
import argparse
import csv
import hashlib
from io import StringIO
from pathlib import Path
from pathlib import PurePosixPath
import re
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
PREFIX = "tt_toolbox/"
PYTHON_SHA256 = "b26ca4b4ee51e157836049934d2b8eabd55939be296f3130254251b6df96ec2f"
R3_SHA256 = "37d38c56fbe2b5246925340ae1311c5e4dda73e7f17da6e29ad551d18f464ea3"
R3_UPDATE_SHA256 = "f19abe6f7996961cfa9f19a059035c67cc69eb45ab2a0fe4cb7a17b077ebbda6"


def check_digest(path, *expected):
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() not in expected:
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


def add_calibration(bundle, calibration):
    with ZipFile(calibration) as source:
        for member in source.infolist():
            name = member.filename.removeprefix("extras/")
            if name != "hunt/profile.json" and not re.fullmatch(r"hunt/templates/[\w-]+\.png", name):
                raise ValueError(f"Unexpected r3 calibration file: {name}")
            bundle.writestr(PREFIX + "extras/" + name, source.read(member))


def package_record(file):
    original = file.read_bytes()
    rows = list(csv.reader(StringIO(original.decode("utf-8"))))

    def shipped(row):
        if not row:
            return True
        sections = PurePosixPath(row[0].replace("\\", "/")).parts
        offset = 0
        while offset < len(sections) and sections[offset] == "..":
            offset += 1
        return not (offset and offset < len(sections) and sections[offset] in {"bin", "Scripts"})

    kept = [row for row in rows if shipped(row)]
    if len(kept) == len(rows):
        return original
    result = StringIO(newline="")
    csv.writer(result, lineterminator="\r\n").writerows(kept)
    return result.getvalue().encode("utf-8")


def add_runtime(bundle, args, stage):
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
    # Paths stay relative to python313.dll.
    bundle.writestr(runtime + "python313._pth", "..\nLib\nDLLs\nLib/site-packages\n.\n")
    for file in sorted(packages.rglob("*")):
        relative = file.relative_to(packages)
        if file.is_file() and include_package(relative):
            name = runtime + "Lib/site-packages/" + relative.as_posix()
            if file.name == "RECORD" and file.parent.name.endswith(".dist-info"):
                bundle.writestr(name, package_record(file))
            else:
                bundle.write(file, name)


def build(args):
    if sysconfig.get_platform() != "win-amd64" or sys.version_info[:2] != (3, 13):
        raise SystemExit("Build with Windows x64 Python 3.13.")
    if not args.without_runtime:
        check_digest(args.runtime, PYTHON_SHA256)
    if not args.runtime_only:
        check_digest(args.calibration, R3_SHA256, R3_UPDATE_SHA256)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as folder:
        stage = Path(folder)
        archive = stage / "tt_toolbox.zip"
        paths = ["requirements.txt", "vendor"] if args.runtime_only else []
        subprocess.run(["git", "archive", "-9", "--format=zip", "--prefix=" + PREFIX,
                        "--output=" + str(archive.resolve()), "HEAD", *paths], cwd=ROOT, check=True)
        with ZipFile(archive, "a", compression=ZIP_DEFLATED, compresslevel=9) as bundle:
            if not args.without_runtime:
                add_runtime(bundle, args, stage)
            if not args.runtime_only:
                add_calibration(bundle, args.calibration)
                if args.version:
                    bundle.writestr(PREFIX + "version.txt", args.version + "\n")
        archive.replace(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, help="python-3.13.17-amd64.zip")
    parser.add_argument("--calibration", type=Path, help="1080x2400 r3 calibration ZIP")
    parser.add_argument("--output", required=True, type=Path, help="destination for the finished ZIP")
    parser.add_argument("--version", help="optional version displayed in the offline toolbox")
    parser.add_argument("--wheels", type=Path, help="optional local directory of Windows x64 wheels")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--without-runtime", action="store_true")
    mode.add_argument("--runtime-only", action="store_true")
    args = parser.parse_args()
    if not args.without_runtime and args.runtime is None:
        parser.error("--runtime is required")
    if not args.runtime_only and args.calibration is None:
        parser.error("--calibration is required")
    if args.version and (args.runtime_only or not re.fullmatch(
            r"v[0-9]{1,4}(?:\.[0-9]{1,2}){2}(?:\.[0-9]{1,9})?", args.version)):
        parser.error("--version must be an application version such as v2026.11.2")
    build(args)
