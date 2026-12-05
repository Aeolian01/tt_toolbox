# SPDX-License-Identifier: GPL-3.0-only
"""Embed the finished portable ZIP in a Windows x64 GUI launcher."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


def build(archive, version, output):
    if version in {"", ".", ".."} or os.path.isreserved(version) or any(c in version for c in "/\\"):
        raise ValueError("版本号须能作为 Windows 文件夹名称，例如 v2026.12.05.4。")
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    output.parent.mkdir(parents=True, exist_ok=True)
    with archive.open("rb") as payload:
        digest = hashlib.file_digest(payload, "sha256").hexdigest().upper()
    with TemporaryDirectory(dir=output.parent) as folder:
        stage = Path(folder).resolve()
        # Fixed resource filenames keep commas and spaces in the user's paths out of /resource syntax.
        embedded = stage / "payload.zip"
        try:
            os.link(archive, embedded)
        except OSError:
            shutil.copyfile(archive, embedded)
        (stage / "release").write_text(f"{version}\n{digest}\n", encoding="utf-8")
        subprocess.run([str(compiler), "/nologo", "/target:winexe", "/platform:x64", "/optimize+",
                        "/codepage:65001", "/reference:System.IO.Compression.FileSystem.dll",
                        "/reference:System.Windows.Forms.dll", "/resource:payload.zip,payload.zip",
                        "/resource:release,release", "/out:tt_toolbox.exe",
                        str(Path(__file__).resolve().with_name("PortableLauncher.cs"))], cwd=stage, check=True)
        (stage / "tt_toolbox.exe").replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", required=True, type=Path)
    parser.add_argument("--version", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    build(args.zip, args.version, args.output)
