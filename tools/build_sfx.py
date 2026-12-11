# SPDX-License-Identifier: GPL-3.0-only
"""Compile the lightweight Windows x64 update launcher."""
import argparse
from base64 import b64decode
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from xml.etree import ElementTree


REPO = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*/[A-Za-z0-9_-][A-Za-z0-9_.-]*\Z")


def build(public_key, gitcode, github, output, fixture="", *, test_channel=False):
    root = ElementTree.fromstring(public_key)
    if (root.tag != "RSAKeyValue" or [item.tag for item in root] != ["Modulus", "Exponent"]
            or len(b64decode(root.findtext("Modulus"), validate=True)) < 256
            or not b64decode(root.findtext("Exponent"), validate=True)):
        raise ValueError("需要至少 2048 位的 RSA XML 公钥。")
    if not REPO.fullmatch(github) or (gitcode and not REPO.fullmatch(gitcode)):
        raise ValueError("更新仓库须为 owner/repo 格式。")
    if test_channel and not gitcode:
        raise ValueError("测试启动器需要 GitCode 测试仓库。")
    if fixture:
        parsed = urlsplit(fixture)
        if parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or not fixture.endswith("/"):
            raise ValueError("验收源须为本机 HTTP 地址。")
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        stage = Path(folder).resolve()
        (stage / "update-config.json").write_text(
            json.dumps({"key": public_key, "gitcode": gitcode, "github": github if not test_channel else "",
                        "fixture": fixture, "test_channel": test_channel}), encoding="utf-8")
        sources = Path(__file__).resolve().parent
        subprocess.run([str(compiler), "/nologo", "/target:winexe", "/platform:x64", "/optimize+",
                        "/codepage:65001", "/reference:System.IO.Compression.dll",
                        "/reference:System.IO.Compression.FileSystem.dll", "/reference:System.Web.Extensions.dll",
                        "/reference:System.Windows.Forms.dll", "/reference:System.Drawing.dll",
                        "/resource:update-config.json,update-config", "/out:tt_toolbox.exe",
                        *(str(sources / name) for name in ("PortableLauncher.cs", "UpdateFeed.cs", "UpdateStore.cs"))],
                       cwd=stage, check=True)
        (stage / "tt_toolbox.exe").replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-key", default=os.environ.get("UPDATE_PUBLIC_KEY"))
    parser.add_argument("--gitcode-repo", default=os.environ.get("GITCODE_REPO", ""))
    parser.add_argument("--github-repo", default=os.environ.get("GITHUB_REPOSITORY", "Aeolian01/tt_toolbox"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--test-channel", action="store_true")
    args = parser.parse_args()
    if not args.public_key:
        parser.error("请设置 UPDATE_PUBLIC_KEY 或传入 --public-key。")
    build(args.public_key, args.gitcode_repo, args.github_repo, args.output, test_channel=args.test_channel)
