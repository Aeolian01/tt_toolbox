# SPDX-License-Identifier: GPL-3.0-only
"""Prepare, fetch and verify content-addressed Windows runtime releases."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path, PurePosixPath
import re
from shutil import copyfileobj
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile

from build_portable import PYTHON_SHA256
from build_sfx import REPO
from build_update import PART_SIZE, VERSION, component_for, split_component


ROOT = Path(__file__).resolve().parent
RUNTIME_TAG = re.compile(r"runtime-[0-9a-f]{64}\Z")
SEED_COMMIT = "0c30b03340c3ebc8814a6c3816a0c1ab6728f717"
SEED_TAG = "v2026.12.11.1"
TEST_LEGACY = "v2026.12.11.2"
RUNTIME_FILE = "tt-runtime.json"


def inputs_digest(revision="HEAD"):
    source = subprocess.check_output(
        ["git", "rev-parse", f"{revision}:requirements.txt", f"{revision}:vendor"],
        cwd=ROOT, text=True,
    )
    return sha256((PYTHON_SHA256 + "\n" + source).encode("ascii")).hexdigest()


def baseline():
    tag = json.loads((ROOT / "runtime-baseline.json").read_bytes())["release"]
    if not RUNTIME_TAG.fullmatch(tag):
        raise ValueError("运行库基线标签格式无效。")
    return tag


def release_url(provider, repo, tag):
    if not REPO.fullmatch(repo) or not (RUNTIME_TAG.fullmatch(tag) or VERSION.fullmatch(tag)):
        raise ValueError("运行库仓库或标签格式无效。")
    host = "gitcode.com" if provider == "gitcode" else "github.com"
    return f"https://{host}/{repo}/releases/download/{tag}"


def download_asset(base, name, path, limit):
    request = Request(f"{base}/{name}", headers={"User-Agent": "TataToolbox-Windows"})
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with urlopen(request, timeout=75) as source, temporary.open("wb") as target:
            remaining = limit
            while data := source.read(min(remaining + 1, 1024 * 1024)):
                remaining -= len(data)
                if remaining < 0:
                    raise ValueError(f"附件超出预期长度：{name}")
                target.write(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_signed(base, output, name, tag):
    output.mkdir(parents=True, exist_ok=True)
    download_asset(base, name, output / name, 256 * 1024)
    subprocess.run(
        ["pwsh", "-NoProfile", "-File", str(ROOT / "verify_signed_update.ps1"),
         "-Directory", str(output), "-Version", tag, "-FileName", name, "-ManifestOnly"],
        check=True,
    )
    return json.loads((output / "manifest.json").read_bytes())


def descriptor(runtime):
    return {"format": 1, "version": "runtime-" + runtime["sha256"], "inputs": inputs_digest(),
            "runtime": runtime}


def check_descriptor(data, tag):
    runtime = data["runtime"]
    if (data["format"] != 1 or data["version"] != tag or "runtime-" + runtime["sha256"] != tag
            or not RUNTIME_TAG.fullmatch(tag) or data["inputs"] != inputs_digest()):
        raise ValueError("运行库基线与本次构建输入不匹配。请先发布对应的运行库。")
    if not 0 < len(runtime["parts"]) <= 64 or runtime["size"] != sum(p["size"] for p in runtime["parts"]):
        raise ValueError("运行库分片大小或数量无效。")
    for index, part in enumerate(runtime["parts"], 1):
        if (part["name"] != f"tt-{runtime['sha256']}-{index:03d}.part" or not 0 < part["size"] <= PART_SIZE
                or not re.fullmatch(r"[0-9a-f]{64}", part["sha256"])):
            raise ValueError("运行库分片格式无效。")


def runtime_parts(base, output, runtime):
    combined = sha256()
    for part in runtime["parts"]:
        path = output / part["name"]
        download_asset(base, part["name"], path, part["size"])
        data = path.read_bytes()
        if len(data) != part["size"] or sha256(data).hexdigest() != part["sha256"]:
            raise ValueError(f"运行库分片校验失败：{part['name']}")
        combined.update(data)
    if combined.hexdigest() != runtime["sha256"]:
        raise ValueError("运行库整体校验失败。")


def write_manifest(output, data):
    (output / "manifest.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")


def seed(output, repo):
    if inputs_digest() != inputs_digest(SEED_COMMIT):
        raise ValueError("运行库依赖已改变，请构建新运行库。")
    base = release_url("github", repo, SEED_TAG)
    signed = read_signed(base, output, "tt-update.json", SEED_TAG)
    runtime = signed["components"]["runtime"]
    data = descriptor(runtime)
    if data["version"] != baseline():
        raise ValueError("当前运行库基线已经更换。")
    check_descriptor(data, data["version"])
    runtime_parts(base, output, runtime)
    (output / "tt-update.json").unlink()
    write_manifest(output, data)


def build(archive, output):
    output.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as source, TemporaryDirectory(dir=output) as scratch:
        files = []
        for item in sorted(source.infolist(), key=lambda member: member.filename):
            if item.is_dir():
                continue
            relative = PurePosixPath(item.filename).relative_to("tt_toolbox")
            if component_for(relative) == "runtime":
                files.append((relative, item))
        if not files:
            raise ValueError("运行库包为空。")
        runtime = split_component(source, files, output, Path(scratch))
    write_manifest(output, descriptor(runtime))


def fetch(output, provider, repo, parts):
    tag = baseline()
    base = release_url(provider, repo, tag)
    data = read_signed(base, output, RUNTIME_FILE, tag)
    check_descriptor(data, tag)
    if parts:
        runtime_parts(base, output, data["runtime"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("seed", "build", "fetch", "legacy", "tag"))
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--provider", choices=("gitcode", "github"), default="gitcode")
    parser.add_argument("--repo")
    parser.add_argument("--parts", action="store_true")
    args = parser.parse_args()
    if args.command == "seed":
        seed(args.directory, args.repo)
    elif args.command == "build":
        build(args.archive, args.directory)
    elif args.command == "fetch":
        fetch(args.directory, args.provider, args.repo, args.parts)
    elif args.command == "legacy":
        tag = TEST_LEGACY if args.provider == "gitcode" else SEED_TAG
        read_signed(release_url(args.provider, args.repo, tag), args.directory, "tt-update.json", tag)
    else:
        print(baseline() if args.directory is None else json.loads(
            (args.directory / "manifest.json").read_bytes())["version"])
