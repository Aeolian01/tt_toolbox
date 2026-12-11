# SPDX-License-Identifier: GPL-3.0-only
"""Mirror a verified GitHub update release to a public GitCode repository."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from build_sfx import REPO
from build_update import VERSION


def publish(directory, version, repo, token, source, *, preview=False, updates_only=False,
            bootstrap=False, test_candidate=False):
    valid_tag = version == "test-launcher" if bootstrap else VERSION.fullmatch(version)
    if not REPO.fullmatch(repo) or not REPO.fullmatch(source) or not valid_tag or not token:
        raise ValueError("请提供有效的 GitCode 仓库、令牌及版本号。")
    base = f"https://api.gitcode.com/api/v5/repos/{repo}/releases"
    browser = f"https://gitcode.com/{repo}/releases/download/{version}"
    title = f"塔塔冒险队工具箱 {version}"
    description = f"Windows x64 工具箱启动版及更新分包。\n\n[源码与完整离线包](https://github.com/{source}/releases/tag/{version})"
    if bootstrap:
        title = "塔塔冒险队工具箱 · 固定测试启动器"
        description = "首次下载 tt_toolbox_test.exe。后续候选版本继续使用这个启动器从测试仓库检查更新。"
        preview = True
    elif test_candidate:
        title = f"塔塔冒险队工具箱 · 测试 {version}"
        description = ("候选更新，供本地验收。\n\n"
                       f"[固定测试启动器](https://gitcode.com/{repo}/releases/download/test-launcher/tt_toolbox_test.exe)")
    elif updates_only:
        description = (f"Windows x64 工具箱热更新 {version}。\n\n"
                       f"[首次安装和完整离线包](https://github.com/{source}/releases/tag/v2026.12.11.1)")
    elif preview:
        description = "预发布版，仅用于验证 GitCode 下载和签名。\n\n" + description

    def api(method, suffix="", params=None, payload=None):
        query = urlencode({"access_token": token, **(params or {})})
        data = json.dumps(payload).encode() if payload else None
        request = Request(f"{base}{suffix}?{query}", data, method=method, headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=25) as response:
                return json.load(response)
        except HTTPError as error:
            if method == "GET" and suffix == f"/{version}" and error.code == 404:
                return None
            raise RuntimeError(f"GitCode 发行版 API 失败，HTTP {error.code}。") from None
        except URLError:
            raise RuntimeError("无法连接 GitCode 发行版 API。") from None

    parts = sorted(directory.glob("tt-*.part"))
    launcher = directory / f"tt_toolbox-exe-{version}.zip"
    manifest = directory / "tt-update.json"
    if bootstrap:
        assets = [directory / "tt_toolbox_test.exe"]
    else:
        if not parts or any(not re.fullmatch(r"tt-[0-9a-f]{64}-[0-9]{3}\.part", part.name) for part in parts):
            raise ValueError("缺少发布所需的更新分片。")
        assets = [*parts, manifest] if updates_only or test_candidate else [*parts, launcher, manifest]
    if any(not asset.is_file() for asset in assets):
        raise ValueError("缺少发布所需的启动器或签名清单。")
    release = api("GET", f"/{version}")
    if release is None:
        release = api("POST", payload={"tag_name": version, "name": title, "body": description, "release_status": "pre"})
    present = {item["name"] for item in release.get("assets", [])}
    if bootstrap and assets[0].name in present:
        raise ValueError("测试启动器已发布，请继续复用现有 EXE。")
    for asset in assets:
        if asset.name in present:
            continue
        upload = api("GET", f"/{version}/upload_url", {"file_name": asset.name})
        if urlsplit(upload["url"]).scheme != "https":
            raise ValueError("GitCode 返回的上传地址需要 HTTPS。")
        headers = dict(upload["headers"], **{"Content-Length": str(asset.stat().st_size)})
        with asset.open("rb") as data:
            request = Request(upload["url"], data, headers=headers, method="PUT")
            try:
                with urlopen(request, timeout=180):
                    pass
            except (URLError, OSError):
                raise RuntimeError(f"上传 GitCode 附件失败 · {asset.name}") from None

    # Verify the same anonymous URLs the launcher uses before marking the release latest.
    for asset in assets:
        with asset.open("rb") as data:
            expected = file_digest(data, "sha256").digest()
        request = Request(f"{browser}/{asset.name}", headers={"User-Agent": "TataToolbox-Windows"})
        for attempt in range(4):
            try:
                with urlopen(request, timeout=45) as response:
                    actual = file_digest(response, "sha256").digest()
                break
            except URLError:
                if attempt == 3:
                    raise RuntimeError(f"无法匿名下载 GitCode 附件 · {asset.name}") from None
                time.sleep(2)
        if actual != expected:
            raise ValueError(f"GitCode 附件 SHA-256 不匹配 · {asset.name}")
        print(f"Verified GitCode asset: {asset.name}", flush=True)
    if preview:
        release = api("GET", f"/{version}")
        if not release or not (release.get("prerelease") or release.get("release_status") == "pre"):
            raise RuntimeError("GitCode 发行版应保持预发布状态。")
        return
    api("PATCH", f"/{version}", payload={"name": title, "body": description, "release_status": "latest"})
    latest = api("GET", "/latest")
    if latest.get("tag_name") != version:
        raise RuntimeError("GitCode 的最新发行版标签与本次发布不一致。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--version", required=True)
    parser.add_argument("--preview", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--updates-only", action="store_true")
    mode.add_argument("--bootstrap", action="store_true")
    mode.add_argument("--test-candidate", action="store_true")
    args = parser.parse_args()
    publish(args.directory, args.version, os.environ.get("GITCODE_REPO", ""),
            os.environ.get("GITCODE_TOKEN", ""), os.environ.get("GITHUB_REPOSITORY", ""),
            preview=args.preview, updates_only=args.updates_only, bootstrap=args.bootstrap,
            test_candidate=args.test_candidate)
