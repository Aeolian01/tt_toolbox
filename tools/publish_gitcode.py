# SPDX-License-Identifier: GPL-3.0-only
"""Mirror a verified GitHub update release to a public GitCode repository."""
import argparse
from base64 import b64decode, b64encode
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from build_sfx import REPO
from build_update import TEST_BUILD, VERSION


def version_number(tag):
    if not isinstance(tag, str) or not VERSION.fullmatch(tag):
        raise ValueError("无法确认正式热更新版本号。")
    return tuple(map(int, tag[1:].split(".")))


def manifest_data(envelope):
    return json.loads(b64decode(json.loads(envelope)["payload"], validate=True))


def public_index(repo):
    """Read the exact main-branch blob without checkout, credentials or line ending conversion."""
    if not REPO.fullmatch(repo):
        raise ValueError("GitCode 仓库名无效。")
    with TemporaryDirectory() as directory:
        env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
        subprocess.run(["git", "-c", "credential.helper=", "clone", "--quiet", "--bare", "--depth=1",
                        "--single-branch", "--branch=main", "--no-tags", f"https://gitcode.com/{repo}.git", "index.git"],
                       cwd=directory, env=env, check=True, timeout=60)
        return subprocess.check_output(["git", "-C", "index.git", "cat-file", "blob",
                                        "refs/heads/main:tt-update-v2.json"], cwd=directory, env=env, timeout=10)


def github_current(source, version, hashes):
    """Only GitHub's current, byte-identical release can advance the official feed."""
    headers = {"User-Agent": "TataToolbox-Windows", "Cache-Control": "no-cache"}
    if token := os.environ.get("GH_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    request = Request(f"https://api.github.com/repos/{source}/releases/latest", headers=headers)
    with urlopen(request, timeout=25) as response:
        release = json.load(response)
    latest = release["tag_name"]
    if version_number(latest) > version_number(version):
        return False
    if latest != version or release["draft"] or release["prerelease"]:
        raise ValueError("GitHub 最新正式版与待同步版本不一致，请核对后重试同步。")
    published = {asset["name"]: asset.get("digest") for asset in release["assets"]}
    for name, digest in hashes.items():
        if published.get(name) != "sha256:" + digest:
            raise ValueError(f"GitHub 附件缺失或 SHA-256 不匹配 · {name}")
    return True


def publish(directory, version, repo, token, source, *, preview=False, updates_only=False,
            bootstrap=False, test_candidate=False, runtime=False, verified_raw_sha256=""):
    bootstrap_files = {"test-launcher": "tt_toolbox_test.exe", "test-launcher-v2.1": "tt_toolbox_test.exe",
                       "test-launcher-v3": "tt_toolbox_test.exe",
                       "launcher-v2": "tt_toolbox.exe"}
    valid_tag = version in bootstrap_files if bootstrap else (
        re.fullmatch(r"runtime-[0-9a-f]{64}", version) if runtime else VERSION.fullmatch(version))
    if not REPO.fullmatch(repo) or not REPO.fullmatch(source) or not valid_tag or not token:
        raise ValueError("请提供有效的 GitCode 仓库、令牌及版本号。")
    repository = f"https://api.gitcode.com/api/v5/repos/{repo}"
    base = repository + "/releases"
    browser = f"https://gitcode.com/{repo}/releases/download/{version}"
    title = f"塔塔冒险队工具箱 {version}"
    description = f"Windows x64 工具箱启动版及更新分包。\n\n[源码与完整离线包](https://github.com/{source}/releases/tag/{version})"
    if bootstrap:
        title = "塔塔冒险队工具箱 · 固定启动器"
        description = f"下载 {bootstrap_files[version]} 后，继续使用同一个启动器检查更新。"
        preview = True
    elif runtime:
        title = "塔塔冒险队工具箱 · 公共运行库"
        description = "按内容哈希发布的 Windows x64 运行库，供启动器按需下载。"
        preview = True
    elif test_candidate:
        title = f"塔塔冒险队工具箱 · 测试 {version}"
        description = ("候选更新，供本地验收。\n\n"
                       f"[固定测试启动器](https://gitcode.com/{repo}/releases/download/test-launcher-v3/tt_toolbox_test.exe)")
    elif updates_only:
        description = (f"Windows x64 工具箱热更新 {version}。\n\n"
                       f"[下载启动器](https://gitcode.com/{repo}/releases/download/launcher-v2/tt_toolbox.exe)")
    elif preview:
        description = "预发布版，仅用于验证 GitCode 下载和签名。\n\n" + description

    def api(method, suffix="", params=None, payload=None, *, root=base, allow_missing=False):
        query = urlencode({"access_token": token, **(params or {})})
        data = json.dumps(payload).encode() if payload else None
        request = Request(f"{root}{suffix}?{query}", data, method=method, headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=25) as response:
                return json.load(response)
        except HTTPError as error:
            if method == "GET" and (suffix == f"/{version}" or allow_missing) and error.code == 404:
                return None
            raise RuntimeError(f"GitCode 发行版 API 失败，HTTP {error.code}。") from None
        except URLError:
            raise RuntimeError("无法连接 GitCode 发行版 API。") from None

    def build_id(envelope):
        payload = manifest_data(envelope)
        value = payload.get("test_build")
        if value is None:
            return ()
        if not TEST_BUILD.fullmatch(value):
            raise ValueError("测试构建标识无效。")
        return tuple(map(int, value.split(".")))

    def check_official_index(previous, signed):
        latest = api("GET", "/latest", {"type": "latest"}, allow_missing=True)
        if latest is not None and not latest.get("prerelease") and latest.get("release_status") != "pre":
            tag = latest["tag_name"]
            if tag != version and version_number(tag) >= version_number(version):
                raise ValueError("GitCode 最新正式版更高或版本号冲突，拒绝覆盖。")
        if previous is not None and previous != signed:
            tag = manifest_data(previous)["version"]
            if version_number(tag) >= version_number(version):
                raise ValueError("GitCode 索引版本更高或同版清单不同，拒绝覆盖。")

    def read_index(asset):
        path = f"/contents/{asset.name}"
        current = api("GET", path, {"ref": "main"}, root=repository, allow_missing=True)
        previous = b64decode(current["content"]) if current is not None else None
        return current, previous

    def publish_index(asset):
        current, previous = read_index(asset)
        signed = asset.read_bytes()
        if not test_candidate:
            check_official_index(previous, signed)
        if verified_raw_sha256:
            # A user-side raw download can only confirm an already published, unchanged index.
            if not updates_only or previous != signed or sha256(signed).hexdigest() != verified_raw_sha256.lower():
                raise ValueError("本机实测哈希、GitCode 现有清单与签名附件必须全部一致。")
        if previous != signed:
            if test_candidate and previous is not None and build_id(signed) <= build_id(previous):
                raise ValueError("该测试构建已被覆盖，请重新运行测试发布。")
            payload = {"content": b64encode(signed).decode("ascii"), "branch": "main",
                       "message": f"更新工具箱热更清单 {version}",
                       "author[name]": "TataToolbox Release",
                       "author[email]": "tt-toolbox-release@users.noreply.github.com"}
            if current is not None:
                payload["sha"] = current["sha"]
            api("POST" if current is None else "PUT", f"/contents/{asset.name}", payload=payload, root=repository)
        url = f"https://raw.gitcode.com/{repo}/raw/main/{asset.name}"
        deadline = time.monotonic() + 330
        last_status = None
        mismatch = False
        while True:
            request = Request(url, headers={"User-Agent": "TataToolbox-Windows", "Cache-Control": "no-cache"})
            try:
                with urlopen(request, timeout=20) as response:
                    data = response.read(len(signed) + 1)
                if data == signed:
                    return
                mismatch = True
                status = f"content mismatch ({len(data)} bytes)"
            except HTTPError as error:
                # Some hosted runners receive HTTP 418 from raw.gitcode.com only.
                # Never override a content mismatch. Normal official releases still require raw.
                if (test_candidate or verified_raw_sha256) and error.code == 418 and not mismatch:
                    if public_index(repo) != signed:
                        raise ValueError("GitCode 仓库 main 清单与签名附件不符。")
                    print("Raw HTTP 418. Verified signed index via anonymous Git on main.", flush=True)
                    return
                status = f"HTTP {error.code}"
            except URLError as error:
                status = type(error.reason).__name__
            except TimeoutError:
                status = "timeout"
            if last_status != status:
                print(f"GitCode index: {url} - {status}", flush=True)
                last_status = status
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(10, remaining))
        raise RuntimeError("GitCode 静态更新清单未通过匿名下载校验。")

    parts = sorted(directory.glob("tt-*.part"))
    launcher = directory / f"tt_toolbox-exe-{version}.zip"
    manifest = directory / "tt-update.json"
    index = directory / "tt-update-v2.json"
    if bootstrap:
        assets = [directory / bootstrap_files[version]]
    else:
        if not parts or any(not re.fullmatch(r"tt-[0-9a-f]{64}-[0-9]{3}\.part", part.name) for part in parts):
            raise ValueError("缺少发布所需的更新分片。")
        if runtime:
            assets = [*parts, directory / "tt-runtime.json"]
        elif test_candidate:
            signed = index.read_bytes()
            if manifest_data(signed)["version"] != version:
                raise ValueError("测试清单版本号与待发布版本不一致。")
            build = build_id(signed)
            if not build:
                raise ValueError("测试发布缺少构建标识。")
            attachment = directory / f"tt-test-{build[0]}.{build[1]}.json"
            attachment.write_bytes(signed)
            assets = [*parts, attachment]
        elif updates_only:
            manifests = [path for path in (manifest, index) if path.is_file()]
            if not manifests:
                raise ValueError("缺少发布所需的签名清单。")
            assets = [*parts, *manifests]
        else:
            assets = [*parts, launcher, manifest]
    if any(not asset.is_file() for asset in assets):
        raise ValueError("缺少发布所需的启动器或签名清单。")
    if index in assets:
        data = manifest_data(index.read_bytes())
        if data.get("format") != 2 or data.get("version") != version:
            raise ValueError("正式清单格式或版本号与待发布版本不一致。")
    release = api("GET", f"/{version}")
    if release is None:
        release = api("POST", payload={"tag_name": version, "name": title, "body": description, "release_status": "pre"})
    present = {item["name"] for item in release.get("assets", [])}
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
    hashes = {}
    for asset in assets:
        with asset.open("rb") as data:
            expected = file_digest(data, "sha256").digest()
        hashes[asset.name] = expected.hex()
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
    if not test_candidate:
        if index not in assets or not github_current(source, version, hashes):
            print("Verified assets only. GitCode index and latest release unchanged.", flush=True)
            return
    publish_index(index)
    # Raw content may take several minutes to refresh. Check the authoritative refs again.
    _, current = read_index(index)
    if current != index.read_bytes():
        raise ValueError("等待缓存刷新期间清单已变化，停止设置最新版本。")
    if not test_candidate:
        if not github_current(source, version, hashes):
            raise ValueError("等待缓存刷新期间 GitHub 已有更新版本，停止设置最新版本。")
        check_official_index(current, index.read_bytes())
    api("PATCH", f"/{version}", payload={"name": title, "body": description, "release_status": "latest"})
    latest = api("GET", "/latest", {"type": "latest"})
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
    mode.add_argument("--runtime", action="store_true")
    args = parser.parse_args()
    publish(args.directory, args.version, os.environ.get("GITCODE_REPO", ""),
            os.environ.get("GITCODE_TOKEN", ""), os.environ.get("GITHUB_REPOSITORY", ""),
            preview=args.preview, updates_only=args.updates_only, bootstrap=args.bootstrap,
            test_candidate=args.test_candidate, runtime=args.runtime,
            verified_raw_sha256=os.environ.get("VERIFIED_RAW_SHA256", ""))
