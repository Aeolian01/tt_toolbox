# SPDX-License-Identifier: GPL-3.0-only
"""Refresh the versioned offline snapshot. Run with python -m tools.update_mainline_cache."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import threading
import time
from urllib.error import HTTPError

import cv2

from toolbox.local import ROOT, cache_history, write_bytes
from toolbox.mainline_formation import Portraits, SPRITE_LIMIT
from toolbox.mainline_guides import (MONSABA, REVIEWED, SITE, family_by_sprite, fetch, merge_chapter_guides,
                                      parse_chapter, reviewed_chapter, reviewed_path)
from toolbox.mainline_monsaba import CACHE_FILE, EMPTY_CACHE, PAGE, download_monsaba, encode_monsaba_cache, parse_monsaba_cache


class Index(HTMLParser):
    def __init__(self, pattern):
        super().__init__()
        self.pattern = pattern
        self.entries = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a" and "is-empty" not in (attrs.get("class") or "").split():
            match = re.fullmatch(self.pattern, attrs.get("href") or "")
            if match:
                self.entries.add(tuple(map(int, match.groups())))


class Downloads:
    """Bound request rates and stop hammering an unavailable site."""
    def __init__(self):
        self.lock = threading.Lock()
        self.next_request = {}
        self.failures = {}

    def get(self, origin, download):
        for attempt in range(3):
            with self.lock:
                if self.failures.get(origin, 0) >= 4:
                    raise OSError("连续连接失败，已暂停访问该站点")
                when = max(time.monotonic(), self.next_request.get(origin, 0))
                self.next_request[origin] = when + .25
            time.sleep(max(0, when - time.monotonic()))
            try:
                content = download()
            except OSError as exc:
                if isinstance(exc, HTTPError) and exc.code not in (408, 429) and exc.code < 500:
                    raise
                if attempt == 2:
                    with self.lock:
                        self.failures[origin] = self.failures.get(origin, 0) + 1
                    raise
                time.sleep(2 ** attempt)
            else:
                with self.lock:
                    self.failures[origin] = 0
                return content


def chapter_html(chapter, content):
    guides = parse_chapter(chapter, content.decode("utf-8"))
    if any(unit.sprite not in family_by_sprite() for guide in guides for unit in guide.units):
        raise ValueError("攻略含有未收录的塔塔图标")
    return guides


def chapter_json(chapter, content):
    return reviewed_chapter(chapter, json.loads(content))


def valid_sprite(content):
    if not content or len(content) > SPRITE_LIMIT or not content.startswith(b"\x89PNG\r\n\x1a\n"):
        return False
    try:
        return Portraits.decode(content) is not None
    except cv2.error:
        return False


def stages(guides):
    return {(guide.chapter, stage) for guide in guides for stage in guide.stages}


def deduplicate_monsaba(content, root):
    guides = parse_monsaba_cache(content)
    primary_boards = set()
    for chapter in {guide.chapter for guide in guides}:
        paths = root / "critter-formations" / str(chapter)

        def cached(suffix, parse):
            try:
                return parse(chapter, paths.with_suffix(suffix).read_bytes())
            except (OSError, ValueError, RecursionError):
                return ()

        primary = merge_chapter_guides(cached(".html", chapter_html), cached(".json", chapter_json))
        primary_boards.update((chapter, stage, guide.key) for guide in primary for stage in guide.stages)
    unique = tuple(guide for guide in guides if (guide.chapter, guide.stages[0], guide.key) not in primary_boards)
    return (encode_monsaba_cache(unique) if len(unique) != len(guides) else content, len(guides) - len(unique))


class Refresh:
    def __init__(self, root):
        self.root = root
        self.history = cache_history(root)
        self.downloads = Downloads()
        self.changed = []
        self.kept = []
        self.skipped = []
        self.errors = []
        self.chapters = set()
        self.existing_chapters = set()
        self.monsaba_stages = set()
        self.monsaba_duplicates_removed = 0

    def index(self, origin, path, pattern):
        try:
            content = self.downloads.get(origin, lambda: fetch(path, 1_000_000, origin=origin))
            parser = Index(pattern)
            parser.feed(content.decode("utf-8"))
            parser.close()
            if not parser.entries:
                raise ValueError("目录中未识别到攻略链接")
            return parser.entries
        except (OSError, ValueError) as exc:
            self.kept.append(f"{origin}{path} 目录不可用，按已有文件刷新 ({type(exc).__name__})")
            return set()

    def sources(self):
        files = {f.relative_to(self.root).as_posix() for f in self.root.glob("*/*") if f.is_file()}
        known = files | self.history.keys()
        chapters = {int(m[1]) for name in known
                    if (m := re.fullmatch(r"critter-formations/([1-9]\d{0,2})\.(?:html|json)", name))}
        self.existing_chapters = chapters.copy()
        chapters.update(n for n, in self.index(SITE, "/", r"/chapter/([1-9]\d{0,2})/"))
        for c in sorted(chapters):
            yield (f"critter-formations/{c}.html", SITE, f"/chapter/{c}/", partial(chapter_html, c))
            yield (f"critter-formations/{c}.json", REVIEWED, reviewed_path(c), partial(chapter_json, c))
        yield (CACHE_FILE, MONSABA, PAGE, parse_monsaba_cache)

    def guide(self, source):
        name, origin, path, parse = source
        old = self.root / name
        before = old.read_bytes() if old.is_file() else None
        try:
            previous = parse(before) if before else ()
        except (ValueError, RecursionError):
            previous = ()
        previous_valid = bool(previous) or (name == CACHE_FILE and before == EMPTY_CACHE)
        try:
            limit = 2_000_000 if origin == REVIEWED else 1_000_000
            if origin == MONSABA:
                fresh = download_monsaba(lambda path, limit, *, origin: self.downloads.get(
                    origin, lambda: fetch(path, limit, origin=origin)))
            else:
                fresh = self.downloads.get(origin, lambda: fetch(path, limit, origin=origin))
            guides = parse(fresh)
            if not guides:
                return name, before, None, previous_valid, "没有可用阵容"
            if not stages(previous).issubset(stages(guides)):
                return name, before, None, True, "新数据缺少原有关卡"
            # Ads and site navigation can change on every visit. Compare the actual teams.
            return name, before, before if guides == previous else fresh, previous_valid, ""
        except (OSError, ValueError, RecursionError) as exc:
            reason = f"HTTP {exc.code}" if isinstance(exc, HTTPError) else type(exc).__name__
            return name, before, None, previous_valid, reason

    def record(self, name, before, content, previous_valid):
        versions = self.history.setdefault(name, [])
        if previous_valid:
            old_hash = sha256(before).hexdigest()
            if old_hash not in versions:
                versions.append(old_hash)
        digest = sha256(content).hexdigest()
        if digest in versions:
            versions.remove(digest)
        versions.append(digest)
        if before != content:
            self.changed.append(name)
            write_bytes(self.root / name, content)

    def sprites(self):
        for sprite in sorted(family_by_sprite()):
            name = f"sprites/{sprite}.png"
            local = self.root / name
            before = local.read_bytes() if local.is_file() else None
            if valid_sprite(before):
                self.record(name, before, before, True)
                continue
            try:
                content = self.downloads.get(SITE, lambda: Portraits.download(sprite))
            except (OSError, ValueError):
                content = None
            if not valid_sprite(content):
                self.errors.append(f"{name} 图标无法补齐")
                continue
            self.record(name, before, content, False)

    def run(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            for name, before, data, valid, reason in pool.map(self.guide, self.sources()):
                if data is None:
                    note = f"{name} ({reason})"
                    if valid:
                        self.kept.append(note)
                        data = before
                    elif before is not None or name in self.history:
                        self.errors.append(note)
                        continue
                    else:
                        self.skipped.append(note)
                        continue
                if name == CACHE_FILE:
                    # This source is processed after the Critter Formations files have been recorded.
                    data, self.monsaba_duplicates_removed = deduplicate_monsaba(data, self.root)
                    self.monsaba_stages = stages(parse_monsaba_cache(data))
                else:
                    self.chapters.add(int(Path(name).stem))
                self.record(name, before, data, valid)
        self.sprites()
        if not self.chapters:
            self.errors.append("缺少可用的主线章节攻略")
        if self.errors:
            raise ValueError("必要的离线缓存不完整，停止提交和打包")
        history = self.root.parent / "mainline-cache-history.json"
        content = (json.dumps(self.history, indent=2, sort_keys=True) + "\n").encode()
        if not history.exists() or history.read_bytes() != content:
            write_bytes(history, content)

    @property
    def new_chapters(self):
        return self.chapters - self.existing_chapters

    def summary(self):
        chapters = sorted(self.chapters)
        lines = ["## 主线攻略缓存更新", "",
                 f"- 章节数 {len(chapters)}，最高章节 {max(chapters, default=0)}",
                 "- 新增章节 " + ("、".join(map(str, sorted(self.new_chapters))) or "无"),
                 f"- Monsaba 主线关卡 {len(self.monsaba_stages)} 个",
                 f"- 移除 Monsaba 重复阵容 {self.monsaba_duplicates_removed} 套",
                 f"- 新增或更新攻略文件 {sum(not p.startswith('sprites/') for p in self.changed)} 个",
                 f"- 补齐图标 {sum(p.startswith('sprites/') for p in self.changed)} 张"]
        for title, entries in (("更新文件", self.changed), ("保留已有缓存", self.kept),
                               ("无旧缓存，跳过", self.skipped), ("校验失败", self.errors)):
            if entries:
                lines.extend(["", f"<details><summary>{title}（{len(entries)}）</summary>", "",
                              *(f"- {entry}" for entry in entries), "", "</details>"])
        return "\n".join(lines) + "\n"


if __name__ == "__main__":
    refresh = Refresh(ROOT / "extras/mainline-cache")
    try:
        refresh.run()
    finally:
        report = refresh.summary()
        print(report)
        if "GITHUB_STEP_SUMMARY" in os.environ:
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as output:
                output.write(report)
