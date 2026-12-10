# SPDX-License-Identifier: GPL-3.0-only
"""Read Critter Formations pages and bundled Tatafish formations."""
from dataclasses import dataclass, replace
from functools import cache
from http.client import HTTPException
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .local import write_bytes
from .mainline_catalog import backup_name


SITE = "https://critterformations.com"
REVIEWED = "https://raw.githubusercontent.com"
MONSABA = "https://monsaba.com"
TATAFISH = "https://www.bilibili.com"
TATAFISH_START_CHAPTER = 39
MAX_DISTANCE = 5
MAX_RETRIES = 2
LINEUP_SIZES = (14, 15)
SPRITE = re.compile(r"/sprites/([a-z0-9_-]+)\.png")
POSITION = re.compile(r"(.+?) · (T[1-4](?: · Glitter)?) · row ([1-5]), column ([1-5])")
ANCHOR = re.compile(r"stage-\d+-\d+(?:-[a-z0-9-]+)?")


@cache
def family_by_sprite():
    path = Path(__file__).resolve().parents[1] / "assets" / "mainline" / "tatari-families.json"
    families = json.loads(path.read_text(encoding="utf-8"))["families"]
    return {sprite: family for family, variants in families.items() for sprite in variants}


@cache
def sprite_tiers():
    ranks = {}
    tiers = {}
    for sprite, family in family_by_sprite().items():
        if not sprite.endswith("-glitter"):
            ranks[family] = ranks.get(family, 0) + 1
        tiers[sprite] = ranks[family]
    return tiers


def guide_source(url):
    if url.startswith(MONSABA + "/"):
        return MONSABA
    if url.startswith(TATAFISH + "/video/"):
        return TATAFISH
    return SITE


def source_label(url):
    if not url:
        return ""
    name = {SITE: "Critter Formations", MONSABA: "Monsaba", TATAFISH: "塔塔鱼（国服）"}[guide_source(url)]
    return f"攻略来源 · {name}"


@dataclass(frozen=True)
class Unit:
    sprite: str
    name: str
    form: str

    @property
    def family(self):
        families = family_by_sprite()
        return families.get(self.sprite, families.get(self.sprite.removesuffix("-glitter"), self.sprite))


@dataclass(frozen=True)
class Guide:
    chapter: int
    stages: tuple[int, ...]
    anchor: str
    posted_at: str
    board: tuple[Unit | None, ...]
    source_url: str = ""
    cached: bool = False
    backup_names: tuple[str, ...] = ()

    @property
    def url(self):
        if self.backup_names:
            return ""
        return self.source_url or f"{chapter_url(self.chapter)}#{self.anchor}"

    @property
    def key(self):
        return tuple(unit.family if unit else None for unit in self.board)

    @property
    def units(self):
        return tuple(unit for unit in self.board if unit is not None)

    @property
    def matching_sprites(self):
        guide_sprites = {unit.sprite: unit.family for unit in self.units}
        families = set(guide_sprites.values())
        return {sprite: family for sprite, family in family_by_sprite().items()
                if family in families} | guide_sprites


def chapter_url(chapter):
    return f"{SITE}/zh-hant/chapter/{chapter}/"


class ChapterParser(HTMLParser):
    def __init__(self, chapter):
        super().__init__()
        self.chapter = chapter
        self.guides = []
        self.article = None
        self.board = []
        self.occupied = False
        self.valid = True

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = attrs.get("class", "").split()
        if tag == "article" and "stage" in classes:
            self.article = attrs
            self.board = []
            self.occupied = False
            self.valid = True
        if self.article is None:
            return
        if tag == "div" and "cell" in classes:
            if self.occupied:
                self.valid = False
            self.occupied = "occupied" in classes
            self.board.append(None)
        elif tag == "img" and self.occupied:
            self.occupied = False
            sprite = SPRITE.fullmatch(attrs.get("src", ""))
            position = POSITION.fullmatch(attrs.get("alt", ""))
            if not sprite or not position:
                self.valid = False
                return
            name, form, row, column = position.groups()
            if (int(row) - 1) * 5 + int(column) != len(self.board):
                self.valid = False
                return
            self.board[-1] = Unit(sprite[1], name, form)

    def handle_endtag(self, tag):
        if tag != "article" or self.article is None:
            return
        attrs, self.article = self.article, None
        anchor = attrs.get("id", "")
        stages = attrs.get("data-stages", "")
        if (not self.valid or self.occupied or len(self.board) != 25
                or attrs.get("data-chapter") != str(self.chapter)
                or not ANCHOR.fullmatch(anchor) or not anchor.startswith(f"stage-{self.chapter}-")
                or not re.fullmatch(r"[0-9]{1,3}(?:,[0-9]{1,3})*", stages)):
            return
        stages = tuple(map(int, stages.split(",")))
        if not all(1 <= stage <= 999 for stage in stages):
            return
        units = [unit.family for unit in self.board if unit is not None]
        if len(units) not in LINEUP_SIZES or len(set(units)) != len(units):
            return
        self.guides.append(Guide(self.chapter, stages, anchor, attrs.get("data-posted-at", ""), tuple(self.board)))


def fetch(path, limit, *, origin=SITE):
    request = Request(origin + path, headers={"User-Agent": "TataToolbox/1.0"})
    try:
        with urlopen(request, timeout=5) as response:
            address = urlsplit(response.geturl())
            if address.scheme != "https" or address.netloc != urlsplit(origin).netloc:
                raise URLError("攻略站返回了其他地址")
            content = response.read(limit + 1)
    except HTTPException as exc:
        raise OSError("攻略站连接中断") from exc
    if len(content) > limit:
        raise ValueError("攻略站返回的数据超出大小限制")
    return content


def parse_chapter(chapter, html):
    parser = ChapterParser(chapter)
    parser.feed(html)
    parser.close()
    return tuple(parser.guides)


def load_guides(download, parse, cache_file):
    error = None
    try:
        content = download()
        guides = parse(content)
    except (OSError, ValueError) as exc:
        error = exc
        guides = ()
    if guides:
        if cache_file is not None:
            try:
                write_bytes(cache_file, content)
            except OSError:
                pass  # An unwritable cache must not prevent use of a valid live response.
        return guides
    if cache_file is not None:
        try:
            cached = parse(cache_file.read_bytes())
        except (OSError, ValueError):
            cached = ()
        if cached:
            return tuple(replace(guide, cached=True) for guide in cached)
    if error is not None:
        raise error
    return ()


def reviewed_path(chapter):
    return f"/qaz6209031/clash-critters-formations/main/stage-{chapter}/reviewed-formations.json"


def fetch_chapter(chapter, *, cache_dir=None):
    if type(chapter) is not int or not 1 <= chapter <= 999:
        raise ValueError("章节号无效")
    path = reviewed_path(chapter)
    reviewed = cache_dir / "critter-formations" / f"{chapter}.json" if cache_dir is not None else None
    published_page = reviewed.with_suffix(".html") if reviewed is not None else None
    try:
        guides = load_guides(lambda: fetch(path, 2_000_000, origin=REVIEWED),
                             lambda data: reviewed_chapter(chapter, json.loads(data)), reviewed)
    except (OSError, ValueError):
        guides = ()
    # Chapters can mix newer reviewed records with older, HTML-only stage assignments.
    try:
        page = load_guides(lambda: fetch(f"/chapter/{chapter}/", 1_000_000),
                           lambda data: parse_chapter(chapter, data.decode("utf-8")), published_page)
    except (OSError, ValueError):
        if guides:
            return guides
        raise
    return merge_chapter_guides(page, guides)


def merge_chapter_guides(page, guides):
    published = {guide.anchor: guide for guide in page}
    for guide in guides:
        page_guide = published.get(guide.anchor)
        if page_guide is not None:
            if guide.cached and not page_guide.cached:
                continue
            guide = replace(guide, posted_at=page_guide.posted_at)
        published[guide.anchor] = guide
    return tuple(published.values())


def source_board(cells):
    if len(cells) != 25:
        return None
    catalog = family_by_sprite()
    if any(not isinstance(cell, str) or cell not in catalog for cell in cells if cell is not None):
        return None
    families = [catalog[cell] for cell in cells if cell is not None]
    if len(families) not in LINEUP_SIZES or len(set(families)) != len(families):
        return None
    tiers = sprite_tiers()
    return tuple(Unit(cell, cell.removesuffix("-glitter").capitalize(),
                      f"T{tiers[cell]}" + (" · Glitter" if cell.endswith("-glitter") else "")) if cell else None
                 for cell in cells)


@cache
def tatafish_chapter(chapter):
    if chapter < TATAFISH_START_CHAPTER:
        return ()
    path = Path(__file__).resolve().parents[1] / "assets" / "mainline" / "tatafish" / f"{chapter}.json"
    try:
        records = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    if not isinstance(records, list):
        return ()
    guides = []
    for record in records:
        if not isinstance(record, dict):
            continue
        stages, cells, url = (record.get(key) for key in ("stages", "board", "source_url"))
        if (not isinstance(stages, list) or not stages
                or any(type(stage) is not int or not 1 <= stage <= 999 for stage in stages)
                or not isinstance(cells, list) or not isinstance(url, str) or guide_source(url) != TATAFISH):
            continue
        board = source_board(cells)
        if board is not None:
            units = tuple(Unit(unit.family, backup_name(unit.family), "") if unit else None for unit in board)
            guides.append(Guide(chapter, tuple(stages), f"stage-{chapter}-{min(stages)}", "", units,
                                source_url=url, cached=True))
    return tuple(guides)


def reviewed_chapter(chapter, records):
    if not isinstance(records, list):
        return ()
    guides = []
    for record in records:
        if not isinstance(record, dict) or record.get("selected_for_website") is not True or record.get("needs_review"):
            continue
        stages = record.get("website_stage_numbers")
        rows = record.get("board")
        if (not isinstance(stages, list) or not stages or any(type(n) is not int or not 1 <= n <= 999 for n in stages)
                or not isinstance(rows, list) or len(rows) != 5 or any(not isinstance(row, list) or len(row) != 5 for row in rows)):
            continue
        cells = [cell.removesuffix(":glitter") + "-glitter"
                 if isinstance(cell, str) and cell.endswith(":glitter") else cell for row in rows for cell in row]
        board = source_board(cells)
        if board is None:
            continue
        count = sum(u is not None for u in board)
        if record.get("deployed_count", count) != count:
            continue
        anchor = f"stage-{chapter}-{min(stages)}" + ("-alt" if record.get("alternative") else "")
        guides.append(Guide(chapter, tuple(stages), anchor, str(record.get("source_message_id", "")), board))
    return tuple(guides)


def candidates(guides, stage, tried=()):
    boss = stage % 10 == 0
    best = []
    # At equal distance, prefer a full board, then the most recent guide.
    for guide in sorted(guides, key=lambda guide: guide.posted_at, reverse=True):
        distance = min((abs(number - stage) for number in guide.stages if (number % 10 == 0) == boss),
                       default=MAX_DISTANCE + 1)
        if distance <= MAX_DISTANCE and guide.key not in tried:
            best.append((distance, -len(guide.units), guide))
    seen = set()
    for _, _, guide in sorted(best, key=lambda item: item[:2]):
        if guide.key not in seen:
            seen.add(guide.key)
            yield guide
