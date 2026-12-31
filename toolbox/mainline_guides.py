# SPDX-License-Identifier: GPL-3.0-only
"""Read bundled stage formations and map portrait forms to their families."""
from dataclasses import dataclass
from functools import cache
from http.client import HTTPException
import json
from pathlib import Path
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen

from .mainline_catalog import backup_name


ROOT = Path(__file__).resolve().parents[1]
TATAFISH = "https://www.bilibili.com"
TATAFISH_START_CHAPTER = 39
WANDONGRI = "https://www.douyin.com"
WANDONGRI_START_CHAPTER = 56
CLASH_OF_CRITTERS = "https://clashofcritters.cc"
CLASH_OF_CRITTERS_SNAPSHOT = ROOT / "assets/mainline/clashofcritters/lineups.json"
LINEUP_SIZES = (14, 15)
SOURCE_NAMES = {TATAFISH: "塔塔鱼（国服）", WANDONGRI: "万冬日（抖音）", CLASH_OF_CRITTERS: "Clash of Critters"}


@cache
def family_by_sprite():
    path = ROOT / "assets/mainline/tatari-families.json"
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
    if url.startswith(TATAFISH + "/video/"):
        return TATAFISH
    if url.startswith(WANDONGRI + "/video/"):
        return WANDONGRI
    if url.startswith(CLASH_OF_CRITTERS + "/stages/"):
        return CLASH_OF_CRITTERS
    return ""


def source_name(url):
    return SOURCE_NAMES.get(guide_source(url), "")


def source_label(url):
    name = source_name(url)
    if name == SOURCE_NAMES[WANDONGRI]:
        # Show the timestamp even when Douyin opens the clip at the beginning.
        seconds = parse_qs(urlsplit(url).query).get("t", [""])[0]
        if seconds.isdecimal() and len(seconds) <= 4:
            minute, second = divmod(int(seconds), 60)
            name += f" · {minute:02}:{second:02}"
    return f"攻略来源 · {name}" if name else ""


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
        return self.source_url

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


def fetch(path, limit, *, origin):
    request = Request(origin + path, headers={"User-Agent": "TataToolbox/1.0"})
    try:
        with urlopen(request, timeout=5) as response:
            address = urlsplit(response.geturl())
            if address.scheme != "https" or address.netloc != urlsplit(origin).netloc:
                raise URLError("图鉴站返回了其他地址")
            content = response.read(limit + 1)
    except HTTPException as exc:
        raise OSError("图鉴站连接中断") from exc
    if len(content) > limit:
        raise ValueError("图鉴站返回的数据超出大小限制")
    return content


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


def family_board(cells):
    board = source_board(cells)
    if board is None:
        return None
    return tuple(Unit(unit.family, backup_name(unit.family), "") if unit else None for unit in board)


def _video_chapter(chapter, directory, source):
    path = ROOT / "assets/mainline" / directory / f"{chapter}.json"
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
                or not isinstance(cells, list) or not isinstance(url, str) or guide_source(url) != source):
            continue
        board = family_board(cells)
        if board is not None:
            guides.append(Guide(chapter, tuple(stages), f"stage-{chapter}-{min(stages)}", "", board,
                                source_url=url, cached=True))
    return tuple(guides)


@cache
def tatafish_chapter(chapter):
    if chapter < TATAFISH_START_CHAPTER:
        return ()
    return _video_chapter(chapter, "tatafish", TATAFISH)


def tatafish_guides(chapter, stage):
    return tuple(guide for guide in tatafish_chapter(chapter) if stage in guide.stages)


def tatafish_guide(chapter, stage):
    guides = tatafish_guides(chapter, stage)
    return guides[0] if guides else None


@cache
def wandongri_chapter(chapter):
    if chapter < WANDONGRI_START_CHAPTER:
        return ()
    return _video_chapter(chapter, "wandongri", WANDONGRI)


def wandongri_guides(chapter, stage):
    return tuple(guide for guide in wandongri_chapter(chapter) if stage in guide.stages)


@cache
def clashofcritters_snapshot():
    try:
        chapters = json.loads(CLASH_OF_CRITTERS_SNAPSHOT.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return chapters if isinstance(chapters, dict) else {}


def clashofcritters_guides(chapter, stage):
    records = clashofcritters_snapshot().get(str(chapter))
    if not isinstance(records, list):
        return ()
    url = f"{CLASH_OF_CRITTERS}/stages/{chapter}/{stage}/"
    guides = {}
    for record in records:
        if not isinstance(record, list) or len(record) != 3:
            continue
        start, end, cells = record
        if (type(start) is not int or type(end) is not int or not 1 <= start <= stage <= end <= 80
                or not isinstance(cells, list)):
            continue
        board = family_board(cells)
        if board is not None:
            guide = Guide(chapter, tuple(range(start, end + 1)), f"stage-{chapter}-{stage}", "", board,
                          source_url=url, cached=True)
            guides.setdefault(guide.key, guide)
    return tuple(guides.values())
