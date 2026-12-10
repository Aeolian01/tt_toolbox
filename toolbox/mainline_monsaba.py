# SPDX-License-Identifier: GPL-3.0-only
"""Read and cache Monsaba's public campaign boards as data."""
from html.parser import HTMLParser
import json
import re
from urllib.parse import urljoin, urlsplit

from .mainline_guides import Guide, MONSABA, fetch, load_guides, source_board


MONSABA_START = 31
PAGE = "/en/wiki/stages"
DATA_PATH = "/wiki/assets/stages-data.js"
CACHE_FILE = "monsaba/stages.json"
EMPTY_CACHE = b"{}\n"
STAGE_CODE = re.compile(r"([1-9][0-9]{0,2})-([1-9][0-9]?)")


class DataScript(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = set()

    def handle_starttag(self, tag, attrs):
        src = dict(attrs).get("src")
        if tag == "script" and src:
            url = urlsplit(urljoin(MONSABA + PAGE, src))
            if url.scheme == "https" and url.netloc == "monsaba.com" and url.path == DATA_PATH:
                self.paths.add(url.path + ("?" + url.query if url.query else ""))


def guides_from_records(records):
    if not isinstance(records, dict):
        raise ValueError("Monsaba 关卡缓存格式无效")
    guides = []
    for code, boards in records.items():
        stage = STAGE_CODE.fullmatch(code)
        if not stage or not isinstance(boards, list):
            continue
        chapter, level = map(int, stage.groups())
        if chapter < MONSABA_START or level > 80:
            continue
        seen = set()
        for cells in boards:
            board = source_board(cells) if isinstance(cells, list) else None
            if board:
                guide = Guide(chapter, (level,), "", "", board, MONSABA + PAGE)
                if guide.key not in seen:
                    seen.add(guide.key)
                    guides.append(guide)
    return tuple(guides)


def parse_monsaba_cache(content):
    return guides_from_records(json.loads(content))


def normalize_monsaba(content):
    script = content.decode("utf-8").strip()
    prefix = "window.STAGE_DATA="
    if not script.startswith(prefix):
        raise ValueError("未找到 Monsaba 关卡数据")
    data = json.loads(script[len(prefix):].removesuffix(";"))
    stages = data.get("stages") if isinstance(data, dict) else None
    if not isinstance(stages, dict):
        raise ValueError("Monsaba 主线数据格式无效")
    records = {}
    for code, teams in stages.items():
        if not STAGE_CODE.fullmatch(code) or not isinstance(teams, list):
            continue
        boards = []
        for team in teams:
            positions = team.get("b") if isinstance(team, dict) else None
            if not isinstance(positions, dict):
                continue
            cells = [None] * 25
            for position, sprite in positions.items():
                if not re.fullmatch(r"(?:[0-9]|1[0-9]|2[0-4])", position) or not isinstance(sprite, str):
                    break
                cells[int(position)] = sprite.replace(":glitter", "-glitter")
            else:
                boards.append(cells)
        if boards:
            records[code] = boards
    # Ship only supported campaign teams, without the site's scripts, images, or other modes.
    return encode_monsaba_cache(guides_from_records(records))


def encode_monsaba_cache(guides):
    valid = {}
    for guide in guides:
        code = f"{guide.chapter}-{guide.stages[0]}"
        valid.setdefault(code, []).append([unit.sprite if unit else None for unit in guide.board])
    return (json.dumps(valid, ensure_ascii=True, separators=(",", ":")) + "\n").encode("utf-8")


def download_monsaba(fetcher=None):
    fetcher = fetch if fetcher is None else fetcher
    parser = DataScript()
    parser.feed(fetcher(PAGE, 1_000_000, origin=MONSABA).decode("utf-8"))
    parser.close()
    if len(parser.paths) != 1:
        raise ValueError("未找到 Monsaba 的主线阵容文件")
    return normalize_monsaba(fetcher(parser.paths.pop(), 5_000_000, origin=MONSABA))


def fetch_monsaba(cache_dir=None):
    local = cache_dir / CACHE_FILE if cache_dir is not None else None
    try:
        guides = load_guides(download_monsaba, parse_monsaba_cache, local)
    except (OSError, ValueError):
        # A deduplicated, empty snapshot is a valid offline result.
        if local is not None and local.is_file() and local.read_bytes() == EMPTY_CACHE:
            return {}
        raise
    index = {}
    for guide in guides:
        index.setdefault((guide.chapter, guide.stages[0]), []).append(guide)
    return index
