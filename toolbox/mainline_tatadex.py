# SPDX-License-Identifier: GPL-3.0-only
"""Read the labelled five-column campaign grids on Tatadex's public stage pages."""
from html.parser import HTMLParser
import re
from urllib.error import HTTPError

from .mainline_guides import Guide, TATADEX, fetch, load_guides, source_board


class TeamParser(HTMLParser):
    def __init__(self, chapter, stage):
        super().__init__()
        self.chapter = chapter
        self.stage = stage
        self.url = f"{TATADEX}/en/campaign/{chapter}-{stage}"
        self.label = f"Team for stage {chapter}-{stage}, top row faces the enemy:"
        self.in_team = False
        self.cells = None
        self.cell = ""
        self.guides = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "div" and attrs.get("role") == "img":
            self.in_team = attrs.get("aria-label", "").startswith(self.label)
        elif self.in_team and tag == "ul" and "grid-cols-5" in attrs.get("class", "").split():
            self.cells = []
        elif self.cells is not None:
            if tag == "li":
                self.cell = attrs.get("class")
                self.cells.append(None if self.cell == "fcell-e" else "")
            elif tag == "img" and self.cell:
                match = re.fullmatch(r"/tatari/([a-z0-9-]+)\.webp(?:\?[^#]*)?", attrs.get("src", ""))
                if self.cell == "fcell" and self.cells[-1] == "" and match:
                    self.cells[-1] = match[1]
                else:
                    self.cells[-1] = ""
                self.cell = "image-seen"

    def handle_endtag(self, tag):
        if tag == "li":
            self.cell = ""
        if tag == "ul" and self.cells is not None:
            board = source_board(self.cells)
            if board:
                self.guides.append(Guide(self.chapter, (self.stage,), "", "", board, self.url))
            self.cells = None
            self.in_team = False
        elif tag == "div" and self.cells is None:
            self.in_team = False


def parse_boss(chapter, stage, content):
    parser = TeamParser(chapter, stage)
    parser.feed(content.decode("utf-8"))
    parser.close()
    return tuple(parser.guides)


def boss_guides(chapter, stage, *, cache_dir=None):
    local = cache_dir / "tatadex" / f"{chapter}-{stage}.html" if cache_dir is not None else None
    try:
        return load_guides(lambda: fetch(f"/en/campaign/{chapter}-{stage}", 1_000_000, origin=TATADEX),
                           lambda data: parse_boss(chapter, stage, data), local)
    except HTTPError as exc:
        if exc.code == 404:
            return ()
        raise
