# SPDX-License-Identifier: GPL-3.0-only
"""Refresh the offline mainline snapshot with `python -m tools.import_clashofcritters`."""
from collections import defaultdict
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from toolbox.mainline_guides import (CLASH_OF_CRITTERS, CLASH_OF_CRITTERS_SNAPSHOT, LINEUP_SIZES, ROOT,
                                     family_by_sprite, fetch, tatafish_chapter)


def import_lineups(payload, supported_families):
    if not isinstance(payload, dict) or not isinstance(payload.get("posts"), list):
        raise ValueError("新站返回的攻略数据缺少 posts 列表。")
    chapters = defaultdict(list)
    for post in payload["posts"]:
        if not isinstance(post, dict):
            continue
        chapter, start, end, images = (post.get(key) for key in ("chapter", "start", "end", "images"))
        if (any(type(number) is not int for number in (chapter, start, end))
                or chapter < 1 or not 1 <= start <= end <= 80 or not isinstance(images, list)):
            continue
        for image in images:
            if (not isinstance(image, dict) or type(image.get("placeable")) is not bool
                    or image.get("needsHuman") is not False or type(image.get("n")) is not int
                    or image["n"] not in LINEUP_SIZES):
                continue
            cells = image.get("cells")
            if not isinstance(cells, list) or len(cells) != 25:
                continue
            board = []
            reviewed = image.get("humanReviewed") is True or str(image.get("f", "")).startswith("manual-")
            for cell in cells:
                if type(cell) is int and cell == 0:
                    board.append(None)
                elif (isinstance(cell, list) and len(cell) >= 4 and isinstance(cell[0], str)
                      and cell[0] in supported_families):
                    board.append(cell[0])
                    reviewed |= cell[3] == "h"
                else:
                    break
            count = len(board) - board.count(None)
            if len(board) != 25 or len(set(board) - {None}) != count:
                continue
            complete = image["placeable"] and count == image["n"]
            one_short = count == 14 and image["n"] == 15
            if not (complete or one_short):
                continue
            chapters[chapter].append(((not reviewed, end - start), (start, end, tuple(board))))

    snapshot = {}
    for chapter, records in sorted(chapters.items()):
        snapshot[chapter] = list(dict.fromkeys(record for _, record in sorted(records, key=lambda item: item[0])))
    if not snapshot:
        raise ValueError("新站未返回可用阵容，保留现有攻略快照。")
    return snapshot


def write_snapshot(path, snapshot):
    chapters = []
    for chapter, records in snapshot.items():
        boards = ",\n".join(f"    {json.dumps(record, separators=(',', ':'))}" for record in records)
        chapters.append(f'  "{chapter}": [\n{boards}\n  ]')
    content = ("{\n" + ",\n".join(chapters) + "\n}\n").encode("utf-8")
    if path.is_file() and path.read_bytes() == content:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    output = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(output.name)
    try:
        with output:
            output.write(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    sprites = family_by_sprite()
    supported = {sprites[path.stem] for path in (ROOT / "extras/mainline-cache/sprites").glob("*.png")
                 if path.stem in sprites}
    snapshot = import_lineups(json.loads(fetch("/collected-lineups.json", 8 * 1024 * 1024,
                                               origin=CLASH_OF_CRITTERS)), supported)
    write_snapshot(CLASH_OF_CRITTERS_SNAPSHOT, snapshot)
    total = added = 0
    for chapter, records in snapshot.items():
        stages = {stage for start, end, _ in records for stage in range(start, end + 1)}
        tatafish_stages = {stage for guide in tatafish_chapter(chapter) for stage in guide.stages}
        total += len(stages)
        added += len(stages - tatafish_stages)
    print(f"已更新新站攻略，覆盖 {len(snapshot)} 章、{total} 关，补齐塔塔鱼未覆盖的 {added} 关。")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"导入失败：{exc}") from exc
