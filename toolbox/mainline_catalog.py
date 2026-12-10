# SPDX-License-Identifier: GPL-3.0-only
"""Family names and candidate settings for the mainline backup formation."""
from functools import cache
import json
from pathlib import Path


BACKUP_CORE = {
    "zappur": "闪电狮", "funglet": "致幻菇", "flameow": "火财喵", "dewgrub": "露水蝶", "dolphie": "漫游海豚",
    "pyropup": "火柴柴", "punchimp": "棍棒吗喽", "ashlarva": "焦焰蝶", "cheerling": "星兔兔",
    "blueflick": "蓝角蝾螈", "droppit": "海兔姬", "manteeny": "兰花螳",
}
BACKUP_POOL = {
    "frostnip": "冰雪猫王", "sparkit": "艳尾狐", "frugling": "巨果蛙", "voltfawn": "磁角电鹿",
    "gibber": "岩背龟", "sealing": "浪花海狮", "tindercub": "静虎居士", "rubblet": "岩暴龙", "zapuni": "电角兽",
    "buddi": "啦啦葵",
}
# The saved row values identify the two yellow groups.
FRONT_ROW = 2
REAR_ROW = 3
CENTER_CELL = 12
YELLOW_GROUP_BY_CELL = {
    2: FRONT_ROW, 5: FRONT_ROW, 6: FRONT_ROW, 8: FRONT_ROW, 9: FRONT_ROW,
    10: REAR_ROW, CENTER_CELL: REAR_ROW, 14: REAR_ROW,
}
YELLOW_CELLS = tuple(YELLOW_GROUP_BY_CELL)
BACKUP_TEMPLATE = (
    None, None, "zappur", None, None,
    "manteeny", "pyropup", "funglet", "punchimp", None,
    "flameow", "ashlarva", None, "cheerling", None,
    None, "blueflick", "dewgrub", "droppit", None,
    None, None, "dolphie", None, None,
)
CORE_CELLS = tuple(cell for cell, family in enumerate(BACKUP_TEMPLATE) if family or cell in YELLOW_CELLS)
DEFAULT_BACKUP_CORE = tuple(BACKUP_TEMPLATE[cell] for cell in CORE_CELLS)


@cache
def backup_catalog():
    path = Path(__file__).resolve().parents[1] / "assets" / "mainline" / "backup-tatari-names.json"
    return json.loads(path.read_text(encoding="utf-8"))["families"]


def backup_name(family):
    return BACKUP_CORE.get(family) or BACKUP_POOL.get(family) or backup_catalog()[family][-1]


def validate_backup_core(value):
    if not isinstance(value, (list, tuple)) or len(value) != len(CORE_CELLS):
        raise ValueError("通用阵容的格数不正确。")
    for cell, family in zip(CORE_CELLS, value, strict=True):
        if family is None and cell in YELLOW_CELLS:
            continue
        if not isinstance(family, str) or family not in backup_catalog():
            raise ValueError("红、蓝格必须填入塔塔，只有黄格可以留空。")
    filled = [family for family in value if family is not None]
    if len(set(filled)) != len(filled):
        raise ValueError("同一只塔塔只能上阵一次。")
    return list(value)


def backup_template(core):
    board = list(BACKUP_TEMPLATE)
    for cell, family in zip(CORE_CELLS, core, strict=True):
        board[cell] = family
    return tuple(board)


def replace_backup_core(core, cell, family):
    """Swap occupied slots atomically, including the displaced unit's row check."""
    updated = list(core)
    target = CORE_CELLS.index(cell)
    if family is not None and family in updated:
        updated[updated.index(family)] = updated[target]
    updated[target] = family
    return validate_backup_core(updated)


def migrate_backup(core, candidates, rows):
    """Keep old green picks pinned and preserve other custom slots on both legacy layouts."""
    if not isinstance(core, (list, tuple)) or len(core) not in (12, 13):
        return core, candidates, rows
    if not isinstance(candidates, (list, tuple)) or any(not isinstance(f, str) for f in core):
        raise ValueError("旧版通用阵容格式无效。")
    blanks = (9, 14) if len(core) == 13 else (9, CENTER_CELL, 14)
    board = dict(zip((cell for cell in CORE_CELLS if cell not in blanks), core, strict=True))
    if len(core) == 12:
        return [board.get(cell) for cell in CORE_CELLS], candidates, rows
    released = [board.pop(CENTER_CELL)]
    if board[10] == "buddi" and "flameow" not in board.values():
        released.append("buddi")
        board[10] = "flameow"
    if isinstance(rows, dict):
        rows = {family: row for family, row in rows.items() if family not in released}
    return [board.get(cell) for cell in CORE_CELLS], [*candidates, *released], rows


def validate_backup_candidates(value, core=DEFAULT_BACKUP_CORE):
    if not isinstance(value, (list, tuple)) or any(not isinstance(family, str) or family not in backup_catalog()
                                                  for family in value):
        raise ValueError("备用名单含有未收录的塔塔或阵容中固定的塔塔。")
    families = [family for family in dict.fromkeys(value) if family not in core]
    needed = core.count(None)
    if len(families) < needed:
        raise ValueError(f"还有 {needed} 个黄格留空，缺少 {needed - len(families)} 只候选塔塔。")
    return families


def normalize_backup_priority(candidates, value):
    if not isinstance(value, (list, tuple)):
        return []
    preferred = {family for family in value if isinstance(family, str)}
    return [family for family in candidates if family in preferred]


def backup_candidates_by_row(candidates, rows):
    front, rear = [], []
    for family in candidates:
        row = rows.get(family)
        if row != REAR_ROW:
            front.append(family)
        if row != FRONT_ROW:
            rear.append(family)
    return front, rear


def yellow_vacancies(template):
    return tuple(sum(template[cell] is None and group == row for cell, group in YELLOW_GROUP_BY_CELL.items())
                 for row in (FRONT_ROW, REAR_ROW))


def can_fill_yellow(candidates, rows, template=BACKUP_TEMPLATE):
    front_needed, rear_needed = yellow_vacancies(template)
    front, rear = backup_candidates_by_row(candidates, rows)
    return (len(candidates) >= front_needed + rear_needed
            and len(front) >= front_needed and len(rear) >= rear_needed)


def validate_backup_rows(candidates, value, core=DEFAULT_BACKUP_CORE):
    if not isinstance(value, dict) or any(type(row) is not int or row not in (FRONT_ROW, REAR_ROW)
                                         for row in value.values()):
        raise ValueError("请将备用塔塔设为前排、后排或不限。")
    rows = {family: value[family] for family in candidates if family in value}
    template = backup_template(core)
    if not can_fill_yellow(candidates, rows, template):
        front, rear = yellow_vacancies(template)
        raise ValueError(f"需补前排 {front} 只、后排 {rear} 只，请调整候选排位。")
    return rows


def backup_limit(candidates):
    return max(1, len(candidates) // 2)
