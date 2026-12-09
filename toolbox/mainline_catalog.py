# SPDX-License-Identifier: GPL-3.0-only
"""Family names and candidate settings for the mainline backup formation."""
from functools import cache
import json
from pathlib import Path


BACKUP_CORE = {
    "zappur": "闪电狮", "funglet": "致幻菇", "flameow": "火财喵", "dewgrub": "露水蝶", "dolphie": "漫游海豚",
    "pyropup": "火柴柴", "punchimp": "棍棒吗喽", "ashlarva": "焦焰蝶", "cheerling": "星兔兔",
    "blueflick": "蓝角蝾螈", "droppit": "海兔姬", "manteeny": "兰花螳", "buddi": "啦啦葵",
}
BACKUP_POOL = {
    "frostnip": "冰雪猫王", "sparkit": "艳尾狐", "frugling": "巨果蛙", "voltfawn": "磁角电鹿",
    "gibber": "岩背龟", "sealing": "浪花海狮", "tindercub": "静虎居士", "rubblet": "岩暴龙", "zapuni": "电角兽",
}
# The default board follows the 36-17 template. Cell numbers are zero-based.
BACKUP_TEMPLATE = (
    None, None, "zappur", None, None,
    "manteeny", "pyropup", "funglet", "punchimp", "frostnip",
    "buddi", "ashlarva", "flameow", "cheerling", "frugling",
    None, "blueflick", "dewgrub", "droppit", None,
    None, None, "dolphie", None, None,
)
CORE_CELLS = tuple(cell for cell, family in enumerate(BACKUP_TEMPLATE) if family in BACKUP_CORE)
DEFAULT_BACKUP_CORE = tuple(BACKUP_TEMPLATE[cell] for cell in CORE_CELLS)
FRONT_ROW = 2
REAR_ROW = 3


@cache
def backup_catalog():
    path = Path(__file__).resolve().parents[1] / "assets" / "mainline" / "backup-tatari-names.json"
    return json.loads(path.read_text(encoding="utf-8"))["families"]


def backup_name(family):
    return BACKUP_CORE.get(family) or BACKUP_POOL.get(family) or backup_catalog()[family][-1]


def validate_backup_core(value):
    if (not isinstance(value, (list, tuple)) or len(value) != len(CORE_CELLS)
            or any(not isinstance(family, str) or family not in backup_catalog() for family in value)):
        raise ValueError("请为红、蓝、绿框的 13 个位置选择塔塔。")
    if len(set(value)) != len(CORE_CELLS):
        raise ValueError("红、蓝、绿框中同一只塔塔只能上阵一次。")
    if any(family == "rubblet" and cell // 5 + 1 != FRONT_ROW
           for cell, family in zip(CORE_CELLS, value, strict=True)):
        raise ValueError("岩暴龙只能放在前排第 2 行。")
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
    if family in updated:
        updated[updated.index(family)] = updated[target]
    updated[target] = family
    return validate_backup_core(updated)


def validate_backup_candidates(value, core=DEFAULT_BACKUP_CORE):
    if not isinstance(value, (list, tuple)) or any(not isinstance(family, str) or family not in backup_catalog()
                                                  for family in value):
        raise ValueError("备用名单含有未收录的塔塔或阵容中固定的塔塔。")
    families = [family for family in dict.fromkeys(value) if family not in core]
    if len(families) < 2:
        raise ValueError("请至少选择两只不同的备用塔塔。")
    return families


def backup_row(family, rows):
    return FRONT_ROW if family == "rubblet" else rows.get(family)


def backup_candidates_by_row(candidates, rows):
    front, rear = [], []
    for family in candidates:
        row = backup_row(family, rows)
        if row != REAR_ROW:
            front.append(family)
        if row != FRONT_ROW:
            rear.append(family)
    return front, rear


def validate_backup_rows(candidates, value):
    if not isinstance(value, dict) or any(type(row) is not int or row not in (FRONT_ROW, REAR_ROW)
                                         for row in value.values()):
        raise ValueError("请将备用塔塔设为前排、后排或不限。")
    rows = {family: value[family] for family in candidates if family in value and family != "rubblet"}
    if not all(backup_candidates_by_row(candidates, rows)):
        raise ValueError("备用名单须能在前排和后排各放一只塔塔。")
    return rows


def backup_limit(candidates):
    return len(candidates) // 2
