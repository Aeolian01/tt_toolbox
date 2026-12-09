# SPDX-License-Identifier: GPL-3.0-only
"""Recommend a board from the five visible enemy lanes and the player's verified roster."""
from functools import cache
import json
from pathlib import Path

import cv2
import numpy as np

from .mainline_guides import Guide, LANE_GUIDE, Unit


ASSETS = Path(__file__).resolve().parents[1] / "assets" / "mainline"
ELEMENTS = ("Fire", "Grass", "Rock", "Lightning", "Water")
BEATS = dict(zip(ELEMENTS, ELEMENTS[1:] + ELEMENTS[:1]))

# Family IDs keep the 36-17 template independent of the account's display tier.
BACKUP_TEMPLATE = (
    None, None, "zappur", None, None,
    "manteeny", "pyropup", "funglet", "punchimp", "frostnip",
    "buddi", "ashlarva", "flameow", "cheerling", "frugling",
    None, "blueflick", "dewgrub", "droppit", None,
    None, None, "dolphie", None, None,
)
BACKUP_CORE = {
    "zappur": "闪电狮", "funglet": "致幻菇", "flameow": "火财喵", "dewgrub": "露水蝶", "dolphie": "漫游海豚",
    "pyropup": "火柴柴", "punchimp": "棍棒吗喽", "ashlarva": "焦焰蝶", "cheerling": "星兔兔",
    "blueflick": "蓝角蝾螈", "droppit": "海兔姬", "manteeny": "兰花螳", "buddi": "啦啦葵",
}
BACKUP_POOL = {
    "frostnip": "冰雪猫王", "sparkit": "艳尾狐", "frugling": "巨果蛙", "voltfawn": "磁角电鹿",
    "gibber": "岩背龟", "sealing": "浪花海狮", "tindercub": "静虎居士", "rubblet": "岩暴龙", "zapuni": "电角兽",
}
BLUE_ROWS = ((6, 8), (11, 13), (16, 18))
EDGE_ROWS = ((5, 9), (10, 14))


@cache
def family_roles():
    return json.loads((ASSETS / "tatari-roles.json").read_text(encoding="utf-8"))["families"]


@cache
def badges():
    atlas = cv2.imdecode(np.frombuffer((ASSETS / "enemy-elements.png").read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    return np.hsplit(atlas, len(ELEMENTS))


def enemy_lanes(frame):
    # Stop at the bottom of the white enemy-preview panel, above the player's board.
    edge = np.flatnonzero(np.min(frame[62:310, 77], axis=1) < 195)
    if not len(edge) or edge[0] < 22:
        return None
    bottom = int(edge[0]) + 62
    lanes = []
    for x in (118, 174, 231, 287, 343):
        strip = frame[59:bottom, x - 12:x + 13]
        matches = []
        for element, badge in zip(ELEMENTS, badges(), strict=True):
            scores = cv2.matchTemplate(strip, badge, cv2.TM_CCOEFF_NORMED).max(axis=1)
            matches.extend((float(scores[y]), int(y), element) for y in np.flatnonzero(scores >= .83))
        hits = {}
        for _, y, element in sorted(matches, reverse=True):
            if all(abs(y - other) > 8 for other in hits):
                hits[y] = element
        if not hits:
            return None
        lanes.append(tuple(hits[y] for y in sorted(hits)))
    return tuple(lanes)


def net_advantage(element, enemies):
    return enemies.count(BEATS[element]) - sum(BEATS[enemy] == element for enemy in enemies)


def row_score(left, right, lanes, cells):
    roles = family_roles()
    first = net_advantage(roles[left][0], lanes[cells[0] % 5])
    second = net_advantage(roles[right][0], lanes[cells[1] % 5])
    return (first > 0) + (second > 0), -((first < 0) + (second < 0))


def best_row(left, right, lanes, cells):
    normal = row_score(left, right, lanes, cells)
    swapped = row_score(right, left, lanes, cells)
    if swapped > normal:
        return swapped, (right, left)
    return normal, (left, right)


def edge_candidates(lanes, available, cells):
    left, right = cells
    green = BACKUP_TEMPLATE[left]
    choices = {}
    for family in available:
        if family == "rubblet" and cells != EDGE_ROWS[0]:
            continue
        score, row = best_row(green, family, lanes, cells)
        retained = (row[0] == green) + (row[1] == BACKUP_TEMPLATE[right])
        choices[family] = score, retained, row
    return sorted(choices, key=lambda family: choices[family][:2], reverse=True), choices


def choose_edges(lanes, available, previous_pair):
    front, front_rows = edge_candidates(lanes, available, EDGE_ROWS[0])
    rear, rear_rows = edge_candidates(lanes, available, EDGE_ROWS[1])

    def assignments(first, second):
        if not first or not second:
            return
        if first[0] != second[0]:
            yield first[0], second[0]
        else:
            # Both rows want the same candidate. Compare who can better spare it.
            if len(first) > 1:
                yield first[1], second[0]
            if len(second) > 1:
                yield first[0], second[1]

    def rank(pair):
        (wins, losses), kept, _ = front_rows[pair[0]]
        (more_wins, more_losses), more_kept, _ = rear_rows[pair[1]]
        return (wins + more_wins, losses + more_losses, set(pair) != previous_pair, kept + more_kept,
                -available.index(pair[0]), -available.index(pair[1]))

    pairs = list(assignments(front, rear))
    if previous_pair:
        pairs.extend(assignments([f for f in front if f not in previous_pair], rear))
        pairs.extend(assignments(front, [f for f in rear if f not in previous_pair]))
    first, second = max(pairs, key=rank)
    return front_rows[first][2], rear_rows[second][2]


def best_backup(chapter, stage, lanes, present, played, previous=None):
    if not lanes or len(lanes) != 5 or not all(lanes):
        return None
    present = set(present)
    available = [family for family in BACKUP_POOL if family in present]
    if not BACKUP_CORE.keys() <= present or len(available) < 2:
        return None
    board = list(BACKUP_TEMPLATE)
    for left, right in BLUE_ROWS:
        _, row = best_row(board[left], board[right], lanes, (left, right))
        board[left], board[right] = row
    previous_pair = set(BACKUP_POOL).intersection(previous or ())
    for (left, right), row in zip(EDGE_ROWS, choose_edges(lanes, available, previous_pair), strict=True):
        board[left], board[right] = row
    if tuple(board) in played:
        # With the best pair already used, make the least costly single-row adjustment.
        adjustments = []
        for left, right in BLUE_ROWS + EDGE_ROWS:
            alternative = board.copy()
            alternative[left], alternative[right] = board[right], board[left]
            if tuple(alternative) in played:
                continue
            current = row_score(board[left], board[right], lanes, (left, right))
            swapped = row_score(board[right], board[left], lanes, (left, right))
            delta = swapped[0] - current[0], swapped[1] - current[1]
            adjustments.append((delta, alternative))
        if not adjustments:
            return None
        _, board = max(adjustments, key=lambda item: item[0])
    names = BACKUP_CORE | BACKUP_POOL
    pair = [family for family in board if family in BACKUP_POOL]
    units = tuple(Unit(family, names[family], "") if family else None for family in board)
    return Guide(chapter, (stage,), "", "", units, backup_names=tuple(names[family] for family in pair))


def recommend(chapter, stage, lanes, present):
    roles = family_roles()
    available = set(present).intersection(roles)
    board = [None] * 25

    def place(row, lane, allowed):
        pool = [family for family in available if roles[family][1] in allowed]
        if not pool:
            return False
        enemies = lanes[lane]

        def rank(family):
            element = roles[family][0]
            advantage = net_advantage(element, enemies)
            return -advantage, family

        family = min(pool, key=rank)
        board[row * 5 + lane] = Unit(family, family.capitalize(), "")
        available.remove(family)
        return True

    pressure = sorted(range(5), key=lambda lane: -len(lanes[lane]))
    for lane in pressure:
        if not place(1, lane, {"Tank", "Guardian"}) or not place(3, lane, {"DPS"}):
            return None
    # Keep a healer or support beside the densest group of three neighbouring lanes.
    support_lane = max((2, 1, 3), key=lambda i: sum(len(lane) for lane in lanes[i - 1:i + 2]))
    if not place(2, support_lane, {"Healer"}) and not place(2, support_lane, {"Support"}):
        return None
    for lane in pressure:
        if lane == support_lane:
            continue
        if not place(2, lane, {"DPS", "Specialist"}):
            place(2, lane, {"Healer", "Support", "Guardian", "Tank"})
    if sum(unit is not None for unit in board) < 14:
        return None
    return Guide(chapter, (stage,), "", "", tuple(board), LANE_GUIDE)
