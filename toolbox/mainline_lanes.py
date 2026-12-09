# SPDX-License-Identifier: GPL-3.0-only
"""Recommend a board from the five visible enemy lanes and the player's verified roster."""
from functools import cache
from itertools import product
from operator import itemgetter
import json
from pathlib import Path

import cv2
import numpy as np

from .mainline_catalog import (BACKUP_POOL, BACKUP_TEMPLATE, CENTER_CELL, CORE_CELLS, YELLOW_CELLS,
                               backup_name, backup_row, can_fill_yellow)
from .mainline_guides import Guide, LANE_GUIDE, Unit


ASSETS = Path(__file__).resolve().parents[1] / "assets" / "mainline"
ELEMENTS = ("Fire", "Grass", "Rock", "Lightning", "Water")
BEATS = dict(zip(ELEMENTS, ELEMENTS[1:] + ELEMENTS[:1]))
BLUE_ROWS = ((6, 8), (11, 13), (16, 18))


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


def yellow_options(lanes, template, available, rows, previous, limit):
    """Match each family once to five yellow cells, keeping only the best untried options.

    A mask records occupied yellow cells. Processing pinned families first without
    a skip branch guarantees they stay in their row even when a counter is better.
    """
    pinned = {template[c]: c // 5 + 1 for c in YELLOW_CELLS if template[c]}
    empty = (None,) * len(YELLOW_CELLS)
    states = {0: [((0, 0, 0, 0, 0, 0), empty)]}
    roles = family_roles()
    for family in (*pinned, *available):
        required = family in pinned
        row = pinned[family] if required else backup_row(family, rows)
        choices = []
        for index, cell in enumerate(YELLOW_CELLS):
            if row and row != cell // 5 + 1:
                continue
            edge = net_advantage(roles[family][0], lanes[cell % 5])
            specific = not required and row is not None
            choices.append((index, specific, edge > 0, edge < 0, family not in previous,
                            template[cell] == family, cell == CENTER_CELL and specific))
        # Descending masks prevent a newly added family from filling a second cell.
        for mask in sorted(states, reverse=True):
            options = states.pop(mask) if required else states[mask]
            for index, specific, win, loss, fresh, kept, center in choices:
                bit = 1 << index
                if mask & bit:
                    continue
                bucket = states.setdefault(mask | bit, [])
                for (priority, wins, losses, changed, retained, middle), placed in options:
                    rank = (priority + specific, wins + win, losses - loss, changed + fresh,
                            retained + kept, middle + center)
                    bucket.append((rank, placed[:index] + (family,) + placed[index + 1:]))
                bucket.sort(key=itemgetter(0), reverse=True)
                del bucket[limit:]
    return states.get((1 << len(YELLOW_CELLS)) - 1, ())


def best_backup(chapter, stage, lanes, present, played, previous=None, *, candidates=tuple(BACKUP_POOL),
                rows=None, template=BACKUP_TEMPLATE):
    if not lanes or len(lanes) != 5 or not all(lanes):
        return None
    present = set(present)
    required = {template[cell] for cell in CORE_CELLS if template[cell]}
    available = [family for family in dict.fromkeys(candidates) if family in present and family not in required]
    rows = rows or {}
    if not required <= present or not can_fill_yellow(available, rows, template):
        return None
    # Each played board can rule out at most one yellow assignment per blue layout.
    yellow = yellow_options(lanes, template, available, rows, set(previous or ()), len(played) + 1)
    blue = []
    for left, right in BLUE_ROWS:
        pair = (template[left], template[right])
        blue.append([(row_score(*order, lanes, (left, right)), order) for order in (pair, pair[::-1])])

    best_rank = board = None
    for layout in product(*blue):
        base = list(template)
        blue_wins = blue_losses = 0
        for (left, right), ((wins, losses), pair) in zip(BLUE_ROWS, layout, strict=True):
            base[left], base[right] = pair
            blue_wins += wins
            blue_losses += losses
        for (priority, wins, losses, changed, retained, center), picks in yellow:
            for cell, family in zip(YELLOW_CELLS, picks, strict=True):
                base[cell] = family
            if tuple(base) in played:
                continue
            rank = (priority, wins + blue_wins, losses + blue_losses, changed, retained, center)
            if best_rank is None or rank > best_rank:
                best_rank, board = rank, tuple(base)
            break
    if board is None:
        return None
    chosen = [family for family in board if family in available]
    if not chosen:
        # A fully pinned team is still a backup, even without automatic picks.
        chosen = [board[cell] for cell in YELLOW_CELLS]
    units = tuple(Unit(family, backup_name(family), "") if family else None for family in board)
    return Guide(chapter, (stage,), "", "", units, backup_names=tuple(backup_name(family) for family in chosen))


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
