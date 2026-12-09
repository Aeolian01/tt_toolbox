# SPDX-License-Identifier: GPL-3.0-only
"""Recommend a board from the five visible enemy lanes and the player's verified roster."""
from functools import cache
import json
from pathlib import Path

import cv2
import numpy as np

from .mainline_catalog import BACKUP_POOL, BACKUP_TEMPLATE, CORE_CELLS, backup_candidates_by_row, backup_name
from .mainline_guides import Guide, LANE_GUIDE, Unit


ASSETS = Path(__file__).resolve().parents[1] / "assets" / "mainline"
ELEMENTS = ("Fire", "Grass", "Rock", "Lightning", "Water")
BEATS = dict(zip(ELEMENTS, ELEMENTS[1:] + ELEMENTS[:1]))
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


def edge_candidates(lanes, available, cells, template):
    left, right = cells
    green = template[left]
    choices = {}
    for family in available:
        score, row = best_row(green, family, lanes, cells)
        retained = (row[0] == green) + (row[1] == template[right])
        choices[family] = score, retained, row
    return sorted(choices, key=lambda family: choices[family][:2], reverse=True), choices


def choose_edges(lanes, available, rows, previous_pair, template, *, used_pairs=()):
    front, rear = backup_candidates_by_row(available, rows)
    front, front_rows = edge_candidates(lanes, front, EDGE_ROWS[0], template)
    rear, rear_rows = edge_candidates(lanes, rear, EDGE_ROWS[1], template)

    def rank(pair):
        (wins, losses), kept, _ = front_rows[pair[0]]
        (more_wins, more_losses), more_kept, _ = rear_rows[pair[1]]
        return (wins + more_wins, losses + more_losses, set(pair) != previous_pair, kept + more_kept,
                -available.index(pair[0]), -available.index(pair[1]))

    pairs = []
    for first in front:
        # Use the best allowed partner for this row after excluding any already-used pairs.
        partners = (second for second in rear if second != first and frozenset((first, second)) not in used_pairs)
        second = next(partners, None)
        if second is None:
            continue
        pairs.append((first, second))
        if {first, second} == previous_pair:
            alternate = next(partners, None)
            if alternate is not None:
                pairs.append((first, alternate))
    pair = max(pairs, key=rank, default=None)
    if pair is None:
        return None
    return front_rows[pair[0]][2], rear_rows[pair[1]][2]


def best_backup(chapter, stage, lanes, present, played, previous=None, *, candidates=tuple(BACKUP_POOL),
                rows=None, template=BACKUP_TEMPLATE):
    if not lanes or len(lanes) != 5 or not all(lanes):
        return None
    present = set(present)
    core = {template[cell] for cell in CORE_CELLS}
    available = [family for family in candidates if family in present and family not in core]
    if not core <= present or len(available) < 2:
        return None
    rows = rows or {}
    previous_pair = frozenset(previous or ()) - core - {None}
    edges = choose_edges(lanes, available, rows, previous_pair, template)
    if edges is None:
        return None
    board = list(template)
    for left, right in BLUE_ROWS:
        _, row = best_row(board[left], board[right], lanes, (left, right))
        board[left], board[right] = row
    for (left, right), row in zip(EDGE_ROWS, edges, strict=True):
        board[left], board[right] = row
    if tuple(board) in played:
        alternatives = []
        used_pairs = {frozenset(key) - core - {None} for key in played}
        new_edges = choose_edges(lanes, available, rows, previous_pair, template, used_pairs=used_pairs)
        if new_edges is not None:
            alternative = board.copy()
            for (left, right), row in zip(EDGE_ROWS, new_edges, strict=True):
                alternative[left], alternative[right] = row
            alternatives.append(alternative)
        for left, right in BLUE_ROWS + EDGE_ROWS:
            alternative = board.copy()
            alternative[left], alternative[right] = board[right], board[left]
            if tuple(alternative) in played:
                continue
            alternatives.append(alternative)
        if not alternatives:
            return None

        def rank(alternative):
            scores = [row_score(alternative[left], alternative[right], lanes, (left, right))
                      for left, right in BLUE_ROWS + EDGE_ROWS]
            pair = frozenset(alternative) - core - {None}
            retained = sum(family == template[cell] for cell, family in enumerate(alternative))
            return sum(score[0] for score in scores), sum(score[1] for score in scores), pair != previous_pair, retained

        board = max(alternatives, key=rank)
    pair = [family for family in board if family in available]
    units = tuple(Unit(family, backup_name(family), "") if family else None for family in board)
    return Guide(chapter, (stage,), "", "", units, backup_names=tuple(backup_name(family) for family in pair))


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
