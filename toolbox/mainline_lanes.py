# SPDX-License-Identifier: GPL-3.0-only
"""Recommend a board from the five visible enemy lanes and the player's verified roster."""
from functools import cache
from itertools import product
from operator import itemgetter
import json
from pathlib import Path

import cv2
import numpy as np

from .mainline_catalog import (BACKUP_POOL, BACKUP_TEMPLATE, CORE_CELLS, YELLOW_CELLS, YELLOW_GROUP_BY_CELL,
                               backup_name, can_fill_yellow)
from .mainline_guides import Guide, Unit


ASSETS = Path(__file__).resolve().parents[1] / "assets" / "mainline"
ELEMENTS = ("Fire", "Grass", "Rock", "Lightning", "Water")
BEATS = dict(zip(ELEMENTS, ELEMENTS[1:] + ELEMENTS[:1]))
BLUE_ROWS = ((11, 13), (16, 18))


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


def matchup_score(element, enemies):
    """Count clean counters, neutral matchups, and mutual counters in priority order."""
    beats_an_enemy = BEATS[element] in enemies
    beaten_by_an_enemy = any(BEATS[enemy] == element for enemy in enemies)
    if beaten_by_an_enemy:
        return 0, 0, int(beats_an_enemy)
    return int(beats_an_enemy), int(not beats_an_enemy), 0


def row_score(left, right, lanes, cells):
    roles = family_roles()
    first = matchup_score(roles[left][0], lanes[cells[0] % 5])
    second = matchup_score(roles[right][0], lanes[cells[1] % 5])
    return tuple(a + b for a, b in zip(first, second, strict=True))


def yellow_options(lanes, template, available, rows, preferred, previous, limit, failed_members, retained_board):
    """Match each family once to the yellow cells, keeping only the best options.

    A mask records occupied yellow cells. Processing pinned families first without
    a skip branch guarantees they stay in their group even when a counter is better.
    """
    pinned = {template[cell]: group for cell, group in YELLOW_GROUP_BY_CELL.items() if template[cell]}
    empty = (None,) * len(YELLOW_CELLS)
    moved_bit = 1 << len(YELLOW_CELLS)
    states = {0: [((0, 0, 0, 0, 0, 0), empty)]}
    roles = family_roles()
    for family in (*pinned, *available):
        required = family in pinned
        group = pinned.get(family, rows.get(family))
        is_preferred = family in preferred
        choices = []
        for index, cell in enumerate(YELLOW_CELLS):
            if group is not None and group != YELLOW_GROUP_BY_CELL[cell]:
                continue
            score = matchup_score(roles[family][0], lanes[cell % 5])
            members = failed_members.get(cell % 5)
            moved = members is not None and family not in members
            kept = members is None and retained_board[cell] == family
            choices.append((index, score, family not in previous, kept, moved))
        # Descending masks prevent a newly added family from filling a second cell.
        for mask in sorted(states, reverse=True):
            options = states.pop(mask) if required else states[mask]
            for index, (win, neutral, mutual), fresh, kept, moved in choices:
                bit = 1 << index
                if mask & bit:
                    continue
                # Keep options that change a failed column separate from those that don't.
                bucket = states.setdefault(mask | bit | (moved_bit if moved else 0), [])
                for (wins, neutrals, mutuals, priority, changed, retained), placed in options:
                    rank = (wins + win, neutrals + neutral, mutuals + mutual,
                            priority + is_preferred, changed + fresh, retained + kept)
                    bucket.append((rank, placed[:index] + (family,) + placed[index + 1:]))
                bucket.sort(key=itemgetter(0), reverse=True)
                del bucket[limit:]
    return states.get(moved_bit - 1, ()), states.get(2 * moved_bit - 1, ())


def best_backup(chapter, stage, lanes, present, played, previous=None, *, candidates=tuple(BACKUP_POOL),
                rows=None, template=BACKUP_TEMPLATE, preferred=(), failed_columns=()):
    if not lanes or len(lanes) != 5 or not all(lanes):
        return None
    present = set(present)
    required = {template[cell] for cell in CORE_CELLS if template[cell]}
    available = [family for family in dict.fromkeys(candidates) if family in present and family not in required]
    rows = rows or {}
    if not required <= present or not can_fill_yellow(available, rows, template):
        return None
    board = None
    previous_units = set(previous or ()) - {None}
    if failed_columns and len(previous_units) == len(CORE_CELLS) and required <= previous_units:
        same_team = [family for family in available if family in previous_units]
        if set(same_team) | required == previous_units and can_fill_yellow(same_team, rows, template):
            failed_members = {column: frozenset(previous[column::5]) for column in failed_columns}
            board = best_backup_board(lanes, played, previous_units, same_team, rows, template, (),
                                      failed_members, previous)
    if board is None:
        board = best_backup_board(lanes, played, previous_units, available, rows, template, preferred, {}, template)
    if board is None:
        return None
    chosen = [family for family in board if family in available]
    if not chosen:
        # A fully pinned team is still a backup, even without automatic picks.
        chosen = [board[cell] for cell in YELLOW_CELLS]
    units = tuple(Unit(family, backup_name(family), "") if family else None for family in board)
    return Guide(chapter, (stage,), "", "", units, backup_names=tuple(backup_name(family) for family in chosen))


def best_backup_board(lanes, played, previous, available, rows, template, preferred, failed_members, retained_board):
    # Each played board can rule out at most one yellow assignment per blue layout.
    yellow, swapped = yellow_options(lanes, template, available, rows, set(preferred).intersection(available),
                                     previous, len(played) + 1, failed_members, retained_board)
    blue = []
    for left, right in BLUE_ROWS:
        pair = (template[left], template[right])
        blue.append([(row_score(*order, lanes, (left, right)), order) for order in (pair, pair[::-1])])

    best_rank = board = None
    for layout in product(*blue):
        base = list(template)
        blue_wins = blue_neutrals = blue_mutuals = 0
        for (left, right), ((wins, neutrals, mutuals), pair) in zip(BLUE_ROWS, layout, strict=True):
            base[left], base[right] = pair
            blue_wins += wins
            blue_neutrals += neutrals
            blue_mutuals += mutuals
        blue_cells = (cell for pair in BLUE_ROWS for cell in pair)
        blue_retained = 0
        blue_swapped = False
        if failed_members:
            for cell in blue_cells:
                members = failed_members.get(cell % 5)
                blue_swapped |= members is not None and base[cell] not in members
                blue_retained += members is None and base[cell] == retained_board[cell]
        options = yellow
        if failed_members:
            options = sorted((*yellow, *swapped), key=itemgetter(0), reverse=True) if blue_swapped else swapped
        for (wins, neutrals, mutuals, priority, changed, retained), picks in options:
            for cell, family in zip(YELLOW_CELLS, picks, strict=True):
                base[cell] = family
            if tuple(base) in played:
                continue
            rank = (wins + blue_wins, neutrals + blue_neutrals, mutuals + blue_mutuals,
                    priority, changed, retained + blue_retained)
            if best_rank is None or rank > best_rank:
                best_rank, board = rank, tuple(base)
            break
    return board
