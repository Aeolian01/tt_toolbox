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
            advantage = enemies.count(BEATS[element]) - sum(BEATS[e] == element for e in enemies)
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
