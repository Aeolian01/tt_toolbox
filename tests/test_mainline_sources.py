# SPDX-License-Identifier: GPL-3.0-only
from dataclasses import replace
from itertools import combinations, permutations, product
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from fisher.vision import read_image
from toolbox.mainline import Runtime
from toolbox.mainline_catalog import (BACKUP_CORE, BACKUP_POOL, CORE_CELLS, DEFAULT_BACKUP_CORE, FRONT_ROW, REAR_ROW,
                                      YELLOW_CELLS, YELLOW_GROUP_BY_CELL, backup_catalog, backup_limit)
from toolbox.mainline_formation import FormationError, Portraits
from toolbox.mainline_guides import (CLASH_OF_CRITTERS, WANDONGRI, clashofcritters_guides, family_by_sprite,
                                     source_board, source_label, tatafish_chapter, tatafish_guide, tatafish_guides,
                                     wandongri_chapter, wandongri_guides)
from toolbox.mainline_lanes import (BACKUP_TEMPLATE, BEATS, best_backup,
                                    enemy_lanes, family_roles, matchup_score)
from toolbox.mainline_vision import Scene
from tools.import_clashofcritters import import_lineups


ASSETS = Path(__file__).with_name("assets")
LANES = (("Lightning",) * 3, ("Rock", "Grass", "Rock"), ("Grass",) * 3,
         ("Grass", "Grass", "Fire"), ("Fire",) * 3)
LANES_36_17 = (("Lightning", "Lightning", "Water"), ("Grass",) * 3, ("Water",) * 3,
               ("Grass",) * 3, ("Grass", "Rock", "Grass"))


class SourceTests(unittest.TestCase):
    def test_board_supports_fourteen_or_fifteen_distinct_families(self):
        families = list(dict.fromkeys(family_by_sprite().values()))
        for count in (14, 15):
            board = families[:count] + [None] * (25 - count)
            self.assertEqual(sum(unit is not None for unit in source_board(board)), count)
        self.assertIsNone(source_board(families[:13] + [None] * 12))
        self.assertIsNone(source_board(["buddi", "solaflora"] + families[10:23] + [None] * 10))

    def test_tatafish_covers_published_stages_with_bundled_portraits(self):
        self.assertEqual(tatafish_chapter(38), ())
        portraits = ASSETS.parents[1] / "extras" / "mainline-cache" / "sprites"
        bundled_families = {family_by_sprite()[path.stem] for path in portraits.glob("*.png")
                            if path.stem in family_by_sprite()}
        extra_boards = {
            56: [70],
            60: [30, 30, 40, 55, 56, 57, 58, 59, 60],
            62: [10, 80],
            63: [31, 32, 33, 34, 50, 60, 80],
            64: [70],
            65: [10],
            67: [50, 60],
            68: [70, 70],
            70: [80],
            71: [50],
        }
        for chapter in range(39, 73):
            with self.subTest(chapter=chapter):
                guides = tatafish_chapter(chapter)
                expected = set(range(1, 81))
                if chapter == 55:
                    # The author confirmed the missing screenshots in the pinned comment.
                    expected.difference_update(range(75, 80))
                self.assertCountEqual((stage for guide in guides for stage in guide.stages),
                                      [*expected, *extra_boards.get(chapter, ())])
                for stage in set(extra_boards.get(chapter, ())):
                    variants = tatafish_guides(chapter, stage)
                    self.assertEqual(len({guide.key for guide in variants}), len(variants))
                self.assertTrue(all(len(guide.board) == 25 and len(guide.units) in (14, 15) and guide.cached
                                    for guide in guides))
                self.assertLessEqual({unit.family for guide in guides for unit in guide.units}, bundled_families)
        guides = tatafish_chapter(39)
        first = guides[0]
        self.assertEqual(first.stages, (1, 2, 3, 4))
        self.assertEqual(first.key[:5], ("maskfry", None, "manteeny", "zappur", "pyropup"))
        self.assertEqual(first.key[15:20], (None, "buddi", None, None, None))
        self.assertIn("塔塔鱼（国服）", source_label(first.url))
        self.assertIn((20, 21, 22, 23, 24), [guide.stages for guide in guides])

    def test_tatafish_42_5_to_9_uses_grass_beetle_at_row_two_column_four(self):
        guide = next(guide for guide in tatafish_chapter(42) if 8 in guide.stages)
        self.assertEqual(guide.stages, (5, 6, 7, 8, 9))
        self.assertEqual(guide.key, (
            None, None, None, None, None,
            None, None, "zappur", "goonbug", None,
            "manteeny", "cheerling", "pyropup", "ashlarva", "punchimp",
            "sparkit", "gibber", "funglet", "buddi", "taptail",
            None, "droppit", "dewgrub", "blueflick", None,
        ))
        self.assertEqual(guide.matching_sprites["donscarab"], "goonbug")
        self.assertNotIn("pandarrior", guide.matching_sprites)

    def test_tatafish_46_80_keeps_fire_toad_and_fox_in_their_own_cells(self):
        guide = next(guide for guide in tatafish_chapter(46) if 80 in guide.stages)
        self.assertEqual(guide.key[6], "poakie")
        self.assertEqual(guide.key[14], "sparkit")
        self.assertEqual(guide.matching_sprites["lickflicker"], "poakie")
        self.assertEqual(guide.matching_sprites["flarevix"], "sparkit")

    def test_tatafish_chapters_54_to_56_keep_video_ranges_and_distinct_units(self):
        guide = tatafish_guide(54, 10)
        self.assertEqual(guide.stages, (10, 11, 12, 13, 14))
        self.assertEqual(guide.key[5:10], (None, "zappur", "poakie", "manteeny", "pyropup"))
        self.assertEqual(guide.url, "https://www.bilibili.com/video/BV1ZZyAzKEf5/?t=11")
        self.assertEqual(tatafish_guide(54, 35).key[3], "ringtail")
        self.assertEqual(tatafish_guide(55, 25).key[2], "zapuni")
        self.assertEqual(tatafish_guide(55, 80).stages, (80,))
        self.assertEqual(tatafish_guide(56, 40).url, "https://www.bilibili.com/video/BV1hECCzwEcf/?t=33")

    def test_tatafish_video_ranges_and_variants_through_chapter_63(self):
        self.assertEqual(tatafish_guide(56, 41).stages, (41, 42, 43, 44))
        self.assertEqual(tatafish_guide(58, 30).stages, (30, 31, 32, 33, 34))
        self.assertEqual(tatafish_guide(60, 50).key[11], "wobbler")
        self.assertEqual([g.stages for g in tatafish_guides(60, 60)], [(60, 61, 62, 63, 64), (60,)])
        self.assertEqual(tatafish_guides(60, 61), (tatafish_guide(60, 60),))
        self.assertEqual(tatafish_guide(62, 70).key[12], "zaplet")
        first, second = tatafish_guides(63, 80)
        self.assertEqual(first.url, "https://www.bilibili.com/video/BV1VU2jzqEKu/?t=80")
        self.assertEqual(second.url, "https://www.bilibili.com/video/BV1VU2jzqEKu/?t=83")
        self.assertEqual(second.key[5:10], (None, "cheerling", "kittazap", "ashlarva", "punchimp"))

    def test_tatafish_chapters_64_to_72_keep_video_ranges_and_variants(self):
        self.assertEqual(tatafish_guide(64, 1).url, "https://www.bilibili.com/video/BV1G528zME8k/?t=6")
        # At 1:02 the author recommends trying the 71-74 board if the first board fails.
        first, second = tatafish_guides(64, 70)
        self.assertEqual(first.stages, (70,))
        self.assertEqual(tatafish_guides(64, 71), (second,))
        self.assertEqual(tatafish_guide(65, 30).stages, (30, 31, 32, 33, 34))
        self.assertEqual(tatafish_guide(66, 70).stages, (70, 71, 72, 73, 74))
        self.assertEqual(tatafish_guide(67, 5).stages, (5, 6, 7, 8, 9))
        self.assertEqual([(g.key[8], g.key[11]) for g in tatafish_guides(67, 50)],
                         [("zapup", "wobbler"), ("cavyzap", "voltfawn")])
        self.assertEqual(tatafish_guide(68, 40).stages, (40, 41, 42, 43, 44))
        self.assertEqual(tatafish_guide(70, 10).stages, (10, 11, 12, 13, 14))
        self.assertEqual([g.key[7] for g in tatafish_guides(71, 50)], ["funglet", "zapup"])
        last, = tatafish_guides(72, 80)
        self.assertEqual(last.url, "https://www.bilibili.com/video/BV1Ba2vzcENy/?t=70")
        self.assertEqual(last.key[15:20], ("buddi", "humbug", "funglet", "cheerling", "taptail"))

    def test_wandongri_covers_every_stage_from_56_to_73_with_bundled_portraits(self):
        self.assertEqual(wandongri_chapter(55), ())
        portraits = ASSETS.parents[1] / "extras" / "mainline-cache" / "sprites"
        bundled = {family_by_sprite()[p.stem] for p in portraits.glob("*.png") if p.stem in family_by_sprite()}
        extras = {60: [60], 68: [70, 80], 71: [30]}
        for chapter in range(56, 74):
            with self.subTest(chapter=chapter):
                guides = wandongri_chapter(chapter)
                self.assertCountEqual((stage for guide in guides for stage in guide.stages),
                                      [*range(1, 81), *extras.get(chapter, ())])
                self.assertTrue(all(g.cached and len(g.units) == 15 for g in guides))
                self.assertLessEqual({u.family for g in guides for u in g.units}, bundled)
                for stage in extras.get(chapter, ()):
                    first, second = wandongri_guides(chapter, stage)
                    self.assertEqual(first.stages, (stage,))
                    self.assertEqual(second.stages, (stage,))
                    self.assertNotEqual(first.key, second.key)

    def test_wandongri_video_endpoints_and_corrected_chapter_title(self):
        first, = wandongri_guides(56, 1)
        self.assertEqual(first.stages, (1, 2, 3, 4))
        self.assertEqual(first.key[5:10], ("cribbler", "punchimp", "zappur", None, "voltkit"))
        self.assertEqual(first.url, f"{WANDONGRI}/video/7715413930629981093?t=1")
        # The video title repeats 61-1 to 61-40, but the game screen shows chapter 62.
        self.assertEqual(wandongri_guides(62, 1)[0].url, f"{WANDONGRI}/video/7716950738299948537?t=1")
        last, = wandongri_guides(73, 80)
        self.assertEqual(last.url, f"{WANDONGRI}/video/7723961880507682673?t=30")
        self.assertEqual(source_label(last.url), "攻略来源 · 万冬日（抖音） · 00:30")
        self.assertEqual(last.key[10:15], ("flameow", "buddi", "sparkit", "punchimp", None))

    def test_wandongri_special_stage_captions_and_boss_variants(self):
        self.assertEqual(wandongri_guides(67, 31)[0].stages, (31, 32, 33))
        self.assertEqual(wandongri_guides(67, 34)[0].stages, (34,))
        self.assertEqual(wandongri_guides(68, 65)[0].stages, (65, 66, 67))
        for stage in (68, 69):
            self.assertEqual(wandongri_guides(68, stage)[0].stages, (stage,))
        self.assertNotEqual(wandongri_guides(68, 68)[0].key, wandongri_guides(68, 69)[0].key)
        for chapter, stage in ((60, 60), (68, 70)):
            first, second = wandongri_guides(chapter, stage)
            self.assertIn("frostnip", first.key)
            self.assertNotIn("frostnip", second.key)
            self.assertIn("maskfry", second.key)
        self.assertEqual([g.key[7] for g in wandongri_guides(71, 30)], ["budboo", "manteeny"])

    def test_clashofcritters_54_10_preserves_published_slots_and_exact_stage_link(self):
        guide = clashofcritters_guides(54, 10)[0]
        self.assertEqual(guide.stages, (10,))
        self.assertEqual(guide.key, (
            None, None, None, None, None,
            "zappur", "voltkit", "pyropup", "manteeny", None,
            "zapuni", "cheerling", "funglet", "ashlarva", "voltfawn",
            "taptail", "frostnip", "droppit", "dewgrub", "blueflick",
            None, None, None, None, "buddi",
        ))
        ranged = next(guide for guide in clashofcritters_guides(54, 2) if guide.stages == (1, 2, 3, 4))
        self.assertEqual(ranged.url, f"{CLASH_OF_CRITTERS}/stages/54/2/")
        self.assertTrue(guide.cached)
        self.assertIn("Clash of Critters", source_label(guide.url))

    def test_clashofcritters_import_filters_invalid_boards_and_preserves_priority(self):
        families = list(dict.fromkeys(family_by_sprite().values()))[:15]

        def image(offset, **flags):
            board = [[family, 1, 1, "l"] for family in families]
            return {"n": 15, "placeable": True, "needsHuman": False,
                    "cells": [0] * offset + board + [0] * (10 - offset), **flags}

        unknown = image(5)
        unknown["cells"][5] = ["unsupported", 1, 1, "l"]
        duplicate = image(5)
        duplicate["cells"][5] = duplicate["cells"][6]
        one_short = image(5, placeable=False)
        one_short["cells"][19] = 0
        incomplete = image(6, placeable=False)
        incomplete["cells"][6:8] = [0, 0]
        unread = image(7, placeable=False)
        unread["cells"][7] = [None, None, 0, "a"]
        payload = {"posts": [
            {"chapter": 54, "start": 5, "end": 9, "images": [image(0), image(1, humanReviewed=True)]},
            {"chapter": 54, "start": 7, "end": 7, "images": [image(2), image(3), image(2), unknown,
                                                               duplicate, one_short, incomplete, unread,
                                                               image(4, needsHuman=True), image(5, placeable=False),
                                                               image(6, n=13)]},
        ]}
        records = import_lineups(payload, set(families))[54]
        self.assertEqual([(start, end, board.index(families[0]), 25 - board.count(None))
                          for start, end, board in records],
                         [(5, 9, 1, 15), (7, 7, 2, 15), (7, 7, 3, 15), (7, 7, 5, 14), (5, 9, 0, 15)])

    def test_portrait_cache_is_read_after_restart_without_network(self):
        frame = np.random.default_rng(13).integers(0, 256, (96, 96, 4), dtype=np.uint8)
        frame[:, :, 3] = 255
        ok, png = cv2.imencode(".png", frame)
        self.assertTrue(ok)
        with TemporaryDirectory() as directory:
            cache_dir = Path(directory)
            with patch.object(Portraits, "download", return_value=png.tobytes()) as download:
                Portraits(cache_dir).load(("bubbit",))
                download.assert_called_once_with("bubbit")
            restarted = Portraits(cache_dir)
            with patch.object(Portraits, "download", side_effect=OSError("offline")) as download:
                restarted.load(("bubbit", "absent"), cached_only=True)
                download.assert_not_called()
            self.assertIsNotNone(restarted.references["bubbit"][1])
            self.assertNotIn("absent", restarted.references)

    def test_all_five_lanes_required_and_board_icons_excluded(self):
        frame = read_image(ASSETS / "mainline-formation.jpg")
        self.assertEqual(enemy_lanes(frame), LANES)
        frame[:, 275:300] = 255
        self.assertIsNone(enemy_lanes(frame))
        self.assertIsNone(enemy_lanes(np.zeros_like(frame)))

class BackupTests(unittest.TestCase):
    def test_custom_candidate_catalog_matches_roles_and_bundled_portraits(self):
        catalog = backup_catalog()
        sprites = family_by_sprite()
        self.assertEqual(catalog.keys(), family_roles().keys())
        self.assertLessEqual(catalog.keys(), set(sprites.values()))
        icon_dir = ASSETS.parent.parent / "extras" / "mainline-cache" / "sprites"
        for sprite, family in sprites.items():
            if family in catalog:
                self.assertTrue((icon_dir / f"{sprite}.png").is_file(), sprite)

    def test_every_candidate_trio_keeps_fixed_slots_and_group_members(self):
        for available in combinations(BACKUP_POOL, 3):
            roster = BACKUP_CORE.keys() | set(available)
            board = best_backup(36, 17, LANES, roster, set()).key
            self.assertEqual((board[7], board[17], board[22]), ("funglet", "dewgrub", "dolphie"))
            self.assertEqual({board[11], board[13]}, {"ashlarva", "cheerling"})
            self.assertEqual({board[16], board[18]}, {"blueflick", "droppit"})
            self.assertLessEqual({"zappur", "manteeny", "pyropup", "punchimp"},
                                 {board[cell] for cell in (2, 5, 6, 8, 9)})
            self.assertIn("flameow", (board[10], board[12], board[14]))
            self.assertEqual(set(board) - {None}, roster)
            self.assertEqual(board.count(None), 10)
            self.assertEqual(len(set(board) - {None}), 15)

    def test_blue_rows_still_pick_the_better_of_each_pair(self):
        changed = (LANES_36_17[0], ("Water",), LANES_36_17[2], ("Fire",), LANES_36_17[4])
        guide = best_backup(36, 17, changed, family_roles(), set())
        self.assertEqual(guide.key[11:14:2], ("cheerling", "ashlarva"))
        self.assertEqual(guide.key[16:19:2], ("blueflick", "droppit"))

    def test_blue_swap_prefers_neutral_over_mutual_with_equal_counters(self):
        lanes = (LANES[0], ("Grass",), LANES[2], ("Fire", "Grass", "Lightning"), LANES[4])
        guide = best_backup(36, 17, lanes, family_roles(), set())
        self.assertEqual(guide.key[16:19:2], ("droppit", "blueflick"))

    def test_candidate_conflict_keeps_the_only_front_option_for_the_front(self):
        roster = BACKUP_CORE.keys() | {"frostnip", "sparkit", "buddi"}
        first = best_backup(36, 17, LANES_36_17, family_roles(), set())
        guide = best_backup(36, 17, LANES_36_17, roster, {first.key}, first.key,
                            rows={"sparkit": 3, "buddi": 3})
        self.assertEqual(YELLOW_GROUP_BY_CELL[guide.key.index("frostnip")], FRONT_ROW)
        self.assertIn(guide.key[12], ("sparkit", "buddi"))

    def test_yellow_counters_swap_across_front_rows_and_keep_rear_picks(self):
        lanes = tuple((element,) for element in ("Water", "Grass", "Rock", "Lightning", "Fire"))
        choices = ("frostnip", "rubblet", "sparkit")
        roster = BACKUP_CORE.keys() | set(choices)
        rows = {"frostnip": FRONT_ROW, "rubblet": REAR_ROW, "sparkit": REAR_ROW}
        board = best_backup(36, 17, lanes, roster, set(), candidates=choices, rows=rows).key
        self.assertEqual((board[2], board[5]), ("manteeny", "zappur"))
        self.assertEqual(board[9], "frostnip")
        self.assertEqual(set(board[10:15:2]), {"flameow", "rubblet", "sparkit"})

    def test_unrestricted_counters_win_over_row_specific_candidates_in_both_rows(self):
        lanes = (("Water",),) * 5
        choices = ("frostnip", "sparkit", "buddi", "fluffle", "voltfawn", "zapuni")
        rows = {"sparkit": 3, "buddi": 3, "frostnip": 2}
        played = set()
        for _ in range(2):
            guide = best_backup(36, 17, lanes, family_roles(), played, candidates=choices, rows=rows,
                                preferred=("frostnip", "sparkit", "buddi"))
            self.assertEqual(set(guide.key) - set(BACKUP_CORE) - {None}, {"fluffle", "voltfawn", "zapuni"})
            self.assertNotIn(guide.key, played)
            played.add(guide.key)
        guide = best_backup(36, 17, (("Fire",),) * 5, family_roles(), set(), candidates=choices, rows=rows)
        self.assertEqual(YELLOW_GROUP_BY_CELL[guide.key.index("frostnip")], FRONT_ROW)
        guide = best_backup(36, 17, (("Grass",),) * 5, family_roles(), set(), candidates=choices, rows=rows)
        self.assertEqual(YELLOW_GROUP_BY_CELL[guide.key.index("sparkit")], REAR_ROW)

    def test_priority_breaks_equal_matchups_on_first_pick_and_retry(self):
        lanes = (tuple(BEATS),) * 5
        roster = family_roles()
        baseline = best_backup(36, 17, lanes, roster, set())
        self.assertNotIn("buddi", baseline.key)
        self.assertEqual(best_backup(36, 17, lanes, roster, set(), preferred=()).key, baseline.key)
        preferred = ("zapuni", "buddi")
        rows = {"zapuni": FRONT_ROW, "buddi": REAR_ROW}
        first = best_backup(36, 17, lanes, roster, set(), preferred=preferred, rows=rows)
        retry = best_backup(36, 17, lanes, roster, {first.key}, first.key, preferred=preferred, rows=rows)
        self.assertNotEqual(retry.key, first.key)
        for guide in (first, retry):
            for family, group in rows.items():
                self.assertEqual(YELLOW_GROUP_BY_CELL[guide.key.index(family)], group)

    def test_priority_cannot_override_losses_roster_or_allowed_group(self):
        roster = set(family_roles())
        choices = ("frostnip", "sparkit", "buddi", "frugling")
        guide = best_backup(36, 17, (("Water",),) * 5, roster, set(), candidates=choices, preferred=("sparkit",))
        self.assertNotIn("sparkit", guide.key)

        template = list(BACKUP_TEMPLATE)
        template[12], template[14] = "voltfawn", "sealing"
        guide = best_backup(36, 17, (tuple(BEATS),) * 5, roster - {"zapuni"}, set(), template=template,
                            preferred=("zapuni", "buddi"), rows={"buddi": REAR_ROW})
        self.assertIsNotNone(guide)
        self.assertNotIn("zapuni", guide.key)
        self.assertNotIn("buddi", guide.key)

    def test_equal_matchups_do_not_award_a_row_or_center_bonus(self):
        lanes = (tuple(BEATS),) * 5
        choices = ("frostnip", "sparkit", "frugling", "voltfawn", "gibber", "buddi")
        baseline = best_backup(36, 17, lanes, family_roles(), set(), candidates=choices)
        rows = {"voltfawn": 2, "gibber": 3, "buddi": 3}
        restricted = best_backup(36, 17, lanes, family_roles(), set(), candidates=choices, rows=rows)
        self.assertEqual(restricted.key, baseline.key)

    def test_yellow_pin_patterns_respect_group_membership_and_missing_units(self):
        picks = ("zappur", "manteeny", "pyropup", "punchimp", "sparkit", "flameow", "rubblet", "voltfawn")
        for mask in (0, 1, 0b10101010, 0b01010101, (1 << len(YELLOW_CELLS)) - 1):
            with self.subTest(mask=mask):
                template = list(BACKUP_TEMPLATE)
                available = []
                for i, (cell, family) in enumerate(zip(YELLOW_CELLS, picks, strict=True)):
                    template[cell] = family if mask & (1 << i) else None
                    if not template[cell]:
                        available.append(family)
                options = dict(template=template, candidates=available,
                               rows={f: YELLOW_GROUP_BY_CELL[c] for c, f in zip(YELLOW_CELLS, picks) if f in available})
                guide = best_backup(36, 17, LANES, family_roles(), set(), **options)
                self.assertTrue(guide.backup_names)
                self.assertEqual(len(set(guide.key) - {None}), 15)
                self.assertEqual({guide.key[c] for c in (2, 5, 6, 8, 9)}, set(picks[:5]))
                self.assertEqual({guide.key[c] for c in (10, 12, 14)}, set(picks[5:]))
                self.assertIsNone(best_backup(36, 17, LANES, set(family_roles()) - {"flameow"}, set(), **options))

    def test_pinned_yellow_units_can_rotate_through_all_three_rear_positions(self):
        template = list(BACKUP_TEMPLATE)
        template[9], template[12], template[14] = "rubblet", "frostnip", "voltfawn"
        lanes = (("Fire",), ("Grass",), ("Water",), ("Rock",), ("Grass",))
        guide = best_backup(36, 17, lanes, family_roles(), set(), template=template, candidates=())
        self.assertEqual(guide.key[10:15:2], ("frostnip", "voltfawn", "flameow"))
        self.assertTrue(guide.backup_names)
        self.assertEqual(backup_limit(()), 1)
        self.assertIsNone(best_backup(36, 17, lanes, set(family_roles()) - {"flameow"}, set(), template=template))

    def test_36_17_prefers_more_winning_positions_then_changes_a_candidate(self):
        first = best_backup(36, 17, LANES_36_17, family_roles(), set())
        self.assertEqual(first.backup_names, ("艳尾狐", "岩背龟", "磁角电鹿"))
        self.assertEqual(first.key[5:10], ("punchimp", "pyropup", "funglet", "sparkit", "manteeny"))
        self.assertEqual(first.key[10:15], ("gibber", "ashlarva", "voltfawn", "cheerling", "flameow"))
        self.assertEqual(first.matching_sprites["magnedart-glitter"], "voltfawn")
        self.assertEqual(first.matching_sprites["turtuff"], "gibber")
        second = best_backup(36, 17, LANES_36_17, family_roles(), {first.key}, first.key)
        self.assertTrue(set(second.backup_names).isdisjoint(first.backup_names))
        for guide in (first, second):
            scores = [matchup_score(family_roles()[family][0], LANES_36_17[cell % 5])
                      for cell, family in enumerate(guide.key) if family]
            self.assertEqual(sum(score[0] for score in scores), 10)
            self.assertTrue(all(any(score) for score in scores))

    def test_lane_score_distinguishes_neutral_and_mutual_and_ignores_duplicates(self):
        for enemies, score in ((("Grass",) * 3, (1, 0, 0)), (("Water",) * 3, (0, 0, 0)),
                               (("Grass", "Grass", "Water"), (0, 0, 1)), (("Water", "Water", "Grass"), (0, 0, 1)),
                               (("Water", "Grass", "Fire"), (0, 0, 1)), (("Fire", "Rock", "Lightning"), (0, 1, 0))):
            with self.subTest(enemies=enemies):
                self.assertEqual(matchup_score("Fire", enemies), score)

    def test_yellow_pick_follows_all_four_matchups_before_candidate_priority(self):
        lanes = (("Grass", "Water"),) * 5
        template = list(BACKUP_TEMPLATE)
        template[12], template[14] = "frugling", "sealing"
        candidates = ("rubblet", "sparkit", "frostnip", "voltfawn")
        for size in range(len(candidates), 0, -1):
            with self.subTest(candidates=candidates[:size]):
                guide = best_backup(36, 17, lanes, family_roles(), set(), template=template,
                                    candidates=candidates[:size], preferred=candidates[:size - 1])
                self.assertEqual(set(guide.key).intersection(candidates), {candidates[size - 1]})

    def test_report_swap_keeps_roster_even_when_counters_get_worse(self):
        lanes = LANES_36_17
        roster = family_roles()
        rows = {"sparkit": FRONT_ROW, "voltfawn": REAR_ROW, "gibber": REAR_ROW}
        first = best_backup(36, 17, lanes, roster, set(), rows=rows)
        retry = best_backup(36, 17, lanes, roster, {first.key}, first.key, rows=rows, failed_columns=(4,))
        self.assertEqual(set(retry.key), set(first.key))
        self.assertNotEqual(set(retry.key[4::5]), set(first.key[4::5]))
        self.assertEqual(tuple(retry.key[cell] for cell in (7, 17, 22)), ("funglet", "dewgrub", "dolphie"))
        for family, group in rows.items():
            self.assertEqual(YELLOW_GROUP_BY_CELL[retry.key.index(family)], group)
        wins = lambda board: sum(matchup_score(roster[f][0], lanes[i % 5])[0] for i, f in enumerate(board) if f)
        self.assertLess(wins(retry.key), wins(first.key))

    def test_report_swap_falls_back_if_roster_is_missing_or_all_targeted_swaps_were_played(self):
        roster = set(family_roles())
        lanes = LANES_36_17
        first = best_backup(36, 17, lanes, roster, set())
        missing = roster - {"sparkit"}
        normal = best_backup(36, 17, lanes, missing, {first.key}, first.key)
        fallback = best_backup(36, 17, lanes, missing, {first.key}, first.key, failed_columns=(4,))
        self.assertEqual(fallback.key, normal.key)

        groups = ((2, 5, 6, 8, 9), (10, 12, 14), (11, 13), (16, 18))
        played = {first.key}
        for layout in product(*(permutations(first.key[cell] for cell in group) for group in groups)):
            board = list(first.key)
            for group, order in zip(groups, layout, strict=True):
                for cell, family in zip(group, order, strict=True):
                    board[cell] = family
            if set(board[4::5]) != set(first.key[4::5]):
                played.add(tuple(board))
        rows = {"sparkit": FRONT_ROW, "gibber": REAR_ROW, "voltfawn": REAR_ROW}
        normal = best_backup(36, 17, lanes, roster, played, first.key, rows=rows)
        fallback = best_backup(36, 17, lanes, roster, played, first.key, rows=rows, failed_columns=(4,))
        self.assertEqual(fallback.key, normal.key)

    def test_neutral_score_keeps_original_then_prefers_a_new_family(self):
        lanes = (tuple(BEATS),) * 5
        first = best_backup(36, 17, lanes, family_roles(), set())
        for cell, family in enumerate(BACKUP_TEMPLATE):
            if family:
                self.assertEqual(first.key[cell], family)
        second = best_backup(36, 17, lanes, family_roles(), {first.key}, first.key)
        self.assertNotEqual(set(second.backup_names), set(first.backup_names))
        three = set(first.key) - {None}
        alternate = best_backup(36, 17, lanes, three, {first.key}, first.key)
        self.assertNotEqual(first.key, alternate.key)
        self.assertEqual(set(first.key), set(alternate.key))

    def test_requires_all_core_units_three_candidates_and_five_lanes(self):
        roster = BACKUP_CORE.keys() | {"rubblet", "sparkit", "buddi"}
        for missing in roster:
            self.assertIsNone(best_backup(36, 17, LANES, roster - {missing}, set()))
        for lanes in (None, LANES[:4], (*LANES[:4], ())):
            self.assertIsNone(best_backup(36, 17, lanes, roster, set()))
        guide = best_backup(36, 17, LANES, roster, set())
        self.assertEqual(set(guide.backup_names), {"岩暴龙", "艳尾狐", "啦啦葵"})

    def test_candidate_rows_filter_before_considering_counters(self):
        roster = BACKUP_CORE.keys() | {"frostnip", "sparkit", "buddi"}
        config = {"candidates": ("frostnip", "sparkit", "buddi"), "rows": {"frostnip": 3, "sparkit": 2}}
        guide = best_backup(36, 17, LANES_36_17, roster, set(), **config)
        self.assertEqual(YELLOW_GROUP_BY_CELL[guide.key.index("sparkit")], FRONT_ROW)
        self.assertEqual(guide.key[12], "frostnip")
        self.assertIn(guide.key.index("buddi"), (10, 14))
        config["rows"]["frostnip"] = 2
        self.assertIsNone(best_backup(36, 17, LANES_36_17, roster, set(), **config))

    def test_larger_candidate_pool_can_produce_its_full_retry_limit(self):
        candidates = tuple(family for family in backup_catalog() if family not in BACKUP_CORE)
        self.assertEqual([backup_limit(candidates[:n]) for n in (2, 4, 9)], [1, 2, 4])
        played = set()
        previous = None
        for _ in range(backup_limit(candidates)):
            guide = best_backup(36, 17, LANES_36_17, family_roles(), played, previous, candidates=candidates)
            self.assertNotIn(guide.key, played)
            played.add(guide.key)
            previous = guide.key


class GuideRoutingTests(unittest.TestCase):
    def setUp(self):
        self.worker = Runtime(Mock())
        self.worker.begin()
        self.worker.portraits.load = Mock()
        self.worker.send = Mock(return_value=True)
        self.frame = read_image(ASSETS / "mainline-formation.jpg")
        self.scene = Scene("formation", (42, 8), (339, 914), True, 15)

    def observe(self, scene):
        for _ in range(2):
            self.worker.step(self.worker.epoch, self.frame, scene, time.monotonic())

    def defeat(self, scene):
        self.observe(Scene("battle", scene.stage))
        self.observe(Scene("defeat", point=(173, 857)))
        self.observe(scene)

    def prepare_editor(self, editor, scene):
        editor.scan.side_effect = lambda sprites: set(sprites.values())
        editor.apply.return_value = lambda *_: True
        editor.io.read.return_value = self.frame, scene

    @patch("toolbox.mainline.Editor")
    def test_failed_stage_without_a_guide_pauses_before_editing(self, edit):
        scene = replace(self.scene, stage=(85, 80))
        self.observe(Scene("battle", scene.stage))
        self.assertTrue(self.worker.enabled.is_set())
        self.assertEqual(self.worker.session.stage, scene.stage)
        self.observe(Scene("defeat", point=(173, 857)))
        self.observe(scene)
        self.assertFalse(self.worker.enabled.is_set())
        self.assertIn("本关没有可用的攻略阵容", self.worker.status.message)
        edit.assert_not_called()
        self.assertEqual(self.worker.send.call_args.args[1], (173, 857))
        self.worker.send.assert_called_once()

    @patch("toolbox.mainline.Editor")
    def test_defeat_skips_the_verified_original_board_and_uses_the_other_source(self, edit):
        guide = tatafish_guide(*self.scene.stage)
        new = next(candidate for candidate in clashofcritters_guides(*self.scene.stage) if candidate.key != guide.key)
        self.worker.verified_board = guide.key, Mock(return_value=True)
        self.prepare_editor(edit.return_value, self.scene)
        self.observe(self.scene)
        self.defeat(self.scene)

        self.assertEqual(self.worker.session.original_board, guide.key)
        edit.return_value.apply.assert_called_once_with(new, new.matching_sprites)
        self.assertEqual(self.worker.status.guide_url, new.url)
        self.assertEqual(self.worker.send.call_count, 3)

    @patch("toolbox.mainline.Editor")
    def test_overlapping_guides_use_tatafish_first_and_skip_the_same_board_in_the_other_source(self, edit):
        tatafish = tatafish_guide(*self.scene.stage)
        new = next(guide for guide in clashofcritters_guides(*self.scene.stage) if guide.key != tatafish.key)
        duplicate = replace(tatafish, source_url=new.url)
        self.enterContext(patch("toolbox.mainline.clashofcritters_guides", return_value=(duplicate, new)))
        self.prepare_editor(edit.return_value, self.scene)
        self.defeat(self.scene)
        self.assertEqual(self.worker.status.guide_url, tatafish.url)
        self.assertEqual(self.worker.status.attempts, 1)
        self.defeat(self.scene)

        self.assertEqual([call.args[0] for call in edit.return_value.apply.call_args_list], [tatafish, new])
        self.assertEqual(self.worker.status.guide_url, new.url)
        self.assertEqual(self.worker.status.attempts, 2)

    @patch("toolbox.mainline.Editor")
    def test_60_30_tries_all_tatafish_boards_then_wandongri_then_clashofcritters(self, edit):
        scene = replace(self.scene, stage=(60, 30), boss=True)
        self.prepare_editor(edit.return_value, scene)
        for second in (27, 30, 33):
            self.defeat(scene)
            self.assertEqual(self.worker.status.guide_url, f"https://www.bilibili.com/video/BV1kvUHzBE6j/?t={second}")
        self.defeat(scene)
        self.assertEqual(self.worker.status.guide_url, f"{WANDONGRI}/video/7715716220830562043?t=25")
        self.defeat(scene)
        self.assertEqual(self.worker.status.guide_url, f"{CLASH_OF_CRITTERS}/stages/60/30/")
        self.assertEqual(self.worker.status.attempts, 5)

    @patch("toolbox.mainline.Editor")
    def test_68_70_tries_three_tatafish_boards_before_both_wandongri_boards(self, edit):
        scene = replace(self.scene, stage=(68, 70), boss=True)
        self.prepare_editor(edit.return_value, scene)
        for second in (59, 62, 64):
            self.defeat(scene)
            self.assertEqual(self.worker.status.guide_url, f"https://www.bilibili.com/video/BV1ub2ez5Ecw/?t={second}")
        for guide in wandongri_guides(*scene.stage):
            self.defeat(scene)
            self.assertEqual(self.worker.status.guide_url, guide.url)
        self.assertEqual(self.worker.status.attempts, 5)

    @patch("toolbox.mainline.Editor")
    def test_wandongri_only_boss_uses_both_variants_after_defeat(self, edit):
        scene = replace(self.scene, stage=(68, 70), boss=True)
        self.enterContext(patch("toolbox.mainline.tatafish_guides", return_value=()))
        self.prepare_editor(edit.return_value, scene)
        self.observe(scene)
        edit.assert_not_called()
        for guide in wandongri_guides(*scene.stage):
            self.defeat(scene)
            self.assertEqual(self.worker.status.guide_url, guide.url)
        self.assertEqual(self.worker.status.attempts, 2)
        self.assertEqual(self.worker.session.tried_sources[scene.stage], {WANDONGRI})

    @patch("toolbox.mainline.Editor")
    def test_72_1_skips_clashofcritters_duplicate_of_wandongri(self, edit):
        scene = replace(self.scene, stage=(72, 1))
        self.prepare_editor(edit.return_value, scene)
        first, = tatafish_guides(*scene.stage)
        guide, = wandongri_guides(*scene.stage)
        self.enterContext(patch("toolbox.mainline.clashofcritters_guides",
                                return_value=(replace(guide, source_url=f"{CLASH_OF_CRITTERS}/stages/72/1/"),)))
        self.defeat(scene)
        self.defeat(scene)
        self.defeat(scene)
        self.assertEqual([call.args for call in edit.return_value.apply.call_args_list],
                         [(first, first.matching_sprites), (guide, guide.matching_sprites)])
        self.assertEqual(self.worker.status.attempts, 2)
        self.assertFalse(self.worker.enabled.is_set())

    @patch("toolbox.mainline.clashofcritters_guides", return_value=())
    @patch("toolbox.mainline.Editor")
    def test_only_tatafish_attempted_reports_no_usable_new_site_lineup(self, edit, _find_new):
        scene = replace(self.scene, stage=(42, 63))
        self.prepare_editor(edit.return_value, scene)
        self.defeat(scene)
        self.defeat(scene)

        edit.return_value.apply.assert_called_once()
        self.assertEqual(self.worker.status.attempts, 1)
        self.assertIn("本关没有可用的 Clash of Critters 阵容", self.worker.status.message)
        self.assertFalse(self.worker.enabled.is_set())

    @patch("toolbox.mainline.Editor")
    def test_42_63_tries_the_imported_fourteen_unit_lineup_after_tatafish(self, edit):
        scene = replace(self.scene, stage=(42, 63))
        tatafish = tatafish_guide(*scene.stage)
        new = next(guide for guide in clashofcritters_guides(*scene.stage) if len(guide.units) == 14)
        self.assertEqual(new.stages, (61, 62, 63, 64))
        editor = edit.return_value
        self.prepare_editor(editor, scene)
        self.defeat(scene)
        self.assertEqual(self.worker.session.tried[scene.stage], {tatafish.key})

        editor.io.read.return_value = self.frame, replace(scene, count=14, full=False)
        self.defeat(scene)
        self.assertEqual(self.worker.transition, "confirm-short")
        self.assertEqual(self.worker.status.guide_url, new.url)
        self.assertEqual(self.worker.status.attempts, 1)

        self.observe(Scene("confirm-short", point=(318, 541)))
        self.assertEqual(self.worker.session.tried[scene.stage], {tatafish.key, new.key})
        self.assertEqual(self.worker.status.attempts, 2)
        self.assertEqual([call.args[0] for call in editor.apply.call_args_list], [tatafish, new])

    @patch("toolbox.mainline.Editor")
    def test_chapter_31_tries_all_distinct_new_site_boards_then_pauses(self, edit):
        scene = replace(self.scene, stage=(31, 50), boss=True)
        guides = clashofcritters_guides(*scene.stage)
        self.assertGreater(len(guides), 2)
        self.assertEqual(len({guide.key for guide in guides}), len(guides))
        self.prepare_editor(edit.return_value, scene)
        for _ in guides:
            self.defeat(scene)
            self.assertTrue(self.worker.enabled.is_set())
        self.defeat(scene)

        self.assertFalse(self.worker.enabled.is_set())
        self.assertIn("攻略阵容已试完", self.worker.status.message)
        self.assertEqual(self.worker.status.attempts, len(guides))
        self.assertEqual([call.args[0] for call in edit.return_value.apply.call_args_list], list(guides))

    @patch("toolbox.mainline.BoardInput.read")
    @patch("toolbox.mainline.Editor")
    def test_new_site_skips_missing_tatari_and_starts_only_a_complete_board(self, edit, read):
        scene = replace(self.scene, stage=(38, 80), boss=True)
        first, second = clashofcritters_guides(*scene.stage)
        read.return_value = self.frame, scene
        editor = edit.return_value
        self.prepare_editor(editor, scene)
        missing = next(iter(first.matching_sprites.values()))
        editor.cached_missing = set()
        editor.scan.side_effect = (set(first.matching_sprites.values()) - {missing},
                                   set(second.matching_sprites.values()))
        self.defeat(scene)

        editor.apply.assert_called_once_with(second, second.matching_sprites)
        self.assertEqual(self.worker.session.tried[scene.stage], {second.key})
        self.assertEqual(self.worker.send.call_count, 2)

    @patch("toolbox.mainline.Editor")
    def test_cancelling_a_roster_scan_does_not_try_the_next_guide(self, edit):
        def cancel(_):
            self.worker.pause()
            return set()

        edit.return_value.scan.side_effect = cancel
        self.defeat(self.scene)
        edit.return_value.scan.assert_called_once()
        edit.return_value.apply.assert_not_called()
        self.assertFalse(self.worker.session.tried)
        self.worker.send.assert_called_once()

    @patch("toolbox.mainline.Editor")
    def test_formation_verification_failure_does_not_fall_through(self, edit):
        editor = edit.return_value
        self.prepare_editor(editor, self.scene)
        editor.apply.side_effect = FormationError("阵容复核未通过")
        with self.assertRaisesRegex(FormationError, "阵容复核未通过"):
            self.defeat(self.scene)
        editor.apply.assert_called_once()
        self.worker.send.assert_called_once()
        self.assertFalse(self.worker.session.tried)

    @patch("toolbox.mainline.Editor")
    def test_rechecking_after_a_missing_unit_stops_if_stage_changed(self, edit):
        self.worker.capture = Mock(return_value=(self.frame, replace(self.scene, stage=(42, 9))))
        edit.return_value.scan.return_value = set()
        edit.return_value.cached_missing = set()
        with self.assertRaisesRegex(FormationError, "未确认原关卡"):
            self.defeat(self.scene)
        edit.return_value.scan.assert_called_once()
        edit.return_value.apply.assert_not_called()
        self.worker.send.assert_called_once()

    @patch("toolbox.mainline.tatafish_guides", wraps=tatafish_guides)
    @patch("toolbox.mainline.Editor")
    def test_native_auto_follows_different_guides_and_only_changes_formation_after_defeat(self, edit, find_guide):
        editor = edit.return_value
        boss = replace(self.scene, stage=(42, 10), boss=True)
        self.prepare_editor(editor, boss)
        find_new = self.enterContext(patch("toolbox.mainline.clashofcritters_guides", wraps=clashofcritters_guides))
        guide = tatafish_guide(*boss.stage)
        self.assertNotEqual(guide.key, tatafish_guide(*self.scene.stage).key)
        defeat = Scene("defeat", point=(173, 857))

        self.observe(self.scene)
        self.observe(Scene("battle", self.scene.stage))
        self.observe(Scene("battle", (42, 9)))
        self.observe(Scene("battle", boss.stage))
        self.assertTrue(self.worker.enabled.is_set())
        self.assertEqual(self.worker.session.stage, boss.stage)
        self.assertEqual(self.worker.status.guide_url, "")
        find_guide.assert_not_called()
        find_new.assert_not_called()
        edit.assert_not_called()
        self.worker.send.assert_called_once()

        self.observe(defeat)
        self.assertEqual(self.worker.session.failed, boss.stage)
        self.observe(boss)
        find_guide.assert_called_once_with(*boss.stage)
        find_new.assert_called_once_with(*boss.stage)
        editor.apply.assert_called_once_with(guide, guide.matching_sprites)
        self.assertEqual(self.worker.status.guide_url, guide.url)
        self.assertEqual(self.worker.session.tried, {boss.stage: {guide.key}})
        self.assertEqual(self.worker.send.call_count, 3)
