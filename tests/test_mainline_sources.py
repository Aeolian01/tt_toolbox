# SPDX-License-Identifier: GPL-3.0-only
from dataclasses import replace
from itertools import combinations
from pathlib import Path
import json
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from fisher.vision import read_image
from toolbox.mainline import BoardInput, Cancelled, MissingPlacement, Runtime
from toolbox.mainline_catalog import (BACKUP_CORE, BACKUP_POOL, CORE_CELLS, DEFAULT_BACKUP_CORE, FRONT_ROW, REAR_ROW,
                                      YELLOW_CELLS, YELLOW_GROUP_BY_CELL, backup_catalog, backup_limit)
from toolbox.mainline_formation import FormationError, Portraits, UnrecognizedUnits
from toolbox.mainline_guides import (Guide, MONSABA, SITE, TATAFISH, family_by_sprite, fetch_chapter,
                                   reviewed_chapter, source_board, source_label, tatafish_chapter)
from toolbox.mainline_lanes import (BACKUP_TEMPLATE, BEATS, best_backup,
                                    enemy_lanes, family_roles, net_advantage)
from toolbox.mainline_monsaba import PAGE, fetch_monsaba, normalize_monsaba, parse_monsaba_cache
from toolbox.mainline_vision import Scene
from toolbox.modes import ModeRuntime


ASSETS = Path(__file__).with_name("assets")
LANES = (("Lightning",) * 3, ("Rock", "Grass", "Rock"), ("Grass",) * 3,
         ("Grass", "Grass", "Fire"), ("Fire",) * 3)
LANES_36_17 = (("Lightning", "Lightning", "Water"), ("Grass",) * 3, ("Water",) * 3,
               ("Grass",) * 3, ("Grass", "Rock", "Grass"))


def grid(count=15):
    return list(family_roles())[:count] + [None] * (25 - count)


def chapter_guide(stage, cells):
    return Guide(30, (stage,), f"stage-30-{stage}", "", source_board(cells))


def monsaba_script(stages):
    return ("window.STAGE_DATA=" + json.dumps({"stages": stages}) + ";").encode()


def critter_article(stage, cells):
    board = "".join(f'<div class="cell occupied"><img src="/sprites/{unit}.png" '
                    f'alt="Unit · T1 · row {i // 5 + 1}, column {i % 5 + 1}"></div>'
                    if unit else '<div class="cell"></div>' for i, unit in enumerate(cells))
    return (f'<article class="stage" id="stage-30-{stage}" data-chapter="30" '
            f'data-stages="{stage}">{board}</article>').encode()


class SourceTests(unittest.TestCase):
    def test_tatafish_covers_chapters_39_through_53_with_bundled_portraits(self):
        self.assertEqual(tatafish_chapter(38), ())
        portraits = ASSETS.parents[1] / "extras" / "mainline-cache" / "sprites"
        bundled_families = {family_by_sprite()[path.stem] for path in portraits.glob("*.png")
                            if path.stem in family_by_sprite()}
        for chapter in range(39, 54):
            with self.subTest(chapter=chapter):
                guides = tatafish_chapter(chapter)
                self.assertEqual(sorted(stage for guide in guides for stage in guide.stages), list(range(1, 81)))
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

    @patch("toolbox.mainline_guides.fetch")
    def test_chapter_preserves_each_source_and_prefers_new_valid_live_data(self, fetch):
        cells = grid(14)
        reviewed = json.dumps([dict(selected_for_website=True, website_stage_numbers=[51], deployed_count=14,
                                    board=[cells[i:i + 5] for i in range(0, 25, 5)])]).encode()
        page = critter_article(53, grid())
        updated_page = critter_article(53, grid(14))
        offline = OSError("offline")
        fetch.side_effect = (reviewed, page, offline, offline, offline, updated_page, b"[]", b"<html></html>")
        with TemporaryDirectory() as directory:
            cache_dir = Path(directory)
            fresh = fetch_chapter(30, cache_dir=cache_dir)
            self.assertTrue(all(not guide.cached for guide in fresh))
            self.assertEqual({(g.stages, len(g.units)) for g in fresh}, {((51,), 14), ((53,), 15)})
            saved = fetch_chapter(30, cache_dir=cache_dir)
            self.assertEqual(saved, tuple(replace(guide, cached=True) for guide in fresh))
            mixed = fetch_chapter(30, cache_dir=cache_dir)
            self.assertEqual({(g.stages, len(g.units), g.cached) for g in mixed},
                             {((51,), 14, True), ((53,), 14, False)})
            self.assertEqual(fetch_chapter(30, cache_dir=cache_dir),
                             tuple(replace(guide, cached=True) for guide in mixed))

    @patch("toolbox.mainline_monsaba.fetch")
    def test_monsaba_reuses_cached_ordinary_and_boss_boards(self, fetch):
        positions = {str(i): family for i, family in enumerate(grid()) if family}
        data = monsaba_script({"31-9": [{"b": positions}], "31-10": [{"b": positions}]})
        fetch.side_effect = (b'<script src="../../wiki/assets/stages-data.js?v=test"></script>', data,
                             OSError("offline"))
        with TemporaryDirectory() as directory:
            local = Path(directory)
            online = fetch_monsaba(local)
            cached = fetch_monsaba(local)
        self.assertEqual(set(cached), {(31, 9), (31, 10)})
        self.assertEqual(cached, {stage: [replace(g, cached=True) for g in guides] for stage, guides in online.items()})
        self.assertIn("Monsaba", source_label(cached[(31, 10)][0].url))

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

    def test_only_verified_public_json_stage_assignments_are_used(self):
        cells = grid(14)
        cells[0] = "charflutter:glitter"
        rows = [cells[i:i + 5] for i in range(0, 25, 5)]
        record = dict(selected_for_website=True, website_stage_numbers=[51, 52, 53, 54],
                      stage_number=55, deployed_count=14, board=rows)
        invalid = [dict(record, **change) for change in (
            {"selected_for_website": False}, {"needs_review": True}, {"website_stage_numbers": []},
            {"deployed_count": 15}, {"board": rows[:4]}, {"board": [["unknown"] * 5] + rows[1:]})]
        duplicate = grid(14)
        duplicate[1] = "charflutter-glitter"  # Already represented by Ashlarva in slot zero.
        self.assertIsNone(source_board(duplicate))
        primary, alt = reviewed_chapter(30, [record, *invalid, dict(record, alternative=True)])
        self.assertEqual(primary.stages, (51, 52, 53, 54))
        self.assertEqual(len(primary.units), 14)
        self.assertEqual(primary.key, tuple(grid(14)))
        self.assertEqual(primary.board[0].form, "T3 · Glitter")
        self.assertTrue(primary.url.endswith("#stage-30-51"))
        self.assertTrue(alt.url.endswith("#stage-30-51-alt"))

    @patch("toolbox.mainline_guides.fetch", side_effect=[b'[{"stage_number": 5}]', b'<html></html>'])
    def test_legacy_json_uses_published_chapter_page(self, fetch):
        self.assertEqual(fetch_chapter(47), ())
        self.assertEqual(fetch.call_count, 2)
        self.assertEqual(fetch.call_args.args[0], "/chapter/47/")

    @patch("toolbox.mainline_guides.fetch")
    def test_mixed_chapter_keeps_primary_and_html_only_boss_alternative(self, fetch):
        cells = grid(14)
        record = dict(selected_for_website=True, website_stage_numbers=[40], deployed_count=14,
                      board=[cells[i:i + 5] for i in range(0, 25, 5)])
        html_cells = "".join(f'<div class="cell occupied"><img src="/sprites/{u}.png" '
                             f'alt="Unit · T1 · row {i // 5 + 1}, column {i % 5 + 1}"></div>'
                             if u else '<div class="cell"></div>' for i, u in enumerate(grid(15)))
        def article(anchor):
            return (f'<article class="stage" id="{anchor}" data-chapter="31" '
                    f'data-stages="40">{html_cells}</article>')
        data = json.dumps([record]).encode()
        page = (article("stage-31-40") + article("stage-31-40-alt")).encode()
        fetch.side_effect = [data, page, data, OSError("offline")]
        guides = fetch_chapter(31)
        self.assertEqual([(g.anchor, len(g.units)) for g in guides],
                         [("stage-31-40", 14), ("stage-31-40-alt", 15)])
        self.assertEqual(fetch_chapter(31)[0].key, guides[0].key)

    def test_monsaba_converts_glitter_and_rejects_unknown_board_positions(self):
        b = {str(i): family for i, family in enumerate(grid(14)) if family}
        raw = monsaba_script({"30-10": [{"b": b}], "31-9": [{"b": b}, {"b": b | {"25": "zappur"}}],
                              "31-10": [{"b": b | {"24": "blitzmane:glitter"}},
                                        {"b": b | {"24": "unrecognized"}}]})
        guides = parse_monsaba_cache(normalize_monsaba(raw))
        self.assertEqual([(g.chapter, g.stages, len(g.units)) for g in guides], [(31, (9,), 14), (31, (10,), 15)])
        self.assertEqual(guides[-1].board[24].sprite, "blitzmane-glitter")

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
            scores = [net_advantage(family_roles()[family][0], LANES_36_17[cell % 5])
                      for cell, family in enumerate(guide.key) if family]
            self.assertEqual(sum(score > 0 for score in scores), 10)
            self.assertTrue(all(score >= 0 for score in scores))

    def test_neutral_score_keeps_original_then_prefers_a_new_family(self):
        lanes = (tuple(BEATS),) * 5
        self.assertEqual(net_advantage("Fire", ("Water", "Grass", "Fire")), 0)
        self.assertEqual(net_advantage("Fire", ("Water", "Water", "Grass")), -1)
        self.assertEqual(net_advantage("Fire", ("Grass", "Grass", "Water")), 1)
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
        self.fetch_monsaba = self.enterContext(patch("toolbox.mainline.fetch_monsaba", return_value={}))
        self.worker = Runtime(Mock())
        self.worker.begin()
        self.worker.portraits.load = Mock()
        self.worker.send = Mock(return_value=True)
        self.frame = read_image(ASSETS / "mainline-formation.jpg")
        self.scene = Scene("formation", (30, 50), (339, 914), True, 15, boss=True)

    def observe(self, scene):
        for _ in range(2):
            self.worker.step(self.worker.epoch, self.frame, scene, time.monotonic())

    @patch("toolbox.mainline.Editor")
    def test_ordinary_retry_order_deduplication_and_stage_reset(self, edit):
        scene = replace(self.scene, stage=(30, 53), boss=False)
        original = best_backup(30, 53, LANES, family_roles(), set())
        direct = replace(original, anchor="stage-30-53", backup_names=())
        nearby = chapter_guide(54, grid())
        self.worker.chapter_cache[30] = (nearby, direct)
        editor = edit.return_value
        editor.scan.side_effect = lambda sprites: set(sprites.values())
        editor.io.read.return_value = self.frame, scene
        editor.apply.return_value = lambda frame, native: True

        self.observe(scene)
        editor.scan.assert_not_called()
        for _ in range(8):
            self.observe(Scene("battle", scene.stage))
            self.observe(Scene("defeat", point=(173, 857)))
            self.observe(scene)
        deployed = [call.args[0] for call in editor.apply.call_args_list]
        self.assertEqual(len(deployed), 7)
        self.assertEqual(deployed[0], direct)
        self.assertTrue(all(guide.backup_names for guide in deployed[1:6]))
        self.assertEqual(deployed[6], nearby)
        self.assertEqual(len({guide.key for guide in deployed}), 7)
        self.assertEqual(self.worker.status.attempts, 2)
        self.assertEqual(self.worker.status.backup_attempts, 5)
        self.assertFalse(self.worker.enabled.is_set())
        self.worker.begin()
        self.observe(replace(scene, stage=(30, 54)))
        self.assertEqual(self.worker.status.attempts, 0)
        self.assertEqual(self.worker.status.backup_attempts, 0)
        self.assertFalse(self.worker.status.backup_names)

    @patch("toolbox.mainline.fetch_chapter", side_effect=OSError("offline"))
    @patch("toolbox.mainline.Editor")
    def test_offline_boss_uses_only_local_backup_and_shows_both_counters(self, edit, chapter):
        self.scene = replace(self.scene, stage=(31, 50))
        self.fetch_monsaba.side_effect = OSError("offline")
        editor = edit.return_value
        editor.scan.side_effect = lambda sprites: set(sprites.values())
        editor.io.read.return_value = self.frame, self.scene
        editor.apply.return_value = lambda frame, native: True
        self.observe(self.scene)
        self.fetch_monsaba.assert_called_once()
        self.assertTrue(self.worker.portraits.load.call_args.kwargs["cached_only"])
        self.assertEqual(set(editor.scan.call_args.args[0].values()), BACKUP_CORE.keys() | BACKUP_POOL.keys())
        self.assertEqual(editor.scan.call_count, 1)
        guide, sprites = editor.apply.call_args.args
        self.assertEqual(len(set(sprites.values())), 15)
        ui = ModeRuntime.status(Mock(mode="mainline", runtime=self.worker))
        self.assertIn("攻略阵容 0/2", ui.counts)
        self.assertIn("通用备用 1/5", ui.counts)
        self.assertIn("、".join(guide.backup_names), ui.detail)
        self.assertFalse(ui.guide_url)
        guard = self.worker.send.call_args.args[2]
        self.assertFalse(guard(self.frame, replace(self.scene, count=14, full=False)))
        with self.assertRaisesRegex(FormationError, "五路预览已变化"):
            guard(np.zeros_like(self.frame), self.scene)

    @patch("toolbox.mainline.fetch_chapter", side_effect=OSError("offline"))
    @patch("toolbox.mainline.Editor")
    def test_custom_selection_reaches_offline_scan_and_deployed_board(self, edit, chapter):
        scene = replace(self.scene, stage=(36, 17), boss=False)
        self.worker.session.stage = self.worker.session.failed = scene.stage
        self.worker.pause()
        mode = Mock(mode="mainline", observe=False, runtime=self.worker)
        mode.status.return_value.running = False
        selected = ["zapuni", "sparkit", "buddi", "snowcub"]
        custom_core = list(DEFAULT_BACKUP_CORE)
        for cell, family in ((2, "gibber"), (5, "budboo"), (6, "cavyzap")):
            custom_core[CORE_CELLS.index(cell)] = family
        options = {"backup_candidates": selected, "backup_core": custom_core,
                   "backup_rows": {"snowcub": 2, "zapuni": 2, "sparkit": 3}, "backup_priority": ["snowcub"]}
        self.assertEqual(ModeRuntime.start(mode, options), "")
        editor = edit.return_value
        editor.scan.side_effect = lambda sprites: set(sprites.values())
        editor.io.read.return_value = self.frame, scene
        editor.apply.return_value = lambda *_: True
        with patch("toolbox.mainline.enemy_lanes", return_value=(tuple(BEATS),) * 5):
            self.observe(scene)
        self.assertEqual(set(editor.scan.call_args.args[0].values()), (set(custom_core) - {None}) | set(selected))
        deployed = editor.apply.call_args.args[0]
        self.assertEqual(set(deployed.backup_names), {"艳尾狐", "盖世英熊", "啦啦葵"})
        self.assertEqual({deployed.key[cell] for cell in (2, 5, 6, 8, 9)},
                         {"gibber", "budboo", "cavyzap", "punchimp", "snowcub"})
        self.assertEqual(set(deployed.key[10:15:2]), {"sparkit", "buddi", "flameow"})
        self.assertIn("通用备用 1/2", ModeRuntime.status(mode).counts)

    @patch("toolbox.mainline.fetch_chapter", side_effect=OSError("offline"))
    @patch("toolbox.mainline.Editor")
    def test_ordinary_offline_resume_after_pause_and_reconnect_uses_next_backup(self, edit, chapter):
        scene = replace(self.scene, stage=(36, 17), boss=False)
        self.worker.session.stage = self.worker.session.failed = scene.stage
        editor = edit.return_value
        editor.io.read.return_value = self.frame, scene
        editor.apply.return_value = lambda frame, native: True

        def pause_during_scan(sprites):
            self.worker.pause()
            return set(sprites.values())

        editor.scan.side_effect = pause_during_scan
        with self.assertRaises(Cancelled):
            self.observe(scene)
        editor.apply.assert_not_called()
        self.worker.send.assert_not_called()
        self.assertFalse(self.worker.session.backups)
        self.worker.begin()
        editor.scan.side_effect = lambda sprites: set(sprites.values())
        self.observe(scene)
        first = editor.apply.call_args.args[0]
        self.worker.game_exited(time.monotonic())
        self.worker.disconnect()
        self.worker = Runtime(Mock(), session=self.worker.session)
        self.worker.portraits.load = Mock()
        self.worker.send = Mock(return_value=True)
        self.worker.begin()
        self.observe(scene)
        second = editor.apply.call_args.args[0]
        self.assertNotEqual(first.key, second.key)
        self.assertEqual(self.worker.status.backup_attempts, 2)
        self.assertEqual(self.worker.status.attempts, 0)

    @patch("toolbox.mainline.Editor")
    def test_carried_board_is_excluded_from_guides_and_backups(self, edit):
        scene = replace(self.scene, stage=(30, 53), boss=False)
        carried = best_backup(30, 53, LANES, family_roles(), set())
        self.worker.verified_board = carried.key, lambda frame, native: True
        self.worker.chapter_cache[30] = (replace(carried, backup_names=()),)
        self.observe(scene)
        self.observe(Scene("battle", scene.stage))
        self.observe(Scene("defeat", point=(173, 857)))
        editor = edit.return_value
        editor.scan.side_effect = lambda sprites: set(sprites.values())
        editor.io.read.return_value = self.frame, scene
        editor.apply.return_value = lambda frame, native: True
        self.observe(scene)
        self.assertNotEqual(editor.apply.call_args.args[0].key, carried.key)
        self.assertEqual(self.worker.status.attempts, 0)
        self.assertEqual(self.worker.status.backup_attempts, 1)

    def test_changed_enemy_preview_blocks_board_reads_and_drags(self):
        board = BoardInput(self.worker, self.worker.epoch, self.scene.stage)
        board.expected_lanes = LANES
        changed = np.zeros_like(self.frame)
        self.worker.confirm_frame = Mock(return_value=(changed, self.scene))
        with self.assertRaisesRegex(FormationError, "五路预览已变化"):
            board.read()
        self.worker.send.side_effect = lambda epoch, point, guard, end, lift: guard(changed, self.scene)
        with self.assertRaisesRegex(FormationError, "五路预览已变化"):
            board.swipe((10, 10), (20, 20), guard=lambda frame, scene: True)

    @patch("toolbox.mainline.Editor")
    def test_new_chapters_try_both_sources_before_using_backup(self, edit):
        for is_boss in (False, True):
            with self.subTest(boss=is_boss):
                self.worker = Runtime(Mock(), backup_options={"backup_candidates": tuple(BACKUP_POOL)[:4]})
                self.worker.portraits.load = Mock()
                self.worker.send = Mock(return_value=True)
                self.worker.begin()
                self.fetch_monsaba.reset_mock()
                editor = edit.return_value
                editor.reset_mock()
                scene = replace(self.scene, stage=(31, 50 if is_boss else 51), boss=is_boss)
                level = scene.stage[1]
                primary = replace(chapter_guide(level, grid()), chapter=31)
                swapped = list(primary.board)
                swapped[0], swapped[1] = swapped[1], swapped[0]
                alternate = replace(primary, board=tuple(swapped), source_url=MONSABA + PAGE, cached=True)
                duplicate = replace(alternate, board=primary.board)
                self.worker.chapter_cache[31] = (primary, replace(primary, board=tuple(swapped), anchor="alt"))
                self.fetch_monsaba.return_value = {scene.stage: [duplicate, alternate]}
                editor.scan.side_effect = lambda sprites: set(sprites.values())
                editor.io.read.return_value = self.frame, scene
                editor.apply.return_value = lambda *_: True

                def retry():
                    self.observe(Scene("battle", scene.stage))
                    self.observe(Scene("defeat", point=(173, 857)))
                    self.observe(scene)

                self.observe(scene)
                if not is_boss:
                    editor.apply.assert_not_called()
                    retry()
                self.fetch_monsaba.assert_not_called()
                self.assertEqual(editor.apply.call_args.args[0], primary)
                retry()
                self.fetch_monsaba.assert_called_once_with(None)
                self.assertEqual(editor.apply.call_args.args[0], alternate)
                self.assertTrue(self.worker.status.guide_cached)
                retry()
                self.assertTrue(editor.apply.call_args.args[0].backup_names)
                self.assertEqual(self.worker.status.attempts, 2)
                self.assertEqual(self.worker.status.backup_attempts, 1)

    def test_duplicate_or_nearby_guides_do_not_get_a_new_attempt(self):
        scene = replace(self.scene, stage=(31, 53), boss=False)
        exact = replace(chapter_guide(53, grid()), chapter=31)
        near = replace(exact, stages=(54,))
        self.worker.set_stage(scene.stage)
        self.worker.record_fight((exact, exact.key))
        self.fetch_monsaba.return_value = {scene.stage: [replace(exact, source_url=MONSABA + PAGE)]}
        self.worker.backup_guide = Mock(return_value=best_backup(31, 53, LANES, family_roles(), set()))
        editor = Mock()
        order = list(self.worker.guide_candidates(self.worker.epoch, editor, self.frame, scene, (near,), {exact.key}))
        self.assertEqual([g.key for g in order if g.key != exact.key], [self.worker.backup_guide.return_value.key])

    @patch("toolbox.mainline.Editor")
    def test_chapter_39_tries_tatafish_after_critter_before_monsaba(self, edit):
        scene = replace(self.scene, stage=(39, 40))
        primary = replace(chapter_guide(40, grid()), chapter=39)
        self.worker.chapter_cache[39] = (primary,)
        editor = edit.return_value
        editor.scan.side_effect = lambda sprites: set(sprites.values())
        editor.io.read.return_value = self.frame, scene
        editor.apply.return_value = lambda *_: True

        self.observe(scene)
        self.assertEqual(editor.apply.call_args.args[0], primary)
        self.observe(Scene("battle", scene.stage))
        self.observe(Scene("defeat", point=(173, 857)))
        self.observe(scene)

        deployed = editor.apply.call_args.args[0]
        self.assertEqual(deployed.stages, (40,))
        self.assertEqual(deployed.key, next(guide.key for guide in tatafish_chapter(39) if 40 in guide.stages))
        self.assertEqual(self.worker.status.guide_url, deployed.url)
        self.assertEqual(self.worker.session.tried_sources[scene.stage], {SITE, TATAFISH})
        self.assertTrue(self.worker.portraits.load.call_args.kwargs["cached_only"])
        self.fetch_monsaba.assert_not_called()

    @patch("toolbox.mainline.Editor")
    def test_31_9_keeps_critter_positions_with_one_unconfirmed_and_skips_repeat(self, edit):
        scene = replace(self.scene, stage=(31, 9), boss=False)
        cells = grid()
        cells[1], cells[22] = cells[22], cells[1]
        exact = Guide(31, (7, 8, 9), "stage-31-7", "", source_board(cells))
        gap = 6
        short = replace(exact, board=exact.board[:gap] + (None,) + exact.board[gap + 1:])
        same_board = replace(short, stages=(8,), anchor="stage-31-8")
        near_cells = cells.copy()
        near_cells[2], near_cells[3] = near_cells[3], near_cells[2]
        secondary = Guide(31, (9,), "", "", source_board(near_cells), MONSABA + PAGE)
        self.worker.chapter_cache[31] = (same_board, exact)
        self.fetch_monsaba.return_value = {scene.stage: [replace(short, source_url=MONSABA + PAGE), secondary]}
        self.worker.set_stage(scene.stage)
        self.worker.session.failed = scene.stage
        editor = edit.return_value
        editor.scan.side_effect = [{unit.family for unit in short.units}, {unit.family for unit in secondary.units}]
        editor.io.read.return_value = self.frame, replace(scene, full=False, count=14)
        editor.apply.return_value = lambda frame, native: True

        self.observe(scene)
        editor.apply.assert_called_once_with(short, exact.matching_sprites)
        self.assertEqual(self.worker.status.guide_url, exact.url)
        self.assertEqual(self.worker.status.unrecognized, (MissingPlacement(exact.board[gap], "31-7", gap),))
        self.assertFalse(self.worker.session.attempt_keys())
        self.assertEqual(self.worker.transition, "confirm-short")
        self.observe(Scene("confirm-short", point=(318, 541)))
        self.assertEqual(self.worker.session.attempt_keys(), {exact.key})

        self.observe(Scene("battle", scene.stage))
        self.observe(Scene("defeat", point=(173, 857)))
        editor.io.read.return_value = self.frame, scene
        self.observe(scene)
        self.assertEqual(editor.apply.call_args.args[0], secondary)
        self.assertEqual(self.worker.session.attempt_keys(), {exact.key, secondary.key})
        self.assertEqual(editor.scan.call_count, 2)
        self.assertEqual(self.worker.status.unrecognized, ())

    @patch("toolbox.mainline.Editor")
    def test_missing_units_remain_visible_with_fallback_and_clear_on_next_stage(self, edit):
        exact = chapter_guide(9, grid())
        near = replace(exact, anchor="stage-30-8", stages=(8,), board=source_board(list(family_roles())[15:30] + [None] * 10))
        scene = replace(self.scene, stage=(30, 9), boss=False)
        self.worker.chapter_cache[30] = (near, exact)
        editor = edit.return_value
        editor.scan.side_effect = [{u.family for u in exact.units[2:]}, set(BACKUP_CORE) - {"ashlarva"},
                                   {u.family for u in near.units}]
        editor.io.read.return_value = self.frame, scene
        editor.apply.return_value = lambda frame, native: True
        self.worker.fight_with_guide(self.worker.epoch, self.frame, scene)
        self.assertEqual(self.worker.status.guide_url, near.url)
        self.assertEqual(self.worker.status.unrecognized,
                         tuple(MissingPlacement(exact.board[i], "30-9", i) for i in (0, 1)))
        self.worker.set_stage((30, 10))
        self.worker.publish(self.frame, replace(scene, stage=(30, 10)), "")
        self.assertFalse(self.worker.status.unrecognized)

    @patch("toolbox.mainline.Editor")
    def test_unit_lost_during_placement_is_reported(self, edit):
        exact = chapter_guide(50, grid())
        self.worker.chapter_cache[30] = (exact,)
        editor = edit.return_value
        editor.scan.return_value = {u.family for u in exact.units}
        editor.apply.side_effect = UnrecognizedUnits({exact.board[3].family})
        with self.assertRaises(UnrecognizedUnits):
            self.worker.fight_with_guide(self.worker.epoch, self.frame, self.scene)
        self.worker.halt(self.worker.epoch, self.frame, self.scene, "布阵暂停")
        self.assertEqual(self.worker.status.unrecognized, (MissingPlacement(exact.board[3], "30-50", 3),))
        self.worker.send.assert_not_called()

    @patch("toolbox.mainline.Editor")
    def test_published_fourteen_requires_all_fourteen(self, edit):
        exact = chapter_guide(9, grid(14))
        scene = replace(self.scene, stage=(30, 9), boss=False)
        self.worker.chapter_cache[30] = (exact,)
        edit.return_value.scan.return_value = {u.family for u in exact.units[:-1]}
        self.worker.fight_with_guide(self.worker.epoch, self.frame, scene)
        edit.return_value.apply.assert_not_called()
        self.worker.send.assert_not_called()
        self.assertIn(exact.units[-1].name, self.worker.status.message)

    @patch("toolbox.mainline.Editor")
    def test_changed_lane_after_preflight_stops_before_placement(self, edit):
        scene = replace(self.scene, stage=(30, 53), boss=False)
        self.worker.set_stage(scene.stage)
        self.worker.chapter_cache[30] = ()
        editor = edit.return_value
        editor.scan.return_value = set(family_roles())
        editor.io.read.return_value = np.zeros_like(self.frame), scene
        with self.assertRaisesRegex(FormationError, "五路预览已变化"):
            self.worker.fight_with_guide(self.worker.epoch, self.frame, scene)
        editor.apply.assert_not_called()
        self.worker.send.assert_not_called()

    @patch("toolbox.mainline.Editor")
    def test_boss_without_same_stage_guide_pauses_before_board_input(self, edit):
        scene = replace(self.scene, stage=(30, 55))
        edit.return_value.scan.return_value = set()
        self.worker.chapter_cache[30] = (chapter_guide(56, grid()),)
        self.observe(scene)
        self.fetch_monsaba.assert_not_called()
        edit.return_value.apply.assert_not_called()
        self.worker.send.assert_not_called()
        self.assertFalse(self.worker.enabled.is_set())

    @patch("toolbox.mainline_formation.Portraits.download", side_effect=AssertionError("unexpected network"))
    @patch("toolbox.mainline_guides.fetch")
    @patch("toolbox.mainline.Editor")
    def test_cached_boss_guide_can_arrange_and_start_after_restarting(self, edit, fetch, download):
        with TemporaryDirectory() as directory:
            cache_dir = Path(directory)
            fetch.side_effect = (b"[]", critter_article(50, grid()), OSError("offline"), OSError("offline"))
            original, = fetch_chapter(30, cache_dir=cache_dir)
            self.worker.cache_dir = cache_dir
            editor = edit.return_value
            editor.scan.return_value = {u.family for u in original.units}
            editor.io.read.return_value = self.frame, self.scene
            editor.apply.return_value = lambda frame, native: True
            self.observe(self.scene)
        self.worker.portraits.load.assert_called_once_with(original.matching_sprites, cached_only=True)
        editor.apply.assert_called_once_with(replace(original, cached=True), original.matching_sprites)
        download.assert_not_called()
        self.worker.send.assert_called_once()
        self.assertTrue(self.worker.status.guide_cached)
        self.assertEqual(self.worker.status.guide_url, original.url)
