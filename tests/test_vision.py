import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from hunt.coins import _digit_templates, calibrated_balance, read_balance, read_lobby_balance
from hunt.density import SweepFloor, SweepTrack
from hunt.score import ScoreBadge, parse_player_score
from hunt.session import LOBBY_ROUTE, Scene
from hunt.sweep import SweepMonitor
from hunt.vision import (GrayEdgeKill, Profile, Reading, Reticle, ScaledTemplate, ShamanBody, Template,
                         lock_countdown_visible, read_number)
from toolbox.video import VideoFrame


class FakeOcr:
    def __init__(self, values):
        self.values = values

    def read(self, crops):
        assert len(crops) == len(self.values)
        assert crops[0][1].shape == (12, 25, 3)
        assert crops[1][1].shape == (12, 25)
        return self.values


class SweepDensity(unittest.TestCase):
    def test_prefers_a_visible_group_and_skips_effects_and_fixed_controls(self):
        reference = np.full((160, 220, 4), 185, dtype=np.uint8)
        reference[:, :, 3] = 0
        reference[20:130, 15:205, 3] = 255
        floor = SweepFloor(reference)
        image = reference[:, :, :3].copy()
        image[135:150, 100:125] = (20, 30, 40)
        image[36:53, 130:150] = (0, 242, 255)
        image[72:87, 95:114] = (140, 45, 125)
        image[93:110, 40:89] = (30, 23, 17)
        image[95:108, 42:87] = (213, 195, 163)
        self.assertIsNone(floor.aim(image))
        image[72:84, 45:58] = (50, 65, 25)
        image[65:77, 142:153] = (70, 32, 80)
        image[49:60, 152:162] = (55, 85, 26)
        image[81:91, 132:141] = (54, 47, 115)
        point, end = floor.aim(image)
        self.assertEqual(point, end)
        self.assertGreater(point[0], 130)
        x, y = point
        self.assertLess(int(image[y, x].max()), 145)
        self.assertIsNone(floor.aim(np.zeros_like(image)))

    def test_moving_target_gets_a_lead_without_turning_for_small_shifts(self):
        reference = np.full((160, 220, 4), 185, dtype=np.uint8)
        reference[:, :, 3] = 0
        reference[20:130, 15:205, 3] = 255
        floor = SweepFloor(reference)
        track = SweepTrack()

        def frame(x):
            image = reference[:, :, :3].copy()
            image[65:77, x:x+11] = (50, 65, 25)
            return image

        first, _ = floor.aim(frame(65), track, 100.)
        self.assertEqual(floor.aim(frame(66), track, 100.1), (first, first))
        lead, _ = floor.aim(frame(74), track, 100.2)
        self.assertGreaterEqual(lead[0], 85)
        another, _ = floor.aim(frame(152), track, 100.3)
        self.assertEqual(another[0], 157)

    def test_sweep_keeps_touching_groups_and_drops_score_outlines_and_stale_aims(self):
        reference = np.full((800, 360, 4), 185, np.uint8)
        reference[:, :, 3] = 0
        reference[250:536, 26:334, 3] = 255
        floor = SweepFloor(reference)
        self.assertAlmostEqual(floor.origin[1], 676 / 1.2, places=3)
        track = SweepTrack()
        scores = reference[:, :, :3].copy()
        for x in (222, 244, 266):
            cv2.rectangle(scores, (x, 350), (x+17, 374), (5, 4, 10), -1)
            cv2.rectangle(scores, (x+2, 352), (x+15, 372), (12, 183, 252), -1)
        field = scores.copy()
        field[374:457, 65:160] = (20, 81, 65)
        field[374:417, 95:130] = 185
        (x, y), _ = floor.aim(field, track, 1.)
        self.assertLess(field[y, x].max(), 145)
        self.assertLess(x, 160)
        self.assertIsNone(floor.aim(scores, track, 1.08))
        self.assertIsNone(track.aim)
        self.assertIsNone(track.centers)

    def test_sweep_leads_a_consistent_far_target_more_than_a_near_one(self):
        reference = np.full((800, 360, 4), 185, np.uint8)
        reference[:, :, 3] = 0
        reference[250:536, 26:334, 3] = 255
        floor = SweepFloor(reference)
        track = SweepTrack()
        for i in range(3):
            points = np.float32([[95+4*i, 496], [240+4*i, 290]])
            predicted = floor.predict(points, track, i / 10)
        near, far = (predicted - points)[:, 0]
        self.assertGreater(near, 0)
        self.assertGreater(far, near)
        np.testing.assert_array_equal(floor.predict(points, track, 1.), points)

    def test_sweep_follows_texture_when_the_densest_point_jumps_in_a_crowd(self):
        reference = np.full((800, 360, 4), 185, np.uint8)
        reference[:, :, 3] = 0
        reference[250:536, 26:334, 3] = 255
        floor = SweepFloor(reference)
        track = SweepTrack()
        gray = np.random.default_rng(44).integers(0, 240, (800, 360), dtype=np.uint8)
        for i, x in enumerate((205, 203, 201)):
            center = np.float32([[x, 350]])
            predicted = floor.predict(center, track, 100 + i * .1, np.roll(gray, i * 4, axis=1))
        self.assertGreater(predicted[0, 0], center[0, 0] + 10)
        np.testing.assert_array_equal(floor.predict(center, track, 101, gray), center)
        self.assertIsNone(track.velocity)

    def test_forward_lane_beats_a_lone_side_target_but_side_alone_is_still_valid(self):
        reference = np.full((800, 360, 4), 185, np.uint8)
        reference[:, :, 3] = 0
        reference[250:536, 26:334, 3] = 255
        floor = SweepFloor(reference)
        field = reference[:, :, :3].copy()
        field[496:521, 40:65] = (30, 70, 55)
        (x, _), _ = floor.aim(field)
        self.assertIn(x, range(40, 65))
        field[356:381, 170:195] = (30, 70, 55)
        (x, _), _ = floor.aim(field)
        self.assertIn(x, range(170, 195))

    def test_blue_sprite_survives_score_filter_and_beats_a_falling_red_sprite(self):
        reference = np.full((160, 220, 4), 185, np.uint8)
        reference[:, :, 3] = 0
        reference[20:130, 15:205, 3] = 255
        floor = SweepFloor(reference)
        image = reference[:, :, :3].copy()
        image[48:74, 45:71] = (0, 5, 114)
        image[42:65, 150:170] = (72, 40, 16)
        image[42:65:3, 150:170] = (216, 158, 58)
        (x, y), _ = floor.aim(image)
        self.assertIn(x, range(150, 170))
        self.assertIn(y, range(42, 65))

    def test_video_aim_keeps_a_brief_gap_and_moves_only_an_existing_touch(self):
        rng = np.random.default_rng(2)
        frame = rng.integers(0, 256, (160, 220, 3), dtype=np.uint8)
        anchors = {name: Template((x, 0, 16, 16), frame[:16, x:x+16].copy(), .93)
                   for name, x in (("badge", 12), ("exit", 120))}
        floor = Mock()
        floor.aim.side_effect = [((88, 64), (88, 64)), None, None, ((92, 64), (92, 64))]
        spec = {"anchors": ["badge", "exit"], "sweep": {"anchor": "exit"}, "controls": {"exit": "exit"}}
        profile = Mock(size=(220, 160), templates=anchors, sweep_floors={"arena": floor}, screens={"arena": spec})
        touch = Mock(holding=True)
        with patch("hunt.sweep.VideoStream"), patch("hunt.sweep.Thread"):
            monitor = SweepMonitor(Mock(), profile, "arena", touch, lambda: True)
        monitor.deadline = 102.
        self.assertEqual(monitor.observe(VideoFrame(frame, 100., 1)), (88, 64))
        self.assertEqual(monitor.observe(VideoFrame(frame, 100.09, 2)), (88, 64))
        touch.release.assert_not_called()
        self.assertIsNone(monitor.observe(VideoFrame(frame, 100.20, 3)))
        touch.release.assert_called_once_with()
        self.assertIsNone(monitor.current(100.56))

        monitor.video.error = None
        monitor.video.latest = VideoFrame(frame, 100.30, 4)

        def move(point, cancelled, *, move_only):
            self.assertEqual(point, (92, 64))
            self.assertTrue(move_only)
            self.assertFalse(cancelled())
            monitor.stop.set()
            return True

        touch.aim.side_effect = move
        with patch("hunt.sweep.perf_counter", return_value=100.31):
            monitor.run()
        touch.aim.assert_called_once()
        self.assertIsNone(monitor.current(100.32))

    def test_stalled_video_releases_the_last_aim_without_another_frame(self):
        monitor = SweepMonitor.__new__(SweepMonitor)
        monitor.deadline = 102.
        monitor.allowed = lambda: True
        monitor.touch = Mock(holding=True)
        monitor.latest = monitor.last_target = (100., (87, 45))
        monitor.stop = Mock()
        monitor.stop.is_set.side_effect = [False, False, True]
        monitor.error = None
        monitor.video = Mock(latest=VideoFrame(None, 100., 1), error=None)
        with patch("hunt.sweep.perf_counter", return_value=100.4):
            monitor.run()
        monitor.touch.release.assert_called_once_with()
        monitor.touch.aim.assert_not_called()
        self.assertIsNone(monitor.last_target)
        self.assertEqual(monitor.latest, (100.4, None))

    def test_video_badge_tolerates_resampling_but_releases_if_multiplier_changes(self):
        def badge(text):
            image = np.full((58, 194, 3), 48, dtype=np.uint8)
            cv2.rectangle(image, (12, 4), (183, 53), (240, 232, 179), -1)
            cv2.rectangle(image, (12, 4), (183, 53), (13, 13, 14), 3)
            cv2.putText(image, text, (27, 43), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (11, 13, 15), 4)
            return image

        exit_icon = np.full((50, 60, 3), 48, dtype=np.uint8)
        cv2.line(exit_icon, (15, 10), (45, 40), (235, 240, 250), 6)
        cv2.line(exit_icon, (15, 40), (45, 10), (235, 240, 250), 6)
        anchors = {"badge": Template((0, 0, 325, 125), badge("1x"), .99),
                   "exit": Template((0, 125, 325, 100), exit_icon, .93)}
        floor = Mock()
        floor.aim.return_value = ((60, 45), (60, 45))
        spec = {"anchors": ["badge", "exit"], "sweep": {"anchor": "exit"}, "controls": {"exit": "exit"}}
        profile = Mock(size=(350, 250), templates=anchors, sweep_floors={"arena": floor}, screens={"arena": spec})
        touch = Mock(holding=True)
        with patch("hunt.sweep.VideoStream"), patch("hunt.sweep.Thread"):
            monitor = SweepMonitor(Mock(), profile, "arena", touch, lambda: True)

        def frame(text, at, number):
            image = np.full((100, 140, 3), 48, dtype=np.uint8)
            preview = cv2.resize(badge(text), (75, 23), interpolation=cv2.INTER_AREA)
            image[9:32, 15:90] = preview
            shift = np.float32([[1, 0, .5], [0, 1, .3]])
            image[:50] = cv2.warpAffine(image[:50], shift, (140, 50))
            image[65:85, 50:74] = cv2.resize(exit_icon, (24, 20), interpolation=cv2.INTER_AREA)
            return VideoFrame(image, at, number)

        self.assertEqual(monitor.observe(frame("1x", 100., 1)), (150, 112))
        touch.release.assert_not_called()
        monitor.deadline = 102.
        self.assertIsNone(monitor.observe(frame("200x", 100.1, 2)))
        self.assertEqual(monitor.current(100.2), (100.1, None))
        self.assertIsNone(monitor.current(100.5))
        touch.release.assert_called_once_with()
        floor.aim.assert_called_once()


class PlayerScore(unittest.TestCase):
    def test_calibrated_coin_label_accepts_one_complete_read(self):
        self.assertEqual(read_balance(["44 ． 14 万", "44 ， 14 万", "44 口 4 万"]), (441400, 100))
        self.assertEqual(read_balance(["）45.7 万", "45.70万", "45 画 7 万"]), (457000, 100))
        self.assertEqual(read_balance(["44 ． 14 万", "44 ． 74 万", "4414 万"]), (441400, 100))
        self.assertEqual(read_balance(["", "?", "31.84 万"]), (318400, 100))

    def test_dropped_decimal_can_only_corroborate_a_clear_balance(self):
        self.assertEqual(read_balance(["3L94 万", "31 94 万", "31 · 94 万", "31 94 万"]), (319400, 100))
        self.assertIsNone(read_balance(["31 94 万", "31 94 万", "3L94 万"]))
        self.assertEqual(read_balance(["31 94 万", "31.84 万", "31.94 万", "31 94 万"]), (318400, 100))

    def test_integer_balance_accepts_zero_and_prefers_a_complete_unit(self):
        for label in ("0", "9", "16", "116", "7763"):
            self.assertEqual(read_balance(["", label, "?"]), (int(label), 1))
        self.assertEqual(read_balance(["7763", "7768", ""]), (7763, 1))
        self.assertEqual(read_balance(["7763", "7763", "77.63万"]), (776300, 100))

    def test_lobby_recovers_with_digit_shapes_when_ocr_drops_decimal_or_misreads_one(self):
        image = np.zeros((96, 432, 3), dtype=np.uint8)
        x = 44
        atlas = _digit_templates().glyphs[0]
        for index, digit in enumerate((4, 7, 2, 3)):
            if index == 2:
                image[48:53, x:x+5] = 255
                x += 10
            glyph = atlas[digit].astype(np.uint8) * 255
            left, top, width, height = cv2.boundingRect(glyph)
            trimmed = glyph[top:top+height, left:left+width]
            image[53-height:53, x:x+width] = trimmed[:, :, None]
            x += width + 6
        suffix = x
        image[21:53, suffix:suffix+35] = 255
        region = (37, 17, suffix + 38 - 37, 42)
        ocr = Mock()
        ocr.read.side_effect = lambda crops: ["4L23 万"] * len(crops)
        self.assertEqual(read_lobby_balance(image, region, ["4723 万"] * 3, ocr), (472300, 100))

        image[:, suffix+12:] = 0
        self.assertIsNone(read_lobby_balance(image, region, ["4723 万"] * 3, ocr))

    def test_score_read_reconciles_decimal_and_unit(self):
        self.assertEqual(parse_player_score("3033 万 分", "30.33FJh", "30 · 33 万 分"), 303300)
        self.assertEqual(parse_player_score("3329 分", "3329B", "3329 分"), 3329)
        self.assertIsNone(parse_player_score("3033 万 分", "3033", "3033 万 分"))
        self.assertEqual(parse_player_score("3033 万 分", "30.23", "30.33 万 分"), 303300)
        self.assertEqual(parse_player_score("", "", "0 分"), 0)
        self.assertIsNone(parse_player_score("", "30.33", ""))

    def test_complete_score_requires_the_leading_digit_and_all_zeros(self):
        random = np.random.default_rng(12)
        expected = random.normal(0, 1, size=(32, 210)).astype(np.float32)
        self.assertTrue(ScoreBadge.digits_match(expected, expected))
        different = expected.copy()
        different[:, 30:60] *= -1
        self.assertFalse(ScoreBadge.digits_match(different, expected))
        clipped = expected.copy()
        clipped[:, 180:] = 0
        self.assertFalse(ScoreBadge.digits_match(clipped, expected))

    def test_clipped_gray_requires_recent_shaman_hit_and_smoke_at_same_edge(self):
        detector = GrayEdgeKill.__new__(GrayEdgeKill)
        detector.size = (432, 960)
        detector.avatar, detector.hit, detector.popup = Mock(), Mock(), Mock()
        detector.seen_avatar = detector.seen_hit = None
        purple = np.full((960, 432, 3), (180, 50, 150), np.uint8)
        detector.avatar.match.return_value = None
        detector.hit.match.return_value = None
        detector.popup.position.return_value = (382, 240)
        self.assertFalse(detector.observe(purple, 1.0))
        detector.avatar.match.return_value = (401, 284)
        self.assertFalse(detector.observe(purple, 2.0))
        detector.avatar.match.return_value = None
        detector.hit.match.return_value = (390, 225)
        self.assertFalse(detector.observe(np.zeros_like(purple), 4.8))
        detector.hit.match.return_value = None
        detector.popup.position.return_value = (200, 240)
        self.assertFalse(detector.observe(purple, 5.3))
        detector.popup.position.return_value = (382, 240)
        self.assertTrue(detector.observe(purple, 5.4))
        self.assertFalse(detector.observe(purple, 5.5))


class Vision(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name)
        self.profile_path = path / "profile.json"
        self.image = np.zeros((220, 120, 3), dtype=np.uint8)
        rng = np.random.default_rng(2)
        templates = {}
        names = ("hud", "multiplier", "coin", "stock", "cost", "shot", "shaman",
                 "active", "inactive", "lock_on_shaman")
        for index, name in enumerate(names):
            x, y = 3, 3 + index * 20
            pixels = rng.integers(0, 256, (12, 12, 3), dtype=np.uint8)
            self.image[y:y+12, x:x+12] = pixels
            (path / f"{name}.png").write_bytes(cv2.imencode(".png", pixels)[1].tobytes())
            templates[name] = {"file": f"{name}.png", "region": [0, y, 25, 12]}
        self.profile_data = {
            "size": [120, 220],
            "templates": templates,
            "screens": {"arena_200": {
                "screen": "arena", "multiplier": 200, "anchors": ["hud", "multiplier"],
                "controls": {"shot": "shot"},
                "signals": {"shaman": "shaman", "lock_active": "active",
                            "lock_inactive": "inactive", "lock_on_shaman": "lock_on_shaman"},
                "fields": {
                    "coins": {"anchor": "coin", "region": [30, 0, 25, 12]},
                    "locks": {"anchor": "stock", "region": [30, 20, 25, 12]},
                    "cost": {"anchor": "cost", "region": [30, 40, 25, 12], "expected": 200},
                    "multiplier": {"anchor": "multiplier", "region": [30, 60, 25, 12], "expected": 200},
                },
            }},
        }
        self.erase("inactive")
        self.texts = ["20,000", "20 000", "5", "5", "200", "200", "200", "200"]

    def erase(self, template):
        _, y, _, _ = self.profile_data["templates"][template]["region"]
        self.image[y:y+12, :25] = 0

    def profile(self):
        self.profile_path.write_text(json.dumps(self.profile_data), encoding="utf-8")
        return Profile(self.profile_path)

    def configure_r3_lobby(self):
        self.profile_data["size"] = [1080, 2400]
        templates = self.profile_data["templates"]
        templates["lobby_title"] = templates.pop("hud")
        templates["lobby_badge_200"] = dict(templates.pop("multiplier"), region=[608, 1567, 252, 106])
        self.profile_data["screens"] = {"lobby-200": {
            "screen": "lobby", "multiplier": 200, "anchors": ["lobby_title", "lobby_badge_200"],
            "blocked_by": ["inactive"], "controls": {"enter_200": "shot", "select_lower": "stock"},
            "fields": {"coins": {"anchor": "coin", "region": [135, 62, 151, 46], "display_step": 100}},
        }}

    def test_incomplete_r3_recognizes_500_digits_without_inheriting_the_200_start_button(self):
        self.configure_r3_lobby()
        profile = self.profile()
        self.assertNotIn("lobby-500", json.loads(self.profile_path.read_text(encoding="utf-8"))["screens"])
        frame = np.zeros((2400, 1080, 3), np.uint8)
        frame[:220, :120] = self.image
        frame[1599:1638, 656:734] = profile.templates["lobby_badge_500"].pixels

        def read():
            return profile.read(frame, None, read_lobby_coins=False)

        self.assertEqual(read().screen_name, "lobby-500")
        self.assertEqual(read().controls, {"select_lower": (9, 69)})
        self.assertEqual(profile.screens["lobby-500"]["fields"], profile.screens["lobby-200"]["fields"])
        frame[163:175, 3:15] = profile.templates["inactive"].pixels
        self.assertEqual(read().scene.screen, "unknown")
        frame[163:175, 3:15] = 0
        frame[1570:1582, 620:632] = profile.templates["lobby_badge_200"].pixels
        self.assertEqual(read().scene.screen, "unknown")
        frame[1599:1638, 656:734] = 0
        self.assertEqual(read().screen_name, "lobby-200")
        self.assertIn("enter_200", read().controls)

    def test_r3_adds_the_500_arena_badge_and_keeps_200_stock_and_margins_separate(self):
        self.configure_r3_lobby()
        templates = self.profile_data["templates"]
        templates["lobby_higher"] = templates["cost"]
        templates["arena_badge_200"] = dict(templates["lobby_badge_200"], region=[516, 0, 238, 99])
        templates["arena_coin"], templates["arena_exit"] = templates["coin"], templates["shot"]
        target = np.zeros((100, 100, 3), np.uint8)
        cv2.circle(target, (50, 50), 32, (255, 255, 255), 9)
        self.profile_path.with_name("target.png").write_bytes(cv2.imencode(".png", target)[1].tobytes())
        templates["target"] = {"file": "target.png", "region": [400, 300, 200, 200]}
        screens = self.profile_data["screens"]
        screens["arena-200"] = {
            "screen": "arena", "multiplier": 200, "anchors": ["arena_badge_200", "arena_coin", "arena_exit"],
            "controls": {"exit": "arena_exit", "lock": "stock"}, "target_reticle": "target",
            "fields": {"coins": {"anchor": "arena_coin", "region": [30, 0, 25, 12]},
                       "locks": {"anchor": "arena_badge_200", "region": [30, 20, 25, 12]}},
            "signals": {"shaman_body": "target", "shaman_edge": "shaman", "lock_on_shaman": "lock_on_shaman",
                        "lock_active": "active", "lock_inactive": "inactive"},
            "player_score_region": [30, 40, 25, 12],
            "auto_spend_rate": 600, "auto_stop_margin": 500, "auto_total_margin": 2600,
        }
        profile = self.profile()
        self.assertNotIn("arena-500", json.loads(self.profile_path.read_text(encoding="utf-8"))["screens"])
        self.assertEqual(profile.screens["arena-200"], screens["arena-200"])
        self.assertNotIn("player_score_region", profile.screens["arena-500"])
        self.assertIn("select_higher", profile.screens["lobby-200"]["controls"])
        self.assertEqual(profile.screens["lobby-500"]["controls"], {"enter_500": "shot", "select_lower": "stock"})
        frame = np.zeros((2400, 1080, 3), np.uint8)
        frame[:220, :120] = self.image
        frame[31:77, 582:742] = profile.templates["arena_badge_500"].pixels
        ocr = FakeOcr(["90,000", "90000", "7", "7"])
        reading = profile.read(frame, ocr, prepare_exit=True)
        self.assertEqual((reading.screen_name, reading.scene.locks, reading.scene.coins), ("arena-500", 7, 90000))
        self.assertEqual((reading.scene.auto_spend_rate, reading.scene.auto_total_margin), (1500, 6500))
        frame[5:17, 520:532] = profile.templates["arena_badge_200"].pixels
        self.assertEqual(profile.read(frame, None).scene.screen, "unknown")
        # A 500x lock needs a complete carousel and usable Shaman body templates.
        for level in LOBBY_ROUTE[:-1]:
            profile.screens[f"lobby-{level}"] = {
                "screen": "lobby", "multiplier": level,
                "controls": {"select_lower": "stock", "select_higher": "lobby_higher", "enter_1": "shot"},
            }
        profile.screens["arena-1"] = {"screen": "arena", "multiplier": 1, "sweep": {}}
        profile.validate_for_input()
        self.assertTrue(profile.verified_500)
        profile.shaman_bodies["arena-500"].patterns.clear()
        profile.validate_for_input()
        self.assertFalse(profile.verified_500)

    def test_custom_500_lobby_needs_its_own_entry_and_a_verified_arena(self):
        self.profile_data["screens"] = {"highest": {
            "screen": "lobby", "multiplier": 500, "anchors": ["hud", "multiplier"],
            "controls": {"select_lower": "stock"},
        }}
        self.assertEqual(self.profile().read(self.image, None).scene.multiplier, 500)
        spec = self.profile_data["screens"]["highest"]
        spec["controls"]["enter_200"] = "shot"
        with self.assertRaisesRegex(ValueError, "500 倍大厅"):
            self.profile()
        spec["controls"] = {"enter_500": "shot", "select_lower": "stock"}
        profile = self.profile()
        self.assertIn("enter_500", profile.read(self.image, None).controls)
        self.assertFalse(profile.verified_500)
        spec["multiplier"] = 200
        with self.assertRaisesRegex(ValueError, "500 倍大厅"):
            self.profile()

    def test_arena_multiplier_ocr_distinguishes_500_from_200_and_checks_margins(self):
        spec = self.profile_data["screens"].pop("arena_200")
        self.profile_data["screens"]["arena_500"] = spec
        spec.update(multiplier=500, auto_stop_margin=1500, auto_total_margin=6500, auto_spend_rate=1500)
        spec["fields"]["multiplier"]["expected"] = spec["fields"]["cost"]["expected"] = 500
        ocr = Mock()
        ocr.read.return_value = self.texts[:4] + ["500"] * 4
        scene = self.profile().read(self.image, ocr).scene
        self.assertTrue(scene.hunt_arena)
        self.assertEqual((scene.multiplier, scene.cost, scene.auto_total_margin), (500, 500, 6500))
        ocr.read.return_value[-1] = "200"
        self.assertEqual(self.profile().read(self.image, ocr).scene.screen, "unknown")
        spec["auto_stop_margin"] = 200
        with self.assertRaisesRegex(ValueError, "500 倍自动开火"):
            self.profile()

    def test_balance_crop_moves_with_its_verified_coin_icon(self):
        coins = self.profile_data["screens"]["arena_200"]["fields"]["coins"]
        coins["anchor_reference"] = [4, 48]
        expected = self.image[1:13, 35:60]
        expected[:] = (43, 82, 130)
        ocr = Mock()
        ocr.read.return_value = self.texts
        self.profile().read(self.image, ocr)
        np.testing.assert_array_equal(ocr.read.call_args.args[0][0][1], expected)

    def test_quantized_balance_corroborates_reads_from_both_crop_batches(self):
        self.profile_data["screens"]["arena_200"]["fields"]["coins"]["display_step"] = 100
        ocr = Mock()
        ocr.read.side_effect = [
            ["3L54 万", "31 ，54 万", "3L54 万", *self.texts[2:]],
            ["3L54 万", "31 · 54 万", "3L54 万", "", "", ""],
        ]
        result = self.profile().read(self.image, ocr)
        self.assertEqual(result.scene.coins_quantized, 315400)

    def arena_wallet(self, label, *, calibrated=True):
        # The base crop covers the prefix. The anchored, wider view includes the entire label.
        coins = {"anchor": "coin", "region": [30, 110, 25, 32]}
        if calibrated:
            coins["display_step"] = 100
        self.profile_data["screens"]["arena_200"].update(fields={"coins": coins}, controls={"exit": "shot"})
        self.image[110:142, 30:] = 0
        cv2.putText(self.image, label, (33, 133), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
        return self.profile()

    def test_arena_accepts_one_complete_integer_and_rejects_a_longer_phantom_read(self):
        for label, reads in (("5421", ["54", "54 21", "54"]), ("54", ["5421", "54", "5421"]),
                             ("0", ["", "0", ""]), ("221", ["22", "221", ""])):
            with self.subTest(label=label):
                profile = self.arena_wallet(label)
                ocr = Mock()
                ocr.read.return_value = reads
                result = profile.read(self.image, ocr)
                self.assertEqual(result.scene.coins, int(label))
                ocr.read.assert_called_once()

    def test_arena_checks_disagreeing_digits_before_using_the_first_amount(self):
        profile = self.arena_wallet("7178")
        ocr = Mock()
        ocr.read.return_value = ["1178", "7178", "| 7178"]
        self.assertEqual(profile.read(self.image, ocr).scene.coins, 7178)
        ocr.read.assert_called_once()
        ocr.read.side_effect = [["7178", "1178", ""], ["1178", "7178", "", "", "", ""]]
        reading = profile.read(self.image, ocr)
        self.assertIsNone(reading.scene.coins)
        self.assertIsNotNone(reading.balance_crop)

    def test_calibrated_balance_counts_each_crop_once_and_checks_the_decimal(self):
        groups = [("1178", "1 178", "》1178"), ("7178",)]
        self.assertIsNone(calibrated_balance(groups, 4, None))
        self.assertEqual(calibrated_balance([*groups, ("7178",)], 4, None), (7178, 1))
        self.assertIsNone(calibrated_balance([("7178", "1178")], 4, None))
        self.assertIsNone(calibrated_balance([("5.37万",), ("5.87万",)], 0, (1, 2)))
        self.assertIsNone(calibrated_balance([("| 37 万",), ("537 万",)], 0, (1, 2)))
        self.assertEqual(calibrated_balance([("丐 37 万",), ("巧 · 37 万",), ("| 5 · 37 万",)],
                                            0, (1, 2)), (53700, 100))

    def test_arena_checks_wan_label_layout_before_accepting_a_lock_balance(self):
        profile = self.arena_wallet("")
        for x in (33, 41, 53, 61):
            self.image[116:133, x:x+5] = 235
        self.image[130:133, 49:52] = 235
        self.image[116:133, 70:86] = 235
        ocr = Mock()
        for truncated in ("73", "73 万"):
            with self.subTest(truncated=truncated):
                ocr.read.side_effect = lambda crops: [truncated] * len(crops)
                reading = profile.read(self.image, ocr, recheck_balance=True)
                self.assertIsNone(reading.scene.coins)
                self.assertIsNone(reading.scene.coins_quantized)
                self.assertIsNotNone(reading.balance_crop)

        ocr.read.side_effect = lambda crops: ["46.73 万" if len(crops) == 6 else "73 万"] * len(crops)
        reading = profile.read(self.image, ocr)
        self.assertEqual(reading.scene.coins_quantized, 467300)
        # If the leading digits disappear entirely, the suffix starts too far from the coin icon.
        self.image[110:142, 32:53] = 0
        ocr.read.side_effect = lambda crops: ["73 万"] * len(crops)
        self.assertIsNone(profile.read(self.image, ocr).scene.coins_quantized)
        # A genuine whole-wan label starts at the usual position.
        self.image[110:142, 33:66] = self.image[110:142, 53:86].copy()
        self.image[110:142, 66:] = 0
        self.assertEqual(profile.read(self.image, ocr).scene.coins_quantized, 730000)

    def test_arena_recovers_digits_when_ocr_only_reads_the_tail_next_to_the_gold_icon(self):
        for whole, fraction, amount in (("1", "68", 16800), ("46", "73", 467300)):
            with self.subTest(amount=amount):
                profile = self.arena_wallet("")
                # The bright rim enters the crop at the same height as a digit.
                self.image[117:131, 30:32] = (45, 220, 255)
                x = 34
                for char in whole + "." + fraction:
                    if char == ".":
                        self.image[130:133, x:x+3] = 255
                        x += 5
                        continue
                    glyph = _digit_templates().glyphs[0][int(char)].astype(np.uint8) * 255
                    left, top, w, h = cv2.boundingRect(glyph)
                    glyph = cv2.resize(glyph[top:top+h, left:left+w], (round(w * 16 / h), 16))
                    self.image[117:133, x:x+glyph.shape[1]] = glyph[:, :, None]
                    x += glyph.shape[1] + 2
                self.image[116:134, x:x+16] = 255
                ocr = Mock()
                ocr.read.side_effect = lambda crops: [fraction + " 万"] * len(crops)
                # This narrow crop clips the suffix.
                self.assertIsNone(profile.read(self.image, ocr).scene.coins_quantized)
                self.profile_data["screens"]["arena_200"]["fields"]["coins"]["region"][2] = 57
                profile = self.profile()
                for partial in (fraction, fraction + " 万"):
                    ocr.read.side_effect = lambda crops: [partial] * len(crops)
                    scene = profile.read(self.image, ocr, recheck_balance=True).scene
                    self.assertIsNone(scene.coins)
                    self.assertEqual(scene.coins_quantized, amount)
                self.image[116:134, x:x+16] = 0
                self.assertIsNone(profile.read(self.image, ocr).scene.coins_quantized)

    def test_only_prefixes_stay_unknown_until_wider_native_crop_recovers_full_balance(self):
        profile = self.arena_wallet("5421")
        ocr = Mock()
        ocr.read.side_effect = lambda crops: ["54"] * len(crops)
        first = profile.read(self.image, ocr)
        self.assertIsNone(first.scene.coins)
        self.assertIsNone(first.scene.coins_quantized)
        self.assertEqual(first.balance_texts, (("54",),) * 9)
        np.testing.assert_array_equal(first.balance_crop, self.image[110:142, 30:87])
        initial_width = ocr.read.call_args_list[0].args[0][0][1].shape[1]
        ocr.read.side_effect = None
        ocr.read.return_value = ["54", "", "5421"]
        fresh = profile.read(self.image, ocr, recheck_balance=True)
        self.assertEqual(fresh.scene.coins, 5421)
        self.assertGreater(ocr.read.call_args.args[0][0][1].shape[1], initial_width)

    def test_legacy_integer_crop_also_skips_a_prefix(self):
        profile = self.arena_wallet("5421", calibrated=False)
        ocr = Mock()
        ocr.read.return_value = ["54", "5421"]
        self.assertEqual(profile.read(self.image, ocr).scene.coins, 5421)
        ocr.read.assert_called_once()

    def test_calibrated_lobby_reads_the_exact_balance_below_ten_thousand(self):
        spec = self.profile_data["screens"]["arena_200"]
        spec.update(screen="lobby", controls={"enter_200": "shot"}, signals={},
                    fields={"coins": {"anchor": "coin", "region": [30, 110, 65, 32], "display_step": 100}})
        cv2.putText(self.image, "7763", (33, 133), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
        ocr = Mock()
        ocr.read.return_value = ["77", "7763", "7763"]
        reading = self.profile().read(self.image, ocr)
        self.assertEqual(reading.scene.coins, 7763)
        self.assertIsNone(reading.scene.coins_quantized)
        ocr.read.assert_called_once()

    def test_lobby_reframes_balance_when_the_decimal_disappears(self):
        spec = self.profile_data["screens"]["arena_200"]
        spec.update(screen="lobby", controls={"enter_200": "shot"}, signals={},
                    fields={"coins": {"anchor": "coin", "region": [30, 5, 25, 12], "display_step": 100}})
        ocr = Mock()
        ocr.read.side_effect = [
            ["2531 万"] * 3,
            ["2531 万"],
            ["2531 万", "25.31 万", "", "", "", ""],
        ]
        profile = self.profile()
        without_debit = profile.read(self.image, ocr, read_lobby_coins=False)
        self.assertEqual(without_debit.scene.screen, "lobby")
        self.assertIn("enter_200", without_debit.controls)
        ocr.read.assert_not_called()
        reading = profile.read(self.image, ocr)
        self.assertEqual(reading.scene.coins_quantized, 253100)
        first = ocr.read.call_args_list[0].args[0][0][1]
        expanded = ocr.read.call_args_list[2].args[0][0][1]
        self.assertGreater(expanded.shape[1], first.shape[1])
        self.assertGreater(expanded.shape[0], first.shape[0])

    def test_lobby_rejects_truncated_balance_and_recovers_with_view_of_full_label(self):
        spec = self.profile_data["screens"]["arena_200"]
        spec.update(screen="lobby", controls={"enter_200": "shot"}, signals={},
                    fields={"coins": {"anchor": "coin", "region": [32, 13, 52, 26], "display_step": 100}})
        self.erase("coin")
        for x in (36, 45, 60, 69, 78):
            self.image[18:33, x:x+5] = 235
        self.image[30:33, 54:57] = 235
        ocr = Mock()
        ocr.read.side_effect = [
            ["23 万", "23 万", "4L23 万"],
            ["47.23 万", "47 23 万", ""],
        ]
        reading = self.profile().read(self.image, ocr)
        self.assertEqual(reading.scene.coins_quantized, 472300)
        self.assertEqual(ocr.read.call_count, 2)
        self.assertIn("enter_200", reading.controls)

    def test_lobby_does_not_settle_if_all_crops_omit_the_leading_digits(self):
        spec = self.profile_data["screens"]["arena_200"]
        spec.update(screen="lobby", controls={"enter_200": "shot"}, signals={},
                    fields={"coins": {"anchor": "coin", "region": [32, 13, 52, 26], "display_step": 100}})
        for x in (36, 45, 60, 69, 78):
            self.image[18:33, x:x+5] = 235
        self.image[30:33, 54:57] = 235
        ocr = Mock()
        ocr.read.side_effect = lambda crops: ["23 万"] * len(crops)
        reading = self.profile().read(self.image, ocr)
        self.assertIsNone(reading.scene.coins_quantized)
        self.assertEqual(ocr.read.call_count, 3)

    def test_lobby_requires_the_white_label_to_accept_whole_wan(self):
        spec = self.profile_data["screens"]["arena_200"]
        spec.update(screen="lobby", controls={"enter_200": "shot"}, signals={},
                    fields={"coins": {"anchor": "coin", "region": [32, 13, 52, 26], "display_step": 100}})
        ocr = Mock()
        ocr.read.side_effect = lambda crops: ["73 万"] * len(crops)
        profile = self.profile()
        self.assertIsNone(profile.read(self.image, ocr).scene.coins_quantized)
        self.image[18:33, 28:31] = (45, 220, 255)
        for x in (36, 45):
            self.image[18:33, x:x+6] = 240
        self.image[17:34, 55:70] = 240
        self.assertEqual(profile.read(self.image, ocr).scene.coins_quantized, 730000)

    def test_exit_recheck_still_reads_configured_multiplier(self):
        profile = self.profile()
        reading = profile.read(self.image, FakeOcr(["200", "200"]), exit_only=True, recheck_exit=True)
        self.assertEqual((reading.scene.screen, reading.scene.multiplier), ("arena", 200))
        self.assertEqual((reading.scene.coins, reading.scene.locks), (None, None))
        reading = profile.read(self.image, FakeOcr(["20", "20"]), exit_only=True, recheck_exit=True)
        self.assertEqual(reading.scene.screen, "unknown")

    def test_conflicting_supported_room_multipliers_block_even_exit_recheck(self):
        profile = self.profile()
        for labels, expected in ((["２００ 倍 场", ""], "arena"), (["200", "1 倍 场"], "unknown"),
                                 (["1", "200"], "unknown"), (["2.00倍场", "2000"], "unknown")):
            with self.subTest(labels=labels):
                result = profile.read(self.image, FakeOcr(labels), exit_only=True, recheck_exit=True)
                self.assertEqual(result.scene.screen, expected)

    def test_countdown_during_hourglass_flip_needs_four_digits_and_a_colon(self):
        image = np.zeros((102, 137, 3), np.uint8)
        template = Template((0, 0, 137, 102), None, .94)
        for x in (34, 53, 80, 97):
            image[36:58, x:x+16] = 235
            image[40:54, x+5:x+11] = 0
        self.assertFalse(lock_countdown_visible(image, template))
        image[43:47, 72:77] = 240
        self.assertFalse(lock_countdown_visible(image, template))
        image[54:58, 72:77] = 240
        self.assertTrue(lock_countdown_visible(image, template))
        image[36:58, 97:] = 0
        self.assertFalse(lock_countdown_visible(image, template))

    def test_retarget_accepts_a_mirrored_red_mask_but_never_a_portrait_platform_or_active_target(self):
        pixels = np.full((94, 94, 3), (15, 185, 245), np.uint8)
        cv2.ellipse(pixels, (30, 45), (16, 35), 10, 0, 360, (5, 5, 20), -1)
        cv2.circle(pixels, (72, 23), 14, (5, 5, 20), -1)
        cv2.rectangle(pixels, (55, 66), (93, 83), (3, 3, 45), -1)
        mask = cv2.flip(cv2.resize(pixels, (47, 47), interpolation=cv2.INTER_AREA), 1)
        mask[:, :, :2] = 0
        icon = np.random.default_rng(87).integers(0, 256, (38, 38, 3), dtype=np.uint8)
        ready = Template((730, 1560, 80, 80), icon, .93)
        body = ShamanBody(Template((0, 440, 864, 1040), pixels, .85), 864, ready)
        profile = Profile.__new__(Profile)
        profile.shaman_bodies = {"arena": body}
        frame = np.zeros((960, 432, 3), np.uint8)
        frame[280:327, 342:389] = mask
        scene = Scene("arena", 200, reticle_mode=True, reticle_point=(140, 300), lock_active=True)
        reading = Reading(scene, {"exit": (432, 1860)}, "arena")
        live = profile.with_shaman_body(reading, frame)
        self.assertEqual(live.scene.shaman_body, (365, 303))
        self.assertEqual(live.controls["retarget"], (730, 606))
        self.assertTrue(live.scene.other_shaman)
        hidden = Reading(Scene("arena", 200, reticle_mode=True, lock_active=True), reading.controls, "arena")
        waiting = profile.with_shaman_body(hidden, frame, opening_portrait=(44, 560))
        self.assertTrue(waiting.scene.other_shaman)
        self.assertNotIn("retarget", waiting.controls)
        same = profile.with_shaman_body(hidden, frame, opening_portrait=(810, 560))
        self.assertIsNone(same.scene.other_shaman)
        self.assertIsNone(body.position(frame, (337, 292), None))
        self.assertIsNone(body.position(frame, (140, 300), (736, 610)))
        frame[785:804, 372:391] = cv2.resize(icon, (19, 19), interpolation=cv2.INTER_AREA)
        self.assertIsNone(body.position(frame, (140, 300), None))
        self.assertEqual(profile.opening_body(frame, "arena", (44, 590)), (365, 303))
        self.assertIsNone(profile.opening_body(frame, "arena", (802, 583)))
        frame[:] = 0
        frame[457:504, 12:59] = mask
        self.assertIsNone(body.position(frame, (140, 300), None))
        frame[280:327, 342:389] = (0, 0, 215)
        self.assertIsNone(body.position(frame, (140, 300), None))

        # A clean mask can show less gold than a mask in the hit animation.
        frame[:] = 0
        mask[:, :, :2] = (145, 155)
        frame[280:327, 342:389] = mask
        self.assertIsNone(body.position(frame, (140, 300), None))
        y, x = np.where(mask[2:-2, 2:-2, 2] >= 195)
        frame[282 + y[:380], 344 + x[:380], :2] = (15, 185)
        self.assertEqual(body.position(frame, (140, 300), None), (365, 303))
        self.assertIsNone(body.position(frame, (140, 300), (730, 606)))

    def test_reticle_recovers_nearly_half_clipped_at_the_left_edge(self):
        detector = Reticle.__new__(Reticle)
        detector.scale = 1
        pattern = np.zeros((68, 68), dtype=np.uint8)
        cv2.circle(pattern, (34, 34), 25, 255, 4)
        cv2.line(pattern, (34, 0), (34, 21), 255, 4)
        cv2.line(pattern, (47, 34), (67, 34), 255, 4)
        detector.patterns = [pattern]
        frame = np.zeros((960, 432, 3), dtype=np.uint8)
        frame[619:687, :36] = pattern[:, 32:, None]
        self.assertEqual(detector.near_position(frame, (23, 676)), (2, 653))

    def test_reticle_recovers_lower_tab_at_all_four_edges(self):
        pattern = np.zeros((68, 68, 3), dtype=np.uint8)
        cv2.circle(pattern, (34, 34), 24, (255, 255, 255), 5)
        cv2.line(pattern, (34, 3), (34, 23), (255, 255, 255), 6)
        cv2.line(pattern, (34, 48), (34, 64), (255, 255, 255), 6)
        cv2.line(pattern, (46, 34), (64, 34), (255, 255, 255), 6)
        detector = Reticle(Template((0, 0, 432, 960), pattern, .85), 432)
        frame = np.zeros((960, 432, 3), dtype=np.uint8)
        cv2.circle(frame, (400, 672), 33, (255, 255, 255), 2)
        self.assertIsNone(detector.covered_position(frame, (400, 672)))
        frame[712:732, 380:] = pattern[48:, :52]
        self.assertEqual(detector.covered_position(frame, (400, 672)), (414, 698))
        frame[212:232, 380:] = pattern[48:, :52]
        self.assertEqual(detector.covered_position(frame, (400, 286), after_portrait=True), (414, 198))
        left = cv2.flip(frame, 1)
        self.assertEqual(detector.covered_position(left, (32, 672)), (18, 698))
        self.assertEqual(detector.covered_position(left, (32, 286), after_portrait=True), (18, 198))
        self.assertIsNone(detector.covered_position(left, (400, 286)))

    def test_lower_portrait_can_hide_the_reticle_as_it_moves_into_the_arena(self):
        pattern = np.zeros((68, 68, 3), dtype=np.uint8)
        white = (255, 255, 255)
        cv2.circle(pattern, (34, 34), 24, white, 5)
        for start, end in (((34, 3), (34, 23)), ((34, 48), (34, 64)),
                           ((46, 34), (64, 34)), ((3, 34), (22, 34))):
            cv2.line(pattern, start, end, white, 6)
        detector = Reticle(Template((0, 0, 432, 960), pattern, .85), 432)
        arc = np.zeros((960, 432, 3), dtype=np.uint8)
        arc[714:734, 12:80] = pattern[48:]
        self.assertEqual(detector.covered_position(arc, (17, 673)), (47, 700))
        self.assertEqual(detector.covered_position(cv2.flip(arc, 1), (415, 673)), (385, 700))
        self.assertIsNone(detector.covered_position(arc, (17, 673), after_portrait=True))
        # As the target rises, only the inward-facing side tab remains.
        side = np.zeros_like(arc)
        side[636:704, 49:77] = pattern[:, 40:]
        cv2.circle(side, (17, 673), 31, white, 3)
        for image, x, center in ((side, 40, 43), (cv2.flip(side, 1), 392, 388)):
            with self.subTest(x=x):
                self.assertIsNone(detector.near_position(image, (x, 674)))
                self.assertIsNone(detector.near_position(image, (x, 712), beside_portrait=True))
                self.assertEqual(detector.near_position(image, (x, 674), beside_portrait=True), (center, 670))

    def test_shaman_portrait_matches_clipped_lower_edges_but_not_the_inside(self):
        colors = np.random.default_rng(3).integers(0, 256, (25, 25, 3), dtype=np.uint8)
        pixels = cv2.resize(colors, (100, 100), interpolation=cv2.INTER_NEAREST)
        detector = ScaledTemplate(Template((0, 100, 400, 100), pixels, .85), edge_bottom=360)
        pattern = cv2.resize(pixels, (50, 50), interpolation=cv2.INTER_AREA)
        part = cv2.resize(pattern[:, 14:], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        frame = np.zeros((420, 400, 3), dtype=np.uint8)
        frame[242:342, :72] = part
        self.assertEqual(detector.position(frame), (22, 292))
        self.assertIsNone(detector.position(frame, exclude=(22, 292, 30)))
        frame[:, :72] = 0
        frame[242:342, 12:84] = part
        self.assertIsNone(detector.position(frame))
        frame[:] = 0
        right = cv2.resize(pattern[:, :36], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        frame[242:342, -72:] = right
        self.assertEqual(detector.position(frame), (378, 292))

    def test_shaman_search_keeps_offset_mirrored_and_excluded_targets(self):
        colors = np.random.default_rng(5).integers(0, 256, (12, 12, 3), dtype=np.uint8)
        pixels = cv2.resize(colors, (120, 120), interpolation=cv2.INTER_LINEAR)
        detector = ScaledTemplate(Template((0, 0, 800, 600), pixels, .85), mirror=True)
        frame = np.zeros((600, 800, 3), dtype=np.uint8)
        frame[38:158, 46:166] = pixels
        frame[466:586, 658:778] = cv2.flip(pixels, 1)
        self.assertEqual(detector.position(frame), (106, 98))
        self.assertEqual(detector.position(frame, exclude=(106, 98, 75)), (718, 526))
        # A very similar grayscale shape still needs to pass the color match.
        frame[:] = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        self.assertIsNone(detector.position(frame))

    def test_lock_hourglass_survives_a_changing_cooldown_background(self):
        template = np.full((60, 48, 3), (45, 13, 36), np.uint8)
        hourglass = np.array([[6, 6], [41, 6], [27, 30], [41, 54], [6, 54], [20, 30]])
        cv2.fillPoly(template, [hourglass], (130, 120, 123))
        (self.profile_path.parent / "active.png").write_bytes(cv2.imencode(".png", template)[1].tobytes())
        self.profile_data["templates"]["active"]["region"] = [40, 90, 78, 87]
        profile = self.profile()
        icon = self.image[101:161, 51:99]
        icon[:] = template
        icon[:, 24:] = (145, 27, 115)
        cv2.fillPoly(icon, [hourglass], (108, 95, 98))
        self.assertIsNone(profile.templates["active"].match(self.image))
        self.assertTrue(profile.read(self.image, FakeOcr(self.texts)).scene.lock_active)
        icon[:] = (145, 27, 115)
        self.assertIsNone(profile.read(self.image, FakeOcr(self.texts)).scene.lock_active)
        # Flat gray, like a dimmed dialog, cannot confirm a countdown.
        icon[:] = 115
        self.assertIsNone(profile.read(self.image, FakeOcr(self.texts)).scene.lock_active)

    def test_raw_crops_accept_one_valid_field_and_keep_target_template_separate(self):
        profile = self.profile()
        result = profile.read(self.image, FakeOcr(self.texts))
        self.assertEqual((result.scene.coins, result.scene.locks, result.scene.cost), (20000, 5, 200))
        self.assertNotIn("shot", result.controls)
        self.assertTrue(result.scene.lock_on_shaman)
        self.erase("lock_on_shaman")
        self.texts[0] = "?"
        self.texts[1] = "20,008"
        self.texts[5] = "2000"
        result = profile.read(self.image, FakeOcr(self.texts))
        self.assertEqual(result.scene.coins, 20008)
        self.assertEqual(result.scene.cost, 200)
        self.assertTrue(result.scene.lock_active)
        self.assertFalse(result.scene.lock_on_shaman)

    def test_any_multiplier_read_must_match_the_current_room(self):
        profile = self.profile()
        self.texts[-2:] = ["20", "200"]
        self.assertEqual(profile.read(self.image, FakeOcr(self.texts)).scene.screen, "arena")
        self.texts[-1] = "2"
        result = profile.read(self.image, FakeOcr(self.texts))
        self.assertEqual(result.scene.screen, "unknown")
        self.erase("hud")
        self.assertEqual(profile.read(self.image, None).controls, {})
        self.assertEqual(profile.read(self.image[1:], None).controls, {})

    def test_200x_edge_portrait_marks_shaman_ready_without_confirming_the_lock(self):
        signals = self.profile_data["screens"]["arena_200"]["signals"]
        template = signals.pop("shaman")
        spec = self.profile_data["templates"]["shaman"]
        _, y, _, h = spec["region"]
        portrait = self.image[y:y+h, 3:15].copy()
        self.erase("shaman")
        spec["region"][2] = 24
        self.erase("lock_on_shaman")
        for signal in ("shaman_edge", "shaman_edge_left"):
            with self.subTest(signal=signal):
                signals[signal] = template
                self.image[y:y+h, 4:16] = portrait
                profile = self.profile()
                sight = profile.read(self.image, FakeOcr(self.texts)).scene
                self.assertTrue(sight.shaman)
                self.assertTrue(sight.shaman_lock_ready)
                self.assertFalse(sight.lock_on_shaman)
                self.erase("shaman")
                sight = profile.read(self.image, FakeOcr(self.texts)).scene
                self.assertIsNone(sight.shaman)
                self.assertFalse(sight.shaman_lock_ready)
                del signals[signal]

    def test_distant_portrait_after_switch_keeps_native_exit_recheck_in_the_room(self):
        signals = self.profile_data["screens"]["arena_200"]["signals"]
        signals["shaman_edge"] = signals.pop("shaman")
        self.profile_data["templates"]["shaman"]["region"] = [0, 123, 24, 12]
        self.erase("shaman")
        self.erase("lock_on_shaman")
        profile = self.profile()
        self.image[123:135, 4:16] = profile.templates["shaman"].pixels
        reticle = profile.reticles["arena_200"] = Mock()
        for point, other in (((300, 430), True), ((32, 357), False), (None, False)):
            with self.subTest(point=point):
                reticle.position.return_value = point
                reading = profile.read(self.image, FakeOcr(self.texts))
                self.assertTrue(reading.scene.shaman_portrait)
                self.assertIs(reading.scene.other_shaman, other)
                self.assertNotIn("retarget", reading.controls)

    def test_native_relock_distinguishes_two_portraits_on_the_same_edge_from_a_body(self):
        signals = self.profile_data["screens"]["arena_200"]["signals"]
        signals["shaman_edge"] = signals.pop("shaman")
        self.profile_data["templates"]["shaman"]["region"] = [0, 123, 24, 96]
        self.erase("active")
        self.erase("lock_on_shaman")
        profile = self.profile()
        self.image[163:175, 3:15] = profile.templates["inactive"].pixels
        portrait = profile.templates["shaman"].pixels
        self.image[123:135, :25] = 0
        self.image[123:135, 4:16] = portrait

        def read():
            return profile.read(self.image, FakeOcr(self.texts), opening_portrait=(10, 129)).scene

        self.assertIs(read().other_shaman, False)
        self.assertEqual(profile.video_other_shaman(self.image, "arena_200", (10, 105), tracked=True,
                                                    opening_portrait=(10, 129)), (True, False))
        self.assertEqual(profile.video_other_shaman(self.image, "arena_200", (10, 105), tracked=True,
                                                    opening_portrait=(10, 129), video_portrait=(10, 129)),
                         (True, False))
        self.image[203:215, 4:16] = portrait
        second = read()
        self.assertTrue(second.other_shaman)
        for seen in ((10, 129), (10, 209)):
            self.assertEqual(profile.video_other_shaman(self.image, "arena_200", (10, 129),
                                                        video_portrait=seen), (True, True))
        self.assertEqual(second.shaman_portrait, (10, 209))
        self.assertTrue(second.shaman_lock_ready)
        self.image[203:215, 4:16] = 0
        body = profile.scaled_signals["arena_200"]["shaman_body"] = Mock()
        body.position.return_value = (80, 181)
        waiting = read()
        self.assertTrue(waiting.other_shaman)
        self.assertFalse(waiting.shaman_lock_ready)
        self.assertIsNone(waiting.shaman_portrait)

    def test_seeking_an_edge_portrait_skips_the_body_scan_only_with_lock_inactive(self):
        profile = self.profile()
        profile.reticles["arena_200"] = Mock()
        body = Mock()
        profile.scaled_signals["arena_200"]["shaman_body"] = body
        _, y, _, _ = profile.templates["inactive"].region
        self.image[y:y+12, 3:15] = profile.templates["inactive"].pixels
        self.erase("active")
        self.erase("shaman")
        result = profile.read(self.image, FakeOcr(self.texts), seek_portrait=True)
        body.visible.assert_not_called()
        self.assertIsNone(result.scene.shaman)
        self.erase("inactive")
        profile.read(self.image, FakeOcr(self.texts), seek_portrait=True)
        body.visible.assert_called_once()

    def test_blocking_modal_and_reward_templates_cannot_expose_actions(self):
        scene = self.profile_data["screens"]["arena_200"]
        scene["blocked_by"] = ["shaman"]
        profile = self.profile()
        self.assertEqual(profile.read(self.image, None).controls, {})

        self.profile_data["screens"] = {"reward": {
            "screen": "reward", "anchors": ["hud", "multiplier"], "controls": {"reward": "shot"},
        }}
        reading = self.profile().read(self.image, None)
        self.assertEqual(reading.scene.screen, "reward")
        self.assertEqual(reading.controls, {})

    def test_1x_sweep_follows_a_visible_enemy_and_rejects_empty_or_outside_positions(self):
        scene = self.profile_data["screens"]["arena_200"]
        scene["multiplier"] = 1
        scene["controls"] = {"exit": "shot"}
        del scene["fields"]["cost"]
        scene["fields"]["multiplier"]["expected"] = 1
        scene["sweep"] = {"anchor": "hud", "targets": ["enemy"]}
        self.profile_data["verified_1x"] = True
        self.texts = ["20000", "20000", "5", "5", "1", "1"]
        sample = self.image[3:15, 3:15].copy()
        (self.profile_path.parent / "enemy.png").write_bytes(cv2.imencode(".png", sample)[1].tobytes())
        self.profile_data["templates"]["enemy"] = {"file": "enemy.png", "region": [35, 58, 76, 119]}
        profile = self.profile()
        for (x, y), expected in (((45, 70), ((45, 82), (57, 82))), ((78, 112), ((78, 124), (90, 124))),
                                 ((60, 153), None)):
            with self.subTest(x=x, y=y):
                frame = self.image.copy()
                frame[y:y+12, x:x+12] = sample
                self.assertEqual(profile.read(frame, FakeOcr(self.texts)).controls.get("sweep"), expected)
        self.assertNotIn("sweep", profile.read(self.image, FakeOcr(self.texts)).controls)

    def test_1x_profile_exposes_density_sweep_only_in_confirmed_arena(self):
        scene = self.profile_data["screens"]["arena_200"]
        scene["multiplier"] = 1
        scene["controls"] = {"exit": "shot"}
        scene["fields"].pop("cost")
        scene["fields"]["multiplier"]["expected"] = 1
        scene["sweep"] = {"anchor": "hud", "floor": "floor.png"}
        self.profile_data["verified_1x"] = True
        empty = self.image.copy()
        empty[30:180, 65:115] = 185
        mask = np.zeros(empty.shape[:2], dtype=np.uint8)
        mask[30:180, 65:115] = 255
        (self.profile_path.parent / "floor.png").write_bytes(
            cv2.imencode(".png", np.dstack((empty, mask)))[1].tobytes())
        profile = self.profile()
        ocr = FakeOcr(["20000", "20000", "5", "5", "1", "1"])
        self.assertNotIn("sweep", profile.read(empty, ocr).controls)
        occupied = empty.copy()
        occupied[89:102, 78:90] = (64, 45, 24)
        self.assertEqual(profile.read(occupied, ocr).controls.get("sweep"), ((84, 95), (84, 95)))
        occupied[3:15, :25] = 0
        self.assertEqual(profile.read(occupied, ocr).controls, {})

    def test_abbreviated_coins_and_prefixed_lock_counts_are_read_separately(self):
        self.profile_data["screens"]["arena_200"]["fields"]["locks"]["prefixed_count"] = True
        self.image[22:30, 34:40] = 255
        self.image[22:30, 43:48] = 255
        profile = self.profile()
        self.texts[:4] = ["46 · 19 万", "46.19万", "Stock: x1 coins", "Lock: x1 available"]
        reading = profile.read(self.image, FakeOcr(self.texts))
        self.assertIsNone(reading.scene.coins)
        self.assertEqual(reading.scene.coins_abbreviated, "46.19万")
        self.assertEqual(reading.scene.locks, 1)
        self.texts[:4] = ["46.19万", "461900", "Stock: x1 coins", "Lock: x7 available"]
        reading = profile.read(self.image, FakeOcr(self.texts))
        self.assertIsNone(reading.scene.coins)
        self.assertEqual(reading.scene.coins_abbreviated, "46.19万")
        self.assertEqual(reading.scene.locks, 1)
        self.texts[2:4] = ["Stock: xo coins", "Lock: xo available"]
        self.assertEqual(profile.read(self.image, FakeOcr(self.texts)).scene.locks, 0)

    def test_lock_count_accepts_either_intact_context(self):
        self.profile_data["screens"]["arena_200"]["fields"]["locks"]["prefixed_count"] = True
        self.image[22:30, 34:40] = 255
        self.image[22:30, 43:48] = 255
        profile = self.profile()
        self.texts[2:4] = ["Stock: XII coins", "Lock: XII available"]
        self.assertEqual(profile.read(self.image, FakeOcr(self.texts)).scene.locks, 11)
        self.texts[3] = ""
        self.assertEqual(profile.read(self.image, FakeOcr(self.texts)).scene.locks, 11)
        self.texts[2:4] = ["Stock: 11", "Lock: x12 available"]
        self.assertEqual(profile.read(self.image, FakeOcr(self.texts)).scene.locks, 12)

    def test_1x_matches_rage_button_without_ocr_on_legacy_count_crop(self):
        scene = self.profile_data["screens"]["arena_200"]
        scene["multiplier"] = 1
        scene["controls"] = {"exit": "shot", "rage": "cost"}
        scene["fields"]["multiplier"]["expected"] = 1
        scene["fields"]["rage_count"] = scene["fields"].pop("cost")
        profile = self.profile()
        reading = profile.read(self.image, FakeOcr(["20000", "20000", "5", "5", "1", "1"]))
        self.assertIn("rage", reading.controls)
        self.assertEqual(reading.scene.locks, 5)
        reduced = profile.read(self.image, FakeOcr(["5", "5", "1", "1"]), read_farm_coins=False)
        self.assertIsNone(reduced.scene.coins)
        self.assertEqual(reduced.scene.locks, 5)
        self.assertEqual(reduced.controls, reading.controls)

    def test_incomplete_calibration_cannot_enable_live_input(self):
        self.assertFalse(self.profile().verified)
        self.profile_data["verified"] = True
        with self.assertRaises(ValueError):
            self.profile()

    def test_numeric_tokens_never_join_unrelated_digits(self):
        values = ["200", "20,000", "20，000", "20 000", "20 / 100", "2 00", "200%"]
        self.assertEqual(list(map(read_number, values)),
                         [200, 20000, 20000, 20000, None, None, None])
