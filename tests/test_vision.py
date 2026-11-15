import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from hunt.vision import Profile, read_number


class FakeOcr:
    def __init__(self, values):
        self.values = values

    def read(self, crops):
        assert len(crops) == len(self.values)
        assert crops[0][1].shape == (12, 25, 3)
        assert crops[1][1].shape == (12, 25)
        return self.values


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

    def test_raw_crops_require_two_reads_and_separate_target_template(self):
        profile = self.profile()
        result = profile.read(self.image, FakeOcr(self.texts))
        self.assertEqual((result.scene.coins, result.scene.locks, result.scene.cost), (20000, 5, 200))
        self.assertEqual(result.controls["shot"], (9, 109))
        self.assertTrue(result.scene.lock_on_shaman)
        self.erase("lock_on_shaman")
        self.texts[1] = "20,008"
        self.texts[5] = "2000"
        result = profile.read(self.image, FakeOcr(self.texts))
        self.assertIsNone(result.scene.coins)
        self.assertIsNone(result.scene.cost)
        self.assertTrue(result.scene.lock_active)
        self.assertFalse(result.scene.lock_on_shaman)

    def test_unknown_screen_and_multiplier_disagreement_are_not_actionable(self):
        profile = self.profile()
        self.texts[-1] = "20"
        result = profile.read(self.image, FakeOcr(self.texts))
        self.assertEqual(result.scene.screen, "unknown")
        self.erase("hud")
        self.assertEqual(profile.read(self.image, None).controls, {})
        self.assertEqual(profile.read(self.image[1:], None).controls, {})

    def test_incomplete_calibration_cannot_enable_live_input(self):
        self.assertFalse(self.profile().verified)
        self.profile_data["verified"] = True
        with self.assertRaises(ValueError):
            self.profile()

    def test_numeric_tokens_never_join_unrelated_digits(self):
        values = ["200", "20,000", "20，000", "20 000", "20 / 100", "2 00", "200%"]
        self.assertEqual(list(map(read_number, values)),
                         [200, 20000, 20000, 20000, None, None, None])
