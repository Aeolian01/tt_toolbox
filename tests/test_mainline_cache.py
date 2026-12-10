# SPDX-License-Identifier: GPL-3.0-only
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from toolbox.local import ROOT, install_mainline_cache


class MainlinePortraitTests(unittest.TestCase):
    def test_startup_removes_legacy_guide_caches_and_installs_only_portraits(self):
        with TemporaryDirectory() as directory:
            cache = Path(directory) / "mainline-cache"
            for name in ("critter-formations", "monsaba"):
                legacy = cache / name
                legacy.mkdir(parents=True)
                (legacy / "old.json").write_text("{}", encoding="utf-8")
            screenshot = cache.parent / "mainline-clears" / "42-8.png"
            screenshot.parent.mkdir()
            screenshot.write_bytes(b"player screenshot")
            custom = cache / "sprites" / "nekoflare.png"
            custom.parent.mkdir()
            custom.write_bytes(b"custom icon")
            install_mainline_cache(cache)
            install_mainline_cache(cache)
            self.assertEqual({path.name for path in cache.iterdir()}, {"sprites"})
            self.assertEqual(custom.read_bytes(), b"custom icon")
            self.assertEqual(screenshot.read_bytes(), b"player screenshot")
            shipped = ROOT / "extras/mainline-cache/sprites/bubbit.png"
            self.assertEqual((cache / "sprites/bubbit.png").read_bytes(), shipped.read_bytes())

    def test_upgrade_replaces_known_old_portraits_but_keeps_custom_versions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "shipped"
            target = root / "user"
            expected = b"new icon"
            names = ("normal.png", "custom.png")
            (source / "sprites").mkdir(parents=True)
            (target / "sprites").mkdir(parents=True)
            for name in names:
                (source / "sprites" / name).write_bytes(expected)
            (target / "sprites/normal.png").write_bytes(b"old icon")
            (target / "sprites/custom.png").write_bytes(b"custom icon")
            history = {f"sprites/{name}": [sha256(data).hexdigest() for data in (b"old icon", expected)]
                       for name in names}
            (root / "mainline-portrait-history.json").write_text(json.dumps(history), encoding="utf-8")
            install_mainline_cache(target, source)
            self.assertEqual((target / "sprites/normal.png").read_bytes(), expected)
            self.assertEqual((target / "sprites/custom.png").read_bytes(), b"custom icon")
