# SPDX-License-Identifier: GPL-3.0-only
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from toolbox.local import ROOT, cache_history, install_mainline_cache
from toolbox.mainline_guides import MONSABA, SITE, family_by_sprite, reviewed_path
from toolbox.mainline_monsaba import CACHE_FILE, DATA_PATH, EMPTY_CACHE, PAGE, fetch_monsaba, normalize_monsaba
from tools.update_mainline_cache import Downloads, Refresh


def team():
    return list(dict.fromkeys(family_by_sprite().values()))[:15] + [None] * 10


def article(chapter, stage=10):
    cells = "".join(f'<div class="cell occupied"><img src="/sprites/{name}.png" '
                    f'alt="Unit · T1 · row {i//5+1}, column {i%5+1}"></div>'
                    if name else '<div class="cell"></div>' for i, name in enumerate(team()))
    return (f'<article class="stage" id="stage-{chapter}-{stage}" data-chapter="{chapter}" '
            f'data-stages="{stage}">{cells}</article>').encode()


def monsaba(*levels):
    board = {str(i): family for i, family in enumerate(team()) if family}
    stages = {level: [{"b": board}] for level in levels}
    return ("window.STAGE_DATA=" + json.dumps({"stages": stages}) + ";").encode()


class CacheTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name) / "extras/mainline-cache"
        self.local = Path(tmp.name) / "user"
        for folder in ("sprites", "critter-formations", "monsaba"):
            (self.cache / folder).mkdir(parents=True)
        self.page = self.cache / "critter-formations/30.html"
        self.page.write_bytes(article(30))
        self.monsaba = self.cache / CACHE_FILE
        self.monsaba.write_bytes(normalize_monsaba(monsaba("31-10")))
        self.sprite = self.cache / "sprites/bubbit.png"
        self.png = (ROOT / "extras/mainline-cache/sprites/bubbit.png").read_bytes()
        self.sprite.write_bytes(self.png)
        self.pages = {
            "/": b'<a href="/chapter/30/"></a><a class="is-empty" href="/chapter/31/"></a>',
            "/chapter/30/": article(30),
            PAGE: b'<script src="../../wiki/assets/stages-data.js?v=test"></script>',
            DATA_PATH + "?v=test": monsaba("31-10"),
        }
        self.requests = []
        catalog = {name: name for name in team() if name} | {"bubbit": "bubbit"}
        self.enterContext(patch("tools.update_mainline_cache.family_by_sprite", return_value=catalog))
        self.enterContext(patch("tools.update_mainline_cache.fetch", side_effect=self.fetch))
        self.enterContext(patch("tools.update_mainline_cache.time.sleep"))
        self.download = self.enterContext(patch("tools.update_mainline_cache.Portraits.download",
                                               side_effect=AssertionError("Unexpected icon request")))
        # Keep the test cache small while using real family names and a decodable icon.
        for name in team()[:15]:
            (self.cache / f"sprites/{name}.png").write_bytes(self.png)

    def fetch(self, path, limit, *, origin):
        self.requests.append((origin, path))
        value = self.pages.get(path, b"[]")
        if isinstance(value, Exception):
            raise value
        return value

    def refresh(self):
        updater = Refresh(self.cache)
        updater.run()
        return updater

    def test_index_discovers_chapters_and_refreshes_monsaba_once(self):
        self.pages["/"] += b'<a href="/chapter/77/"></a>' * 2 + b'<a href="https://elsewhere/chapter/78/"></a>'
        self.pages["/chapter/77/"] = article(77)
        self.pages[DATA_PATH + "?v=test"] = monsaba("31-10", "31-11")
        cells = team()
        record = dict(selected_for_website=True, website_stage_numbers=[10],
                      board=[cells[i:i+5] for i in range(0, 25, 5)])
        self.pages[reviewed_path(77)] = json.dumps([record]).encode()
        first = self.refresh()
        self.assertEqual(first.new_chapters, {77})
        self.assertEqual(set(first.changed), {"critter-formations/77.html", "critter-formations/77.json",
                                              CACHE_FILE})
        self.assertEqual(self.requests.count((SITE, "/chapter/77/")), 1)
        self.assertNotIn((SITE, "/chapter/31/"), self.requests)
        self.assertNotIn((SITE, "/chapter/78/"), self.requests)
        self.assertEqual(self.requests.count((MONSABA, DATA_PATH + "?v=test")), 1)
        self.assertEqual(first.monsaba_stages, {(31, 10), (31, 11)})
        previous = cache_history(self.cache)
        self.pages["/chapter/77/"] += b"<!-- volatile metadata -->"
        self.assertFalse(self.refresh().changed)
        self.assertEqual(cache_history(self.cache), previous)
        self.download.assert_not_called()

    def test_offline_bad_and_partial_pages_preserve_previous_snapshot(self):
        for path in list(self.pages):
            self.pages[path] = TimeoutError()
        self.assertEqual(len(self.refresh().kept), 3)
        self.assertEqual(self.page.read_bytes(), article(30))
        self.assertEqual(self.monsaba.read_bytes(), normalize_monsaba(monsaba("31-10")))
        self.pages["/chapter/30/"] = article(30, 20)
        self.pages[DATA_PATH + "?v=test"] = monsaba("32-10")
        self.pages[reviewed_path(30)] = b"{broken"
        self.assertFalse(self.refresh().changed)
        self.assertEqual(self.page.read_bytes(), article(30))
        self.assertEqual(self.monsaba.read_bytes(), normalize_monsaba(monsaba("31-10")))

    def test_refresh_deduplicates_after_updating_primary_and_keeps_new_positions(self):
        self.pages["/"] += b'<a href="/chapter/31/"></a>'
        self.pages["/chapter/31/"] = article(31, 10) + article(31, 11)
        data = json.loads(monsaba("31-10", "31-11", "31-12").decode().removeprefix("window.STAGE_DATA=").removesuffix(";"))
        moved = data["stages"]["31-11"][0]["b"].copy()
        moved["0"], moved["1"] = moved["1"], moved["0"]
        data["stages"]["31-11"].append({"b": moved})
        self.pages[DATA_PATH + "?v=test"] = ("window.STAGE_DATA=" + json.dumps(data) + ";").encode()
        refresh = self.refresh()
        result = json.loads(self.monsaba.read_bytes())
        self.assertEqual(set(result), {"31-11", "31-12"})
        self.assertEqual(len(result["31-11"]), 1)
        self.assertEqual(result["31-11"][0][0], team()[1])
        self.assertEqual(result["31-12"], [team()])
        self.assertEqual(refresh.monsaba_duplicates_removed, 2)
        self.assertFalse(self.refresh().changed)

    def test_empty_after_deduplication_is_a_valid_offline_cache(self):
        self.pages["/"] += b'<a href="/chapter/31/"></a>'
        self.pages["/chapter/31/"] = article(31, 10)
        self.assertEqual(self.refresh().monsaba_duplicates_removed, 1)
        self.assertEqual(self.monsaba.read_bytes(), EMPTY_CACHE)
        self.pages[PAGE] = TimeoutError()
        self.assertFalse(self.refresh().changed)
        with patch("toolbox.mainline_monsaba.download_monsaba", side_effect=OSError("offline")):
            self.assertEqual(fetch_monsaba(self.cache), {})

    def test_deduplication_uses_the_effective_reviewed_critter_formation(self):
        self.pages["/"] += b'<a href="/chapter/31/"></a>'
        self.pages["/chapter/31/"] = article(31, 10)
        cells = team()
        cells[0], cells[1] = cells[1], cells[0]
        record = dict(selected_for_website=True, website_stage_numbers=[10],
                      board=[cells[i:i+5] for i in range(0, 25, 5)])
        self.pages[reviewed_path(31)] = json.dumps([record]).encode()
        self.assertEqual(self.refresh().monsaba_duplicates_removed, 0)
        self.assertEqual(json.loads(self.monsaba.read_bytes()), {"31-10": [team()]})

    def test_retries_transient_errors_but_not_404(self):
        for code, count in [(429, 3), (503, 3), (404, 1)]:
            self.requests.clear()
            self.pages["/"] = HTTPError(SITE, code, "error", {}, None)
            with self.assertRaises(HTTPError):
                Downloads().get(SITE, lambda: self.fetch("/", 100, origin=SITE))
            self.assertEqual(len(self.requests), count)

    def test_corrupt_or_missing_icon_is_repaired_only_with_valid_png(self):
        self.sprite.write_bytes(b"invalid")
        self.download.side_effect = [self.png, b"<html>"]
        self.assertEqual(self.refresh().changed, ["sprites/bubbit.png"])
        self.assertEqual(self.sprite.read_bytes(), self.png)
        self.sprite.unlink()
        with self.assertRaises(ValueError):
            self.refresh()
        self.assertFalse(self.sprite.exists())

    def test_broken_existing_guide_blocks_release_if_no_good_copy(self):
        self.page.write_bytes(b"not a chapter")
        self.pages["/chapter/30/"] = b""
        with self.assertRaises(ValueError):
            self.refresh()

    def test_upgrade_recognizes_original_and_skipped_versions_but_keeps_custom_files(self):
        original = self.page.read_bytes()
        install_mainline_cache(self.local, self.cache)
        local_page = self.local / "critter-formations/30.html"
        custom = self.local / CACHE_FILE
        custom.write_bytes(b"newer local data")
        self.pages["/chapter/30/"] += article(30, 20)
        self.pages[DATA_PATH + "?v=test"] = monsaba("31-10", "31-11")
        self.refresh()
        intermediate = self.page.read_bytes()
        self.pages["/chapter/30/"] += article(30, 30)
        self.refresh()
        hashes = cache_history(self.cache)["critter-formations/30.html"]
        self.assertEqual(hashes, [sha256(b).hexdigest() for b in (original, intermediate, self.page.read_bytes())])
        (self.local / "sprites/bubbit.png").unlink()
        install_mainline_cache(self.local, self.cache)
        self.assertEqual(local_page.read_bytes(), self.page.read_bytes())
        self.assertEqual(custom.read_bytes(), b"newer local data")
        self.assertEqual((self.local / "sprites/bubbit.png").read_bytes(), self.png)
        with patch("toolbox.local.write_bytes") as write:
            install_mainline_cache(self.local, self.cache)
            write.assert_not_called()

    def test_corrupt_history_never_authorizes_replacement(self):
        install_mainline_cache(self.local, self.cache)
        self.page.write_bytes(article(30, 20))
        (self.cache.parent / "mainline-cache-history.json").write_text("not json")
        install_mainline_cache(self.local, self.cache)
        self.assertEqual((self.local / "critter-formations/30.html").read_bytes(), article(30))
        with self.assertRaises(ValueError):
            self.refresh()
