# SPDX-License-Identifier: GPL-3.0-only
from base64 import b64encode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import urlsplit


with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "tools"), *sys.path]):
    import publish_gitcode as mirror


TAG = "v2026.12.12.10"
OLD = "v2026.12.12.9"
NEW = "v2026.12.12.11"
INDEX = "tt-update-v2.json"
PART = "tt-" + "a" * 64 + "-001.part"


def envelope(tag, build="15.1"):
    payload = json.dumps(dict(format=2, version=tag, test_build=build)).encode()
    return json.dumps(dict(payload=b64encode(payload).decode())).encode()


def response(**values):
    return BytesIO(json.dumps(values).encode())


class MirrorTests(unittest.TestCase):
    """Simulate the provider APIs, anonymous downloads, and the delayed static index."""
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.assets = {INDEX: envelope(TAG), PART: b"app"}
        for name, content in self.assets.items():
            (self.directory / name).write_bytes(content)
        self.github = TAG
        self.latest = OLD
        self.index = envelope(OLD, "14.1")
        self.writes = []
        self.raw_reads = 0
        self.after_read = None
        self.enterContext(patch.object(mirror, "urlopen", side_effect=self.request))
        self.enterContext(patch.object(mirror.time, "sleep"))
        self.enterContext(patch("builtins.print"))

    def request(self, request, timeout):
        url = urlsplit(request.full_url)
        path, method = url.path, request.get_method()
        if url.hostname == "api.github.com":
            return response(tag_name=self.github, prerelease=False, draft=False, assets=[
                dict(name=name, digest="sha256:" + sha256(data).hexdigest()) for name, data in self.assets.items()
            ])
        if url.hostname == "raw.gitcode.com":
            self.raw_reads += 1
            data = self.index
            if self.after_read:
                self.after_read()
            return BytesIO(b"stale" if self.raw_reads == 1 else data)
        if url.hostname == "gitcode.com":
            return BytesIO(self.assets[path.split("/")[-1]])
        self.assertEqual(url.hostname, "api.gitcode.com")
        if path.endswith("/contents/" + INDEX):
            if method == "GET":
                if self.index is None:
                    raise HTTPError(request.full_url, 404, "not found", {}, None)
                return response(sha="current", content=b64encode(self.index).decode())
            payload = json.loads(request.data)
            if method == "PUT":
                self.assertEqual(payload["sha"], "current")
            self.writes.append(method)
            self.index = mirror.b64decode(payload["content"])
            return response(ok=True)
        if path.endswith("/latest"):
            if self.latest is None:
                raise HTTPError(request.full_url, 404, "not found", {}, None)
            return response(tag_name=self.latest, release_status="latest")
        self.assertTrue(path.endswith("/" + TAG))
        if method == "PATCH":
            self.assertEqual(json.loads(request.data)["release_status"], "latest")
            self.writes.append(method)
            self.latest = TAG
        return response(assets=[dict(name=name) for name in self.assets])

    def publish(self, **flags):
        mirror.publish(self.directory, TAG, "owner/repo", "fake", "owner/source",
                       **(flags or {"updates_only": True}))

    def test_old_mirror_only_checks_assets_without_repointing_either_feed(self):
        self.github = self.latest = NEW
        self.index = envelope(NEW)
        self.publish()
        self.assertEqual((self.latest, self.index, self.writes), (NEW, envelope(NEW), []))

    def test_new_release_waits_for_raw_cache_and_retry_does_not_rewrite_the_index(self):
        self.publish()
        self.assertEqual(self.raw_reads, 2)
        self.assertEqual((self.latest, self.index), (TAG, envelope(TAG)))
        self.assertEqual(self.writes, ["PUT", "PATCH"])
        self.latest = OLD  # The previous run stopped between the index and the final PATCH.
        self.publish()
        self.assertEqual(self.writes, ["PUT", "PATCH", "PATCH"])
        self.assertEqual(self.latest, TAG)

    def test_first_release_with_no_latest_or_index(self):
        self.index = self.latest = None
        self.publish()
        self.assertEqual(self.writes, ["POST", "PATCH"])

    def test_standalone_portable_keeps_the_current_hot_update(self):
        self.assets.pop(INDEX)
        self.assets["tt-update.json"] = b"portable manifest"
        self.assets[f"tt_toolbox-exe-{TAG}.zip"] = b"portable archive"
        for name, data in self.assets.items():
            (self.directory / name).write_bytes(data)
        self.publish(updates_only=False)
        self.assertEqual(self.latest, OLD)
        self.assertFalse(self.writes)

    def test_unavailable_github_and_digest_mismatch_do_not_change_the_feed(self):
        with patch.object(mirror, "github_current", side_effect=TimeoutError), self.assertRaises(TimeoutError):
            self.publish()
        with self.assertRaisesRegex(ValueError, "GitHub 附件"):
            mirror.github_current("owner/source", TAG, {PART: "0" * 64})
        self.assertFalse(self.writes)

    def test_rejects_newer_feed_and_conflicting_same_version(self):
        for self.latest, self.index in ((NEW, envelope(OLD)), (OLD, envelope(NEW)),
                                        (TAG, envelope(TAG, "15.2"))):
            with self.subTest(tag=self.latest, index=self.index), self.assertRaises(ValueError):
                self.publish()
            self.assertFalse(self.writes)

    def test_changed_feed_during_cache_wait_stops_before_latest(self):
        self.after_read = lambda: setattr(self, "latest", NEW)
        with self.assertRaisesRegex(ValueError, "最新正式版"):
            self.publish()
        self.assertEqual(self.writes, ["PUT"])

    def test_index_replaced_during_cache_wait_cannot_promote_stale_build(self):
        def replace_index():
            if self.raw_reads == 2:
                self.index = envelope(NEW)

        self.after_read = replace_index
        with self.assertRaisesRegex(ValueError, "清单已变化"):
            self.publish()
        self.assertEqual(self.writes, ["PUT"])
        self.assertEqual(self.latest, OLD)

    def test_corrupt_download_or_older_github_stops_before_feed_write(self):
        self.github = OLD
        with self.assertRaisesRegex(ValueError, "GitHub"):
            self.publish()
        self.github = TAG
        self.assets[PART] = b"different"
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.publish()
        self.assertFalse(self.writes)

    def test_test_channel_uses_actual_build_number_and_prevents_stale_retry(self):
        self.assets["tt-test-15.1.json"] = self.assets.pop(INDEX)
        self.publish(test_candidate=True)
        self.assertEqual(self.writes, ["PUT", "PATCH"])
        self.index = envelope(TAG, "15.2")
        with self.assertRaisesRegex(ValueError, "已被覆盖"):
            self.publish(test_candidate=True)
        self.assertEqual(self.index, envelope(TAG, "15.2"))

    def raw_unavailable(self, request, timeout):
        if urlsplit(request.full_url).hostname == "raw.gitcode.com":
            raise HTTPError(request.full_url, 418, "unavailable", {}, None)
        return self.request(request, timeout)

    def test_test_channel_requires_matching_public_git_blob_on_raw_418(self):
        signed = self.assets["tt-test-15.1.json"] = self.assets.pop(INDEX)
        with patch.object(mirror, "urlopen", side_effect=self.raw_unavailable), \
                patch.object(mirror, "public_index", return_value=envelope(OLD)) as read:
            with self.assertRaisesRegex(ValueError, "签名附件不符"):
                self.publish(test_candidate=True)
            read.assert_called_once_with("owner/repo")
            self.assertEqual(self.latest, OLD)
            read.return_value = signed
            self.publish(test_candidate=True)
        self.assertEqual(self.latest, TAG)

    def test_official_418_still_requires_raw_verification(self):
        with patch.object(mirror, "urlopen", side_effect=self.raw_unavailable), \
                patch.object(mirror, "public_index") as read, \
                patch.object(mirror.time, "monotonic", side_effect=[0, 331]):
            with self.assertRaisesRegex(RuntimeError, "静态更新清单"):
                self.publish()
            read.assert_not_called()
        self.assertEqual(self.latest, OLD)

    def test_mirror_418_requires_matching_local_hash_existing_index_and_public_git(self):
        signed = self.assets[INDEX]
        digest = sha256(signed).hexdigest()
        with patch.object(mirror, "urlopen", side_effect=self.raw_unavailable), \
                patch.object(mirror, "public_index", return_value=envelope(OLD)) as read:
            with self.assertRaisesRegex(ValueError, "实测哈希"):
                self.publish(updates_only=True, verified_raw_sha256=digest)
            self.index = signed
            with self.assertRaisesRegex(ValueError, "实测哈希"):
                self.publish(updates_only=True, verified_raw_sha256="0" * 64)
            read.assert_not_called()
            with self.assertRaisesRegex(ValueError, "签名附件不符"):
                self.publish(updates_only=True, verified_raw_sha256=digest)
            self.assertFalse(self.writes)
            read.return_value = signed
            self.publish(updates_only=True, verified_raw_sha256=digest.upper())
            self.assertEqual(self.writes, ["PATCH"])
            self.assertEqual(self.latest, TAG)

    def test_raw_mismatch_then_418_cannot_use_git_fallback(self):
        self.assets["tt-test-15.1.json"] = self.assets.pop(INDEX)
        self.index = self.assets["tt-test-15.1.json"]
        def first_stale(request, timeout):
            return (self.raw_unavailable if self.raw_reads else self.request)(request, timeout)

        with patch.object(mirror, "urlopen", side_effect=first_stale), \
                patch.object(mirror, "public_index") as read, \
                patch.object(mirror.time, "monotonic", side_effect=[0, 1, 331]):
            with self.assertRaisesRegex(RuntimeError, "静态更新清单"):
                self.publish(test_candidate=True)
            read.assert_not_called()
        self.assertEqual(self.latest, OLD)
        self.assertFalse(self.writes)
