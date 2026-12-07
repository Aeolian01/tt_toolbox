# SPDX-License-Identifier: GPL-3.0-only
"""Find roster cards and verify the board after each drag."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import combinations
import time
from urllib.error import HTTPError

import cv2
import numpy as np

from .local import write_bytes
from .mainline_guides import fetch
from .mainline_vision import BOARD_POINTS


PORTRAIT_ROWS = (slice(692, 728), slice(771, 807))
PAGES = 28
SCROLL_SETTLE_SECONDS = 7
LEFT = ((108, 703), (319, 703))
# Leave several full cards visible on both pages, including at a partial-column offset.
RIGHT = ((257, 703), (151, 703))
PLANNER = "https://jeremycanlas.github.io"
SPRITE_LIMIT = 300_000
PORTRAIT_CACHE_SIZE = 512


@dataclass(frozen=True)
class Card:
    family: str
    point: tuple[int, int]
    selected: bool


class FormationError(Exception):
    pass


class UnrecognizedUnits(FormationError):
    def __init__(self, families):
        super().__init__("布阵时未能认出全部目标塔塔，请查看未识别列表。")
        self.families = set(families)


class RosterChanged(UnrecognizedUnits):
    """A previously confirmed unit could not be found during placement."""


@dataclass
class RosterCache:
    first: np.ndarray | None = None
    families: set[str] = field(default_factory=set)


class Portraits:
    def __init__(self, cache_dir=None):
        self.sift = cv2.SIFT_create(contrastThreshold=.019)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.references = {}
        self.card_scores = OrderedDict()
        self.cache_dir = cache_dir / "sprites" if cache_dir is not None else None

    def features(self, gray, mask=None):
        points, desc = self.sift.detectAndCompute(gray, mask)
        return np.float32([point.pt for point in points]), desc

    def load(self, sprites, *, cached_only=False):
        missing = sorted(set(sprites) - self.references.keys())
        if not missing:
            return
        with ThreadPoolExecutor(max_workers=10) as pool:
            images = pool.map(lambda sprite: self.load_image(sprite, cached_only), missing)
            for sprite, image in zip(missing, images, strict=True):
                if image is None:
                    if not cached_only:
                        self.references[sprite] = (None, None)
                    continue
                gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
                self.references[sprite] = self.features(gray, cv2.inRange(image[:, :, 3], 180, 255))

    @staticmethod
    def decode(content):
        if content:
            image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_UNCHANGED)
            if image is not None and image.ndim == 3 and image.shape[2] == 4:
                return image
        return None

    def load_image(self, sprite, cached_only):
        path = self.cache_dir / f"{sprite}.png" if self.cache_dir is not None else None
        if path is not None:
            try:
                image = self.decode(path.read_bytes())
            except (OSError, cv2.error):
                image = None
            if image is not None:
                return image
        if cached_only:
            return None
        content = self.download(sprite)
        if content is None:
            return None
        image = self.decode(content)
        if image is None:
            raise ValueError("攻略塔塔图标无法读取")
        if path is not None:
            try:
                write_bytes(path, content)
            except OSError:
                pass
        return image

    @staticmethod
    def download(sprite):
        try:
            return fetch(f"/sprites/{sprite}.png", SPRITE_LIMIT)
        except HTTPError as exc:
            if exc.code != 404:
                raise
        # The formation site serves only the forms it uses. Its reference planner has the others.
        base = sprite.removesuffix("-glitter")
        folder = "glitter" if base != sprite else "tatari"
        path = f"/clash-of-critters-horde-planner/data/images/{folder}/{base}.png"
        try:
            return fetch(path, SPRITE_LIMIT, origin=PLANNER)
        except HTTPError as exc:
            if exc.code != 404:
                raise
            return None

    def matches(self, image, sprites):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        key = gray.shape, sha256(gray).digest()
        scores = self.card_scores.setdefault(key, {})
        self.card_scores.move_to_end(key)
        if len(self.card_scores) > PORTRAIT_CACHE_SIZE:
            self.card_scores.popitem(last=False)

        # A different guide can request more sprites for the same portrait.
        missing = [sprite for sprite in sprites if sprite not in scores
                   and self.references.get(sprite, (None, None))[1] is not None]
        if missing:
            scores.update(self.score_sprites(gray, missing))
        return sorted(((scores[sprite], sprite) for sprite in sprites if scores.get(sprite)), reverse=True)

    def score_sprites(self, gray, sprites):
        scores = dict.fromkeys(sprites, 0)
        if gray.shape[0] < 110:
            scale = 110 / gray.shape[0]
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        points, desc = self.features(gray)
        if desc is None or len(desc) < 9:
            return scores
        for sprite in sprites:
            source, reference = self.references[sprite]
            pairs = self.matcher.knnMatch(reference, desc, k=2)
            matches = [first for pair in pairs if len(pair) == 2 for first, second in [pair]
                       if first.distance < .75 * second.distance]
            if len(matches) < 9:
                continue
            original = source[[match.queryIdx for match in matches]]
            target = points[[match.trainIdx for match in matches]]
            matrix, inliers = cv2.estimateAffinePartial2D(original, target, ransacReprojThreshold=4.)
            if matrix is None:
                continue
            good = inliers.ravel().astype(bool)
            count = len(set(map(tuple, target[good])))
            if count >= 9 and min(np.ptp(target[good], axis=0)) >= 17 and count >= len(matches) * .35:
                scores[sprite] = count
        return scores

    def cards(self, frame, sprites, native=None):
        results = {}
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        source = frame if native is None else native
        sy, sx = (length / base for length, base in zip(source.shape[:2], frame.shape[:2], strict=True))
        for y in (667, 746):
            # The carousel can stop at any horizontal offset. Locate the paired vertical borders.
            strip = (gray[y + 7:y + 70, 8:417] < 65).mean(axis=0) >= .84
            edges = np.diff(np.r_[False, strip, False].astype(int))
            starts = np.flatnonzero(edges == 1) + 8
            ends = np.flatnonzero(edges == -1) + 8
            borders = [left for left, right in zip(starts, ends, strict=True) if right - left <= 4]
            spans = [(left, right) for left, right in zip(borders, borders[1:])
                     if 61 <= right - left <= 64 and right < 398]
            if spans:
                # A dark line inside the artwork can split a full card. Require both visible
                # borders and the expected gap to a neighbour before accepting such a card.
                neighbors = tuple(spans)
                for left, right in combinations(borders, 2):
                    if (61 <= right - left <= 64 and right < 398 and (left, right) not in neighbors
                            and any(8 <= left - end <= 11 or 8 <= start - right <= 11
                                    for start, end in neighbors)):
                        spans.append((left, right))
            for x, right in spans:
                # Use the original pixels for the covered artwork on dimmed, deployed cards.
                crop = source[round((y + 14) * sy):round((y + 64) * sy),
                              round((x + 4) * sx):round((right - 2) * sx)]
                family_scores = {}
                for score, sprite in self.matches(crop, sprites):
                    family_scores.setdefault(sprites[sprite], score)
                scores = iter(family_scores.items())
                best = next(scores, None)
                if best is None:
                    continue
                family, score = best
                _, rival = next(scores, (None, 0))
                if score < rival + 4:
                    continue
                point = (int((x + right) // 2), y + 38)
                if family not in results or results[family][0] < score:
                    results[family] = score, Card(family, point, card_selected(frame, point))
        return {family: card for family, (_, card) in results.items()}


def card_selected(frame, point):
    x, y = point
    hsv = cv2.cvtColor(frame[y - 14:y + 18, x - 22:x + 22], cv2.COLOR_BGR2HSV)
    mark = cv2.inRange(hsv, (40, 125, 105), (76, 255, 255))
    # Deployed cards are dimmed except for the bright green check over the centre.
    return np.count_nonzero(mark) >= 55 and np.count_nonzero(hsv[:, :, 2] < 160) > hsv.size / 3 * .65


def same_rack(first, second):
    # The game alternates between the level and favourite at the top of each card.
    return all(np.mean(cv2.absdiff(first[row, 12:397], second[row, 12:397])) < 6 for row in PORTRAIT_ROWS)


def board_patch(frame, cell):
    x, y = BOARD_POINTS[cell]
    return frame[y - 10:y + 13, x - 14:x + 14]


def card_patch(frame, point):
    x, y = point
    return frame[y - 14:y + 20, x - 23:x + 23]


def patch_delta(first, second):
    return np.mean(cv2.absdiff(first, second))


def same_placement(first, second):
    if patch_delta(first, second) < 18:
        return True
    histograms = []
    for patch in (first, second):
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        histogram = cv2.calcHist([hsv], [0, 1, 2], None, [12, 3, 6], [0, 180, 0, 256, 0, 256])
        histograms.append(histogram / histogram.sum())
    # The sprite can be in another idle-animation frame while its palette remains stable.
    return cv2.compareHist(*histograms, cv2.HISTCMP_BHATTACHARYYA) < .36


def changed_cells(before, after, threshold=21):
    return frozenset(cell for cell in range(25)
                     if patch_delta(board_patch(before, cell), board_patch(after, cell)) >= threshold)


class Editor:
    """Scan the undeployed roster, then verify each placement on fresh guarded frames."""
    def __init__(self, io, portraits, roster=None):
        self.io = io
        self.portraits = portraits
        self.roster = roster if roster is not None else RosterCache()
        self.reused_roster = False
        self.verify_all = False

    def scroll(self, direction):
        self.io.swipe(*direction, guard=self.io.all_selected)
        deadline = time.monotonic() + SCROLL_SETTLE_SECONDS
        previous, _ = self.io.read()
        while time.monotonic() < deadline:
            fresh, _ = self.io.read()
            if same_rack(previous, fresh):
                return fresh
            previous = fresh
        raise FormationError("塔塔列表仍在滑动，换阵已暂停。")

    def first_page(self, frame):
        if self.roster.first is not None and same_rack(self.roster.first, frame):
            if not self.io.all_selected(frame):
                raise FormationError("请在上阵页选择「全部」塔塔后按 F8。")
            return frame
        for _ in range(PAGES):
            fresh = self.scroll(LEFT)
            if same_rack(frame, fresh):
                return fresh
            frame = fresh
        raise FormationError("找不到塔塔列表起点。")

    def scan(self, sprites):
        families = set(sprites.values())
        frame, scene = self.io.read()
        if not self.io.all_selected(frame):
            raise FormationError("请在上阵页选择「全部」塔塔后按 F8。")
        if scene.count is None:
            raise FormationError("读不出上阵塔塔数量。")
        if scene.count:
            self.io.clear(frame, scene.count)
            frame, scene = self.io.read()
            if scene.count != 0:
                raise FormationError("一键下阵后未确认人数为 0/15，请检查上阵页。")
        frame = self.first_page(frame)
        if self.roster.first is None or not same_rack(self.roster.first, frame):
            self.roster.first = frame.copy()
            self.roster.families.clear()
        needed = families if self.verify_all else families - self.roster.families
        self.reused_roster = not needed
        if self.reused_roster:
            return families
        found = set()
        for _ in range(PAGES):
            found.update(self.portraits.cards(frame, sprites, self.io.native_frame))
            if needed <= found:
                self.reused_roster = found != families
                found = families
                break
            fresh = self.scroll(RIGHT)
            if same_rack(frame, fresh):
                break
            frame = fresh
        else:
            raise FormationError("塔塔列表未能完整核对。")
        self.roster.families.difference_update(families - found)
        self.roster.families.update(found)
        return found

    def apply(self, guide, sprites):
        empty, scene = self.io.read()
        if scene.count != 0:
            raise FormationError("布阵前未确认人数为 0/15，请检查上阵页。")
        remaining = {unit.family: cell for cell, unit in enumerate(guide.board) if unit is not None}
        expected_count = len(guide.units)
        verified = {}
        frame = self.first_page(empty)
        for _ in range(PAGES):
            while remaining:
                cards = self.portraits.cards(frame, sprites, self.io.native_frame)
                available = cards.keys() & remaining.keys()
                if not available:
                    break
                family = min(available, key=remaining.__getitem__)
                card = cards[family]
                cell = remaining[family]
                frame, verified[cell] = self.place(frame, card, cell, len(verified))
                del remaining[family]
            if not remaining:
                break
            fresh = self.scroll(RIGHT)
            if same_rack(frame, fresh):
                break
            frame = fresh
        if remaining:
            if self.reused_roster:
                self.roster.first = None
                self.roster.families.clear()
                raise RosterChanged(remaining)
            raise UnrecognizedUnits(remaining)
        if not self.complete(empty, verified, frame, expected_count):
            raise FormationError("阵容未能全部复核，请检查站位。")
        return lambda fresh: self.complete(empty, verified, fresh, expected_count)

    def place(self, frame, card, cell, count):
        target = BOARD_POINTS[cell]
        before = board_patch(frame, cell)
        portrait = card_patch(frame, card.point)

        def guard(fresh, scene):
            return (not card.selected and not card_selected(fresh, card.point) and scene.count == count
                    and patch_delta(portrait, card_patch(fresh, card.point)) < 11
                    and patch_delta(before, board_patch(fresh, cell)) < 12)

        self.io.swipe(card.point, target, guard=guard)
        samples = []
        # Record another animation frame before any subsequent board input.
        for _ in range(2):
            fresh, scene = self.io.read()
            if (scene.count != count + 1 or not card_selected(fresh, card.point)
                    or cell not in changed_cells(frame, fresh)):
                raise FormationError("拖动后未能确认目标塔塔和站位。")
            samples.append(board_patch(fresh, cell).copy())
        return fresh, samples

    @staticmethod
    def complete(empty, verified, frame, expected_count):
        return (len(verified) == expected_count and verified.keys() <= changed_cells(empty, frame)
                and all(any(same_placement(sample, board_patch(frame, cell)) for sample in samples)
                        for cell, samples in verified.items()))
