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
from .mainline_guides import family_by_sprite, fetch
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
ROSTER_QUERY_LIMIT = 32
RECOGNITION_ATTEMPTS = 3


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
    """A live card contradicts the roster used to select this lineup."""


class DragNotApplied(FormationError):
    def __init__(self, message, frame, scene):
        super().__init__(message)
        self.frame, self.scene = frame, scene


@dataclass
class RosterPage:
    strips: tuple[np.ndarray, ...]
    cards: dict[str, tuple[Card, np.ndarray]]


@dataclass
class RosterCache:
    first: np.ndarray | None = None
    families: set[str] = field(default_factory=set)
    missing_by_query: dict = field(default_factory=dict)
    pages: list[RosterPage] = field(default_factory=list)

    def reset(self):
        self.first = None
        self.families.clear()
        self.missing_by_query.clear()
        self.pages.clear()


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

    def query_key(self, sprites):
        # Extra forms and rival families can both change an ambiguous match.
        return frozenset((sprite, family, self.references.get(sprite, (None, None))[1] is not None)
                         for sprite, family in sprites.items())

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

    def identify(self, crop, sprites):
        family_scores = {}
        for score, sprite in self.matches(crop, sprites):
            family_scores.setdefault(sprites[sprite], score)
        scores = iter(family_scores.items())
        best = next(scores, None)
        _, rival = next(scores, (None, 0))
        if best is not None and best[1] >= rival + 4:
            return best
        return None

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
                best = self.identify(crop, sprites)
                if best is None:
                    continue
                family, score = best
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


def rack_strips(frame):
    # The game alternates between the level and favourite at the top of each card.
    return tuple(frame[row, 12:397] for row in PORTRAIT_ROWS)


def same_rack(first, second):
    return all(patch_delta(a, b) < 6 for a, b in zip(rack_strips(first), rack_strips(second), strict=True))


def first_column_aligned(frame):
    # At the left stop the first card in each row has borders at x=12 and x=74.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return all(((gray[y + 7:y + 70, x - 2:x + 3] < 65).mean(axis=0) >= .84).any()
               for y in (667, 746) for x in (12, 74))


def board_patch(frame, cell):
    x, y = BOARD_POINTS[cell]
    return frame[y - 10:y + 13, x - 14:x + 14]


def board_portrait(frame, native, cell):
    source = frame if native is None else native
    sy, sx = (n / s for n, s in zip(source.shape[:2], frame.shape[:2], strict=True))
    x, y = BOARD_POINTS[cell]
    # The drag target is at the sprite's feet. Keep its whole portrait within this cell.
    return source[round((y - 40) * sy):round((y + 12) * sy),
                  round((x - 25) * sx):round((x + 25) * sx)]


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
        self.cached_missing = set()
        self.verify_all = False

    def read_confirmed(self, check, error):
        for remaining in range(RECOGNITION_ATTEMPTS - 1, -1, -1):
            frame, scene = self.io.read()
            if check(frame, scene):
                return frame, scene
            if remaining:
                self.io.retry_recognition(frame, scene)
        raise FormationError(error)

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

    def first_page(self, frame, *, for_placement=False):
        if (not for_placement and self.roster.first is not None and first_column_aligned(frame)
                and same_rack(self.roster.first, frame)):
            if not self.io.all_selected(frame):
                raise FormationError("请在上阵页选择「全部」塔塔后按 F8。")
            return frame
        stationary = 0
        for _ in range(PAGES):
            fresh = self.scroll(LEFT)
            if same_rack(frame, fresh) and first_column_aligned(fresh):
                stationary += 1
                if not for_placement or stationary == 2:
                    return fresh
            else:
                stationary = 0
            frame = fresh
        raise FormationError("未确认塔塔列表已到最左端且首列完整，请检查上阵页。")

    def scan(self, sprites):
        families = set(sprites.values())
        frame, scene = self.read_confirmed(
            lambda image, current: current.count is not None and self.io.all_selected(image),
            "多次识别仍未确认上阵人数或「全部」筛选，请检查上阵页。")
        if scene.count:
            self.io.clear(frame, scene.count)
            frame, scene = self.read_confirmed(lambda _, current: current.count == 0,
                                               "一键下阵后多次识别仍未确认人数为 0/15，请检查上阵页。")
        frame = self.first_page(frame)
        index_all = self.roster.first is None or not same_rack(self.roster.first, frame)
        if index_all:
            self.roster.reset()
            first = frame
            catalog = family_by_sprite() | sprites
            self.portraits.load(catalog, cached_only=True)
        query = self.portraits.query_key(sprites)
        missing = self.roster.missing_by_query.get(query, frozenset()) if not self.verify_all else frozenset()
        needed = families if self.verify_all else families - self.roster.families - missing
        self.reused_roster = not needed
        if self.reused_roster and not index_all:
            self.cached_missing.update(missing)
            self.io.report(frame, scene, "已从缓存读取本关攻略所需的塔塔。")
            return families - missing
        message = ("首次扫描待上阵列表，正在记录所有塔塔的位置。" if index_all
                   else f"正在识别列表中的 {len(needed)} 只待确认塔塔。")
        self.io.report(frame, scene, message)
        pages = []
        found = set()
        for _ in range(PAGES):
            if index_all:
                cards = self.portraits.cards(frame, catalog, self.io.native_frame)
                found.update(cards)
                if not families <= found and sprites != catalog:
                    # Preserve guide-specific matches when a full-catalog match was inconclusive.
                    points = {card.point for card in cards.values()}
                    for family, card in self.portraits.cards(frame, sprites, self.io.native_frame).items():
                        if family not in cards and card.point not in points:
                            cards[family] = card
                            points.add(card.point)
                    found.update(cards)
                pages.append(RosterPage(tuple(strip.copy() for strip in rack_strips(frame)),
                                        {family: (card, card_patch(frame, card.point).copy())
                                         for family, card in cards.items()}))
            else:
                found.update(self.portraits.cards(frame, sprites, self.io.native_frame))
            if not index_all and needed <= found:
                self.reused_roster = found != families
                found.update(families - missing)
                break
            fresh = self.scroll(RIGHT)
            if same_rack(frame, fresh):
                # Only reaching the end establishes that a requested unit was not recognized.
                self.roster.missing_by_query[query] = frozenset(families - found)
                if len(self.roster.missing_by_query) > ROSTER_QUERY_LIMIT:
                    del self.roster.missing_by_query[next(iter(self.roster.missing_by_query))]
                break
            frame = fresh
        else:
            raise FormationError("塔塔列表未能完整核对。")
        if index_all:
            self.roster.first = first.copy()
            self.roster.pages = pages
        if found - self.roster.families:
            self.roster.missing_by_query = {key: absent for key, absent in self.roster.missing_by_query.items()
                                            if found.isdisjoint(absent)}
        self.roster.families.difference_update(families - found)
        self.roster.families.update(found)
        return families & found

    def apply(self, guide, sprites):
        empty, _ = self.read_confirmed(lambda _, scene: scene.count == 0,
                                       "布阵前多次识别仍未确认人数为 0/15，请检查上阵页。")
        remaining = {unit.family: cell for cell, unit in enumerate(guide.board) if unit is not None}
        omitted = set(sprites.values()) - remaining.keys()
        expected_count = len(guide.units)
        verified = {}
        frame = self.first_page(empty, for_placement=True)
        if self.roster.first is not None and not same_rack(self.roster.first, frame):
            self.roster.reset()
            raise FormationError("布阵首屏与核对阵容时不同，请重新核对塔塔列表。")
        for sweep in range(2):
            if sweep:
                frame = self.first_page(frame, for_placement=True)
            for page in range(PAGES):
                frame = self.place_visible(frame, sprites, remaining, verified, omitted, page=page)
                if not remaining:
                    break
                fresh = self.scroll(RIGHT)
                if same_rack(frame, fresh):
                    frame = fresh
                    break
                frame = fresh
            if not remaining:
                break
        if remaining:
            if self.reused_roster:
                self.roster.reset()
                raise RosterChanged(remaining)
            raise UnrecognizedUnits(remaining)
        if not self.complete(empty, verified, frame, expected_count):
            self.recheck_board(empty, verified, guide, sprites)
        portraits = self.portraits

        def verify(fresh, native=None):
            return (Editor.complete(empty, verified, fresh, expected_count)
                    or (native is not None and not Editor.unconfirmed_cells(
                        empty, verified, guide, sprites, portraits, fresh, native)))

        return verify

    @staticmethod
    def unconfirmed_cells(empty, verified, guide, sprites, portraits, frame, native):
        changed = changed_cells(empty, frame)
        unresolved = []
        for cell, unit in enumerate(guide.board):
            if unit is None:
                continue
            samples = verified.get(cell)
            patch = board_patch(frame, cell)
            if samples and cell in changed:
                if any(same_placement(sample, patch) for sample in samples):
                    continue
                match = portraits.identify(board_portrait(frame, native, cell), sprites)
                if match is not None and match[0] == unit.family:
                    # Keep both post-drag samples and the latest confirmed animation frame.
                    samples[2:] = [patch.copy()]
                    continue
            unresolved.append(cell)
        return unresolved

    def recheck_board(self, empty, verified, guide, sprites):
        count = len(guide.units)
        for remaining in range(RECOGNITION_ATTEMPTS - 1, -1, -1):
            frame, scene = self.io.read()
            if scene.count == count:
                unresolved = self.unconfirmed_cells(empty, verified, guide, sprites, self.portraits,
                                                   frame, self.io.native_frame)
                if not unresolved:
                    return
            if remaining:
                self.io.retry_recognition(frame, scene)
        if scene.count != count:
            raise FormationError(f"未能确认上阵人数为 {count}/15，请检查上阵页。")
        cells = "、".join(f"{cell // 5 + 1}行{cell % 5 + 1}列（{guide.board[cell].name}）" for cell in unresolved)
        raise FormationError(f"阵容复核未通过，请检查站位 · {cells}")

    def place_visible(self, frame, sprites, remaining, verified, omitted, *, page=None):
        viewport = self.roster.pages[page] if page is not None and page < len(self.roster.pages) else None
        # A fresh match can find a previously missing unit in a short lineup.
        cached = None if self.reused_roster and omitted else viewport
        while remaining:
            cards = {}
            if cached is not None:
                targets = remaining.keys() & cached.cards.keys()
                for family in targets:
                    card, patch = cached.cards[family]
                    if np.array_equal(patch, card_patch(frame, card.point)):
                        cards[family] = Card(family, card.point, False)
                if (not targets and remaining.keys() <=
                        {family for viewport in self.roster.pages for family in viewport.cards}
                        and all(patch_delta(saved, fresh) < 6 for saved, fresh in
                                zip(cached.strips, rack_strips(frame), strict=True))):
                    break
            if not cards:
                cards = self.portraits.cards(frame, sprites, self.io.native_frame)
                if viewport is not None:
                    viewport.cards.update({family: (card, card_patch(frame, card.point).copy())
                                           for family, card in cards.items() if not card.selected})
                cached = None
            if self.reused_roster and (appeared := omitted.intersection(cards)):
                self.roster.reset()
                raise RosterChanged(appeared)
            available = cards.keys() & remaining.keys()
            if not available:
                break
            family = min(available, key=remaining.__getitem__)
            cell = remaining[family]
            frame, verified[cell] = self.place(frame, cards[family], cell, len(verified), sprites)
            del remaining[family]
        return frame

    def place(self, frame, card, cell, count, sprites):
        try:
            return self.drag_card(frame, card, cell, count, sprites)
        except DragNotApplied as exc:
            self.io.report(exc.frame, exc.scene, "上阵人数和目标格未变化，正在重新定位卡片并补拖一次。")
            frame, card = self.relocate_card(exc.frame, card.family, sprites)
            return self.drag_card(frame, card, cell, count, sprites, lift=True)

    def relocate_card(self, frame, family, sprites):
        card = self.portraits.cards(frame, sprites, self.io.native_frame).get(family)
        if card is not None and not card.selected:
            return frame, card
        frame = self.first_page(frame, for_placement=True)
        for _ in range(PAGES):
            card = self.portraits.cards(frame, sprites, self.io.native_frame).get(family)
            if card is not None and not card.selected:
                return frame, card
            fresh = self.scroll(RIGHT)
            if same_rack(frame, fresh):
                break
            frame = fresh
        raise UnrecognizedUnits({family})

    def drag_card(self, frame, card, cell, count, sprites, *, lift=False):
        target = BOARD_POINTS[cell]
        before = board_patch(frame, cell)
        portrait = card_patch(frame, card.point)
        unchanged = 0
        last_frame = last_scene = None

        def guard(fresh, scene):
            return (not card.selected and not card_selected(fresh, card.point) and scene.count == count
                    and patch_delta(portrait, card_patch(fresh, card.point)) < 11
                    and patch_delta(before, board_patch(fresh, cell)) < 12)

        def deployed(fresh, scene):
            nonlocal unchanged, last_frame, last_scene
            last_frame, last_scene = fresh, scene
            if scene.count == count and patch_delta(before, board_patch(fresh, cell)) < 12:
                unchanged += 1
            if scene.count != count + 1 or cell not in changed_cells(frame, fresh):
                return False
            if card_selected(fresh, card.point):
                return True
            # After a drag the source card may move out of view. Confirm its identity on the board.
            match = self.portraits.identify(board_portrait(fresh, self.io.native_frame, cell), sprites)
            return match is not None and match[0] == card.family

        drag = self.io.lift_drag if lift else self.io.swipe
        drag(card.point, target, guard=guard)
        samples = []
        # Record another animation frame before any subsequent board input.
        message = f"拖动后未确认第 {cell // 5 + 1} 行第 {cell % 5 + 1} 列（预期上阵 {count + 1}/15）。"
        try:
            for _ in range(2):
                fresh, _ = self.read_confirmed(deployed, message)
                samples.append(board_patch(fresh, cell).copy())
        except FormationError as exc:
            if not lift and not samples and unchanged == RECOGNITION_ATTEMPTS:
                raise DragNotApplied(message, last_frame, last_scene) from exc
            if lift and unchanged == RECOGNITION_ATTEMPTS:
                raise FormationError(f"补拖一次后仍未上阵。{message}") from exc
            raise
        return fresh, samples

    @staticmethod
    def complete(empty, verified, frame, expected_count):
        return (len(verified) == expected_count and verified.keys() <= changed_cells(empty, frame)
                and all(any(same_placement(sample, board_patch(frame, cell)) for sample in samples)
                        for cell, samples in verified.items()))
