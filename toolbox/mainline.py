# SPDX-License-Identifier: GPL-3.0-only
"""Run main-stage progression through the shared, foreground-checked ADB device."""
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
import threading
import time

import cv2

from hunt.touch import HeldTouch

from .android import AdbUnavailable, PACKAGE
from .game import GameRecovery, WAIT_FOR_GAME
from .mainline_clears import ClearScreenshots, read_player_level
from .mainline_formation import (RECOGNITION_ATTEMPTS, Editor, FormationError, Portraits, RosterCache, RosterChanged,
                                 UnrecognizedUnits)
from .mainline_guides import (LINEUP_SIZES, MAX_RETRIES, MONSABA, SITE, TATAFISH, Unit,
                              candidates, chapter_url, family_by_sprite, fetch_chapter, guide_source, tatafish_chapter)
from .mainline_catalog import (BACKUP_POOL, CORE_CELLS, DEFAULT_BACKUP_CORE, backup_limit, backup_name,
                               backup_template, can_fill_yellow, yellow_vacancies)
from .mainline_lanes import best_backup, enemy_lanes
from .mainline_monsaba import MONSABA_START, PAGE as MONSABA_PAGE, fetch_monsaba
from .mainline_vision import Detector, Scene, SIZE
from .ocr import WindowsOcr
from .recognition import RecognitionWait, RecognitionWatch


LABELS = {"unknown": "主线画面待识别", "home": "游戏主页", "formation": "上阵", "battle": "主线战斗",
          "map": "主线地图", "defeat": "挑战失败", "victory": "挑战胜利",
          "unlock": "里程碑待解锁", "milestone": "里程碑奖励", "confirm-short": "少一只上阵确认"}
TRANSITION_SECONDS = 8
CHAPTER_SETTLE_SECONDS = 3
MAX_START_RETRIES = 2
RECOVERY_SECONDS = 60
UNLOCK_SECONDS = 16
UNLOCK_ANIMATION_START = 2
RECOGNITION_RETRY_SECONDS = .2
CLEAR_LEVEL_ATTEMPTS = 6


@dataclass
class PendingStart:
    scene: Scene
    verify: Callable | None
    retries: int = 0
    player_level: int | None = None


@dataclass(frozen=True)
class MissingPlacement:
    unit: Unit
    entry: str
    cell: int


@dataclass
class Session:
    stage: tuple[int, int] | None = None
    failed: tuple[int, int] | None = None
    tried: dict = field(default_factory=dict)
    tried_sources: dict = field(default_factory=dict)
    guide_url: str = ""
    guide_cached: bool = False
    shortened_boards: dict = field(default_factory=dict)
    unrecognized: dict[str, MissingPlacement] = field(default_factory=dict)
    backups: dict = field(default_factory=dict)
    backup_names: tuple[str, ...] = ()
    original_board: tuple | None = None

    def attempt_keys(self):
        return self.tried.setdefault(self.stage, set())

    def record_attempt(self, attempt):
        if attempt is None:
            return
        guide, deployed = attempt
        if guide is None:
            self.original_board = deployed
        elif guide.backup_names:
            self.backups.setdefault(self.stage, {})[deployed] = None
        else:
            self.attempt_keys().add(guide.key)
            source = guide_source(guide.url)
            self.tried_sources.setdefault(self.stage, set()).add(source)
            if guide.key != deployed:
                self.shortened_boards.setdefault(self.stage, set()).add(deployed)

    def played_boards(self):
        played = self.attempt_keys().union(self.shortened_boards.get(self.stage, ()), self.backups.get(self.stage, ()))
        if self.original_board is not None:
            played.add(self.original_board)
        return played

    def recognized(self, families):
        for family in families:
            self.unrecognized.pop(family, None)

    def note_missing(self, guide, families):
        entry = f"{guide.chapter}-{guide.stages[0]}"
        if guide.backup_names:
            entry = "通用备用"
        for cell, unit in enumerate(guide.board):
            if unit and unit.family in families:
                self.unrecognized.setdefault(unit.family, MissingPlacement(unit, entry, cell))

    def select_source(self, url, cached=False, backup_names=()):
        self.guide_url = url
        self.guide_cached = cached
        self.backup_names = backup_names


@dataclass(frozen=True)
class Status:
    frame: object = None
    scene: Scene = Scene()
    message: str = "打开主线地图或上阵页后按 F8。"
    stage: tuple[int, int] | None = None
    attempts: int = 0
    guide_url: str = ""
    guide_cached: bool = False
    unrecognized: tuple[MissingPlacement, ...] = ()
    backup_attempts: int = 0
    backup_names: tuple[str, ...] = ()


class Cancelled(Exception):
    pass


def check_lanes(frame, expected):
    if expected is not None and enemy_lanes(frame) != expected:
        raise FormationError("敌方五路预览已变化，请核对后按 F8。")


class BoardInput:
    def __init__(self, runtime, epoch, stage):
        self.runtime = runtime
        self.epoch = epoch
        self.stage = stage
        self.native_frame = None
        self.expected_lanes = None

    def read(self):
        runtime = self.runtime
        confirmed = runtime.confirm_frame(self.epoch, lambda _, scene: scene.kind == "formation"
                                          and scene.stage == self.stage)
        if confirmed is None:
            if not runtime.live(self.epoch):
                raise Cancelled
            if not runtime.device.foreground():
                raise FormationError("游戏已离开前台，换阵已暂停。")
            raise FormationError("多次识别仍未确认原关卡的上阵画面，换阵已暂停。")
        frame, scene = confirmed
        check_lanes(frame, self.expected_lanes)
        self.native_frame = runtime.native_frame
        runtime.publish(frame, scene, runtime.message)
        return frame, scene

    def send(self, point, guard, end=None, *, lift=False):
        def recheck(frame, scene):
            if scene.kind != "formation" or scene.stage != self.stage:
                return False
            check_lanes(frame, self.expected_lanes)
            return guard(frame, scene)

        if not self.runtime.send(self.epoch, point, recheck, end, lift=lift):
            if not self.runtime.live(self.epoch):
                raise Cancelled
            raise FormationError("操作前多次识别仍未通过，换阵已暂停。")
        self.runtime.stop.wait(.65)

    def swipe(self, start, end, *, guard):
        self.send(start, guard, end)

    def lift_drag(self, start, end, *, guard):
        self.send(start, guard, end, lift=True)

    def report(self, frame, scene, message):
        self.runtime.publish(frame, scene, message)

    def retry_recognition(self, frame, scene):
        self.runtime.retry_recognition(frame, scene)

    def clear(self, frame, count):
        def button(image):
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            return self.runtime.detector.find(gray, "clear", (368, 519, 429, 579), .94)

        point = button(frame)
        if point is None:
            runtime = self.runtime
            runtime.retry_recognition(frame, runtime.status.scene)
            confirmed = runtime.confirm_frame(
                self.epoch, lambda fresh, scene: scene.kind == "formation" and scene.stage == self.stage
                and scene.count == count and self.all_selected(fresh) and button(fresh) is not None,
                attempts=RECOGNITION_ATTEMPTS - 1)
            if confirmed is None:
                if not runtime.live(self.epoch):
                    raise Cancelled
                raise FormationError("多次识别仍未确认右下角「一键下阵」按钮。")
            frame, _ = confirmed
            point = button(frame)
        self.send(point, lambda fresh, scene: scene.count == count and self.all_selected(fresh)
                  and button(fresh) == point)

    def all_selected(self, frame, _=None):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return self.runtime.detector.find(gray, "all", (6, 831, 68, 883)) is not None

class Runtime:
    def __init__(self, device, observe=False, session=None, *, cache_dir=None, backup_options=None,
                 clear_screenshot_dir=None):
        self.device = device
        self.observe = observe
        self.session = session if session is not None else Session()
        self.cache_dir = cache_dir
        self.game = GameRecovery(device)
        self.resume_until = None
        self.watch = RecognitionWatch()
        self.enabled = threading.Event()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, name="mainline-monitor", daemon=True)
        self.epoch = 0
        self.status = Status()
        self.message = self.status.message
        self.chapter_cache = {}
        self.monsaba_index = None
        self.backup_issue = ""
        self.clear_screenshot_dir = clear_screenshot_dir
        self.clear_screenshots = ClearScreenshots()
        self.configure(**(backup_options or {}))
        self.portraits = Portraits(cache_dir)
        self.roster = RosterCache()
        self.touch = HeldTouch(device)
        self.verified_board = None
        self.detector = None
        self.native_frame = None
        self.size = None
        self.reset_transitions()

    def reset_transitions(self):
        self.clear_screenshots.discard()
        self.previous = None
        self.transition = None
        self.pending_guide = None
        self.pending_start = None
        self.chapter_ready_at = None
        self.deadline = 0.
        self.unknown_since = None

    def configure(self, *, save_clear_screenshots=False, clear_screenshot_folder="", **backup_options):
        self.configure_backup(**backup_options)
        self.configure_clear_screenshots(save_clear_screenshots, clear_screenshot_folder)

    def configure_clear_screenshots(self, enabled, folder):
        path = Path(folder) if folder else self.clear_screenshot_dir
        self.clear_screenshots.configure(path if enabled and not self.observe else None)

    def configure_backup(self, *, backup_candidates=tuple(BACKUP_POOL), backup_rows=None,
                         backup_core=DEFAULT_BACKUP_CORE, backup_priority=()):
        self.backup_candidates = tuple(backup_candidates)
        self.backup_rows = dict(backup_rows or {})
        self.backup_priority = frozenset(backup_priority)
        self.backup_template = backup_template(backup_core)

    def begin(self, **options):
        if options:
            self.configure(**options)
        self.epoch += 1
        self.enabled.set()

    def pause(self):
        self.enabled.clear()
        self.epoch += 1
        self.clear_screenshots.discard()

    def disconnect(self):
        self.pause()
        self.stop.set()

    def live(self, epoch):
        return (not self.observe and self.enabled.is_set() and not self.stop.is_set()
                and epoch == self.epoch and self.device.gate.enabled)

    def game_exited(self, now):
        self.roster.reset()
        self.verified_board = None
        self.resume_until = now + RECOVERY_SECONDS
        self.reset_transitions()
        self.watch.reset()

    def capture(self):
        native = self.device.screenshot(self.size, fast=True)
        self.native_frame = native
        frame = cv2.resize(native, SIZE, interpolation=cv2.INTER_AREA)
        scene = self.detector.read(frame)
        if (scene.kind == "unknown" and self.session.stage and self.transition != "defeat"
                and self.live(self.epoch)):
            scene = self.detector.victory(frame)
        return frame, scene

    def publish(self, frame, scene, message):
        self.message = message
        if error := self.clear_screenshots.error:
            message = f"{message}\n{error}"
        stage = scene.stage or self.session.stage
        same_stage = stage == self.session.stage
        self.status = Status(frame, scene, message, stage, len(self.session.tried.get(stage, ())),
                             self.session.guide_url if same_stage else "", same_stage and self.session.guide_cached,
                             tuple(self.session.unrecognized.values()) if same_stage else (),
                             len(self.session.backups.get(stage, ())), self.session.backup_names if same_stage else ())

    def halt(self, epoch, frame, scene, message):
        if self.live(epoch):
            self.publish(frame, scene, message)
            self.enabled.clear()

    def retry_recognition(self, frame, scene):
        self.status = replace(self.status, frame=frame, scene=scene, message="画面暂未确认，正在重新识别。")
        self.stop.wait(RECOGNITION_RETRY_SECONDS)

    def confirm_frame(self, epoch, check, *, attempts=RECOGNITION_ATTEMPTS):
        for remaining in range(attempts - 1, -1, -1):
            if not self.live(epoch) or not self.device.foreground():
                return None
            frame, scene = self.capture()
            if not self.live(epoch):
                return None
            if check(frame, scene):
                return frame, scene
            if remaining and self.live(epoch):
                self.retry_recognition(frame, scene)
        return None

    def send(self, epoch, point, check, end=None, *, lift=False):
        def guard():
            return self.confirm_frame(epoch, check) is not None and self.live(epoch) and self.device.foreground()

        def native(point):
            return tuple(round(coord * scale / base) for coord, scale, base in zip(point, self.size, SIZE, strict=True))

        def cancelled():
            return not self.live(epoch)

        if end is None:
            return self.device.tap(native(point), cancelled, guard)
        if lift:
            if not guard():
                return False
            return self.lift_drag(native(point), native((point[0], point[1] - 25)),
                                  native((point[0], 625)), native(end), cancelled)
        return self.device.swipe(native(point), native(end), cancelled, guard)

    def lift_drag(self, start, pickup, above_rack, end, cancelled):
        try:
            if not self.touch.aim(start, cancelled):
                return False
            for point in (pickup, above_rack, end):
                if self.stop.wait(.1) or cancelled() or not self.device.foreground():
                    return False
                if not self.touch.aim(point, cancelled, move_only=True):
                    return False
            self.stop.wait(.1)
            return True
        finally:
            self.touch.release(wait=True)

    def click(self, epoch, frame, scene, transition, *, verify=None):
        board_unconfirmed = False

        def check(fresh, current):
            nonlocal board_unconfirmed
            board_unconfirmed = False
            if current != scene:
                return False
            board_unconfirmed = verify is not None and not verify(fresh, self.native_frame)
            return not board_unconfirmed

        sent = self.send(epoch, scene.point, check)
        if sent and self.live(epoch) and transition in {"fight", "confirm-short"}:
            level = self.pending_start.player_level if self.pending_start is not None else None
            self.clear_screenshots.opening(scene, self.native_frame,
                                           level=level,
                                           awaiting_confirmation=transition == "confirm-short")
        # The map can disappear by itself as the next formation screen opens.
        if sent or (transition == "map" and self.live(epoch)):
            self.transition = transition
            self.deadline = time.monotonic() + (UNLOCK_SECONDS if transition == "unlock" else TRANSITION_SECONDS)
            self.previous = None
            return sent
        if self.live(epoch):
            if not self.device.foreground():
                self.game.connection_lost()
                self.publish(frame, Scene(), WAIT_FOR_GAME)
            else:
                message = ("开战前多次识别后仍未确认站位，请检查站位后按 F8。" if board_unconfirmed
                           else "点击前多次识别仍未确认目标画面，请核对后按 F8。")
                self.halt(epoch, frame, scene, message)
        return False

    def set_stage(self, stage):
        if stage != self.session.stage:
            self.session.stage = stage
            self.session.failed = None
            self.session.original_board = None
            self.session.select_source("")
            self.session.unrecognized.clear()

    def clear_player_level(self, epoch, frame, scene):
        if self.clear_screenshots.folder is None or self.detector is None:
            return None
        level = None

        def check(fresh, current):
            nonlocal level
            if self.clear_screenshots.folder is None:
                return True
            if current.kind == "formation" and current.stage == scene.stage:
                level = read_player_level(fresh, self.native_frame, self.detector.ocr)
            return level is not None

        try:
            if not check(frame, scene):
                # The roster alternates between level and favourite labels.
                self.confirm_frame(epoch, check, attempts=CLEAR_LEVEL_ATTEMPTS)
        except (OSError, ValueError, cv2.error):
            return None
        return level

    def start_fight(self, epoch, frame, scene, *, verify=None, attempt=None, expected_count=None):
        allowed = LINEUP_SIZES if expected_count is None else (expected_count,)
        if scene.count not in allowed:
            self.retry_recognition(frame, scene)
            confirmed = self.confirm_frame(epoch, lambda _, fresh: fresh.kind == "formation"
                                           and fresh.stage == scene.stage and fresh.count in allowed,
                                           attempts=RECOGNITION_ATTEMPTS - 1)
            if confirmed is None:
                count = "14 或 15" if expected_count is None else str(expected_count)
                self.halt(epoch, frame, scene, f"多次识别仍未确认上阵塔塔数量为 {count} 只，请核对后按 F8。")
                return
            frame, scene = confirmed
        self.set_stage(scene.stage)
        if attempt is None and self.verified_board is not None:
            key, prior_verify = self.verified_board
            if scene.count == sum(family is not None for family in key) and prior_verify(frame, self.native_frame):
                attempt = None, key
                verify = prior_verify
        level = self.clear_player_level(epoch, frame, scene)
        if not self.live(epoch):
            return
        self.pending_start = PendingStart(scene, verify, player_level=level)
        if scene.count == 14:
            if self.click(epoch, frame, scene, "confirm-short", verify=verify):
                self.pending_guide = attempt
                self.publish(frame, scene, "当前已上阵 14 只，等待游戏显示少一只开战的确认框。")
            return
        self.send_fight(epoch, frame, scene, attempt, verify)

    def record_fight(self, attempt):
        self.session.record_attempt(attempt)
        self.session.failed = None

    def send_fight(self, epoch, frame, scene, attempt, verify=None):
        try:
            started = self.click(epoch, frame, scene, "fight", verify=verify)
        except OSError:
            # ADB may report failure after Android received the start tap.
            self.session.record_attempt(attempt)
            raise
        if started:
            self.record_fight(attempt)
            self.publish(frame, scene, "已点击开战，等待游戏确认战斗。")

    def retry_start(self, epoch, frame, scene):
        pending = self.pending_start
        if pending is None or scene != pending.scene or scene.stage != self.session.stage:
            self.halt(epoch, frame, scene, "开战前的关卡、上阵人数或按钮已变化，请核对后按 F8。")
            return
        if pending.retries >= MAX_START_RETRIES:
            self.halt(epoch, frame, scene, f"已补点开战 {MAX_START_RETRIES} 次仍未进入战斗，请核对后按 F8。")
            return
        # Repeat only the guarded start tap, without choosing or charging another lineup.
        if self.click(epoch, frame, scene, self.transition, verify=pending.verify):
            pending.retries += 1
            self.publish(frame, scene, f"已补点开战 {pending.retries}/{MAX_START_RETRIES} 次，等待游戏确认。")

    def exact_guides(self, epoch, frame, scene, ranked):
        chapter, stage = scene.stage
        sources = self.session.tried_sources.get(scene.stage, ())
        if chapter < MONSABA_START or SITE not in sources:
            yield from (guide for guide in ranked if stage in guide.stages)
        if TATAFISH not in sources:
            yield from (guide for guide in tatafish_chapter(chapter) if stage in guide.stages)
        if chapter < MONSABA_START or MONSABA in sources:
            return
        if not self.live(epoch):
            raise Cancelled
        if self.monsaba_index is None:
            self.session.select_source(MONSABA + MONSABA_PAGE)
            self.publish(frame, scene, "正在查询 Monsaba 本关站位。")
            try:
                self.monsaba_index = fetch_monsaba(self.cache_dir)
            except (OSError, ValueError):
                self.publish(frame, scene, "Monsaba 攻略暂时无法读取，正在检查通用备用阵容。")
                return
        yield from self.monsaba_index.get(scene.stage, ())

    def backup_guide(self, epoch, editor, frame, scene, lanes, played):
        rows, template = self.backup_rows, self.backup_template
        core = {template[cell] for cell in CORE_CELLS if template[cell]}
        candidates = self.backup_candidates if len(core) < len(CORE_CELLS) else ()
        self.session.select_source("")
        self.publish(frame, scene, f"正在核对通用阵容的 {len(core)} 只必选塔塔和 {len(candidates)} 只候选塔塔。")
        families = core | set(candidates)
        sprites = {sprite: family for sprite, family in family_by_sprite().items()
                   if family in families}
        self.portraits.load(sprites, cached_only=True)
        if not self.live(epoch):
            raise Cancelled
        self.verified_board = None
        editor.io.expected_lanes = lanes
        present = editor.scan(sprites)
        if not self.live(epoch):
            raise Cancelled
        self.session.recognized(present)
        previous = next(reversed(self.session.backups.get(scene.stage, {})), None)
        guide = best_backup(*scene.stage, lanes, present, played, previous, candidates=candidates,
                            rows=rows, template=template, preferred=self.backup_priority)
        if guide is not None:
            return guide
        editor.io.expected_lanes = None
        missing = core - present
        if missing:
            for cell in CORE_CELLS:
                family = template[cell]
                if family in missing:
                    unit = Unit(family, backup_name(family), "")
                    self.session.unrecognized.setdefault(family, MissingPlacement(unit, "通用备用", cell))
            self.backup_issue = "通用备用站位缺少必选塔塔，请查看未识别列表。"
        elif not can_fill_yellow((set(candidates) & present) - core, rows, template):
            front, rear = yellow_vacancies(template)
            self.backup_issue = f"已识别的候选无法补齐前排 {front} 只、后排 {rear} 只，请检查通用阵容设置。"
        else:
            self.backup_issue = "通用备用站位没有新的可用组合。"
        return None

    def guide_candidates(self, epoch, editor, frame, scene, guides, tried):
        chapter, stage = scene.stage
        ranked = list(candidates(guides or (), stage, tried))
        attempts = self.session.tried.get(scene.stage, ())
        backups = self.session.backups.get(scene.stage, ())
        first = not attempts and not backups
        if (first or chapter >= MONSABA_START) and len(attempts) < MAX_RETRIES:
            yield from self.exact_guides(epoch, frame, scene, ranked)
        if not self.live(epoch):
            raise Cancelled
        lanes = enemy_lanes(frame)
        if len(backups) < backup_limit(self.backup_candidates):
            if lanes:
                backup = self.backup_guide(epoch, editor, frame, scene, lanes, tried)
                if backup is not None:
                    yield backup
                    editor.io.expected_lanes = None
            else:
                self.backup_issue = "未能识别完整的五路敌人属性，已跳过通用备用站位。"
        if chapter >= MONSABA_START or len(attempts) >= MAX_RETRIES:
            return
        if not first:
            yield from self.exact_guides(epoch, frame, scene, ranked)
        if not scene.boss:
            yield from (guide for guide in ranked if stage not in guide.stages)

    def fight_with_guide(self, epoch, frame, scene):
        self.set_stage(scene.stage)
        chapter, _ = scene.stage
        tried = self.session.attempt_keys()
        if len(tried) >= MAX_RETRIES:
            limit = backup_limit(self.backup_candidates)
            if len(self.session.backups.get(scene.stage, ())) >= limit:
                self.halt(epoch, frame, scene, f"本关已尝试两套攻略和 {limit} 套通用备用站位，请手动调整。")
                return
            if not enemy_lanes(frame):
                self.halt(epoch, frame, scene, "本关已尝试两套攻略，未能识别完整的五路敌人属性。")
                return
        self.session.select_source(chapter_url(chapter))
        if scene.boss and self.session.failed != scene.stage:
            self.publish(frame, scene, "首领开战前，正在查询本关站位。")
        else:
            self.publish(frame, scene, "已确认战败，正在查询覆盖本关的攻略。")
        try:
            guides = self.chapter_cache.get(chapter)
            if guides is None and len(tried) < MAX_RETRIES:
                guides = self.chapter_cache[chapter] = fetch_chapter(chapter, cache_dir=self.cache_dir)
        except (OSError, ValueError):
            if chapter < MONSABA_START and not scene.boss and not enemy_lanes(frame):
                self.halt(epoch, frame, scene, "攻略站暂时无法读取，本地也没有可用缓存。按 F8 可重新查询。")
                return
            guides = None

        editor = Editor(BoardInput(self, epoch, scene.stage), self.portraits, self.roster)
        try:
            self.arrange_from_guides(epoch, editor, frame, scene, guides)
        except RosterChanged:
            frame, scene = editor.io.read()
            editor.io.expected_lanes = None
            self.roster.reset()
            editor.verify_all = True
            self.publish(frame, scene, "正在用当前待上阵列表复核缓存结果。")
            self.arrange_from_guides(epoch, editor, frame, scene, guides)

    def arrange_from_guides(self, epoch, editor, frame, scene, guides):
        missing = None
        self.backup_issue = ""
        played = self.session.played_boards()
        seen = set(played)
        for guide in self.guide_candidates(epoch, editor, frame, scene, guides, seen):
            if not self.live(epoch):
                return
            if guide.key in seen:
                continue
            seen.add(guide.key)
            self.session.select_source(guide.url, cached=guide.cached, backup_names=guide.backup_names)
            expected_count = len(guide.units)
            if self.verified_board is not None and self.verified_board[0] == guide.key:
                verify = self.verified_board[1]
                fresh, current = editor.io.read()
                if current.count == expected_count and verify(fresh, editor.io.native_frame):
                    self.session.recognized(unit.family for unit in guide.units)
                    self.publish(fresh, current, "当前站位与攻略一致，沿用已上阵的塔塔。")
                    self.start_fight(epoch, fresh, current, verify=verify, attempt=(guide, guide.key),
                                     expected_count=expected_count)
                    return
            self.verified_board = None
            sprites = guide.matching_sprites
            # The local template is built only from the just-verified roster.
            absent = set()
            if not guide.backup_names:
                self.publish(frame, scene, f"本关攻略使用 {expected_count} 只塔塔。")
                try:
                    self.portraits.load(sprites, cached_only=guide.cached)
                except (OSError, ValueError, cv2.error):
                    self.publish(frame, scene, "攻略塔塔图标暂时无法读取，正在检查其他阵容。")
                    continue
                present = editor.scan(sprites)
                self.session.recognized(present)
                absent = set(sprites.values()) - present
                self.session.note_missing(guide, absent)
            names = tuple(unit.name for unit in guide.units if unit.family in absent)
            lineup = guide
            message = ("已复用待上阵塔塔缓存，正在逐格布阵。" if editor.reused_roster
                       else "攻略阵容已核齐，正在逐格布阵。")
            if len(names) == 1 and expected_count == 15 and guide.url.startswith(SITE + "/"):
                lineup = replace(guide, board=tuple(unit if unit and unit.family not in absent else None
                                                    for unit in guide.board))
                if lineup.key in played:
                    continue
                source = "缓存中未认出" if editor.reused_roster else "未确认"
                message = f"{source} {names[0]}，该格留空。其余 14 只按攻略原位布阵。"
            elif names:
                if missing is None or len(names) < len(missing[0]):
                    missing = names, guide
                continue
            if guide.backup_names:
                message = "通用备用站位已核齐，正在逐格布阵。"
            lanes = enemy_lanes(frame) if guide.backup_names else None
            if lanes:
                check_lanes(editor.io.read()[0], lanes)
            self.publish(self.status.frame, scene, message)
            try:
                verify = editor.apply(lineup, sprites)
            except RosterChanged:
                raise
            except UnrecognizedUnits as exc:
                self.session.note_missing(guide, exc.families)
                raise
            fresh, current = editor.io.read()
            check_lanes(fresh, lanes)
            self.verified_board = lineup.key, verify

            def verify_fight(image, native):
                check_lanes(image, lanes)
                return verify(image, native)

            self.start_fight(epoch, fresh, current, verify=verify_fight, attempt=(guide, lineup.key),
                             expected_count=len(lineup.units))
            return
        if editor.cached_missing and not editor.verify_all:
            # Give newly acquired units on later pages a chance before declaring that no guide works.
            raise RosterChanged(editor.cached_missing)
        if missing:
            names, guide = missing
            self.session.select_source(guide.url, cached=guide.cached)
            message = "攻略阵容缺少或未确认 · " + "、".join(names)
        elif self.backup_issue:
            message = self.backup_issue
        else:
            message = "本关没有新的可核实阵容，请查看攻略并手动调整。"
        self.halt(epoch, self.status.frame, scene, message)

    def step(self, epoch, frame, scene, now):
        if not self.live(epoch):
            return
        stable = scene == self.previous
        self.previous = scene
        if not stable:
            self.chapter_ready_at = None
        if scene.kind in {"battle", "victory", "defeat"}:
            self.pending_start = None
        if self.resume_until is not None and now >= self.resume_until:
            issue = RecognitionWait("游戏重开后仍未确认主线，请回到主线地图后按 F8。")
            hint = self.watch.observe(issue, now, frame)
            self.halt(epoch, frame, scene, hint or issue)
            return
        if self.transition == "unlock" and now < self.deadline:
            if scene.kind in {"unlock", "unknown"}:
                return
            if scene.kind == "milestone" and now < self.deadline - UNLOCK_SECONDS + UNLOCK_ANIMATION_START:
                return
        if scene.kind == "unknown":
            if self.resume_until is not None:
                self.publish(frame, scene, "正在识别游戏重开后的主线入口。")
                return
            if self.unknown_since is None:
                self.unknown_since = now
            if now - self.unknown_since >= TRANSITION_SECONDS:
                issue = RecognitionWait("主线画面无法确认，请打开上阵页后按 F8。")
                hint = self.watch.observe(issue, now, frame)
                self.halt(epoch, frame, scene, hint or issue)
            return
        self.unknown_since = None
        if not stable:
            return
        self.clear_screenshots.observe(scene, self.transition, self.session.stage)
        # The chapter introduction can still block input after the button becomes visible.
        if scene.kind == "formation" and self.transition not in {"fight", "confirm-short"}:
            previous = self.session.stage
            if (previous and scene.stage[0] > previous[0]) or (previous is None and scene.stage[1] == 1):
                if self.chapter_ready_at is None:
                    self.chapter_ready_at = now + CHAPTER_SETTLE_SECONDS
                    self.publish(frame, scene, f"已进入第 {scene.stage[0]} 章，等待上阵页稳定后开战。")
                if now < self.chapter_ready_at:
                    return
        if self.transition:
            waiting = ((self.transition in {"fight", "confirm-short"} and scene.kind == "formation")
                       or (self.transition == "fight" and scene.kind == "confirm-short")
                       or (self.transition == "defeat" and
                           (scene.kind == "defeat" or (scene.kind == "map" and not scene.map_retry)))
                       or (self.transition in {"map", "map-retry"} and scene.kind == "map")
                       or (self.transition == "home" and scene.kind == "home")
                       or (self.transition == "victory" and scene.kind == "victory")
                       or (self.transition == "unlock" and scene.kind == "unlock")
                       or (self.transition == "milestone" and scene.kind == "milestone"))
            if waiting:
                if now >= self.deadline:
                    if scene.kind == "formation" and self.pending_start is not None:
                        self.retry_start(epoch, frame, scene)
                    else:
                        self.halt(epoch, frame, scene, "游戏未确认上一次操作，请核对画面后按 F8。")
                return
            transition, self.transition = self.transition, None
            self.pending_start = None
            if transition == "confirm-short":
                attempt, self.pending_guide = self.pending_guide, None
                if scene.kind == "confirm-short":
                    self.send_fight(epoch, frame, scene, attempt)
                    return
                if scene.kind != "battle" or scene.stage not in (None, self.session.stage):
                    self.halt(epoch, frame, scene, "未确认少一只的开战提示，请核对游戏画面。")
                    return
                self.record_fight(attempt)
            if (self.resume_until is None and transition in {"map", "victory", "milestone"} and scene.kind == "formation"
                    and self.session.stage and scene.stage <= self.session.stage):
                self.halt(epoch, frame, scene, "地图未确认进入后续关卡，请核对后按 F8。")
                return
            if transition == "map-retry":
                if (scene.kind != "formation" or (self.session.failed and scene.stage != self.session.failed)
                        or (self.session.stage and scene.stage < self.session.stage)):
                    self.halt(epoch, frame, scene, "重新挑战后未确认回到原关卡上阵页，请核对画面。")
                    return
            if transition == "defeat" and not (scene.kind == "map" and scene.map_retry):
                if scene.kind != "formation" or scene.stage < self.session.failed:
                    self.halt(epoch, frame, scene, "再次挑战后未确认回到原关卡，请核对画面。")
                    return
                self.set_stage(scene.stage)
                self.session.failed = scene.stage
        if self.resume_until is not None and scene.stage is not None and scene.kind in {"formation", "battle"}:
            if self.session.stage and scene.stage < self.session.stage:
                self.halt(epoch, frame, scene, "重开后显示了较早的关卡，请核对主线进度后按 F8。")
                return
            self.resume_until = None
        if scene.kind == "formation":
            retrying = self.session.tried.get(scene.stage) or self.session.backups.get(scene.stage)
            if scene.boss or self.session.failed == scene.stage or retrying:
                self.fight_with_guide(epoch, frame, scene)
            else:
                self.start_fight(epoch, frame, scene)
        elif scene.kind == "confirm-short":
            self.halt(epoch, frame, scene, "请返回上阵页，再按 F8 核对少一只的阵容。")
        elif scene.kind == "battle":
            if scene.stage is not None:
                self.set_stage(scene.stage)
                self.session.failed = None
            self.publish(frame, scene, "等待游戏战斗结束。")
        elif scene.kind == "defeat":
            if self.session.stage is None:
                self.halt(epoch, frame, scene, "请在游戏中回到主线上阵页，再按 F8。")
                return
            self.session.failed = self.session.stage
            if self.click(epoch, frame, scene, "defeat"):
                self.publish(frame, scene, "战败，正在返回上阵页。")
        elif scene.kind == "victory" and self.session.stage:
            if self.click(epoch, frame, scene, "victory"):
                self.publish(frame, scene, "挑战胜利，正在进入下一关。")
        elif scene.kind in {"unlock", "milestone"}:
            if self.session.stage is None:
                self.halt(epoch, frame, scene, "请先在游戏中打开主线上阵页，再按 F8。")
            elif self.click(epoch, frame, scene, scene.kind):
                if scene.kind == "unlock":
                    self.roster.missing_by_query.clear()
                message = "已点击解锁，等待奖励展示结束。" if scene.kind == "unlock" else "已关闭里程碑奖励页，正在返回主线。"
                self.publish(frame, scene, message)
        elif scene.kind == "map":
            if scene.point:
                transition = "map-retry" if scene.map_retry else "map"
                if self.click(epoch, frame, scene, transition):
                    self.publish(frame, scene, "正在打开主线上阵页。")
            elif self.session.stage is None:
                self.halt(epoch, frame, scene, "主线地图上未识别到挑战按钮，请打开上阵页后按 F8。")
            else:
                self.publish(frame, scene, "等待游戏进入下一关。")
        elif scene.kind == "home":
            if self.resume_until is None:
                self.halt(epoch, frame, scene, "请打开主线地图或上阵页后按 F8。")
            elif self.click(epoch, frame, scene, "home"):
                self.publish(frame, scene, "游戏已重开，正在进入主线。")

    def advance(self, epoch, frame, scene, now):
        def allowed():
            return self.live(epoch)

        focus = self.device.focused_app()
        recovery = self.game.update(focus, now, allowed, self.game_exited)
        if focus != PACKAGE:
            self.previous = self.unknown_since = None
            self.clear_screenshots.discard()
            self.publish(frame, Scene(), recovery or WAIT_FOR_GAME)
        elif self.resume_until is not None and scene.kind in {"home", "unknown"} and (popup := self.game.startup_popup(
                self.native_frame, self.size, now, allowed, in_activity=False)):
            self.previous = None
            self.publish(frame, scene, popup)
        elif allowed():
            self.step(epoch, frame, scene, now)

    def monitor(self):
        seen_epoch = None
        while not self.stop.is_set():
            epoch = self.epoch
            if seen_epoch != epoch:
                self.roster.missing_by_query.clear()
                if seen_epoch is not None:
                    self.game.reset()
                    self.resume_until = None
                seen_epoch = epoch
                self.reset_transitions()
                if self.enabled.is_set():
                    self.message = "正在核对主线画面。"
                self.watch.reset()
            frame, scene = self.capture()
            before = self.status
            if self.live(epoch):
                try:
                    self.advance(epoch, frame, scene, time.monotonic())
                except FormationError as exc:
                    if self.live(epoch) and not self.device.foreground():
                        self.game.connection_lost()
                        self.publish(frame, Scene(), WAIT_FOR_GAME)
                    else:
                        self.halt(epoch, self.status.frame, self.status.scene, str(exc))
                except Cancelled:
                    continue
            if self.status is before:
                self.publish(frame, scene, self.message)
            self.stop.wait(.24)

    def run(self):
        while not self.stop.is_set():
            ocr = None
            try:
                self.size = self.device.dimensions()
                if abs(self.size[0] / self.size[1] - SIZE[0] / SIZE[1]) > .008:
                    raise ValueError("自动推主线需要 9:20 竖屏，例如 1080×2400。")
                ocr = WindowsOcr()
                self.detector = Detector(ocr)
                self.monitor()
            except (OSError, ValueError, cv2.error) as exc:
                if isinstance(exc, AdbUnavailable) or self.device.gate.disconnected:
                    self.game.connection_lost()
                    self.publish(self.status.frame, Scene(), f"正在重连 · {exc}")
                else:
                    self.pause()
                    self.publish(self.status.frame, Scene(), f"主线已暂停 · {exc}")
            finally:
                if ocr is not None:
                    ocr.close()
            self.stop.wait(1)
