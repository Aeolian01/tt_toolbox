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
from .diagnostics import LocalLog
from .game import GameRecovery, WAIT_FOR_GAME
from .mainline_clears import ClearScreenshots, next_mainline_stage, read_player_level
from .mainline_formation import (RECOGNITION_ATTEMPTS, Editor, FormationError, Portraits, RosterCache, RosterChanged,
                                 UnrecognizedUnits)
from .mainline_guides import (LINEUP_SIZES, Unit, clashofcritters_guides, guide_source, tatafish_guides,
                              wandongri_guides)
from .mainline_catalog import BACKUP_POOL, DEFAULT_BACKUP_CORE, backup_template
from .mainline_lanes import enemy_lanes
from .mainline_vision import Detector, Scene, SIZE
from .ocr import WindowsOcr
from .recognition import RecognitionWait, RecognitionWatch


LABELS = {"unknown": "主线画面待识别", "home": "游戏主页", "formation": "上阵", "battle": "主线战斗",
          "map": "主线地图", "defeat": "挑战失败", "defeat-report": "失败战报", "victory": "挑战胜利",
          "unlock": "里程碑待解锁", "milestone": "里程碑奖励", "confirm-short": "少一只上阵确认"}
TRANSITION_SECONDS = 8
CHAPTER_SETTLE_SECONDS = 3
MAX_START_RETRIES = 2
REPORT_SETTLE_SECONDS = 1.5
REPORT_CLOSE_SECONDS = 3
MAX_REPORT_CLOSE_ATTEMPTS = 3
RECOVERY_SECONDS = 60
UNLOCK_SECONDS = 16
UNLOCK_ANIMATION_START = 2
RECOGNITION_RETRY_SECONDS = .2
CLEAR_LEVEL_ATTEMPTS = 6
STAGE_RECHECK_FRAMES = 3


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


@dataclass(frozen=True)
class BattleReport:
    stage: tuple[int, int]
    board: tuple
    columns: tuple[int, ...]
    frame: object = field(compare=False, repr=False)

    @property
    def label(self):
        chapter, level = self.stage
        columns = "、".join(str(column + 1) for column in self.columns)
        result = f"标红第 {columns} 列" if columns else "未确认标红列"
        return f"{chapter}-{level} · {result}"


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
    last_report: BattleReport | None = None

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
        played = set(self.tried.get(self.stage, ()))
        played.update(self.shortened_boards.get(self.stage, ()), self.backups.get(self.stage, ()))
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
    battle_report: BattleReport | None = None


class Cancelled(Exception):
    pass


def same_controls(scene, previous):
    """The optional report icon can flicker independently of the formation controls."""
    if previous is None or scene.kind != "formation":
        return scene == previous
    return scene == replace(previous, report_point=scene.report_point)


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
                 clear_screenshot_dir=None, log_path=None):
        self.device = device
        self.observe = observe
        self.session = session if session is not None else Session()
        self.cache_dir = cache_dir
        self.game = GameRecovery(device)
        self.resume_until = None
        self.watch = RecognitionWatch()
        self.log = LocalLog(log_path) if log_path else None
        self.enabled = threading.Event()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, name="mainline-monitor", daemon=True)
        self.epoch = 0
        self.status = Status()
        self.message = self.status.message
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
        self.reset_progress()
        self.previous = None
        self.transition = None
        self.pending_guide = None
        self.pending_start = None
        self.chapter_ready_at = None
        self.deadline = 0.
        self.unknown_since = None
        self.backup_fight = None
        self.backup_confirmed = False
        self.report_battle = None
        self.retry_report = None
        self.report_ready_at = None
        self.report_close_attempts = 0

    def reset_progress(self):
        self.chain_stage = None
        self.missed_battle = False
        self.confirmed_frames = 0
        self.progress_since = None
        self.last_issue = None
        self.watch.reset()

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
        if (scene.kind == "unknown" and scene.reading is None and self.session.stage
                and self.transition not in {"defeat", "open-report", "close-report"}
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
                             len(self.session.backups.get(stage, ())), self.session.backup_names if same_stage else (),
                             self.session.last_report)

    def diagnose(self, frame, scene, reason, *, event="关卡识别异常"):
        key = event, reason, self.session.stage, scene.stage
        if self.last_issue == key:
            return
        if self.last_issue and self.last_issue[1:] != key[1:] and event != "主线暂停":
            self.watch.reset()
        self.last_issue = key
        if frame is not None and not self.watch.sample_note:
            self.watch.observe(RecognitionWait(reason), time.monotonic(), frame)
        if self.log:
            reading = scene.reading
            self.log.write(event, 原因=str(reason), 页面=scene.kind, 上一关=self.session.stage,
                           当前读数=scene.stage, 战败关卡=self.session.failed, 操作=self.transition,
                           模板=reading.template if reading else None,
                           数字分数及领先差值=reading.scores if reading else (),
                           OCR=reading.texts if reading else (), OCR判定=reading.ocr if reading else None,
                           截图=self.watch.sample_note)

    def halt(self, epoch, frame, scene, message):
        if self.live(epoch):
            self.diagnose(frame, scene, message, event="主线暂停")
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
            if scene.reading and (not scene.stage or scene.stage != self.session.stage):
                self.diagnose(frame, scene, "操作前关卡复核未通过")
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

    def click(self, epoch, frame, scene, transition, *, verify=None, point=None):
        board_unconfirmed = False

        def check(fresh, current):
            nonlocal board_unconfirmed
            board_unconfirmed = False
            if not same_controls(current, scene) or (transition == "open-report" and current.report_point != point):
                return False
            board_unconfirmed = verify is not None and not verify(fresh, self.native_frame)
            return not board_unconfirmed

        sent = self.send(epoch, point if point is not None else scene.point, check)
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
            self.backup_fight = None
            self.backup_confirmed = False
            self.report_battle = None
            self.retry_report = None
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
        self.chain_stage = self.session.stage
        self.missed_battle = False
        self.session.failed = None
        self.retry_report = None
        guide, board = attempt if attempt is not None else (None, None)
        self.backup_fight = (self.session.stage, board) if guide is not None and guide.backup_names else None
        self.backup_confirmed = False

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
        if pending is None or not same_controls(scene, pending.scene) or scene.stage != self.session.stage:
            self.halt(epoch, frame, scene, "开战前的关卡、上阵人数或按钮已变化，请核对后按 F8。")
            return
        if pending.retries >= MAX_START_RETRIES:
            self.halt(epoch, frame, scene, f"已补点开战 {MAX_START_RETRIES} 次仍未进入战斗，请核对后按 F8。")
            return
        # Repeat only the guarded start tap, without choosing or charging another lineup.
        if self.click(epoch, frame, scene, self.transition, verify=pending.verify):
            pending.retries += 1
            self.publish(frame, scene, f"已补点开战 {pending.retries}/{MAX_START_RETRIES} 次，等待游戏确认。")

    def fight_with_guide(self, epoch, frame, scene):
        self.set_stage(scene.stage)
        video_guides = tatafish_guides(*scene.stage) + wandongri_guides(*scene.stage)
        new_site_guides = clashofcritters_guides(*scene.stage)
        guides = video_guides + new_site_guides
        if not guides:
            self.halt(epoch, frame, scene, "本关没有可用的攻略阵容，已暂停。")
            return

        seen = self.session.played_boards()
        io = BoardInput(self, epoch, scene.stage)
        if self.session.failed == scene.stage and not seen and self.verified_board is not None:
            # Native chaining can start a stage without passing through start_fight().
            key, verify = self.verified_board
            if any(guide.key == key for guide in guides):
                frame, scene = io.read()
                if scene.count == sum(family is not None for family in key) and verify(frame, io.native_frame):
                    self.session.original_board = key
                    seen.add(key)

        missing = False
        for guide in guides:
            if not self.live(epoch):
                return
            if guide.key in seen:
                continue
            seen.add(guide.key)
            if missing:
                frame, scene = io.read()
            self.session.select_source(guide.url, cached=guide.cached)
            self.publish(frame, scene, f"正在核对本关攻略阵容，共 {len(guide.units)} 只。")
            editor = Editor(io, self.portraits, self.roster)
            try:
                try:
                    self.arrange_guide(epoch, editor, frame, scene, guide)
                except RosterChanged:
                    frame, scene = editor.io.read()
                    self.roster.reset()
                    editor.verify_all = True
                    self.publish(frame, scene, "正在用当前待上阵列表复核缓存结果。")
                    self.arrange_guide(epoch, editor, frame, scene, guide)
            except RosterChanged:
                raise
            except UnrecognizedUnits as exc:
                self.session.note_missing(guide, exc.families)
                missing = True
                continue
            return

        if missing:
            names = "、".join(item.unit.name for item in self.session.unrecognized.values())
            self.halt(epoch, self.status.frame, scene, f"本关没有可用的未试攻略阵容。缺少或未确认 · {names}")
        elif not new_site_guides:
            self.halt(epoch, frame, scene, "视频攻略阵容已试过，本关没有可用的 Clash of Critters 阵容，已暂停。")
        else:
            self.halt(epoch, frame, scene, "本关攻略阵容已试完，已暂停。")

    def arrange_guide(self, epoch, editor, frame, scene, guide):
        count = len(guide.units)
        if self.verified_board is not None and self.verified_board[0] == guide.key:
            verify = self.verified_board[1]
            fresh, current = editor.io.read()
            if current.count == count and verify(fresh, editor.io.native_frame):
                self.session.recognized(unit.family for unit in guide.units)
                self.publish(fresh, current, "当前站位与攻略一致，沿用已上阵的塔塔。")
                self.start_fight(epoch, fresh, current, verify=verify, attempt=(guide, guide.key),
                                 expected_count=count)
                return
        self.verified_board = None
        sprites = guide.matching_sprites
        try:
            self.portraits.load(sprites, cached_only=True)
        except (OSError, ValueError, cv2.error):
            self.halt(epoch, frame, scene, "无法读取攻略阵容的识别图标，请检查主线图标。")
            return
        present = editor.scan(sprites)
        if not self.live(epoch):
            return
        self.session.recognized(present)
        absent = set(sprites.values()) - present
        if absent:
            if editor.cached_missing and not editor.verify_all:
                raise RosterChanged(editor.cached_missing)
            raise UnrecognizedUnits(absent)
        message = ("已复用待上阵塔塔缓存，正在逐格布阵。" if editor.reused_roster
                   else "攻略阵容已核齐，正在逐格布阵。")
        self.publish(self.status.frame, scene, message)
        verify = editor.apply(guide, sprites)
        fresh, current = editor.io.read()
        self.verified_board = guide.key, verify
        self.start_fight(epoch, fresh, current, verify=verify, attempt=(guide, guide.key), expected_count=count)

    def close_report(self, epoch, frame, scene):
        if self.report_close_attempts >= MAX_REPORT_CLOSE_ATTEMPTS:
            self.halt(epoch, frame, scene, "多次尝试后战报仍未关闭，请手动关闭后按 F8。")
            return
        stage, _ = self.report_battle

        def check(_, current):
            # Portrait animations can change the detected columns while the close button stays in place.
            return self.session.stage == stage and current.kind == "defeat-report" and current.point == scene.point

        sent = self.send(epoch, scene.point, check)
        if not self.live(epoch):
            return
        self.report_close_attempts += 1
        self.transition = "close-report"
        self.deadline = time.monotonic() + REPORT_CLOSE_SECONDS
        self.previous = None
        progress = f"{self.report_close_attempts}/{MAX_REPORT_CLOSE_ATTEMPTS}"
        message = (f"已点击关闭战报（{progress}），等待游戏确认。"
                   if sent else f"关闭前暂未确认战报（{progress}），稍后重新核对。")
        self.publish(frame, scene, message)

    def advance_report(self, epoch, frame, scene, now, *, columns_stable):
        stage, board = self.report_battle
        same_formation = scene.kind == "formation" and scene.stage == stage
        if self.transition == "open-report":
            if scene.kind == "defeat-report":
                if self.report_ready_at is None:
                    self.report_ready_at = now + REPORT_SETTLE_SECONDS
                    self.publish(frame, scene, "已打开失败战报，等待弹窗稳定。")
                if now < self.report_ready_at:
                    return True
                report = BattleReport(stage, board, scene.failed_columns if columns_stable else (), frame)
                self.session.last_report = report
                self.retry_report = report
                self.close_report(epoch, frame, scene)
                return True
            if same_formation and now < self.deadline:
                return True
        elif scene.kind == "defeat-report":
            if now >= self.deadline:
                self.close_report(epoch, frame, scene)
            return True

        self.transition = self.report_battle = None
        if same_formation:
            return False
        self.halt(epoch, frame, scene, "战报操作后未确认回到原关卡上阵页，请核对后按 F8。")
        return True

    def check_progress(self, epoch, frame, scene, now):
        """Run before changing stage, attributing a clear, or selecting a guide."""
        prior = self.session.stage
        if self.progress_since is not None and scene.kind in {"defeat", "victory"}:
            self.halt(epoch, frame, scene, "战斗结束前未确认跳关后的关卡号，请核对后按 F8。")
            return False
        if not prior or scene.kind not in {"formation", "battle"} or not scene.stage:
            return True
        following = next_mainline_stage(prior)
        retry = self.transition in {"defeat", "map-retry"} and self.session.failed is not None
        if scene.stage == prior or (scene.stage == following and not retry):
            self.progress_since = None
            return True
        if self.transition == "confirm-short" or self.report_battle:
            return True  # These transitions have stricter checks for the original stage.
        if self.resume_until is not None and scene.stage < prior:
            return True  # The restart guard stops immediately.
        if retry:
            if (scene.kind != "formation" or self.session.failed != prior or not self.missed_battle
                    or self.chain_stage != prior or scene.stage != following):
                return True  # Keep the original wrong-stage stop.
            reason = "战败返回的关卡与记录不符，正在复核上阵页。"
            ready = scene.report_point is not None and scene.count in LINEUP_SIZES
        else:
            reason = "关卡进度不连续，正在重新识别。"
            ready = scene.stage > prior and (scene.kind == "battle" or self.transition != "fight")
            self.clear_screenshots.discard()
        if self.progress_since is None:
            self.progress_since = now
        if ready and self.confirmed_frames >= STAGE_RECHECK_FRAMES:
            self.diagnose(frame, scene, reason, event="纠正战败关卡" if retry else "重新同步关卡")
            self.progress_since = None
            if retry:
                self.set_stage(scene.stage)
                self.session.failed = scene.stage
                self.missed_battle = False
            return True
        self.diagnose(frame, scene, reason)
        if now - self.progress_since >= TRANSITION_SECONDS:
            self.halt(epoch, frame, scene, "多次复核未确认主线进度，请检查关卡后按 F8。")
        else:
            self.publish(frame, scene, reason)
        return False

    def step(self, epoch, frame, scene, now):
        if not self.live(epoch):
            return
        previous = self.previous
        stable = same_controls(scene, previous)
        same_report = (previous is not None and scene.kind == previous.kind == "defeat-report"
                       and scene.point == previous.point)
        self.previous = scene
        reading = scene.reading
        if scene.stage_confirmed:
            self.confirmed_frames = self.confirmed_frames + 1 if stable else 1
        else:
            self.confirmed_frames = 0
        if reading and not scene.stage:
            self.diagnose(frame, scene, "模板与 OCR 读数冲突" if reading.conflict else "关卡号无法确认")
        elif reading and (not reading.template or not reading.ocr):
            self.diagnose(frame, scene, "仅一种方式识别出关卡号")
        if scene.kind in {"home", "victory", "milestone", "unlock"} or (
                scene.kind == "map" and scene.point and not (scene.map_retry and self.transition in {"defeat", "map-retry"})):
            self.chain_stage = None
            self.missed_battle = False
        if not stable:
            self.chapter_ready_at = None
        if scene.kind in {"battle", "victory", "defeat", "defeat-report"}:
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
        if self.transition in {"open-report", "close-report"}:
            if scene.kind != "unknown" and (stable or same_report):
                self.unknown_since = None
                if self.advance_report(epoch, frame, scene, now, columns_stable=stable):
                    return
            else:
                # A changing scene must not keep postponing the report deadline.
                if now >= self.deadline:
                    issue = RecognitionWait("战报操作超时，未确认战报或原关卡上阵页，请核对后按 F8。")
                    self.halt(epoch, frame, scene, self.watch.observe(issue, now, frame) or issue)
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
        if not self.check_progress(epoch, frame, scene, now):
            return
        if scene.stage_confirmed:
            self.last_issue = None
            self.watch.reset()
        self.clear_screenshots.observe(scene, self.transition, self.session.stage)
        # The chapter introduction can still block input after the button becomes visible.
        if scene.kind == "formation" and self.transition not in {"fight", "confirm-short"}:
            prior_stage = self.session.stage
            if (prior_stage and scene.stage[0] > prior_stage[0]) or (prior_stage is None and scene.stage[1] == 1):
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
                if scene.kind != "formation" or scene.stage != self.session.failed:
                    self.halt(epoch, frame, scene, "再次挑战后未确认回到原关卡，请核对画面。")
                    return
        if self.resume_until is not None and scene.stage is not None and scene.kind in {"formation", "battle"}:
            if self.session.stage and scene.stage < self.session.stage:
                self.halt(epoch, frame, scene, "重开后显示了较早的关卡，请核对主线进度后按 F8。")
                return
            self.resume_until = None
        if scene.kind == "formation":
            if self.report_battle:
                if scene.stage != self.report_battle[0]:
                    self.halt(epoch, frame, scene, "未确认回到原关卡上阵页，请核对后按 F8。")
                    return
                if scene.report_point and scene.report_point == previous.report_point:
                    if self.click(epoch, frame, scene, "open-report", point=scene.report_point):
                        self.report_ready_at = None
                        self.report_close_attempts = 0
                        self.publish(frame, scene, "已回到原关卡，正在打开上阵页的失败战报。")
                    return
                self.report_battle = None
            if scene.stage == self.session.failed:
                self.fight_with_guide(epoch, frame, scene)
            else:
                self.start_fight(epoch, frame, scene)
        elif scene.kind == "confirm-short":
            self.halt(epoch, frame, scene, "请返回上阵页，再按 F8 核对少一只的阵容。")
        elif scene.kind == "battle":
            if scene.stage is not None:
                self.set_stage(scene.stage)
                self.chain_stage = scene.stage
                self.missed_battle = False
                self.session.failed = None
                if self.backup_fight and self.backup_fight[0] == scene.stage:
                    self.backup_confirmed = True
            elif self.chain_stage and self.chain_stage == self.session.stage:
                self.missed_battle = True
            self.publish(frame, scene, "等待游戏战斗结束。" if scene.stage else "战斗中，正在复核关卡号。")
        elif scene.kind == "defeat":
            if self.session.stage is None:
                self.halt(epoch, frame, scene, "请在游戏中回到主线上阵页，再按 F8。")
                return
            self.session.failed = self.session.stage
            backup = self.backup_fight if self.backup_confirmed else None
            self.backup_fight = None
            self.backup_confirmed = False
            if self.click(epoch, frame, scene, "defeat"):
                self.report_battle = backup
                self.publish(frame, scene, "战败，正在返回上阵页。")
        elif scene.kind == "defeat-report":
            self.halt(epoch, frame, scene, "请先关闭游戏内战报，再按 F8。")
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
            self.reset_progress()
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
                    self.diagnose(self.status.frame, self.status.scene, str(exc), event="主线暂停")
                    self.pause()
                    self.publish(self.status.frame, Scene(), f"主线已暂停 · {exc}")
            finally:
                if ocr is not None:
                    ocr.close()
                if self.log:
                    self.log.close()
            self.stop.wait(1)
