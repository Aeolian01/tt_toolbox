# SPDX-License-Identifier: GPL-3.0-only
"""Lifecycle and status of the selected mode in the shared window."""
from copy import deepcopy
from dataclasses import dataclass, field
import queue

from fisher.android_runtime import AndroidRuntime, FishingProgress, android_config
from fisher.ruins import Expedition, LABELS as RUINS_LABELS
from fisher.ruins_runtime import RuinsRuntime
from hunt.worker import Worker
from rally.runtime import Runtime as RallyRuntime
from rally.session import Session as RallySession

from .android import AdbDevice, InputGate
from .connections import DeviceChoice
from .local import DEFAULTS, MAINLINE_CLEAR_DIRECTORY
from .mainline import (LABELS as MAINLINE_LABELS, BattleReport, Runtime as MainlineRuntime,
                       Session as MainlineSession)
from .mainline_guides import source_label
from .mvp_runtime import Runtime as MvpRuntime
from .wave import LABELS as WAVE_LABELS, current_slot
from .wave_runtime import Runtime as WaveRuntime


MODES = {"fish": "自动钓鱼", "ruins": "遗迹探险", "rally": "夺金总攻", "hunt": "围猎臭臭",
         "mainline": "自动推主线", "wave": "臭潮挂机", "mvp": "夺金 MVP 红包"}
RALLY_LABELS = {
    "home": "营地", "map": "夺金地图", "chat": "势力聊天", "list": "总攻列表",
    "chat_channels": "左侧频道列表",
    "login_interrupted": "等待重新登录",
    "detail": "总攻详情", "applied": "已申请", "unknown": "未识别画面",
    "battle_result": "总攻完成", "result_wait": "复核总攻结果",
    "grouped_rewards": "夺金扭蛋奖励",
    "daily_report": "昨日战报",
    "day_card": "夺金天数提示",
    "result_covered": "总攻详情遮挡结算",
    "rally_failure": "总攻未完成", "rally_failure_wait": "复核总攻失败提示",
    "wave": "总攻期间臭潮挂机",
}
HUNT_LABELS = {"lobby": "围猎大厅", "arena": "围猎场", "reward": "围猎奖励"}


@dataclass
class SavedRuns:
    fish: FishingProgress = field(default_factory=FishingProgress)
    ruins: Expedition | None = None
    rally: RallySession = field(default_factory=RallySession)
    mainline: MainlineSession = field(default_factory=MainlineSession)


@dataclass(frozen=True)
class Status:
    phase: str = "等待画面"
    reason: str = ""
    counts: str = ""
    frame: object = None
    running: bool = False
    detail: str = ""
    guide_url: str = ""
    unrecognized: tuple = ()
    battle_report: BattleReport | None = None


def fishing_config(values, observe):
    return android_config(dry_run=observe, continuous_fishing=values["continuous"],
                          auto_bait=values.get("auto_bait", False), bait_below=values.get("bait_below", 8),
                          require_cast_luck=values.get("require_cast_luck", False),
                          min_cast_luck=values.get("min_cast_luck", 8),
                          max_casts=values["max_casts"], input_latency_ms=values["latency"])


class ModeRuntime:
    def __init__(self, mode, choice: DeviceChoice, observe, values, saved, data, *, after_restart=False):
        self.mode, self.observe = mode, observe
        self.gate = InputGate(choice.gate)
        device = AdbDevice(choice.adb, choice.serial, self.gate, instance=choice.instance,
                           transport_id=choice.transport_id)
        self.last = Status(reason="正在连接模拟器")
        if mode == "fish":
            runtime = AndroidRuntime(device, fishing_config(values, observe), values["video_delay"],
                                     progress=saved.fish)
        elif mode == "ruins":
            if saved.ruins is None:
                saved.ruins = Expedition(values["budget"], values["retreat_below"], values["s_retreat_below"])
            runtime = RuinsRuntime(device, saved.ruins, observe=observe, mumu=choice.mumu)
        elif mode == "rally":
            session = deepcopy(saved.rally) if observe else saved.rally
            runtime = RallyRuntime(device, observe=observe, session=session,
                                   log_path=data / "logs" / "rally.jsonl", wave_path=data / "wave-slots.json")
            runtime.wave.configure(values.get("wave", False))
        elif mode == "mainline":
            runtime = MainlineRuntime(device, observe=observe, session=saved.mainline,
                                      cache_dir=data / "mainline-cache", backup_options=values,
                                      clear_screenshot_dir=data / MAINLINE_CLEAR_DIRECTORY,
                                      log_path=data / "logs" / "mainline.jsonl")
        elif mode == "wave":
            runtime = WaveRuntime(device, data, observe=observe)
        elif mode == "mvp":
            runtime = MvpRuntime(device, data, observe=observe, mumu=choice.mumu)
        else:
            runtime = Worker(device, data / "hunt", log_path=data / "logs" / "hunt.jsonl")
        runtime.watch.sample_dir = data / "logs" / "recognition" / mode
        runtime.watch.foreground = device.foreground
        self.runtime = runtime
        self.thread = runtime.thread
        if after_restart:
            runtime.game.framework_restarted = True
            self.start(values, after_restart=True)
        self.thread.start()

    def can_recover(self):
        if self.observe or not self.gate.requested:
            return False
        if self.mode == "mainline":
            return self.runtime.enabled.is_set()
        if self.runtime.game.framework_restarted:
            return True  # The replacement worker is still starting.
        if self.mode == "fish":
            return self.runtime.recovery_allowed() or self.runtime.connection_interrupted
        if self.mode == "ruins":
            return self.runtime.recovery_allowed()
        if self.mode in {"rally", "wave", "mvp"}:
            return self.runtime.enabled.is_set()
        return self.runtime.allowed() or (self.runtime.request is not None and not self.runtime.resetting
                                          and self.runtime.game.last_focus is not None)

    def start(self, values, *, after_restart=False):
        runtime = self.runtime
        if self.mode == "hunt" and self.observe:
            return "取消勾选「仅观察」后，可按 F8 开始或继续围猎。"
        if self.mode == "mainline" and self.observe:
            return "取消勾选「仅观察」后，可从主线地图或上阵页按 F8 开始。"
        if self.mode == "wave" and self.observe:
            return "取消勾选「仅观察」后，可按 F8 开始臭潮挂机。"
        if self.mode == "mvp":
            if self.observe:
                return "取消勾选「仅观察」后，可按 F8 等待夺金结算。"
            if not values["uids"]:
                return "请先填写要拜访的玩家 UID。"
        if self.mode == "hunt" and runtime.resetting:
            return "正在清零本轮累计，请稍候。"
        if self.status().running:
            return ""
        if not self.gate.set(not self.observe):
            return "模拟器已掉线，请在重连后按 F8。"
        if self.mode == "fish":
            runtime.command("recover" if after_restart else "start",
                            (fishing_config(values, self.observe), values["video_delay"]))
        elif self.mode == "ruins":
            runtime.command("start", (values["budget"], values["retreat_below"], values["s_retreat_below"]))
        elif self.mode == "rally":
            runtime.wave.configure(values.get("wave", False))
            runtime.begin(after_restart=after_restart)
        elif self.mode == "mainline":
            runtime.begin(**(DEFAULTS["mainline"] | values))
        elif self.mode == "wave":
            runtime.begin()
        elif self.mode == "mvp":
            runtime.begin(values["uids"])
        else:
            runtime.begin(values["budget"], values["stock"], False, values["exit_seconds"], values["multiplier"])
        return ""

    def pause(self):
        self.gate.set(False)
        if self.mode in {"hunt", "mainline", "rally", "wave", "mvp"}:
            self.runtime.pause()
        else:
            self.runtime.command("pause")

    def can_start_wave_now(self):
        if self.observe or self.gate.disconnected:
            return False
        if self.mode == "wave":
            return self.runtime.immediate.request is None
        return (self.mode == "rally" and self.gate.enabled and self.runtime.live()
                and self.runtime.wave.immediate.request is None)

    def start_wave_now(self):
        if self.observe:
            return "取消勾选「仅观察」后，可马上去臭潮挂机。"
        if self.mode == "rally":
            if not self.gate.enabled or not self.runtime.live():
                return "先按 F8 开启夺金总攻。"
            trip = self.runtime.wave
            trip.immediate.begin(trip.clock())
            return ""
        if self.mode != "wave":
            return "请切换到臭潮挂机或夺金总攻。"
        wall = self.runtime.clock()
        if current_slot(wall) is not None and not self.gate.set(True):
            return "模拟器已掉线，请重连后再试。"
        self.runtime.immediate.begin(wall)
        return ""

    def close(self):
        self.pause()
        if self.mode == "hunt":
            self.runtime.stop.set()
        elif self.mode in {"rally", "mainline", "wave", "mvp"}:
            self.runtime.disconnect()
        else:
            self.runtime.command("disconnect")

    def new_round(self, values):
        if self.mode == "fish":
            self.runtime.command("new")
        elif self.mode == "ruins":
            self.runtime.command("new", values["budget"])
        elif self.mode == "hunt":
            self.gate.set(False)
            self.runtime.reset_round(values["budget"], values["stock"], values["exit_seconds"], values["multiplier"])
        return ""

    def status(self):
        runtime = self.runtime
        if self.mode == "fish":
            try:
                while True:
                    kind, data = runtime.messages.get_nowait()
                    if kind == "frame":
                        counts = f'抛竿 {data["casts"]} 次 · 完成 {data["rounds"]} 轮'
                        detail = f'识别 {data["fps"]:.1f} 次/秒 · 匹配度 {data["confidence"]:.0%}'
                        self.last = Status(data["state"], data["reason"], counts, data["image"],
                                           data["active"], detail)
                    elif kind in {"notice", "error", "finished"}:
                        last = self.last
                        self.last = Status(last.phase, data, last.counts, last.frame,
                                           runtime.active, last.detail)
            except queue.Empty:
                return self.last
        status = runtime.status
        if self.mode == "ruins":
            budget = "不限" if status.budget is None else f"{status.budget} 把"
            counts = f"火把 {status.spent} 把 / {budget} · 完成 {status.rounds} 轮"
            scene = status.scene
            detail = ""
            if scene.chance is not None:
                detail = f"我方胜率 {scene.chance}%"
                if scene.bonus:
                    detail += f"（{scene.base_chance}% + {scene.bonus}% 好友助力）"
            elif scene.multiplier is not None:
                detail = f"{scene.multiplier} 倍场"
                if scene.balance is not None:
                    detail += f" · 游戏余额 {scene.balance} 把"
            treasure = "持有 S 级宝物" if status.has_s_treasure else ""
            if scene.state in ("encounter", "backpack") and not status.has_s_treasure:
                treasure = "背包品级待核对" if status.has_s_treasure is None else "无 S 级宝物"
            return Status(RUINS_LABELS[scene.state], status.reason, counts, status.image,
                          status.active, " · ".join(filter(None, (detail, treasure, status.action))))
        if self.mode == "rally":
            return Status(RALLY_LABELS.get(status.state, "总攻详情"), status.message,
                          f"已确认申请 {status.count} 次", status.frame, runtime.enabled.is_set(),
                          runtime.wave.immediate.notice)
        if self.mode == "mainline":
            phase = MAINLINE_LABELS[status.scene.kind]
            if status.stage:
                chapter, stage = status.stage
                phase = f"{chapter}-{stage} · {phase}"
            source = source_label(status.guide_url)
            counts = f"本关已试 {status.attempts} 套攻略阵容" if status.attempts else ""
            return Status(phase, status.message, counts, status.frame,
                          runtime.enabled.is_set(), source, status.guide_url, status.unrecognized, status.battle_report)
        if self.mode == "wave":
            return Status(WAVE_LABELS[status.scene.kind], status.message, frame=status.frame,
                          running=runtime.allowed(), detail=runtime.immediate.notice)
        if self.mode == "mvp":
            counts = f"已确认领取 {status.count} 份 · 名单 {status.total} 人"
            return Status(status.phase, status.message, counts, status.frame, runtime.enabled.is_set())
        scene = status.scene
        counts = f"已确认累计 {status.spent:,}" if status.spend_incomplete else f"累计 {status.spent:,}"
        if status.resumable:
            counts += " / 无上限" if status.budget is None else f" / {status.budget:,}"
            counts += f" · 每个目标计时 {status.exit_seconds} 秒"
        if status.reserved:
            counts += f" · 待确认 {status.reserved:,}"
        multiplier = f"{scene.multiplier} 倍" if scene.multiplier else "倍率待识别"
        stock = "—" if scene.locks is None else str(scene.locks)
        coins = (scene.coins_abbreviated or "—") if scene.coins is None else f"{scene.coins:,}"
        starting = status.starting and runtime.request is not None
        phase = "正在确认围猎画面" if starting else HUNT_LABELS.get(scene.screen, "围猎画面待识别")
        detail = f"{multiplier} · 锁定库存 {stock} · 金猎币 {coins}"
        if scene.screen == "lobby":
            detail = f"{multiplier} · 金猎币 {coins}"
        running = starting or runtime.allowed()
        if running and not starting:
            detail += f" · 目标 {status.hunt_multiplier} 倍"
        return Status(phase, status.reason, counts, status.image, running, detail)


class Coordinator:
    def __init__(self, data, factory=ModeRuntime):
        self.data, self.factory = data, factory
        self.mode, self.device, self.observe = "fish", None, True
        self.current = self.retiring = None
        self.saved = {}
        self.resume_from = None

    def connection_lost(self):
        if self.current and self.current.can_recover():
            self.resume_from = self.device
        self.select(self.mode, None, self.observe)

    def select(self, mode, device, observe, force=False):
        if (force or (mode, observe) != (self.mode, self.observe)
                or device and self.resume_from and not device.framework_restarted_since(self.resume_from)):
            self.resume_from = None
        if not force and (mode, device, observe) == (self.mode, self.device, self.observe):
            return
        self.mode, self.device, self.observe = mode, device, observe
        if self.current:
            self.current.close()
            self.retiring, self.current = self.current, None

    def poll(self, settings):
        if self.retiring:
            if self.retiring.thread.is_alive():
                return Status(reason="正在停止上一项操作并释放画面连接。")
            self.retiring = None
        if self.current is None and self.device is not None:
            saved = self.saved.setdefault(self.device, SavedRuns())
            self.current = self.factory(self.mode, self.device, self.observe,
                                        settings.get(self.mode, {}), saved, self.data,
                                        after_restart=self.resume_from is not None)
            self.resume_from = None
        if self.current is None:
            return Status(reason="连接就绪后将自动显示预览。")
        return self.current.status()

    def start(self, values):
        if self.current is None or not self.current.thread.is_alive():
            return "画面连接尚未就绪，请等待或重新连接。"
        return self.current.start(values)

    def start_wave_now(self):
        if self.current is None or not self.current.thread.is_alive():
            return "画面连接尚未就绪，请等待或重新连接。"
        return self.current.start_wave_now()

    def pause(self):
        self.resume_from = None
        if self.current:
            self.current.pause()
