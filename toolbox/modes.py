# SPDX-License-Identifier: GPL-3.0-only
"""Lifecycle and status of the selected mode in the shared window."""
from copy import deepcopy
from dataclasses import dataclass, field
import queue

from fisher.android_runtime import AndroidRuntime, FishingProgress, android_config
from fisher.ruins import Expedition, LABELS as RUINS_LABELS
from fisher.ruins_runtime import RuinsRuntime
from hunt.session import ROOM_CAP
from hunt.worker import Worker
from rally.runtime import Runtime as RallyRuntime
from rally.session import Session as RallySession

from .android import AdbDevice, InputGate, loopback_port
from .mumu import MuMuInstance, MuMuRecovery


MODES = {"fish": "自动钓鱼", "ruins": "遗迹探险", "rally": "夺金总攻", "hunt": "围猎臭臭"}
RALLY_LABELS = {
    "home": "营地", "map": "夺金地图", "chat": "势力聊天", "list": "总攻列表",
    "chat_channels": "左侧频道列表",
    "detail": "总攻详情", "applied": "已申请", "unknown": "未识别画面",
    "battle_result": "总攻完成", "result_wait": "复核总攻结果",
    "result_covered": "总攻详情遮挡结算",
    "rally_failure": "总攻未完成", "rally_failure_wait": "复核总攻失败提示",
}
HUNT_LABELS = {"lobby": "围猎大厅", "arena": "围猎场", "reward": "围猎奖励"}


@dataclass(frozen=True)
class DeviceChoice:
    adb: str
    serial: str
    instance: str
    mumu: MuMuInstance | None = field(default=None, compare=False)

    @property
    def name(self):
        return "MuMu" if loopback_port(self.serial) is not None else self.instance


@dataclass
class SavedRuns:
    fish: FishingProgress = field(default_factory=FishingProgress)
    ruins: Expedition | None = None
    rally: RallySession = field(default_factory=RallySession)


@dataclass(frozen=True)
class Status:
    phase: str = "等待画面"
    reason: str = ""
    counts: str = ""
    frame: object = None
    running: bool = False
    detail: str = ""


def fishing_config(values, observe):
    return android_config(dry_run=observe, continuous_fishing=values["continuous"],
                          auto_bait=values.get("auto_bait", False), bait_below=values.get("bait_below", 8),
                          require_cast_luck=values.get("require_cast_luck", False),
                          min_cast_luck=values.get("min_cast_luck", 8),
                          max_casts=values["max_casts"], input_latency_ms=values["latency"])


class ModeRuntime:
    def __init__(self, mode, choice, observe, values, saved, data):
        self.mode, self.observe = mode, observe
        self.gate = InputGate()
        device = AdbDevice(choice.adb, choice.serial, self.gate, instance=choice.instance)
        self.recovery = MuMuRecovery(choice.mumu, device) if choice.mumu else None
        self.last = Status(reason="正在连接模拟器")
        if mode == "fish":
            runtime = AndroidRuntime(device, fishing_config(values, observe), values["video_delay"],
                                     progress=saved.fish)
        elif mode == "ruins":
            if saved.ruins is None:
                saved.ruins = Expedition(values["budget"], values["retreat_below"], values["s_retreat_below"])
            runtime = RuinsRuntime(device, saved.ruins, observe=observe)
        elif mode == "rally":
            session = deepcopy(saved.rally) if observe else saved.rally
            runtime = RallyRuntime(device, observe=observe, session=session,
                                   log_path=data / "logs" / "rally.jsonl")
        else:
            runtime = Worker(device, data / "hunt", log_path=data / "logs" / "hunt.jsonl")
        runtime.watch.sample_dir = data / "logs" / "recognition" / mode
        runtime.watch.foreground = device.foreground
        self.runtime = runtime
        self.thread = runtime.thread
        self.thread.start()
        if self.recovery:
            self.recovery.thread.start()

    def start(self, values):
        runtime = self.runtime
        if self.mode == "hunt" and self.observe:
            return "取消勾选「仅观察」后，可按 F8 开始或继续围猎。"
        if self.mode == "hunt" and runtime.resetting:
            return "正在清零本轮累计，请稍候。"
        if self.status().running:
            return ""
        self.gate.set(not self.observe)
        if self.mode == "fish":
            runtime.command("start", (fishing_config(values, self.observe), values["video_delay"]))
        elif self.mode == "ruins":
            runtime.command("start", (values["budget"], values["retreat_below"], values["s_retreat_below"]))
        elif self.mode == "rally":
            runtime.begin()
        else:
            runtime.begin(values["budget"], values["stock"], False, values.get("room_cap", ROOM_CAP))
        return ""

    def pause(self):
        self.gate.set(False)
        if self.mode == "hunt":
            self.runtime.pause()
        elif self.mode == "rally":
            self.runtime.enabled.clear()
        else:
            self.runtime.command("pause")

    def close(self):
        self.pause()
        if self.recovery:
            self.recovery.stop.set()
        if self.mode == "hunt":
            self.runtime.stop.set()
        elif self.mode == "rally":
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
            self.runtime.reset_round(values["budget"], values["stock"], values.get("room_cap", ROOM_CAP))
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
                          f"已确认申请 {status.count} 次", status.frame, runtime.enabled.is_set())
        scene = status.scene
        cap = f" / {status.room_cap:,}" if status.room == 200 else ""
        counts = f"累计 {status.spent:,}"
        if status.resumable:
            counts += " / 无上限" if status.budget is None else f" / {status.budget:,}"
        counts += f" · 本房 {status.room_spent:,}{cap}"
        if status.reserved:
            counts += f" · 待确认 {status.reserved:,}"
        multiplier = f"{scene.multiplier} 倍" if scene.multiplier else "倍率待识别"
        stock = "—" if scene.locks is None else str(scene.locks)
        coins = (scene.coins_abbreviated or "—") if scene.coins is None else f"{scene.coins:,}"
        reason = status.reason
        if status.last_exit_reason is not None:
            reason += f"\n上房退场 · {status.last_exit_reason}"
            if status.last_room_debit is not None:
                reason += f" · 实扣 {status.last_room_debit:,} 金猎币"
        return Status(HUNT_LABELS.get(scene.screen, "围猎画面待识别"), reason, counts,
                      status.image, runtime.allowed(),
                      f"{multiplier} · 锁定库存 {stock} · 金猎币 {coins}")


class Coordinator:
    def __init__(self, data, factory=ModeRuntime):
        self.data, self.factory = data, factory
        self.mode, self.device, self.observe = "fish", None, True
        self.current = self.retiring = None
        self.saved = {}

    def select(self, mode, device, observe, force=False):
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
        if (self.current and self.mode == "fish" and self.device.mumu
                and not self.current.thread.is_alive() and self.current.recovery.restored.is_set()):
            self.current.close()
            self.current = None
        if self.current is None and self.device is not None:
            saved = self.saved.setdefault(self.device, SavedRuns())
            self.current = self.factory(self.mode, self.device, self.observe,
                                        settings.get(self.mode, {}), saved, self.data)
        if self.current is None:
            return Status(reason="请选择模拟器，或输入 MuMu 的 ADB 端口后连接。")
        return self.current.status()

    def start(self, values):
        if self.current is None or not self.current.thread.is_alive():
            return "画面连接尚未就绪，请等待或重新连接。"
        return self.current.start(values)

    def pause(self):
        if self.current:
            self.current.pause()
