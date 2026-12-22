# SPDX-License-Identifier: GPL-3.0-only
"""Persist a single settlement and its pending MVP gift visits per emulator."""
from bisect import bisect_right
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta

from .local import parse_mvp_uids, read_json, write_json
from .wave import BEIJING


POLL_SECONDS = 10 * 60
RETRY_MINUTES = (2, 5, 15, 30, 60, 120)
PASSES = (0, *(POLL_SECONDS + minutes * 60 for minutes in RETRY_MINUTES))
FINAL_START_GRACE = 60
WEEK_SECONDS = 7 * 24 * 60 * 60
SETTLEMENT_TEXT = "北京时间每周三 08:00"
FINAL_RESULTS = {"claimed", "already", "empty", "expired"}
RESULT_LABELS = {
    "claimed": "已确认领取", "already": "游戏显示已领取", "empty": "已抢完", "expired": "已过期",
    "unavailable": "未发现可领礼盒或暂时无法访问", "unconfirmed": "领取发送后未核实结果",
    # Older progress files can still contain this outcome.
    "uid_mismatch": "资料卡 UID 与搜索目标不符",
}


def latest_settlement(now):
    local = datetime.fromtimestamp(now, BEIJING)
    wednesday = local - timedelta(days=(local.weekday() - 2) % 7)
    end = int(wednesday.replace(hour=8, minute=0, second=0, microsecond=0).timestamp())
    return end if end <= now else end - WEEK_SECONDS


@dataclass(frozen=True)
class Settlement:
    end: int
    pass_index: int = -1
    uids: list[str] = field(default_factory=list)
    queue: list[str] = field(default_factory=list)
    outcomes: dict[str, str] = field(default_factory=dict)
    submitted: list[str] = field(default_factory=list)
    complete: bool = False
    schedule_version: int = 2

    @classmethod
    def load(cls, raw):
        try:
            entry = cls(**raw)
            if (type(entry.end) is not int or entry.end <= 0 or type(entry.pass_index) is not int
                    or type(entry.schedule_version) is not int or entry.schedule_version != 2
                    or not -1 <= entry.pass_index < len(PASSES) or type(entry.complete) is not bool
                    or any(not isinstance(items, list) or parse_mvp_uids(" ".join(items)) != items
                           for items in (entry.uids, entry.queue, entry.submitted))
                    or not isinstance(entry.outcomes, dict)
                    or not (set(entry.queue) | set(entry.submitted) | entry.outcomes.keys()) <= set(entry.uids)
                    or any(result not in RESULT_LABELS for result in entry.outcomes.values())):
                raise ValueError
        except (TypeError, ValueError):
            raise ValueError("夺金 MVP 红包本地进度格式异常。") from None
        if "schedule_version" not in raw and not entry.complete and entry.pass_index > 0:
            previous_offset = RETRY_MINUTES[entry.pass_index - 1] * 60
            entry = replace(entry, pass_index=bisect_right(PASSES, previous_offset) - 1)
        return entry


class Run:
    def __init__(self, path, device, log):
        self.path, self.device, self.log = path, device, log
        self.records = read_json(path) if path.is_file() else {}
        self.entry = Settlement.load(self.records[device]) if device in self.records else None

    def store(self, entry):
        records = {**self.records, self.device: asdict(entry)}
        write_json(self.path, records)
        self.records, self.entry = records, entry

    def schedule(self, now):
        recent = latest_settlement(now)
        current = self.entry
        in_window = now <= recent + PASSES[-1] + FINAL_START_GRACE
        next_end = recent + WEEK_SECONDS
        # A completed period may already have rolled forward on an earlier restart.
        finished = current is not None and (
            abs(current.end - next_end) <= 10 or (abs(current.end - recent) <= 10 and current.complete)
        )
        end = recent if in_window and not finished else next_end
        if current and abs(current.end - end) <= 10:
            if current.end != end:
                self.store(replace(current, end=end))
            return
        self.store(Settlement(end))
        self.log("已设定夺金结算时间", 结算时间=datetime.fromtimestamp(end, BEIJING).isoformat())

    def advance(self, now, uids, *, visiting=False):
        entry = self.entry
        if not entry or entry.complete or now < entry.end:
            return
        elapsed = now - entry.end
        polling = elapsed < POLL_SECONDS
        targets = list(uids)
        queue = [uid for uid in entry.queue if uid in targets]
        if queue != entry.queue:
            entry = replace(entry, queue=queue)
        if entry.queue:
            if polling or entry.pass_index != 0 or visiting:
                if entry is not self.entry:
                    self.store(entry)
                return
            # Let the current visit finish, then defer the rest of this pass.
            entry = replace(entry, queue=[])
        due = bisect_right(PASSES, elapsed) - 1
        waiting = [uid for uid in targets if entry.outcomes.get(uid) not in FINAL_RESULTS]
        if not waiting or entry.pass_index == len(PASSES) - 1 or elapsed > PASSES[-1] + FINAL_START_GRACE:
            self.store(replace(entry, complete=True))
            self.log("红包任务完成", 已确认领取=self.count, 玩家数=len(targets))
        elif polling or due > max(0, entry.pass_index):
            # Keep saved results and submitted claims if a player is removed or added back.
            recorded = list(dict.fromkeys([*targets, *entry.outcomes, *entry.submitted]))
            self.store(replace(entry, pass_index=due, uids=recorded, queue=waiting))
            self.log("开始轮询" if polling else "开始补查", 结算后分钟=int(elapsed // 60), 玩家数=len(waiting))
        elif entry is not self.entry:
            self.store(entry)

    @property
    def target(self):
        return self.entry.queue[0] if self.entry and self.entry.queue else None

    @property
    def count(self):
        return sum(value == "claimed" for value in self.entry.outcomes.values()) if self.entry else 0

    @property
    def awaiting_receipt(self):
        return self.target is not None and self.target in self.entry.submitted

    def mark_submitted(self):
        self.store(replace(self.entry, submitted=[*self.entry.submitted, self.target]))
        self.log("准备领取并等待游戏回显", UID=self.target)

    def undo_submission(self):
        self.store(replace(self.entry, submitted=[uid for uid in self.entry.submitted if uid != self.target]))

    def finish_target(self, result):
        entry, uid = self.entry, self.target
        if uid is None:
            return
        if self.awaiting_receipt and result == "unavailable":
            result = "unconfirmed"
        self.store(replace(entry, queue=entry.queue[1:], outcomes={**entry.outcomes, uid: result}))
        self.log("走访结果", UID=uid, 结果=RESULT_LABELS[result])
