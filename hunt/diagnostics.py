# SPDX-License-Identifier: GPL-3.0-only
"""Record why the hunt acted and what the game actually charged."""
from datetime import datetime
import re
from time import time

import cv2

from toolbox.diagnostics import LocalLog
from toolbox.local import write_png
from .session import BALANCE_WAIT, LOBBY_SETTLEMENT, LOW_BALANCE_BLOCK, TOTAL_BUDGET_BLOCK


def capture_order(path):
    # Timestamp-only names were written before captures had a persistent sequence.
    match = re.match(r"exit-([0-9]+)_", path.name)
    return (int(match[1]) if match else 0), path.name


class HuntLog(LocalLog):
    def __init__(self, path):
        super().__init__(path)
        self.last_wait = None

    def record(self, event, session, scene, **details):
        fields = {
            "倍率": scene.multiplier,
            "锁定库存": scene.locks,
            "游戏余额": scene.coins if scene.coins is not None else scene.coins_quantized,
            "总预算": session.budget if session.budget is not None else "无上限",
            "累计已扣": session.spent,
            "总预算剩余": session.remaining_budget,
            "场上有萨满": scene.shaman,
            "场上有其他萨满": scene.other_shaman,
        }
        if scene.auto_stop_margin is not None:
            if session.budget is not None:
                fields["总预算退场预留"] = scene.auto_total_margin or scene.auto_stop_margin
        if session.auto_balance is not None:
            fields["最近确认余额"] = session.auto_balance
            estimate = session.outstanding_timed_spend(scene, time())
            if estimate is not None:
                fields["预计未入账扣费"] = estimate
                if session.budget is not None:
                    fields["扣除预估后总预算剩余"] = session.remaining_budget - estimate
        fields.update(details)
        self.write(event, **{key: value for key, value in fields.items() if value is not None})

    def record_exit(self, session, reading):
        folder = self.path.parent / "hunt-exits"
        capture = None
        if reading.exit_image is not None:
            try:
                previous = sorted(folder.glob("exit-*.png"), key=capture_order)
                sequence = capture_order(previous[-1])[0] + 1 if previous else 1
                filename = f"exit-{sequence:08d}_{datetime.now():%Y%m%d-%H%M%S-%f}.png"
                write_png(folder / filename, reading.exit_image)
                capture = f"hunt-exits/{filename}"
                for old in previous[:-39]:
                    old.unlink(missing_ok=True)
            except (OSError, cv2.error):
                capture = capture or "保存失败"
        scene = reading.scene
        self.record("退场指令已发送", session, scene, 原因=session.room_exit_reason,
                    复核画面="视频" if reading.exit_from_video else "原图", 截图=capture,
                    准星=scene.reticle_point, 准星连续确认=scene.reticle_stable if scene.reticle_mode else None,
                    已确认锁中萨满=scene.lock_on_shaman)

    def record_balance_failure(self, session, reading):
        if self.last_wait == BALANCE_WAIT:
            return
        capture = None
        if reading.balance_crop is not None:
            capture = "recognition/hunt-balance.png"
            try:
                write_png(self.path.parent / capture, reading.balance_crop)
            except (OSError, cv2.error):
                capture = "保存失败"
        self.record("开锁前余额复读失败", session, reading.scene, 余额裁图=capture, 各裁图读数=reading.balance_texts)
        self.last_wait = BALANCE_WAIT

    def wait(self, session, scene, reason):
        if self.last_wait == BALANCE_WAIT and BALANCE_WAIT not in reason:
            self.last_wait = None
        if reason in {TOTAL_BUDGET_BLOCK, LOW_BALANCE_BLOCK}:
            event = "开锁受限"
            key = reason, session.budget, session.spent
        elif LOBBY_SETTLEMENT in reason:
            event = LOBBY_SETTLEMENT
            key = (event, session.auto_started_at, session.auto_balance, scene.coins, scene.coins_quantized,
                   scene.coins_abbreviated, session.spent)
        else:
            return
        if self.last_wait != key:
            self.last_wait = key
            self.record(event, session, scene, 原因=reason)
