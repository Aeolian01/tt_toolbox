# SPDX-License-Identifier: GPL-3.0-only
"""One verified input at a time, with the reservation saved before ADB."""
class Controller:
    def __init__(self, ledger, session):
        self.ledger = ledger
        self.session = session
        self.previous = None
        self.stable = None

    def disconnected(self):
        self.previous = None
        self.stable = None

    def update(self, reading):
        self.stable = reading.stable_with(self.previous)
        self.previous = reading
        return self.stable

    def step(self, refresh, tap, allowed):
        stable = self.stable
        session = self.session
        if not allowed():
            return "已暂停，等待开始或继续"
        session.reconcile(stable.scene)
        action, reason = session.decision(stable.scene)
        self.ledger.save(session)
        if action is None:
            return reason
        point = stable.controls.get(action)
        if point is None:
            return f"{reason}，等待复核当前按钮"
        latest = refresh()
        confirmed = self.update(latest)
        if (confirmed.scene != stable.scene or confirmed.controls.get(action) != point
                or action == "enter_200" and latest.scene.room_200_locked):
            return "画面已变化，正在重新识别"
        if not allowed():
            return "已暂停，等待开始或继续"
        session.reserve(action, confirmed.scene)
        try:
            self.ledger.save(session)
        except OSError:
            session.pending = None
            raise
        if allowed() and tap(point):
            # Even a fast game transition needs two new observations after input.
            self.disconnected()
            return session.decision(confirmed.scene)[1]
        session.pending = None
        self.ledger.save(session)
        return "操作取消，正在重新核对画面"
