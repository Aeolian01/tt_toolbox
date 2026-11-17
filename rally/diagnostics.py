# SPDX-License-Identifier: GPL-3.0-only
"""Local, bounded diagnostics for the rally worker."""
from collections import OrderedDict

from toolbox.diagnostics import LocalLog


def no_log(event, **fields):
    pass


class RallyLog(LocalLog):
    def __init__(self, path):
        super().__init__(path)
        self.skips = OrderedDict()

    def write(self, event, **fields):
        if self.unavailable:
            return
        if event == "跳过":
            key = (fields.get("场次"), fields.get("页面"), fields.get("原因"))
            if key in self.skips:
                self.skips.move_to_end(key)
                return
            self.skips[key] = None
            if len(self.skips) > 512:
                self.skips.popitem(last=False)
        super().write(event, **fields)
