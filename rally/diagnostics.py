# SPDX-License-Identifier: GPL-3.0-only
"""Local, bounded diagnostics for the rally worker."""
from collections import OrderedDict
from datetime import datetime
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


def no_log(event, **fields):
    pass


class RallyLog:
    def __init__(self, path):
        self.path = Path(path)
        self.handler = None
        self.unavailable = False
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
        try:
            if self.handler is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.handler = RotatingFileHandler(self.path, maxBytes=1_000_000,
                                                   backupCount=2, encoding="utf-8")
            entry = {"时间": datetime.now().astimezone().isoformat(timespec="seconds"),
                     "事件": event, **fields}
            line = json.dumps(entry, ensure_ascii=False)
            record = logging.LogRecord("rally", logging.INFO, __file__, 0, line, (), None)
            self.handler.handle(record)
        except OSError:
            # The diagnostic file must never stop the game or its reconnect loop.
            self.unavailable = True

    def close(self):
        if self.handler is not None:
            self.handler.close()
