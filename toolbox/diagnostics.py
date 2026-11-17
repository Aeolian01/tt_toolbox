# SPDX-License-Identifier: GPL-3.0-only
"""Bounded local event logs shared by toolbox modes."""
from datetime import datetime
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


class LocalLog:
    def __init__(self, path):
        self.path = Path(path)
        self.handler = None
        self.unavailable = False

    def write(self, event, **fields):
        if self.unavailable:
            return
        try:
            if self.handler is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.handler = RotatingFileHandler(self.path, maxBytes=1_000_000,
                                                   backupCount=2, encoding="utf-8")
            entry = {"时间": datetime.now().astimezone().isoformat(timespec="seconds"),
                     "事件": event, **fields}
            line = json.dumps(entry, ensure_ascii=False)
            record = logging.LogRecord("toolbox", logging.INFO, __file__, 0, line, (), None)
            self.handler.handle(record)
        except OSError:
            self.unavailable = True

    def close(self):
        if self.handler is not None:
            self.handler.close()
