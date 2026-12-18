"""The user's current instruction, with a version number.

Every time the transcript text changes, the version goes up. Anything planned
for an older version (an in-flight model call, queued actions) is thrown away.
A partial transcript turning final with the same text does NOT bump the
version, so work done speculatively on the partial is kept.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


@dataclass
class Intent:
    text: str = ""
    version: int = 0
    final: bool = False
    updated: float = 0.0


class IntentState:
    def __init__(self):
        self.current = Intent()

    def update(self, text: str, final: bool) -> tuple[Intent, bool]:
        """Returns (intent, text_changed)."""
        cur = self.current
        changed = _norm(text) != _norm(cur.text)
        version = cur.version + 1 if changed else cur.version
        self.current = Intent(text=text.strip(), version=version, final=final,
                              updated=time.monotonic())
        return self.current, changed
