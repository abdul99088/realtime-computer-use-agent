"""The action protocol and an incremental parser for streamed model output.

The model writes one JSON object per line. As soon as a line is complete we
turn it into a Command and hand it to the executor, while the model keeps
generating the rest. This is what removes "wait for the whole response".
"""
from __future__ import annotations

import itertools
import json
import time
from dataclasses import dataclass, field

SPATIAL_OPS = {"click", "double_click", "right_click", "move"}
OPS = SPATIAL_OPS | {"type", "key", "hotkey", "scroll", "wait", "done"}

_seq = itertools.count(1)


@dataclass
class Command:
    op: str
    args: dict
    gen: int                 # which inference produced it
    intent_version: int      # which instruction it was planned for
    frame: object            # the Frame the model was looking at
    created: float = field(default_factory=time.monotonic)
    seq: int = field(default_factory=lambda: next(_seq))

    @property
    def spatial(self) -> bool:
        return self.op in SPATIAL_OPS

    def describe(self) -> str:
        if self.spatial:
            return f"{self.op}({self.args['x']:.3f},{self.args['y']:.3f})"
        extra = {k: v for k, v in self.args.items()}
        return f"{self.op}({json.dumps(extra)})" if extra else self.op


def to_unit(v) -> float | None:
    """Convert a model coordinate to a 0..1 fraction.

    The prompt asks for integers on a 0-1000 scale (Gemini's native grounding
    scale). Fractions like 0.42 are also accepted. Anything else (1.7, 9.68,
    1200) is ambiguous or off-screen and rejected rather than guessed.
    """
    v = float(v)
    if 0.0 <= v <= 1.0 and not v.is_integer():
        return v
    if v.is_integer() and 0 <= v <= 1000:
        return v / 1000.0
    return None


def parse_line(line: str) -> dict | None:
    """Return a validated action dict, or None for anything unusable."""
    line = line.strip().strip(",")
    if not line or line.startswith("```"):
        return None
    if not line.startswith("{"):
        return None
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or obj.get("op") not in OPS:
        return None
    if obj["op"] in SPATIAL_OPS:
        try:
            x, y = to_unit(obj["x"]), to_unit(obj["y"])
        except (KeyError, TypeError, ValueError):
            return None
        if x is None or y is None:
            return None
        obj["x"], obj["y"] = x, y
    if obj["op"] == "type" and not isinstance(obj.get("text"), str):
        return None
    if obj["op"] in ("key",) and not isinstance(obj.get("key"), str):
        return None
    if obj["op"] == "hotkey" and not isinstance(obj.get("keys"), list):
        return None
    return obj


class StreamParser:
    """Feed it text chunks; get back every action whose line is complete."""

    def __init__(self):
        self._buf = ""

    def feed(self, chunk: str) -> list[dict]:
        self._buf += chunk
        out = []
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            obj = parse_line(line)
            if obj is not None:
                out.append(obj)
        return out

    def flush(self) -> list[dict]:
        rest, self._buf = self._buf, ""
        obj = parse_line(rest)
        return [obj] if obj is not None else []
