"""A simulated desktop, voice and model, so both agents can be benchmarked
repeatably without an API key.

What is simulated, and with which numbers, is stated here so the results can
be judged honestly:
  - screen capture costs CAPTURE_S per grab (mss on a 1080p screen is ~10-30 ms)
  - the model has a time-to-first-token around TTFT_S (jitter +-TTFT_JITTER)
    and decodes at TOKENS_PER_S; ~4 characters per token
  - speech: one word every WORD_S; the recogniser emits a partial per word and
    the final transcript ENDPOINT_S after the last word (silence detection)
Everything else (frame diffing, JPEG encoding, parsing, scheduling, staleness
checks) is the real agent code running in real time.
"""
from __future__ import annotations

import asyncio
import random
import re
import time

import numpy as np

from agent.frames import make_frame

CAPTURE_S = 0.015
TTFT_S = 0.45
TTFT_JITTER = 0.08
TOKENS_PER_S = 150.0
WORD_S = 0.22
ENDPOINT_S = 0.50
PAUSE_S = 0.45      # a hesitation inside one utterance (shorter than the endpoint)

W, H = 1280, 720
COLORS = {"red": (220, 50, 50), "blue": (50, 90, 220), "green": (40, 170, 80),
          "yellow": (230, 200, 40), "settings": (90, 90, 90), "save": (20, 140, 140)}


class SimScreen:
    def __init__(self, buttons: dict[str, tuple[int, int, int, int]], diff_size=(160, 90)):
        self.buttons = dict(buttons)        # name -> (x0, y0, x1, y1) in pixels
        self.state = "normal"               # normal | loading | dialog
        self.diff_size = diff_size
        self.clicks: list[tuple[float, str | None]] = []
        self._pixels = None
        self.load_s = 2.0
        self.loop = asyncio.get_running_loop()   # clicks arrive from worker threads

    # -- rendering (only when something changes)
    def _render(self) -> np.ndarray:
        px = np.full((H, W, 3), 235, np.uint8)
        px[0:40] = (60, 60, 70)                       # a title bar
        for name, (x0, y0, x1, y1) in self.buttons.items():
            px[y0:y1, x0:x1] = COLORS[name]
        if self.state == "loading":
            px[200:520, 340:940] = (200, 200, 205)
            px[350:370, 560:720] = (120, 120, 130)    # a "spinner"
        return px

    def _dirty(self) -> None:
        self._pixels = None

    def grab(self):
        time.sleep(CAPTURE_S)
        if self._pixels is None:
            self._pixels = self._render()
        meta = {"buttons": dict(self.buttons), "state": self.state}
        return make_frame(self._pixels, self.diff_size, meta)

    # -- world changes
    def move(self, name: str, rect) -> None:
        self.buttons[name] = rect
        self._dirty()

    def click(self, x: float, y: float) -> str | None:
        px, py = x * W, y * H
        hit = None
        for name, (x0, y0, x1, y1) in self.buttons.items():
            if x0 <= px < x1 and y0 <= py < y1:
                hit = name
        self.clicks.append((time.monotonic(), hit))
        if hit == "settings" and self.state == "normal":
            self.state = "loading"
            self._dirty()
            self.loop.call_soon_threadsafe(self.loop.call_later, self.load_s, self._open_dialog)
        return hit

    def _open_dialog(self) -> None:
        self.state = "dialog"
        self.buttons.pop("settings", None)
        self.buttons["save"] = (560, 420, 720, 470)
        self._dirty()


class SimActuator:
    def __init__(self, screen: SimScreen):
        self.screen = screen

    def perform(self, cmd) -> None:
        time.sleep(0.003)
        if cmd.op in ("click", "double_click"):
            self.screen.click(cmd.args["x"], cmd.args["y"])


class SimModel:
    """Reads the button positions out of the frame it is given (as a vision
    model would read the screenshot) and answers in the real action format."""

    name = "sim"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    async def warmup(self) -> None:
        await asyncio.sleep(0.05)

    def _plan(self, intent: str, history: list[str], meta: dict) -> list[dict]:
        text = intent.lower()
        mentioned = [m.group(0) for m in re.finditer("|".join(COLORS), text)]
        if meta["state"] == "loading":
            return [{"op": "wait"}]
        buttons = meta["buttons"]
        if "settings" in mentioned and "save" in mentioned:
            if meta["state"] == "dialog":
                target, last = "save", True
            else:
                target, last = "settings", False     # screen-changing: stop after it
        else:
            colours = [m for m in mentioned if m in ("red", "blue", "green", "yellow")]
            if not colours:
                return [{"op": "done"}]
            target, last = colours[-1], True          # "red ... no, blue" -> blue
        if target not in buttons:
            return [{"op": "wait"}]
        x0, y0, x1, y1 = buttons[target]
        plan = [{"op": "click", "x": round((x0 + x1) / 2 / W * 1000), "y": round((y0 + y1) / 2 / H * 1000)}]
        if last:
            plan.append({"op": "done"})
        return plan

    async def stream(self, req):
        import json

        plan = self._plan(req.intent, req.history, req.frame.meta)
        text = "".join(json.dumps(p) + "\n" for p in plan)
        ttft = max(0.15, self.rng.gauss(TTFT_S, TTFT_JITTER))
        await asyncio.sleep(ttft)
        per_token = 1.0 / TOKENS_PER_S
        for i in range(0, len(text), 4):
            yield text[i:i + 4]
            await asyncio.sleep(per_token)


class SpeechSource:
    """Plays utterances as a streaming recogniser would.

    script: list of (start_offset_s, sentence). Records the time each
    utterance's last word was spoken in `self.speech_end`.
    """

    def __init__(self, script: list[tuple[float, str]]):
        self.script = script
        self.speech_end: list[float] = []
        self.t0 = None

    def __aiter__(self):
        return self._run()

    async def _run(self):
        self.t0 = time.monotonic()
        events = []
        for start, sentence in self.script:
            words, at, spoken = [], start, []
            for token in sentence.split():
                if token == "|":            # mid-sentence pause
                    at += PAUSE_S - WORD_S
                    continue
                spoken.append(token)
                words.append((at, " ".join(spoken)))
                at += WORD_S
            for when, text in words:
                events.append((when, text, False))
            last = words[-1][0]
            self.speech_end.append(self.t0 + last)
            events.append((last + ENDPOINT_S, " ".join(spoken), True))
        events.sort(key=lambda e: e[0])
        for at, text, final in events:
            delay = self.t0 + at - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            yield text, final
        await asyncio.Event().wait()   # stay open like a microphone
