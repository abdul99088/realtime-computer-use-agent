"""The traditional sequential loop, used as the benchmark baseline.

    wait for the user to finish speaking
    repeat: capture -> send -> wait for the FULL reply -> execute all -> sleep

It uses the same provider, prompt, image encoding and executor as the
concurrent agent, so the comparison isolates the architecture.
"""
from __future__ import annotations

import asyncio
import time
from collections import Counter
from typing import AsyncIterator

from .commands import Command, StreamParser
from .config import AgentConfig
from .executor import Actuator
from .frames import encode_jpeg
from .providers import InferenceRequest, Provider


class SequentialAgent:
    def __init__(self, screen, intents: AsyncIterator[tuple[str, bool]], provider: Provider,
                 actuator: Actuator, cfg: AgentConfig | None = None,
                 settle_s: float = 0.25, max_steps: int = 10, verbose: bool = False):
        self.screen, self.intents = screen, intents
        self.provider, self.actuator = provider, actuator
        self.cfg = cfg or AgentConfig()
        self.settle_s, self.max_steps, self.verbose = settle_s, max_steps, verbose
        self.stats: Counter = Counter()
        self.events: list[tuple[float, str, dict]] = []
        self._pending: str | None = None
        self._text = ""
        self._active = False
        self._new = asyncio.Event()
        self._stop = asyncio.Event()

    def _log(self, kind: str, **kw) -> None:
        self.events.append((time.monotonic(), kind, kw))
        if self.verbose:
            print(f"{time.monotonic():10.3f} {kind:14s} {kw}")

    def stop(self) -> None:
        self._stop.set()
        self._new.set()

    async def _listen(self) -> None:
        # Only final transcripts are used. A correction spoken while a task is
        # running is appended, exactly as in the concurrent agent.
        async for text, final in self.intents:
            if final and text.strip():
                self._pending = f"{self._text} ... {text}" if self._active else text
                self._log("intent", text=self._pending, final=True)
                self._new.set()

    async def _step(self, intent: str, history: list[str]) -> bool:
        frame = await asyncio.to_thread(self.screen.grab)
        self.stats["frames_captured"] += 1
        t0 = time.monotonic()
        self.stats["model_calls"] += 1
        self._log("infer_start", frame=frame.id, intent=intent)
        jpeg = await asyncio.to_thread(encode_jpeg, frame, self.cfg.max_image_width, self.cfg.jpeg_quality)
        req = InferenceRequest(jpeg=jpeg, intent=intent, history=list(history), frame=frame)
        parser, objs = StreamParser(), []
        try:
            async for chunk in self.provider.stream(req):   # wait for everything
                objs += parser.feed(chunk)
            objs += parser.flush()
        except Exception as exc:
            self.stats["model_errors"] += 1
            self._log("infer_error", error=repr(exc))
            return False
        self._log("infer_end", seconds=round(time.monotonic() - t0, 3))
        done = False
        for obj in objs:
            op = obj.pop("op")
            if op == "done":
                done = True
                continue
            if op == "wait":
                continue
            cmd = Command(op=op, args=obj, gen=0, intent_version=0, frame=frame)
            await asyncio.to_thread(self.actuator.perform, cmd)
            self.stats["actions_executed"] += 1
            history.append(cmd.describe())
            self._log("action", op=cmd.describe(), planned_after=round(time.monotonic() - frame.ts, 3))
            await asyncio.sleep(self.cfg.inter_action_s)
        return done

    async def run(self, warmup: bool = True) -> None:
        if warmup:
            try:
                await self.provider.warmup()
            except Exception as exc:
                self._log("warmup_failed", error=repr(exc))
        listener = asyncio.create_task(self._listen())
        try:
            while not self._stop.is_set():
                await self._new.wait()
                self._new.clear()
                if self._stop.is_set() or self._pending is None:
                    continue
                self._text, self._pending = self._pending, None
                self._active, history = True, []
                for _ in range(self.max_steps):
                    if self._stop.is_set():
                        break
                    if self._pending is not None:        # picked up between steps only
                        self._text, self._pending = self._pending, None
                        self._new.clear()
                    if await self._step(self._text, history):
                        self._log("task_done")
                        break
                    await asyncio.sleep(self.settle_s)
                self._active = False
        finally:
            listener.cancel()
