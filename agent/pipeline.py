"""The concurrent agent: four loops sharing state, none of them waiting on another.

    observe()  grab frames at 30 FPS, keep only the latest, detect change
    listen()   stream the transcript, version the instruction, cancel stale work
    infer()    start a model call only when something meaningful changed
    execute()  run each action the moment its line is streamed, if still valid

Back pressure is handled by never queueing frames: the model always gets the
newest frame when it is ready for one, and every frame in between is dropped.
"""
from __future__ import annotations

import asyncio
import time
from collections import Counter, deque
from typing import AsyncIterator

from .commands import Command, StreamParser
from .config import AgentConfig
from .executor import Actuator, stale_reason
from .frames import Frame, change_fraction, encode_jpeg
from .intent import IntentState
from .providers import InferenceRequest, Provider


class ConcurrentAgent:
    def __init__(self, screen, intents: AsyncIterator[tuple[str, bool]], provider: Provider,
                 actuator: Actuator, cfg: AgentConfig | None = None, verbose: bool = False):
        self.screen, self.intents = screen, intents
        self.provider, self.actuator = provider, actuator
        self.cfg = cfg or AgentConfig()
        self.verbose = verbose

        self.intent = IntentState()
        self.actions: asyncio.Queue[Command] = asyncio.Queue()
        self.latest: Frame | None = None        # newest captured frame
        self._ref: Frame | None = None          # frame the model last saw
        self._prev: Frame | None = None         # previous captured frame (motion)
        self._last_motion = 0.0
        self.task_active = False
        self.history: list[str] = []

        self._wake = asyncio.Event()
        self._reasons: set[str] = set()
        self._stable_version = -1
        self._stable_timer: asyncio.Task | None = None
        self._planned_version = -1
        self._gen = 0
        self._gen_task: asyncio.Task | None = None
        self._gen_task_id = 0
        self._dropped_gens: set[int] = set()
        self._last_call = 0.0
        self._backoff_until = 0.0
        self._waits = 0
        self._calls: deque[float] = deque()
        self._utt_open = False
        self._base = ""
        self._replan = False
        self._task_done_at = -1e9
        self._errors = 0

        self.stats: Counter = Counter()
        self.events: list[tuple[float, str, dict]] = []
        self._stop = asyncio.Event()

    # ---------------------------------------------------------------- helpers
    def _log(self, kind: str, **kw) -> None:
        self.events.append((time.monotonic(), kind, kw))
        if self.verbose:
            print(f"{time.monotonic():10.3f} {kind:14s} {kw}")

    def _signal(self, reason: str) -> None:
        self._reasons.add(reason)
        self._wake.set()

    def _cancel_generation(self, why: str) -> None:
        if self._gen_task and not self._gen_task.done():
            self._gen_task.cancel()
            self.stats["calls_cancelled"] += 1
            self._log("infer_cancel", gen=self._gen_task_id, why=why)
        self._dropped_gens.add(self._gen_task_id)

    def stop(self) -> None:
        self._stop.set()

    # ---------------------------------------------------------------- observe
    async def observe(self) -> None:
        period = 1.0 / self.cfg.capture_fps
        while not self._stop.is_set():
            t0 = time.monotonic()
            frame = await asyncio.to_thread(self.screen.grab)
            self.stats["frames_captured"] += 1
            self.latest = frame
            pc, thr = self.cfg.pixel_change, self.cfg.change_threshold
            if self._prev is not None and change_fraction(self._prev, frame, pc) > thr:
                self._last_motion = frame.ts
            self._prev = frame
            if self._ref is None:
                self._ref = frame
            elif self.task_active and change_fraction(self._ref, frame, pc) > thr:
                self._signal("screen")
            await asyncio.sleep(max(0.0, period - (time.monotonic() - t0)))

    async def _settled(self, quiet_s: float = 0.10, max_s: float = 0.5) -> None:
        """Wait until the screen has stopped moving (UI finished reacting)."""
        start = time.monotonic()
        while time.monotonic() - start < max_s:
            if time.monotonic() - self._last_motion >= quiet_s:
                return
            await asyncio.sleep(0.02)

    # ---------------------------------------------------------------- listen
    async def listen(self) -> None:
        async for text, final in self.intents:
            if self._stop.is_set():
                return
            if not text.strip():
                continue
            if not self._utt_open:
                # A new utterance while a task is running amends it ("no, the
                # blue one"); otherwise it starts a new task.
                self._utt_open = True
                cur = self.intent.current
                recent = time.monotonic() - self._task_done_at < 3.0
                self._base = cur.text if ((self.task_active or recent) and cur.text) else ""
            full = f"{self._base} ... {text}" if self._base else text
            intent, changed = self.intent.update(full, final)
            if final:
                self._utt_open = False
            self._log("intent", text=intent.text, final=final, version=intent.version)
            if changed:
                self._cancel_generation("intent_changed")
                if not self._base:
                    self.history = []
                self.task_active = True
                self._stable_version = -1
                if self._stable_timer:
                    self._stable_timer.cancel()
                if not final:
                    self._stable_timer = asyncio.create_task(self._mark_stable(intent.version))
            if final:
                if self._stable_timer:
                    self._stable_timer.cancel()
                self._signal("intent_final")

    async def _mark_stable(self, version: int) -> None:
        await asyncio.sleep(self.cfg.partial_stable_s)
        if self.intent.current.version == version and not self.intent.current.final:
            self._stable_version = version
            self._log("intent_stable", version=version)
            self._signal("intent_stable")

    # ---------------------------------------------------------------- infer
    def _screen_moved_on(self) -> bool:
        """Has the screen changed meaningfully since the frame the model last saw?"""
        if self._ref is None or self.latest is None:
            return False
        return change_fraction(self._ref, self.latest, self.cfg.pixel_change) > self.cfg.change_threshold

    def _need_inference(self) -> bool:
        cur = self.intent.current
        if not self.task_active or not cur.text:
            return False
        if not (cur.final or self._stable_version == cur.version):
            return False  # the user is still talking
        return cur.version != self._planned_version or self._replan or self._screen_moved_on()

    async def infer(self) -> None:
        while not self._stop.is_set():
            await self._wake.wait()
            self._wake.clear()
            reasons, self._reasons = self._reasons, set()
            if not self._need_inference():
                continue
            # Let the current plan finish streaming and executing first, so a
            # screen change caused by our own click does not trigger a
            # duplicate plan. A new instruction cancels it immediately instead.
            if self._gen_task and not self._gen_task.done():
                await asyncio.wait({self._gen_task})
            await self.actions.join()
            if "screen" in reasons or "replan" in reasons:
                await self._settled()
            if not self._need_inference():
                continue
            await self._respect_budget()
            if not self._need_inference():
                continue
            cur = self.intent.current
            frame = self.latest
            self._ref = frame
            self._planned_version = cur.version
            self._replan = False
            self._gen += 1
            self._gen_task_id = self._gen
            self._gen_task = asyncio.create_task(self._generate(self._gen, frame, cur))

    async def _respect_budget(self) -> None:
        now = time.monotonic()
        wait = max(self.cfg.min_infer_interval_s - (now - self._last_call),
                   self._backoff_until - now, 0.0)
        while self._calls and now - self._calls[0] > 60:
            self._calls.popleft()
        if len(self._calls) >= self.cfg.max_calls_per_minute:
            wait = max(wait, 60 - (now - self._calls[0]))
            self.stats["budget_waits"] += 1
        if wait > 0:
            await asyncio.sleep(wait)

    async def _generate(self, gen: int, frame: Frame, intent) -> None:
        t0 = time.monotonic()
        self._last_call = t0
        self._calls.append(t0)
        self.stats["model_calls"] += 1
        self.stats["frames_sent"] += 1
        self._log("infer_start", gen=gen, frame=frame.id, intent=intent.text, final=intent.final)
        jpeg = await asyncio.to_thread(encode_jpeg, frame, self.cfg.max_image_width, self.cfg.jpeg_quality)
        req = InferenceRequest(jpeg=jpeg, intent=intent.text, history=list(self.history), frame=frame)
        parser, first, held = StreamParser(), True, []
        try:
            async for chunk in self.provider.stream(req):
                self._errors = 0
                for obj in parser.feed(chunk):
                    if self.cfg.stream_actions:
                        await self._emit(obj, gen, intent, frame, t0, first)
                        first = False
                    else:
                        held.append(obj)
            for obj in held + parser.flush():
                await self._emit(obj, gen, intent, frame, t0, first)
                first = False
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # network errors, bad keys, retired models...
            self.stats["model_errors"] += 1
            self._errors += 1
            self._log("infer_error", gen=gen, error=repr(exc)[:300])
            # Back off instead of retrying on every screen change, and give up
            # on the instruction after 3 failures in a row.
            self._backoff_until = time.monotonic() + min(2.0 ** self._errors, 10.0)
            if self._errors >= 3:
                self.task_active = False
                self._errors = 0
                print("Model call failed 3 times; stopped this instruction. Check the error above.")
        finally:
            self._log("infer_end", gen=gen, seconds=round(time.monotonic() - t0, 3))

    async def _emit(self, obj: dict, gen: int, intent, frame: Frame, t0: float, first: bool) -> None:
        op = obj.pop("op")
        if first:
            self._log("first_action", gen=gen, after=round(time.monotonic() - t0, 3))
        if op == "wait":
            self._waits += 1
            self._backoff_until = time.monotonic() + min(0.3 * 2 ** (self._waits - 1), 3.0)
        else:
            self._waits = 0
        await self.actions.put(Command(op=op, args=obj, gen=gen,
                                       intent_version=intent.version, frame=frame))

    # ---------------------------------------------------------------- execute
    async def execute(self) -> None:
        while not self._stop.is_set():
            cmd = await self.actions.get()
            try:
                await self._run_one(cmd)
            finally:
                self.actions.task_done()

    async def _run_one(self, cmd: Command) -> None:
        if cmd.gen in self._dropped_gens:
            self.stats["actions_skipped"] += 1
            return
        # Actions planned on a partial transcript wait until the user stops
        # talking; if the words change, they are discarded.
        while True:
            cur = self.intent.current
            if cur.version != cmd.intent_version or cur.final:
                break
            await asyncio.sleep(0.01)
        cur = self.intent.current
        if cmd.op == "wait":
            return
        if cmd.op == "done":
            if cur.version == cmd.intent_version:
                self.task_active = False
                self._task_done_at = time.monotonic()
                self._log("task_done", gen=cmd.gen)
            return
        reason = stale_reason(cmd, self.latest, cur.version, self.cfg)
        if reason:
            self.stats[f"dropped_{reason}"] += 1
            self._log("action_dropped", gen=cmd.gen, op=cmd.describe(), reason=reason)
            if cmd.gen == self._gen_task_id:
                self._cancel_generation(reason)
            self._dropped_gens.add(cmd.gen)
            if reason != "intent_changed":
                self._replan = True
                self._signal("replan")
            return
        await asyncio.to_thread(self.actuator.perform, cmd)
        self.stats["actions_executed"] += 1
        self.history.append(cmd.describe())
        self._log("action", gen=cmd.gen, op=cmd.describe(),
                  planned_after=round(time.monotonic() - cmd.frame.ts, 3))
        await asyncio.sleep(self.cfg.inter_action_s)

    # ---------------------------------------------------------------- run
    async def run(self, warmup: bool = True) -> None:
        if warmup:
            try:
                t = time.monotonic()
                await self.provider.warmup()
                self._log("warmup", seconds=round(time.monotonic() - t, 3))
            except Exception as exc:
                self._log("warmup_failed", error=repr(exc))
        loops = [asyncio.create_task(c) for c in
                 (self.observe(), self.listen(), self.infer(), self.execute())]
        await self._stop.wait()
        for t in loops + [self._gen_task, self._stable_timer]:
            if t and not t.done():
                t.cancel()
        await asyncio.gather(*[t for t in loops if t], return_exceptions=True)
