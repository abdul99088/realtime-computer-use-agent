"""Turning commands into real input, with staleness checks.

Before each action the executor asks three questions:
1. Is it still for the instruction the user is giving now? (intent version)
2. Is the plan too old? (age)
3. For clicks: does the screen around the target still look the way it did
   when the model planned the click? (pixel patch comparison)
If any answer is no, the action and the rest of its plan are dropped and a
re-plan is requested with a fresh screenshot.
"""
from __future__ import annotations

import sys
import time
from typing import Protocol

from .commands import Command
from .config import AgentConfig
from .frames import Frame, patch_delta


class Actuator(Protocol):
    def perform(self, cmd: Command) -> None: ...


def stale_reason(cmd: Command, latest: Frame | None, intent_version: int,
                 cfg: AgentConfig, now: float | None = None) -> str | None:
    now = time.monotonic() if now is None else now
    if cmd.intent_version != intent_version:
        return "intent_changed"
    if now - cmd.frame.ts > cfg.max_action_age_s:
        return "too_old"
    if cmd.spatial and latest is not None and latest is not cmd.frame:
        delta = patch_delta(cmd.frame, latest, cmd.args["x"], cmd.args["y"], cfg.target_patch_px)
        if delta > cfg.stale_patch_delta:
            return "target_moved"
    return None


class PyAutoGuiActuator:
    """Real mouse/keyboard. Normalised coordinates are mapped onto the
    captured monitor. Move the mouse into a screen corner to abort
    (pyautogui fail-safe)."""

    def __init__(self, screen, dry_run: bool = False):
        self.screen = screen  # ScreenSource, for monitor bounds
        self.dry_run = dry_run
        if sys.platform == "win32":
            # Make Windows report physical pixels so mss and pyautogui agree
            # on coordinates when display scaling is not 100%.
            import ctypes
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except Exception:
                ctypes.windll.user32.SetProcessDPIAware()
        import pyautogui

        pyautogui.PAUSE = 0
        pyautogui.FAILSAFE = True
        self.pg = pyautogui

    def _xy(self, cmd: Command) -> tuple[int, int]:
        left, top, w, h = self.screen.bounds
        return int(left + cmd.args["x"] * w), int(top + cmd.args["y"] * h)

    def perform(self, cmd: Command) -> None:
        if self.dry_run:
            print(f"[dry-run] {cmd.describe()}")
            return
        pg, op, a = self.pg, cmd.op, cmd.args
        if op == "click":
            pg.click(*self._xy(cmd))
        elif op == "double_click":
            pg.doubleClick(*self._xy(cmd))
        elif op == "right_click":
            pg.rightClick(*self._xy(cmd))
        elif op == "move":
            pg.moveTo(*self._xy(cmd))
        elif op == "type":
            pg.write(a["text"], interval=0.005)
        elif op == "key":
            pg.press(a["key"])
        elif op == "hotkey":
            pg.hotkey(*a["keys"])
        elif op == "scroll":
            pg.scroll(int(a.get("amount", -3)) * 100)
