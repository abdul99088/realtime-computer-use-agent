"""Run the agent on your real screen.

Examples (PowerShell):
    $env:GEMINI_API_KEY="..."
    python run_agent.py --provider gemini --dry-run          # print actions only
    python run_agent.py --provider gemini --vosk models\\vosk-model-small-en-us-0.15
    python run_agent.py --provider groq --mode sequential    # the baseline

Abort at any time by slamming the mouse into a screen corner, or Ctrl+C.
"""
import argparse
import asyncio
import json
import time

from agent.baseline import SequentialAgent
from agent.config import AgentConfig
from agent.executor import PyAutoGuiActuator
from agent.frames import ScreenSource
from agent.pipeline import ConcurrentAgent
from agent.providers import make_provider
from agent.stt import keyboard_source, vosk_source


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="gemini", choices=["gemini", "groq", "openai"])
    ap.add_argument("--mode", default="concurrent", choices=["concurrent", "sequential"])
    ap.add_argument("--vosk", help="path to a Vosk model folder (omit to type instructions)")
    ap.add_argument("--monitor", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true", help="print actions instead of performing them")
    ap.add_argument("--log", default="session_log.jsonl", help="where to write the event log")
    ap.add_argument("--image-width", type=int, default=1024,
                    help="screenshot width sent to the model (smaller = faster, less precise)")
    args = ap.parse_args()

    cfg = AgentConfig(max_image_width=args.image_width)
    screen = ScreenSource(args.monitor, cfg.diff_size)
    screen.grab()  # fills in monitor bounds
    actuator = PyAutoGuiActuator(screen, dry_run=args.dry_run)
    provider = make_provider(args.provider, cfg.max_tokens)
    intents = vosk_source(args.vosk) if args.vosk else keyboard_source()
    Agent = ConcurrentAgent if args.mode == "concurrent" else SequentialAgent
    agent = Agent(screen, intents, provider, actuator, cfg=cfg, verbose=True)

    try:
        asyncio.run(agent.run())
    except KeyboardInterrupt:
        pass
    finally:
        t0 = agent.events[0][0] if agent.events else time.monotonic()
        with open(args.log, "w") as f:
            for ts, kind, kw in agent.events:
                f.write(json.dumps({"t": round(ts - t0, 4), "event": kind, **kw}, default=str) + "\n")
        print("\nstats:", dict(agent.stats))
        print(f"event log written to {args.log}")


if __name__ == "__main__":
    main()
