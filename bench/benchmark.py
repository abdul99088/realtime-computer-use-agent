"""Sequential baseline vs concurrent agent, on the simulated desktop.

    python -m bench.benchmark            # full run (~5 min, real time)
    python -m bench.benchmark --quick    # 2 trials per scenario

Latency is measured from the moment the user's LAST WORD was spoken to the
moment the correct click happened - the delay a user actually feels.
Writes results/results.json and results/RESULTS.md.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
from dataclasses import replace
from pathlib import Path

from agent.baseline import SequentialAgent
from agent.config import AgentConfig
from agent.pipeline import ConcurrentAgent
from bench import sim

COLOURS = ["red", "blue", "green", "yellow"]


def random_buttons(rng: random.Random) -> dict:
    cells = [(c, r) for c in range(5) for r in range(3)]
    rng.shuffle(cells)
    out = {}
    for name, (c, r) in zip(COLOURS, cells):
        x0 = 60 + c * 240 + rng.randint(0, 40)
        y0 = 90 + r * 200 + rng.randint(0, 40)
        out[name] = (x0, y0, x0 + 150, y0 + 60)
    return out


def free_spot(buttons: dict, rng: random.Random):
    while True:
        x0, y0 = rng.randint(60, 1060), rng.randint(90, 620)
        rect = (x0, y0, x0 + 150, y0 + 60)
        if all(rect[2] < b[0] or rect[0] > b[2] or rect[3] < b[1] or rect[1] > b[3]
               for b in buttons.values()):
            return rect


async def trial(mode: str, scenario: str, seed: int, cfg: AgentConfig) -> dict:
    rng = random.Random(seed)
    buttons = random_buttons(rng)
    target, ref_utt, script = None, 0, []
    if scenario in ("static", "moving"):
        target = rng.choice(COLOURS)
        script = [(0.0, f"click the {target} button")]
    elif scenario == "mid_sentence":
        first, target = rng.sample(COLOURS, 2)
        script = [(0.0, f"click the {first} button | no the {target} one")]
    elif scenario == "correction":
        first, target = rng.sample(COLOURS, 2)
        # The correction starts just after the first sentence is finalised,
        # while the agent is still working on it.
        end_first = 3 * sim.WORD_S + sim.ENDPOINT_S
        script = [(0.0, f"click the {first} button"), (end_first + 0.05, f"no the {target} one")]
        ref_utt = 1
    elif scenario == "multistep":
        buttons["settings"] = (1080, 50, 1230, 85)
        target = "save"
        script = [(0.0, "open settings and click save")]

    screen = sim.SimScreen(buttons, cfg.diff_size)
    speech = sim.SpeechSource(script)
    model, actuator = sim.SimModel(seed), sim.SimActuator(screen)
    Agent = ConcurrentAgent if mode == "concurrent" else SequentialAgent
    agent = Agent(screen, speech, model, actuator, cfg=cfg)
    runner = asyncio.create_task(agent.run(warmup=True))

    while len(speech.speech_end) < len(script):
        await asyncio.sleep(0.005)
    if scenario == "moving":
        # Move the target while the model is working on it.
        delay = rng.uniform(0.75, 1.05)
        new_rect = free_spot(buttons, rng)
        wait = max(0.0, speech.speech_end[0] + delay - time.monotonic())
        asyncio.get_running_loop().call_later(wait, screen.move, target, new_rect)

    deadline = time.monotonic() + 9.0
    while time.monotonic() < deadline and not any(n == target for _, n in screen.clicks):
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.6)  # catch any extra clicks or calls afterwards
    agent.stop()
    await asyncio.wait_for(runner, 5)

    ok = [t for t, n in screen.clicks if n == target]
    ref = speech.speech_end[ref_utt]
    return {
        "mode": mode, "scenario": scenario, "seed": seed,
        "success": bool(ok),
        "latency": round(ok[0] - ref, 3) if ok else None,
        "wrong_clicks": sum(1 for _, n in screen.clicks if n != target and n != "settings"),
        "model_calls": agent.stats["model_calls"],
        "calls_cancelled": agent.stats["calls_cancelled"],
        "frames_captured": agent.stats["frames_captured"],
        "frames_sent": agent.stats["frames_sent"] or agent.stats["model_calls"],
        "stale_drops": sum(v for k, v in agent.stats.items() if k.startswith("dropped_")),
    }


def summarise(rows: list[dict]) -> dict:
    lat = sorted(r["latency"] for r in rows if r["latency"] is not None)
    def pct(p):
        return round(lat[min(len(lat) - 1, int(round(p * (len(lat) - 1))))], 3) if lat else None
    return {
        "trials": len(rows),
        "success": sum(r["success"] for r in rows),
        "median_latency": round(statistics.median(lat), 3) if lat else None,
        "p90_latency": pct(0.9),
        "under_1s": sum(1 for x in lat if x < 1.0),
        "wrong_clicks": sum(r["wrong_clicks"] for r in rows),
        "model_calls": round(statistics.mean(r["model_calls"] for r in rows), 2),
        "calls_cancelled": sum(r["calls_cancelled"] for r in rows),
        "stale_drops": sum(r["stale_drops"] for r in rows),
        "frames_captured": sum(r["frames_captured"] for r in rows),
        "frames_sent": sum(r["frames_sent"] for r in rows),
    }


SCENARIOS = {
    "static": "Click a named button on a still screen",
    "moving": "The target button moves while the model is thinking",
    "mid_sentence": "User changes the instruction mid-sentence, after a pause",
    "correction": "User corrects the instruction while the agent is working",
    "multistep": "Open settings (2 s load), then click save",
}


async def main(trials: int, out: Path) -> None:
    base = AgentConfig()
    plan = [(s, n) for s, n in [("static", trials), ("moving", trials), ("mid_sentence", trials),
                                ("correction", trials), ("multistep", max(2, trials // 2))]]
    rows = []
    for scenario, n in plan:
        for i in range(n):
            for mode in ("sequential", "concurrent"):
                r = await trial(mode, scenario, 1000 + i, base)
                rows.append(r)
                print(f"{scenario:12s} {mode:10s} seed={r['seed']} ok={r['success']} "
                      f"lat={r['latency']} wrong={r['wrong_clicks']} calls={r['model_calls']}")

    # Ablation on the static scenario: switch techniques off one at a time.
    ablations = {
        "all techniques": base,
        "no speculative start on partial speech": replace(base, partial_stable_s=999.0),
        "no streamed execution (wait for full reply)": replace(base, stream_actions=False),
    }
    for label, cfg in ablations.items():
        for i in range(trials):
            r = await trial("concurrent", "static", 1000 + i, cfg)
            r["ablation"] = label
            rows.append(r)
            print(f"ablation {label:45s} lat={r['latency']}")

    summary = {}
    for scenario in SCENARIOS:
        for mode in ("sequential", "concurrent"):
            sel = [r for r in rows if r["scenario"] == scenario and r["mode"] == mode and "ablation" not in r]
            summary[f"{scenario}/{mode}"] = summarise(sel)
    for label in ablations:
        summary[f"ablation/{label}"] = summarise([r for r in rows if r.get("ablation") == label])

    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps({"summary": summary, "rows": rows,
                                                 "assumptions": assumptions()}, indent=2))
    (out / "RESULTS.md").write_text(render_md(summary))
    print(render_md(summary))


def assumptions() -> dict:
    return {k: getattr(sim, k) for k in ("CAPTURE_S", "TTFT_S", "TTFT_JITTER", "TOKENS_PER_S",
                                         "WORD_S", "ENDPOINT_S", "PAUSE_S")}


def render_md(summary: dict) -> str:
    a = assumptions()
    lines = ["# Benchmark results (simulated desktop)", "",
             f"Model: TTFT {a['TTFT_S']} s +- {a['TTFT_JITTER']}, {a['TOKENS_PER_S']:.0f} tok/s. "
             f"Speech: {a['WORD_S']} s/word, final transcript {a['ENDPOINT_S']} s after the last word. "
             f"Capture {a['CAPTURE_S'] * 1000:.0f} ms/frame at 30 FPS.", "",
             "Latency = last spoken word to correct click.", "",
             "| Scenario | Agent | Success | Median latency | p90 | < 1 s | Wrong clicks | Model calls/trial | Cancelled calls |",
             "|---|---|---|---|---|---|---|---|---|"]
    for scenario, desc in SCENARIOS.items():
        for mode in ("sequential", "concurrent"):
            s = summary[f"{scenario}/{mode}"]
            lines.append(f"| {desc} | {mode} | {s['success']}/{s['trials']} | "
                         f"{fmt(s['median_latency'])} | {fmt(s['p90_latency'])} | "
                         f"{s['under_1s']}/{s['trials']} | {s['wrong_clicks']} | "
                         f"{s['model_calls']} | {s['calls_cancelled']} |")
    lines += ["", "## Ablation (static scenario, concurrent agent)", "",
              "| Configuration | Median latency | p90 |", "|---|---|---|"]
    for k, s in summary.items():
        if k.startswith("ablation/"):
            lines.append(f"| {k.split('/', 1)[1]} | {fmt(s['median_latency'])} | {fmt(s['p90_latency'])} |")
    conc = [s for k, s in summary.items() if k.endswith("/concurrent")]
    cap = sum(s["frames_captured"] for s in conc)
    sent = sum(s["frames_sent"] for s in conc)
    lines += ["", f"Back pressure: the concurrent agent captured {cap} frames and sent {sent} "
              f"to the model ({100 * (1 - sent / cap):.1f}% dropped).", ""]
    return "\n".join(lines)


def fmt(x):
    return "-" if x is None else f"{x:.2f} s"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    asyncio.run(main(2 if args.quick else args.trials, Path(args.out)))
