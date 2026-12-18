"""Measure a REAL model on your machine (needs an API key).

Takes one screenshot of your screen (or --image), then times N calls:
  - time to the first complete action line (what the concurrent agent waits for)
  - time to the full reply (what the sequential loop waits for)
  - with the image downscaled to 1024 px vs. sent at full resolution
The first call is reported separately because it includes connection setup.

    python -m bench.bench_real --provider gemini --instruction "click the Start button"
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time

import numpy as np
from PIL import Image

from agent.commands import StreamParser
from agent.frames import ScreenSource, encode_jpeg, make_frame
from agent.providers import InferenceRequest, make_provider


async def one_call(provider, jpeg: bytes, instruction: str) -> dict:
    parser, first, text = StreamParser(), None, ""
    t0 = time.monotonic()
    async for chunk in provider.stream(InferenceRequest(jpeg=jpeg, intent=instruction, history=[])):
        text += chunk
        if first is None and parser.feed(chunk):
            first = time.monotonic() - t0
    full = time.monotonic() - t0
    if first is None and parser.flush():
        first = full
    return {"first_action_s": first, "full_reply_s": full, "reply": text.strip()}


async def main(args) -> None:
    if args.image:
        f = make_frame(np.asarray(Image.open(args.image).convert("RGB")), (160, 90))
    else:
        f = ScreenSource().grab()
    provider = make_provider(args.provider)
    results = {}
    for label, width in (("1024px", 1024), ("full", f.size[0])):
        jpeg = encode_jpeg(f, width, 60)
        runs = [await one_call(provider, jpeg, args.instruction) for _ in range(args.n)]
        cold, warm = runs[0], runs[1:]
        valid = sum(1 for r in runs if r["first_action_s"] is not None)
        results[label] = {
            "image_kb": round(len(jpeg) / 1024, 1),
            "replies_with_valid_action": f"{valid}/{len(runs)}",
            "warm_first_action_min_s": min(r["first_action_s"] or r["full_reply_s"] for r in warm),
            "warm_first_action_max_s": max(r["first_action_s"] or r["full_reply_s"] for r in warm),
            "cold_first_action_s": cold["first_action_s"],
            "warm_first_action_median_s": statistics.median(r["first_action_s"] or r["full_reply_s"] for r in warm),
            "warm_full_reply_median_s": statistics.median(r["full_reply_s"] for r in warm),
            "example_reply": warm[-1]["reply"],
        }
        print(label, json.dumps(results[label], indent=2))
    with open(args.out, "w") as fh:
        json.dump({"provider": args.provider, "instruction": args.instruction, "results": results}, fh, indent=2)
    print(f"saved to {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="gemini", choices=["gemini", "groq", "openai"])
    ap.add_argument("--instruction", default="click the Start button")
    ap.add_argument("--image", help="use this screenshot instead of capturing the screen")
    ap.add_argument("-n", type=int, default=6)
    ap.add_argument("--out", default="results/real_model.json")
    asyncio.run(main(ap.parse_args()))
