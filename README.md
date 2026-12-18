# Real-time computer-use agent

A computer-use agent that watches the screen, listens to your voice and acts, built for the Scogo AI challenge. It does not run the usual *screenshot → model → wait → act → repeat* loop. Perception, listening, inference and execution run as four concurrent loops, and none of them waits for another.

**Result (simulated desktop, same model latency for both agents):** the median time from your last spoken word to the correct click falls from **1.03 s to 0.83 s**. All 8 static trials finish **under 1 s** with the concurrent agent, against 2 of 8 for the sequential loop. When the UI moves mid-thought, the concurrent agent succeeds **8/8 with 0 wrong clicks**, and the sequential loop succeeds 1/8 with 7 misclicks. Full table below.

## Architecture

```
          ┌──────────── shared state ────────────┐
observe() │ latest frame (overwritten, never      │  30 FPS capture, cheap thumbnail diff
          │ queued) · frame the model last saw    │
listen()  │ instruction text + version number     │  streaming STT, partial + final
infer()   │ in-flight call (cancellable)          │  starts a call only when something changed
execute() │ action queue, each tagged with the    │  runs each action the moment its line arrives
          │ frame + instruction version it used   │
          └───────────────────────────────────────┘
```

| Loop | File | What it does |
|---|---|---|
| observe | `agent/pipeline.py` | Grabs frames with `mss`, keeps only the newest, and compares 160×90 greyscale thumbnails to decide whether the screen *meaningfully* changed |
| listen | `agent/pipeline.py`, `agent/stt.py` | Streams Vosk partial transcripts. Each change of wording bumps a version, which cancels any in-flight call |
| infer | `agent/pipeline.py`, `agent/providers.py` | Starts a call when the instruction is ready or the screen changed since the model last looked. Streams the reply |
| execute | `agent/pipeline.py`, `agent/executor.py` | Parses each complete JSON line and validates it against the newest frame before acting |

## Answers to the four hard problems

**1. Screen at 30 FPS, model at 2 FPS (back pressure).** Frames are never queued. The observe loop overwrites a single "latest" reference, and the model always gets the newest frame when it is ready for one. Every frame in between is dropped on purpose. In the benchmark, 3,136 frames were captured and 62 sent to the model (98% dropped). Bursts of change are merged into one call, because a new call starts only after the current plan has finished and the screen has settled for 100 ms.

**2. The UI changes while the model is generating coordinates.** Every action carries the frame it was planned on. Before a click, the executor compares a 56×56 px patch around the target in that frame with the same patch in the newest frame (`stale_reason` in `agent/executor.py`). If the patch changed, the click and the rest of that plan are dropped, the in-flight call is cancelled, and a re-plan starts on a fresh frame. Changes elsewhere on the screen don't block the click. The prompt also tells the model to stop after any action that changes the screen, so it never guesses where a menu item will appear.

**3. The instruction changes mid-sentence.** The instruction has a version number that goes up whenever the words change.
- Once a partial transcript has been stable for 350 ms, the agent starts a call **speculatively**, before the speech recogniser marks it final.
- Actions planned on a partial transcript are **held** until the sentence is final. If the words change first, the call is cancelled and its actions are discarded. Speculation saves time but can never click on half a sentence.
- A new utterance while a task is running ("no, the blue one") is appended to the current instruction, so the model sees the correction in context.

**4. Staying aware without burning credits.** Calls are event-driven, not polled. A call happens only when the instruction changes, the screen changes since the model last looked, or a plan was invalidated. After `{"op":"done"}` the agent goes idle and makes no calls until you speak again. If the model replies `wait` (still loading), the agent backs off exponentially. Hard limits: at least 200 ms between calls and at most 60 calls per minute. Images are downscaled to 1,024 px wide JPEG before sending. In the multi-step test (open settings, wait for a 2 s load, click save) the concurrent agent used **3 calls against 5** for the sequential loop.

Other latency levers: one long-lived HTTPS client per provider plus a warm-up call at start (no TLS handshake on the first instruction), a fixed system prompt placed first so providers with prefix caching can reuse it, minimal reasoning (`thinking_budget=0` on Gemini), and a one-JSON-per-line action format that can be executed before the reply ends.

## Benchmark

`python -m bench.benchmark` runs both agents against a simulated desktop (`bench/sim.py`). Both use **the same** simulated model, speech and capture timings. All agent code runs for real in real time: change detection, JPEG encoding, parsing, scheduling and staleness checks. Latency is measured from the user's **last spoken word** to the **correct click**, which is the delay a user actually feels.

Simulation assumptions: model time-to-first-token 0.45 s ± 0.08 at 150 tokens/s. Speech at 0.22 s per word, with the recogniser finalising 0.5 s after the last word. Capture costs 15 ms per frame. The sequential loop waits 0.25 s after acting.

| Scenario | Agent | Success | Median latency | p90 | < 1 s | Wrong clicks | Model calls/trial | Cancelled calls |
|---|---|---|---|---|---|---|---|---|
| Click a named button on a still screen | sequential | 8/8 | 1.03 s | 1.11 s | 2/8 | 0 | 1 | 0 |
| | **concurrent** | 8/8 | **0.83 s** | 0.91 s | **8/8** | 0 | 1 | 0 |
| Target button moves while the model is thinking | sequential | 1/8 | 0.89 s | 0.89 s | 1/8 | **7** | 1 | 0 |
| | **concurrent** | **8/8** | 0.83 s | 1.35 s | 6/8 | **0** | 1.25 | 2 |
| User changes the instruction mid-sentence, after a pause | sequential | 8/8 | 1.03 s | 1.10 s | 3/8 | 0 | 1 | 0 |
| | **concurrent** | 8/8 | **0.88 s** | 0.93 s | **8/8** | 0 | 2 | 8 |
| User corrects the instruction while the agent is working | sequential | 8/8 | 1.07 s | 1.13 s | 2/8 | **8** | 2 | 0 |
| | **concurrent** | 8/8 | **0.88 s** | 0.93 s | **8/8** | **0** | 2 | 8 |
| Open settings (2 s load), then click save | sequential | 4/4 | 4.04 s | 4.14 s | 0/4 | 0 | 5 | 0 |
| | **concurrent** | 4/4 | **3.50 s** | 3.61 s | 0/4 | 0 | **3** | 0 |

In the multi-step row, 2 s of each latency is the app loading, so the agent's own overhead is about 1.5 s concurrent against 2.0 s sequential.

**Ablation** (static scenario, concurrent agent, one technique switched off at a time):

| Configuration | Median latency | p90 |
|---|---|---|
| All techniques | 0.83 s | 0.90 s |
| No speculative start on partial speech | 0.98 s | 1.05 s |
| No streamed execution (wait for full reply) | 0.86 s | 0.93 s |

### What the numbers do and don't show

- **Speculative start on partial speech is the biggest single gain** for one-click tasks (about 150 ms). Streaming execution adds only about 30 ms here, because the replies are two short lines. It matters more for longer plans, or for models that write anything before the first action.
- The biggest differences are in **correctness**, not speed: the sequential loop clicks on stale coordinates (7 misses out of 8) and carries out instructions the user already took back (8 wrong clicks).
- Speculation has a cost: in the two correction scenarios, every trial wasted one cancelled call. That's the trade made for lower latency.
- **This is a simulation.** With a real API, time-to-first-token varies a lot by provider and load, often 0.3–1.5 s. Under 1 s end to end is only reachable with a fast multimodal model. `bench/bench_real.py` measures your actual provider (see below). Real UIs also animate, so the change threshold and the 100 ms settle time may need tuning.
- The challenge suggests WebRTC for streaming. This prototype runs on the same machine as the screen, so it captures locally, which is faster than any network stream. WebRTC would matter if the agent ran on a server and the screen were remote. Then the same latest-frame design applies to the incoming video track.

Raw per-trial data is in `results/results.json`.

### Real model (Gemini 3.5 Flash Lite, free tier, from Pakistan)

`bench/bench_real.py` sent the same screenshot and instruction ("click the Windows Start button on the taskbar") 6 times per image size, on a home connection in Islamabad.

| Screenshot sent | Size | Valid replies | First action, median | Fastest | Slowest | First call |
|---|---|---|---|---|---|---|
| Downscaled to 1,024 px | 53 KB | 6/6 | **2.29 s** | 1.30 s | 6.26 s | 6.93 s |
| Full resolution | 165 KB | 6/6 | 12.87 s | 1.67 s | 19.57 s | 8.81 s |

What this shows:
- **On this setup the model is the bottleneck, not the pipeline.** The agent's own overhead (capture, diff, encode, parse, staleness check) is tens of milliseconds. The fastest real call took 1.3 s, so under 1 s end to end is not reachable with this model and connection. It would need a faster provider, a region closer to the API, or a local model.
- **Downscaling matters a lot under load.** The 1,024 px image was about 3× smaller and had a much lower median. Part of the full-resolution slowdown is probably free-tier throttling, since the calls were made back to back, so treat the gap as indicative rather than exact.
- **Latency varies widely on a free tier** (1.3–6.3 s for identical requests). This is why the agent tags each action with the frame it was planned on and re-checks the screen before acting. With a model this slow and jittery, the screen will often have changed.
- **Model output is imperfect.** On the first attempt the model ignored the 0–1 coordinate format and answered in its native 0–1000 scale, so the prompt now uses 0–1000. One full-resolution reply also contained malformed JSON. The parser rejects lines like that instead of guessing a click position.
- **The agent can see itself.** With the terminal in view, the model sometimes "typed" the instruction into the terminal instead of acting on the screen. A production agent should hide its own window or mask it out of the screenshot.

## Run it

Requires Python 3.10+ on Windows (macOS and Linux should also work).

```powershell
pip install -r requirements.txt
python -m pytest -q                       # 10 tests
python -m bench.benchmark --quick         # 2 trials per scenario, about 1.5 min
```

On your real screen (start with `--dry-run`, which prints actions instead of performing them):

```powershell
$env:GEMINI_API_KEY="your-key"            # or GROQ_API_KEY / OPENAI_API_KEY
python run_agent.py --provider gemini --dry-run
python run_agent.py --provider gemini                                  # type instructions
python run_agent.py --provider gemini --vosk models\vosk-model-small-en-us-0.15   # speak them
python run_agent.py --provider gemini --mode sequential                # the baseline, for comparison
python -m bench.bench_real --provider gemini --instruction "click the Start button"
```

Model names come from `GEMINI_MODEL`, `GROQ_MODEL` and `OPENAI_MODEL`. Providers rename models often, so set these to a current fast vision model. Download a Vosk model from <https://alphacephei.com/vosk/models>. **To abort, move the mouse into a screen corner** (pyautogui fail-safe) or press Ctrl+C. Each run writes an event log with timestamps to `session_log.jsonl`.

## Layout

```
agent/      config, frames, intent, commands, prompt, providers, executor, stt,
            pipeline (concurrent agent), baseline (sequential agent)
bench/      sim.py (simulated desktop/voice/model), benchmark.py, bench_real.py
tests/      unit + end-to-end tests
results/    benchmark output
run_agent.py
```

## Limitations and next steps

- Clicks are planned from one screenshot. There's no element detection or accessibility-tree grounding, so small targets depend on the model's coordinate accuracy.
- Vosk is fast and offline but less accurate than cloud speech-to-text. A streaming cloud STT (e.g. Deepgram) would also emit partials sooner.
- The staleness check compares pixels. It would miss a different element appearing with exactly the same look at the same spot.
- Real-model latency (median 2.3 s here) dominates everything else. The next step is a faster provider (e.g. Groq) or a local vision model, measured with `bench_real.py`.
- Mask the agent's own window out of the screenshot.
- End the utterance with a voice-activity detector instead of waiting for the recogniser's final transcript.
