# Benchmark results (simulated desktop)

Model: TTFT 0.45 s +- 0.08, 150 tok/s. Speech: 0.22 s/word, final transcript 0.5 s after the last word. Capture 15 ms/frame at 30 FPS.

Latency = last spoken word to correct click.

| Scenario | Agent | Success | Median latency | p90 | < 1 s | Wrong clicks | Model calls/trial | Cancelled calls |
|---|---|---|---|---|---|---|---|---|
| Click a named button on a still screen | sequential | 8/8 | 1.03 s | 1.11 s | 2/8 | 0 | 1 | 0 |
| Click a named button on a still screen | concurrent | 8/8 | 0.83 s | 0.91 s | 8/8 | 0 | 1 | 0 |
| The target button moves while the model is thinking | sequential | 1/8 | 0.89 s | 0.89 s | 1/8 | 7 | 1 | 0 |
| The target button moves while the model is thinking | concurrent | 8/8 | 0.83 s | 1.35 s | 6/8 | 0 | 1.25 | 2 |
| User changes the instruction mid-sentence, after a pause | sequential | 8/8 | 1.03 s | 1.10 s | 3/8 | 0 | 1 | 0 |
| User changes the instruction mid-sentence, after a pause | concurrent | 8/8 | 0.88 s | 0.93 s | 8/8 | 0 | 2 | 8 |
| User corrects the instruction while the agent is working | sequential | 8/8 | 1.07 s | 1.13 s | 2/8 | 8 | 2 | 0 |
| User corrects the instruction while the agent is working | concurrent | 8/8 | 0.88 s | 0.93 s | 8/8 | 0 | 2 | 8 |
| Open settings (2 s load), then click save | sequential | 4/4 | 4.04 s | 4.14 s | 0/4 | 0 | 5 | 0 |
| Open settings (2 s load), then click save | concurrent | 4/4 | 3.50 s | 3.61 s | 0/4 | 0 | 3 | 0 |

## Ablation (static scenario, concurrent agent)

| Configuration | Median latency | p90 |
|---|---|---|
| all techniques | 0.83 s | 0.90 s |
| no speculative start on partial speech | 0.98 s | 1.05 s |
| no streamed execution (wait for full reply) | 0.86 s | 0.93 s |

Back pressure: the concurrent agent captured 3136 frames and sent 62 to the model (98.0% dropped).
