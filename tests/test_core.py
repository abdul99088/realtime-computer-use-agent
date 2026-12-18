import asyncio
import time

import numpy as np

from agent.commands import Command, StreamParser, parse_line
from agent.config import AgentConfig
from agent.executor import stale_reason
from agent.frames import change_fraction, encode_jpeg, make_frame
from agent.intent import IntentState


def frame(px):
    return make_frame(px, (160, 90))


def blank():
    return np.full((720, 1280, 3), 235, np.uint8)


def test_parser_handles_lines_split_across_chunks():
    p = StreamParser()
    out = []
    for chunk in ['{"op":"cli', 'ck","x":500,', '"y":250}\n{"op":', '"done"}']:
        out += p.feed(chunk)
    assert out == [{"op": "click", "x": 0.5, "y": 0.25}]   # first line emitted before the reply ends
    assert p.flush() == [{"op": "done"}]


def test_parser_rejects_bad_lines():
    assert parse_line("```json") is None
    assert parse_line("Sure! I will click it.") is None
    assert parse_line('{"op":"click","x":1.7,"y":0.2}') is None       # ambiguous scale
    assert parse_line('{"op":"click","x":0.16,"y":9.68}') is None     # seen from a real model
    assert parse_line('{"op":"click","x":1200,"y":5}') is None        # off screen
    assert parse_line('{"op":"rm -rf"}') is None
    assert parse_line('{"op":"type"}') is None
    assert parse_line('{"op":"hotkey","keys":["ctrl","s"]}') == {"op": "hotkey", "keys": ["ctrl", "s"]}


def test_parser_accepts_0_1000_scale_and_fractions():
    assert parse_line('{"op":"click","x":18,"y":971}') == {"op": "click", "x": 0.018, "y": 0.971}
    assert parse_line('{"op":"click","x":18.0,"y":971.0}') == {"op": "click", "x": 0.018, "y": 0.971}
    assert parse_line('{"op":"click","x":0.42,"y":0.9}') == {"op": "click", "x": 0.42, "y": 0.9}


def test_intent_version_only_changes_when_words_change():
    s = IntentState()
    a, changed = s.update("click the red button", False)
    assert changed and a.version == 1
    b, changed = s.update("click the red button", True)      # partial -> final, same words
    assert not changed and b.version == 1 and b.final
    c, changed = s.update("click the red button no the blue one", False)
    assert changed and c.version == 2


def test_change_detection_ignores_identical_frames_and_sees_new_button():
    a = frame(blank())
    px = blank()
    px[100:160, 100:250] = (220, 50, 50)
    b = frame(px)
    assert change_fraction(a, frame(blank()), 12) == 0.0
    assert change_fraction(a, b, 12) > AgentConfig().change_threshold


def test_click_is_stale_when_target_moved():
    cfg = AgentConfig()
    before = blank()
    before[100:160, 100:250] = (220, 50, 50)
    after = blank()
    after[400:460, 700:850] = (220, 50, 50)
    f0, f1 = frame(before), frame(after)
    cmd = Command(op="click", args={"x": 175 / 1280, "y": 130 / 720}, gen=1, intent_version=1, frame=f0)
    assert stale_reason(cmd, f0, 1, cfg) is None
    assert stale_reason(cmd, f1, 1, cfg) == "target_moved"
    assert stale_reason(cmd, f0, 2, cfg) == "intent_changed"
    assert stale_reason(cmd, f0, 1, cfg, now=time.monotonic() + 10) == "too_old"


def test_click_not_stale_when_unrelated_part_of_screen_changes():
    cfg = AgentConfig()
    before = blank()
    before[100:160, 100:250] = (220, 50, 50)
    after = before.copy()
    after[600:700, 1000:1200] = (0, 0, 0)
    cmd = Command(op="click", args={"x": 175 / 1280, "y": 130 / 720}, gen=1, intent_version=1,
                  frame=frame(before))
    assert stale_reason(cmd, frame(after), 1, cfg) is None


def test_jpeg_is_downscaled():
    jpeg = encode_jpeg(frame(np.zeros((1440, 2560, 3), np.uint8)), 1024, 60)
    from io import BytesIO
    from PIL import Image
    assert Image.open(BytesIO(jpeg)).size == (1024, 576)


def test_concurrent_agent_clicks_the_right_button_end_to_end():
    from bench.benchmark import trial
    r = asyncio.run(trial("concurrent", "static", 7, AgentConfig()))
    assert r["success"] and r["wrong_clicks"] == 0


def test_concurrent_agent_survives_a_moving_target():
    from bench.benchmark import trial
    r = asyncio.run(trial("concurrent", "moving", 1000, AgentConfig()))
    assert r["success"] and r["wrong_clicks"] == 0


def test_failing_model_is_not_retried_forever():
    from agent.pipeline import ConcurrentAgent
    from bench import sim

    class Broken:
        name = "broken"

        async def warmup(self):
            pass

        async def stream(self, req):
            raise RuntimeError("404 model retired")
            yield ""

    async def go():
        screen = sim.SimScreen({"red": (100, 100, 250, 160)})
        agent = ConcurrentAgent(screen, sim.SpeechSource([(0.0, "click the red button")]),
                                Broken(), sim.SimActuator(screen))
        runner = asyncio.create_task(agent.run())
        for i in range(60):          # 6 s of a constantly changing screen
            await asyncio.sleep(0.1)
            screen.move("red", (100 + (i % 2) * 300, 100, 250 + (i % 2) * 300, 160))
        agent.stop()
        await runner
        return agent.stats["model_calls"]

    assert asyncio.run(go()) <= 3
