"""Instruction sources. Each yields (text, is_final) as the user speaks.

Vosk runs offline on the CPU and gives partial transcripts every few hundred
milliseconds, which is what lets the agent start thinking before the user has
finished the sentence. Download a small model from
https://alphacephei.com/vosk/models (e.g. vosk-model-small-en-us-0.15).
"""
from __future__ import annotations

import asyncio
import json
import sys
import threading
from typing import AsyncIterator


async def vosk_source(model_path: str, samplerate: int = 16000) -> AsyncIterator[tuple[str, bool]]:
    import sounddevice as sd
    from vosk import KaldiRecognizer, Model

    rec = KaldiRecognizer(Model(model_path), samplerate)
    loop = asyncio.get_running_loop()
    audio: asyncio.Queue[bytes] = asyncio.Queue()

    def callback(indata, frames, time_info, status):  # audio thread
        loop.call_soon_threadsafe(audio.put_nowait, bytes(indata))

    last_partial = ""
    with sd.RawInputStream(samplerate=samplerate, blocksize=1600, dtype="int16",
                           channels=1, callback=callback):
        print("Listening... speak an instruction.")
        while True:
            chunk = await audio.get()
            if rec.AcceptWaveform(chunk):
                text = json.loads(rec.Result()).get("text", "")
                last_partial = ""
                if text:
                    yield text, True
            else:
                partial = json.loads(rec.PartialResult()).get("partial", "")
                if partial and partial != last_partial:
                    last_partial = partial
                    yield partial, False


async def keyboard_source() -> AsyncIterator[tuple[str, bool]]:
    """Type instructions instead of speaking (each line is final)."""
    loop = asyncio.get_running_loop()
    lines: asyncio.Queue[str] = asyncio.Queue()

    def reader():
        for line in sys.stdin:
            loop.call_soon_threadsafe(lines.put_nowait, line.strip())

    threading.Thread(target=reader, daemon=True).start()
    print("Type an instruction and press Enter.")
    while True:
        line = await lines.get()
        if line:
            yield line, True
