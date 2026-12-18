"""Model providers. Every provider streams text.

All of them keep one long-lived client (so the HTTPS connection is reused
between calls) and put the fixed system prompt first (so providers that do
prefix caching can reuse it). `warmup()` opens the connection before the user
says anything, so the first real call does not pay the TLS handshake.

Model names change often; override them with the env vars below.
"""
from __future__ import annotations

import base64
import os
from dataclasses import dataclass
from typing import AsyncIterator, Protocol

from .prompt import SYSTEM_PROMPT, user_message


@dataclass
class InferenceRequest:
    jpeg: bytes
    intent: str
    history: list[str]
    frame: object = None  # the Frame; only the simulator looks at it


class Provider(Protocol):
    name: str

    async def warmup(self) -> None: ...

    def stream(self, req: InferenceRequest) -> AsyncIterator[str]: ...


class OpenAICompatProvider:
    """OpenAI, Groq, or any OpenAI-compatible endpoint with vision."""

    def __init__(self, model: str, api_key: str, base_url: str | None = None,
                 max_tokens: int = 200, name: str = "openai"):
        from openai import AsyncOpenAI

        self.name = name
        self.model = model
        self.max_tokens = max_tokens
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)

    async def warmup(self) -> None:
        await self.client.chat.completions.create(
            model=self.model, max_tokens=1,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": "ok"}])

    async def stream(self, req: InferenceRequest) -> AsyncIterator[str]:
        b64 = base64.b64encode(req.jpeg).decode()
        stream = await self.client.chat.completions.create(
            model=self.model, stream=True, temperature=0, max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "text", "text": user_message(req.intent, req.history)},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ]},
            ])
        async for event in stream:
            if event.choices and event.choices[0].delta.content:
                yield event.choices[0].delta.content


class GeminiProvider:
    def __init__(self, model: str, api_key: str, max_tokens: int = 200):
        from google import genai
        from google.genai import types

        self.name = "gemini"
        self.model = model
        self.types = types
        self.client = genai.Client(api_key=api_key)
        budget = os.getenv("GEMINI_THINKING_BUDGET", "none")  # newer models reject 0
        thinking = None if budget.lower() == "none" else types.ThinkingConfig(thinking_budget=int(budget))
        self.config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT, temperature=0,
            max_output_tokens=max_tokens, thinking_config=thinking)

    async def warmup(self) -> None:
        await self.client.aio.models.generate_content(
            model=self.model, contents="ok", config=self.config)

    async def stream(self, req: InferenceRequest) -> AsyncIterator[str]:
        parts = [self.types.Part.from_bytes(data=req.jpeg, mime_type="image/jpeg"),
                 user_message(req.intent, req.history)]
        stream = await self.client.aio.models.generate_content_stream(
            model=self.model, contents=parts, config=self.config)
        async for chunk in stream:
            if chunk.text:
                yield chunk.text


def make_provider(name: str, max_tokens: int = 200) -> Provider:
    name = name.lower()
    if name == "gemini":
        return GeminiProvider(os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
                              os.environ["GEMINI_API_KEY"], max_tokens)
    if name == "groq":
        return OpenAICompatProvider(
            os.getenv("GROQ_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct"),
            os.environ["GROQ_API_KEY"], "https://api.groq.com/openai/v1", max_tokens, "groq")
    if name == "openai":
        return OpenAICompatProvider(os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                                    os.environ["OPENAI_API_KEY"], None, max_tokens, "openai")
    raise ValueError(f"unknown provider {name!r} (use gemini, groq or openai)")
