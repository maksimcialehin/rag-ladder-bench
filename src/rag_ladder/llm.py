"""OpenAI-compatible chat client (llama-server or any API) that counts tokens."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0

    def add(self, other: Usage) -> None:
        self.calls += other.calls
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.seconds += other.seconds


@dataclass
class Reply:
    content: str
    tool_calls: list[dict[str, str]] = field(default_factory=list)  # id, name, arguments
    usage: Usage = field(default_factory=Usage)


class LLM:
    def __init__(self, base_url: str | None = None, model: str | None = None) -> None:
        self.base_url = base_url or os.environ.get("LADDER_BASE_URL", "http://127.0.0.1:8082/v1")
        self.model = model or os.environ.get("LADDER_MODEL", "local")
        key = os.environ.get("LADDER_API_KEY", "no-key")
        self._client = OpenAI(base_url=self.base_url, api_key=key, timeout=600)

    def chat(self, messages: list[dict[str, Any]], tools: list[dict] | None = None) -> Reply:
        t0 = time.perf_counter()
        r = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0,
            seed=0,
            max_tokens=1024,
            **({"tools": tools} if tools else {}),
        )
        msg = r.choices[0].message
        return Reply(
            content=msg.content or "",
            tool_calls=[
                {"id": c.id, "name": c.function.name, "arguments": c.function.arguments or "{}"}
                for c in msg.tool_calls or []
            ],
            usage=Usage(
                1, r.usage.prompt_tokens, r.usage.completion_tokens, time.perf_counter() - t0
            ),
        )
