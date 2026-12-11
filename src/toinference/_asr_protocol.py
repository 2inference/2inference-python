from __future__ import annotations

import json
from typing import TypedDict
from uuid import UUID

from ._protocol import Payload, ProtocolError


class Event(TypedDict):
    event: str
    data: Payload


def poll_path(request_id: str | UUID, wait_seconds: int) -> str:
    if type(wait_seconds) is not int or not 0 <= wait_seconds <= 30:
        raise ValueError("wait_seconds must be an integer from 0 to 30")
    return f"/v1/jobs/{UUID(str(request_id))}"


def native_options(stream: bool, words: bool, fallback: bool) -> dict[str, str]:
    return {
        "output": "sse" if stream else "json",
        "word_timestamps": str(words).lower(),
        "allow_queue_fallback": str(fallback).lower(),
    }


def audio_options(
    model: str,
    stream: bool,
    language: str | None,
    response_format: str | None,
    temperature: float | None,
) -> dict[str, str]:
    data = {"model": model, "stream": str(stream).lower()}
    if language is not None:
        data["language"] = language
    if response_format is not None:
        data["response_format"] = response_format
    if temperature is not None:
        data["temperature"] = str(temperature)
    return data


class Decoder:
    """Decode named native events and data-only OpenAI-compatible events."""

    def __init__(self):
        self.name = ""
        self.lines: list[str] = []
        self.done = False

    def feed(self, line: str) -> Event | None:
        if line:
            field, _, value = line.partition(":")
            if field == "event":
                self.name = value.removeprefix(" ")
            elif field == "data":
                self.lines.append(value.removeprefix(" "))
            return None
        name, self.name = self.name, ""
        if not self.lines:
            return None
        raw = "\n".join(self.lines)
        self.lines.clear()
        if raw == "[DONE]":
            self.done = True
            return None
        try:
            item = json.loads(raw)
        except ValueError as exc:
            raise ProtocolError("Malformed SSE JSON") from exc
        if not isinstance(item, dict):
            raise ProtocolError("Expected an SSE JSON object")
        name = name or item.get("type", "message")
        self.done = name in ("error", "final", "transcript.text.done")
        return {"event": name, "data": item}
