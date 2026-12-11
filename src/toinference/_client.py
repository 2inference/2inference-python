from __future__ import annotations

from collections.abc import AsyncGenerator, Generator
from typing import Literal, Self, overload
from uuid import UUID

import httpx2

from ._protocol import (
    Decoder,
    Event,
    FileInput,
    Payload,
    ProtocolError,
    audio_options,
    checked,
    native_options,
    payload,
    poll_path,
    settings,
    upload,
)


class TwoInference:
    """Synchronous client for on-demand and queued speech recognition."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = "https://api.2inference.com",
        end_user_id: str | None = None,
        timeout: float | httpx2.Timeout = 3600,
        transport: httpx2.BaseTransport | None = None,
    ):
        self._http = httpx2.Client(
            base_url=base_url,
            timeout=timeout,
            transport=transport,
            headers=settings(api_key, end_user_id),
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    def health(self) -> bool:
        response = checked(self._http.get("/health", timeout=10))
        if response.status_code != 204:
            raise ProtocolError("Expected HTTP 204 from the health endpoint")
        return True

    def job(self, request_id: str | UUID, wait_seconds: int = 0) -> Payload:
        path = poll_path(request_id, wait_seconds)
        return payload(self._http.get(path, params={"wait_seconds": wait_seconds}))

    def enqueue(self, file: FileInput, *, word_timestamps: bool = False) -> Payload:
        return self._post(
            "/v1/jobs", file, {"word_timestamps": str(word_timestamps).lower()}
        )

    @overload
    def transcribe(
        self,
        file: FileInput,
        *,
        word_timestamps: bool = False,
        allow_queue_fallback: bool = False,
        stream: Literal[False] = False,
    ) -> Payload: ...

    @overload
    def transcribe(
        self,
        file: FileInput,
        *,
        word_timestamps: bool = False,
        allow_queue_fallback: bool = False,
        stream: Literal[True],
    ) -> Generator[Event, None, None]: ...

    @overload
    def transcribe(
        self,
        file: FileInput,
        *,
        word_timestamps: bool = False,
        allow_queue_fallback: bool = False,
        stream: bool,
    ) -> Payload | Generator[Event, None, None]: ...

    def transcribe(
        self,
        file: FileInput,
        *,
        word_timestamps: bool = False,
        allow_queue_fallback: bool = False,
        stream: bool = False,
    ) -> Payload | Generator[Event, None, None]:
        data = native_options(stream, word_timestamps, allow_queue_fallback)
        if stream:
            return self._stream("/v1/transcriptions", file, data)
        return self._post("/v1/transcriptions", file, data)

    @overload
    def audio(
        self,
        file: FileInput,
        *,
        model: str = "gigaam-v4",
        language: str | None = None,
        response_format: str | None = None,
        temperature: float | None = None,
        stream: Literal[False] = False,
    ) -> Payload: ...

    @overload
    def audio(
        self,
        file: FileInput,
        *,
        model: str = "gigaam-v4",
        language: str | None = None,
        response_format: str | None = None,
        temperature: float | None = None,
        stream: Literal[True],
    ) -> Generator[Event, None, None]: ...

    @overload
    def audio(
        self,
        file: FileInput,
        *,
        model: str = "gigaam-v4",
        language: str | None = None,
        response_format: str | None = None,
        temperature: float | None = None,
        stream: bool,
    ) -> Payload | Generator[Event, None, None]: ...

    def audio(
        self,
        file: FileInput,
        *,
        model: str = "gigaam-v4",
        language: str | None = None,
        response_format: str | None = None,
        temperature: float | None = None,
        stream: bool = False,
    ) -> Payload | Generator[Event, None, None]:
        data = audio_options(model, stream, language, response_format, temperature)
        if stream:
            return self._stream("/v1/audio/transcriptions", file, data)
        return self._post("/v1/audio/transcriptions", file, data)

    def _post(self, path: str, file: FileInput, data: dict[str, str]) -> Payload:
        with upload(file) as files:
            return payload(self._http.post(path, data=data, files=files))

    def _stream(
        self, path: str, file: FileInput, data: dict[str, str]
    ) -> Generator[Event, None, None]:
        with (
            upload(file) as files,
            self._http.stream("POST", path, data=data, files=files) as response,
        ):
            if not response.is_success or response.status_code == 202:
                response.read()
                yield {"event": "queued", "data": payload(response)}
                return
            if (
                response.headers.get("content-type", "").split(";")[0].strip().lower()
                != "text/event-stream"
            ):
                raise ProtocolError("Expected text/event-stream")
            decoder = Decoder()
            for line in response.iter_lines():
                event = decoder.feed(line)
                if event is not None:
                    yield event
                if decoder.done:
                    return
            raise ProtocolError("Missing terminal SSE event")


class AsyncTwoInference:
    """Asynchronous client for on-demand and queued speech recognition."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = "https://api.2inference.com",
        end_user_id: str | None = None,
        timeout: float | httpx2.Timeout = 3600,
        transport: httpx2.AsyncBaseTransport | None = None,
    ):
        self._http = httpx2.AsyncClient(
            base_url=base_url,
            timeout=timeout,
            transport=transport,
            headers=settings(api_key, end_user_id),
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def close(self) -> None:
        await self._http.aclose()

    async def health(self) -> bool:
        response = checked(await self._http.get("/health", timeout=10))
        if response.status_code != 204:
            raise ProtocolError("Expected HTTP 204 from the health endpoint")
        return True

    async def job(self, request_id: str | UUID, wait_seconds: int = 0) -> Payload:
        path = poll_path(request_id, wait_seconds)
        return payload(
            await self._http.get(path, params={"wait_seconds": wait_seconds})
        )

    async def enqueue(
        self, file: FileInput, *, word_timestamps: bool = False
    ) -> Payload:
        return await self._post(
            "/v1/jobs", file, {"word_timestamps": str(word_timestamps).lower()}
        )

    @overload
    async def transcribe(
        self,
        file: FileInput,
        *,
        word_timestamps: bool = False,
        allow_queue_fallback: bool = False,
        stream: Literal[False] = False,
    ) -> Payload: ...

    @overload
    async def transcribe(
        self,
        file: FileInput,
        *,
        word_timestamps: bool = False,
        allow_queue_fallback: bool = False,
        stream: Literal[True],
    ) -> AsyncGenerator[Event, None]: ...

    @overload
    async def transcribe(
        self,
        file: FileInput,
        *,
        word_timestamps: bool = False,
        allow_queue_fallback: bool = False,
        stream: bool,
    ) -> Payload | AsyncGenerator[Event, None]: ...

    async def transcribe(
        self,
        file: FileInput,
        *,
        word_timestamps: bool = False,
        allow_queue_fallback: bool = False,
        stream: bool = False,
    ) -> Payload | AsyncGenerator[Event, None]:
        data = native_options(stream, word_timestamps, allow_queue_fallback)
        if stream:
            return self._stream("/v1/transcriptions", file, data)
        return await self._post("/v1/transcriptions", file, data)

    @overload
    async def audio(
        self,
        file: FileInput,
        *,
        model: str = "gigaam-v4",
        language: str | None = None,
        response_format: str | None = None,
        temperature: float | None = None,
        stream: Literal[False] = False,
    ) -> Payload: ...

    @overload
    async def audio(
        self,
        file: FileInput,
        *,
        model: str = "gigaam-v4",
        language: str | None = None,
        response_format: str | None = None,
        temperature: float | None = None,
        stream: Literal[True],
    ) -> AsyncGenerator[Event, None]: ...

    @overload
    async def audio(
        self,
        file: FileInput,
        *,
        model: str = "gigaam-v4",
        language: str | None = None,
        response_format: str | None = None,
        temperature: float | None = None,
        stream: bool,
    ) -> Payload | AsyncGenerator[Event, None]: ...

    async def audio(
        self,
        file: FileInput,
        *,
        model: str = "gigaam-v4",
        language: str | None = None,
        response_format: str | None = None,
        temperature: float | None = None,
        stream: bool = False,
    ) -> Payload | AsyncGenerator[Event, None]:
        data = audio_options(model, stream, language, response_format, temperature)
        if stream:
            return self._stream("/v1/audio/transcriptions", file, data)
        return await self._post("/v1/audio/transcriptions", file, data)

    async def _post(self, path: str, file: FileInput, data: dict[str, str]) -> Payload:
        with upload(file) as files:
            return payload(await self._http.post(path, data=data, files=files))

    async def _stream(
        self, path: str, file: FileInput, data: dict[str, str]
    ) -> AsyncGenerator[Event, None]:
        with upload(file) as files:
            async with self._http.stream(
                "POST", path, data=data, files=files
            ) as response:
                if not response.is_success or response.status_code == 202:
                    await response.aread()
                    yield {"event": "queued", "data": payload(response)}
                    return
                if (
                    response.headers.get("content-type", "")
                    .split(";")[0]
                    .strip()
                    .lower()
                    != "text/event-stream"
                ):
                    raise ProtocolError("Expected text/event-stream")
                decoder = Decoder()
                async for line in response.aiter_lines():
                    event = decoder.feed(line)
                    if event is not None:
                        yield event
                    if decoder.done:
                        return
                raise ProtocolError("Missing terminal SSE event")
