from __future__ import annotations

from collections.abc import AsyncGenerator, Generator
from typing import Literal, overload
from uuid import UUID

from ._asr_protocol import Decoder, Event, audio_options, native_options, poll_path
from ._protocol import FileInput, Payload, ProtocolError, payload, upload
from ._transport import AsyncTransport, Transport


class _Resource:
    def __init__(self, http: Transport):
        self._http = http

    def _post(self, path: str, file: FileInput, data: dict[str, str]) -> Payload:
        with upload(file, fallback_name="audio") as files:
            return payload(self._http.request("POST", path, data=data, files=files))


class Jobs(_Resource):
    def retrieve(self, request_id: str | UUID, wait_seconds: int = 0) -> Payload:
        path = poll_path(request_id, wait_seconds)
        return payload(
            self._http.request("GET", path, params={"wait_seconds": wait_seconds})
        )

    def create(self, file: FileInput, *, word_timestamps: bool = False) -> Payload:
        return self._post(
            "/v1/jobs", file, {"word_timestamps": str(word_timestamps).lower()}
        )


class ASR(_Resource):
    """Speech recognition, including streaming and queued jobs."""

    def __init__(self, http: Transport):
        super().__init__(http)
        self.jobs = Jobs(http)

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
    def transcribe_openai(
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
    def transcribe_openai(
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
    def transcribe_openai(
        self,
        file: FileInput,
        *,
        model: str = "gigaam-v4",
        language: str | None = None,
        response_format: str | None = None,
        temperature: float | None = None,
        stream: bool,
    ) -> Payload | Generator[Event, None, None]: ...

    def transcribe_openai(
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

    def _stream(
        self, path: str, file: FileInput, data: dict[str, str]
    ) -> Generator[Event, None, None]:
        with (
            upload(file, fallback_name="audio") as files,
            self._http.stream("POST", path, data=data, files=files) as response,
        ):
            if response.status_code == 202:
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


class _AsyncResource:
    def __init__(self, http: AsyncTransport):
        self._http = http

    async def _post(self, path: str, file: FileInput, data: dict[str, str]) -> Payload:
        with upload(file, fallback_name="audio") as files:
            return payload(
                await self._http.request("POST", path, data=data, files=files)
            )


class AsyncJobs(_AsyncResource):
    async def retrieve(self, request_id: str | UUID, wait_seconds: int = 0) -> Payload:
        path = poll_path(request_id, wait_seconds)
        return payload(
            await self._http.request("GET", path, params={"wait_seconds": wait_seconds})
        )

    async def create(
        self, file: FileInput, *, word_timestamps: bool = False
    ) -> Payload:
        return await self._post(
            "/v1/jobs", file, {"word_timestamps": str(word_timestamps).lower()}
        )


class AsyncASR(_AsyncResource):
    """Speech recognition, including streaming and queued jobs."""

    def __init__(self, http: AsyncTransport):
        super().__init__(http)
        self.jobs = AsyncJobs(http)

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
    async def transcribe_openai(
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
    async def transcribe_openai(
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
    async def transcribe_openai(
        self,
        file: FileInput,
        *,
        model: str = "gigaam-v4",
        language: str | None = None,
        response_format: str | None = None,
        temperature: float | None = None,
        stream: bool,
    ) -> Payload | AsyncGenerator[Event, None]: ...

    async def transcribe_openai(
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

    async def _stream(
        self, path: str, file: FileInput, data: dict[str, str]
    ) -> AsyncGenerator[Event, None]:
        with upload(file, fallback_name="audio") as files:
            async with self._http.stream(
                "POST", path, data=data, files=files
            ) as response:
                if response.status_code == 202:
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
