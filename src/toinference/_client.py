from __future__ import annotations

from typing import Self

import httpx2

from ._asr import ASR, AsyncASR
from ._protocol import ProtocolError, settings
from ._transport import AsyncTransport, Transport


class ToInference:
    """Synchronous client for the 2inference API."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = "https://api.2inference.com",
        end_user_id: str | None = None,
        timeout: float | httpx2.Timeout = 3600,
        transport: httpx2.BaseTransport | None = None,
    ):
        http = httpx2.Client(
            base_url=base_url,
            timeout=timeout,
            transport=transport,
            headers=settings(api_key, end_user_id),
        )
        self._transport = Transport(http)
        self.request = self._transport.request
        self.stream = self._transport.stream
        self.asr = ASR(self._transport)

        # Compatibility with the 0.1 API.
        self.transcribe = self.asr.transcribe
        self.enqueue = self.asr.jobs.create
        self.job = self.asr.jobs.retrieve
        self.audio = self.asr.transcribe_openai

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._transport.close()

    def health(self) -> bool:
        response = self.request("GET", "/health", timeout=10)
        if response.status_code != 204:
            raise ProtocolError("Expected HTTP 204 from the health endpoint")
        return True


class AsyncToInference:
    """Asynchronous client for the 2inference API."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = "https://api.2inference.com",
        end_user_id: str | None = None,
        timeout: float | httpx2.Timeout = 3600,
        transport: httpx2.AsyncBaseTransport | None = None,
    ):
        http = httpx2.AsyncClient(
            base_url=base_url,
            timeout=timeout,
            transport=transport,
            headers=settings(api_key, end_user_id),
        )
        self._transport = AsyncTransport(http)
        self.request = self._transport.request
        self.stream = self._transport.stream
        self.asr = AsyncASR(self._transport)

        # Compatibility with the 0.1 API.
        self.transcribe = self.asr.transcribe
        self.enqueue = self.asr.jobs.create
        self.job = self.asr.jobs.retrieve
        self.audio = self.asr.transcribe_openai

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def close(self) -> None:
        await self._transport.close()

    async def health(self) -> bool:
        response = await self.request("GET", "/health", timeout=10)
        if response.status_code != 204:
            raise ProtocolError("Expected HTTP 204 from the health endpoint")
        return True
