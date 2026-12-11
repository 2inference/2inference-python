from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Any, TypedDict, Unpack

import httpx2

from ._protocol import checked


class RequestOptions(TypedDict, total=False):
    params: dict[str, Any]
    headers: dict[str, str]
    json: object
    content: bytes | str
    data: dict[str, Any]
    files: dict[str, Any]
    timeout: float | httpx2.Timeout


def validate(path: str, options: RequestOptions) -> None:
    # Never attach the client's credentials to an absolute or network URL.
    if not path.startswith("/") or path.startswith("//") or "\\" in path:
        raise ValueError("Expected an API path starting with a single slash")
    if options.keys() - RequestOptions.__annotations__.keys():
        raise TypeError("Unsupported request option")
    if sum(k in options for k in ("json", "content", "files")) > 1 or (
        "data" in options and ("json" in options or "content" in options)
    ):
        raise ValueError("Choose one of JSON, content or form data")


class Transport:
    def __init__(self, http: httpx2.Client):
        self._http = http

    def close(self) -> None:
        self._http.close()

    def request(
        self, method: str, path: str, **options: Unpack[RequestOptions]
    ) -> httpx2.Response:
        """Send an authenticated request and read the complete response."""
        validate(path, options)
        return checked(self._http.request(method, path, **options))

    @contextmanager
    def stream(
        self, method: str, path: str, **options: Unpack[RequestOptions]
    ) -> Iterator[httpx2.Response]:
        """Stream response bytes without buffering a successful response."""
        validate(path, options)
        with self._http.stream(method, path, **options) as response:
            if not response.is_success:
                response.read()
                checked(response)
            yield response


class AsyncTransport:
    def __init__(self, http: httpx2.AsyncClient):
        self._http = http

    async def close(self) -> None:
        await self._http.aclose()

    async def request(
        self, method: str, path: str, **options: Unpack[RequestOptions]
    ) -> httpx2.Response:
        """Send an authenticated request and read the complete response."""
        validate(path, options)
        return checked(await self._http.request(method, path, **options))

    @asynccontextmanager
    async def stream(
        self, method: str, path: str, **options: Unpack[RequestOptions]
    ) -> AsyncIterator[httpx2.Response]:
        """Stream response bytes without buffering a successful response."""
        validate(path, options)
        async with self._http.stream(method, path, **options) as response:
            if not response.is_success:
                await response.aread()
                checked(response)
            yield response
