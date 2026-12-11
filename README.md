# 2inference Python SDK

Use the 2inference speech API from synchronous or asynchronous Python 3.11+ applications. Both clients use HTTPX2 and expose the same methods.

## Install

While the first PyPI release is pending, install from GitHub:

```sh
uv add "2inference @ git+https://github.com/2inference/2inference-python.git@main"
```

After publication, install with `uv add 2inference` or `pip install 2inference`. Import the package as `toinference`.

## Transcribe a recording

Set `TWOINFERENCE_API_KEY` in your server environment or pass `api_key=` to the constructor. The SDK also accepts the existing `API_KEY` environment variable.

```python
from toinference import TwoInference

with TwoInference() as client:
    result = client.transcribe("speech.wav", word_timestamps=True)
    print(result["text"])
    for word in result["words"]:
        print(word["start"], word["end"], word["word"])
```

Files can be paths, bytes, or open binary file objects. The caller owns any file object it passes. Use `end_user_id=` on the client to send the reseller's user identifier.

## Asynchronous streaming

```python
import asyncio
from contextlib import aclosing

from toinference import AsyncTwoInference


async def main():
    async with AsyncTwoInference() as client:
        stream = await client.transcribe("speech.wav", stream=True)
        async with aclosing(stream):
            async for event in stream:
                data = event["data"]
                if event["event"] == "delta":
                    print(data["delta"], end="", flush=True)
                elif event["event"] == "error":
                    raise RuntimeError(data)


asyncio.run(main())
```

The synchronous equivalent is `with closing(client.transcribe(file, stream=True)) as stream:` followed by a regular `for` loop (`closing` is in `contextlib`). Iteration starts the HTTP request. Each native `delta` contains new text including its original spacing. The terminal `final` event contains the full result.

## Queue and polling

```python
from toinference import TwoInference

with TwoInference() as client:
    ticket = client.enqueue("speech.wav")
    while True:
        job = client.job(ticket["request_id"], wait_seconds=30)
        if job["status"] == "completed":
            print(job["text"])
            break
        if job["status"] == "failed":
            raise RuntimeError(job["error"])
```

Use `wait_seconds=0` for short polling. Passing `allow_queue_fallback=True` to `transcribe` allows a busy service to return a queue ticket. With streaming enabled the SDK yields a single `queued` event containing that ticket.

## Other methods and errors

| Method | Result |
| --- | --- |
| `client.audio(file, model="gigaam-v4")` | OpenAI-compatible transcription as a dictionary with a `text` field. With `stream=True`, yields `transcript.text.delta`, `transcript.text.done`, or `error` events. |
| `client.health()` | Returns `True` on HTTP 204. |

Reuse a client for connection pooling. Both clients accept `base_url`, `timeout` and an HTTPX2 `transport`. Non-success HTTP responses raise `toinference.APIError`, with `status_code`, `code`, `request_id` and the underlying `response` (including `Retry-After`). Network failures propagate as HTTPX2 exceptions. A truncated SSE stream raises `toinference.ProtocolError`. An error reported inside an established SSE stream is delivered as an `error` event. The SDK does not automatically retry billable uploads.

[API reference](https://2inference.com/docs) · [Документация на русском](https://2inference.com/ru/docs)

## Development and releases

```sh
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
uv build --no-sources
```

Open a pull request from a feature branch into `main`. GitHub Actions tests the clients, builds the wheel and source distribution, and checks that both can be installed. For a new release, bump the version in `pyproject.toml` and run `uv lock` in the feature branch.

After PyPI approves the organization, configure its Trusted Publisher for project `2inference`, owner `2inference`, repository `2inference-python`, workflow `release.yml`, and GitHub environment `pypi`. Set the GitHub **repository variable** `PYPI_PUBLISH_ENABLED=true`. Pushes to `main` then publish the tested build via OIDC. To publish the first version already on `main`, select **Run workflow** on that branch. The workflow retains build artifacts while publishing is disabled.
