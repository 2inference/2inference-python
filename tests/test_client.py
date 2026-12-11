import asyncio
import io
import tempfile
import unittest
from contextlib import aclosing, closing
from email.parser import BytesParser
from email.policy import default
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

import httpx2

from toinference import APIError, AsyncTwoInference, ProtocolError, TwoInference

ID = UUID("00112233-4455-4677-8899-aabbccddeeff")
TICKET = {"request_id": str(ID), "status": "queued", "billing_tier": "queue"}
NATIVE = (
    ': keep-alive\r\n\r\nevent: delta\r\ndata: {"delta":"Привет"}\r\n\r\n'
    'event: delta\ndata: {"delta":\ndata: " мир"}\n\n'
    'event: final\ndata: {"text":"Привет мир"}\n\n'
)
OPENAI = 'data: {"type":"transcript.text.delta","delta":"Hi"}\n\ndata: {"type":"transcript.text.done","text":"Hi"}\n\n'


def sse(content):
    return httpx2.Response(
        200,
        content=content.encode(),
        headers={"Content-Type": "text/event-stream; charset=utf-8"},
    )


def service(request):
    assert request.headers["authorization"] == "Bearer test"
    assert request.headers["x-end-user-id"] == "reseller-user"
    path = request.url.path
    if path == "/health":
        return httpx2.Response(204)
    if request.method == "GET":
        assert path == f"/v1/jobs/{ID}" and request.url.params["wait_seconds"] == "30"
        return httpx2.Response(202, json=TICKET)
    raw = (
        b"Content-Type: "
        + request.headers["Content-Type"].encode()
        + b"\r\n\r\n"
        + request.content
    )
    parts = list(BytesParser(policy=default).parsebytes(raw).iter_parts())
    names = [p.get_param("name", header="content-disposition") for p in parts]
    assert names[-1] == "file" and parts[-1].get_payload(decode=True) == b"wave"
    fields = dict(zip(names[:-1], [p.get_content() for p in parts[:-1]]))
    if path == "/v1/jobs" or fields.get("allow_queue_fallback") == "true":
        return httpx2.Response(202, json=TICKET)
    if path == "/v1/audio/transcriptions":
        assert fields["model"] == "gigaam-v4"
        return (
            sse(OPENAI)
            if fields["stream"] == "true"
            else httpx2.Response(200, json={"text": "Hi"})
        )
    assert path == "/v1/transcriptions"
    if fields["output"] == "sse":
        return sse(NATIVE)
    assert fields["word_timestamps"] == "true"
    return httpx2.Response(200, json={"text": "Привет мир", "words": []})


def kwargs(handler=service):
    return {
        "api_key": "test",
        "end_user_id": "reseller-user",
        "transport": httpx2.MockTransport(handler),
    }


def verify_events(case, events):
    case.assertEqual([e["event"] for e in events], ["delta", "delta", "final"])
    case.assertEqual(
        "".join(e["data"]["delta"] for e in events[:-1]), events[-1]["data"]["text"]
    )


class SyncTests(unittest.TestCase):
    def test_api(self):
        with TwoInference(**kwargs()) as client, tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp, "sample.wav")
            file.write_bytes(b"wave")
            self.assertTrue(client.health())
            self.assertEqual(client.enqueue(file), TICKET)
            self.assertEqual(client.job(ID, 30), TICKET)
            source = io.BytesIO(b"wave")
            self.assertEqual(
                client.transcribe(source, word_timestamps=True)["words"], []
            )
            self.assertFalse(source.closed)
            self.assertEqual(
                client.audio(file, language="ru", temperature=0)["text"], "Hi"
            )
            with closing(client.transcribe(file, stream=True)) as events:
                verify_events(self, list(events))
            self.assertEqual(
                list(client.audio(file, stream=True))[-1]["event"],
                "transcript.text.done",
            )
            events = list(
                client.transcribe(b"wave", stream=True, allow_queue_fallback=True)
            )
            self.assertEqual(events, [{"event": "queued", "data": TICKET}])
            with self.assertRaises(ValueError):
                client.job(ID, 31)

    def test_errors(self):
        for body in [
            {"code": "period_limit", "message": "limit"},
            {"error": {"code": "period_limit", "message": "limit"}},
        ]:
            with TwoInference(
                **kwargs(
                    lambda _, body=body: httpx2.Response(
                        429, json=body, headers={"X-Request-Id": str(ID)}
                    )
                )
            ) as client:
                with self.assertRaises(APIError) as error:
                    list(client.transcribe(b"wave", stream=True))
                self.assertEqual(
                    (
                        error.exception.status_code,
                        error.exception.code,
                        error.exception.request_id,
                    ),
                    (429, "period_limit", str(ID)),
                )

    def test_stream_protocol(self):
        for wire in (
            'event: delta\ndata: {"delta":"hello"}\n\n',
            "event: delta\ndata: {broken}\n\n",
        ):
            with (
                TwoInference(**kwargs(lambda _, wire=wire: sse(wire))) as client,
                self.assertRaises(ProtocolError),
            ):
                list(client.transcribe(b"wave", stream=True))
        with TwoInference(
            **kwargs(lambda _: sse('event: error\ndata: {"code":"invalid_audio"}\n\n'))
        ) as client:
            self.assertEqual(
                next(iter(client.transcribe(b"wave", stream=True)))["event"], "error"
            )

    def test_credentials(self):
        with patch.dict("os.environ", {}, clear=True), self.assertRaises(ValueError):
            TwoInference()
        with (
            patch.dict("os.environ", {"TWOINFERENCE_API_KEY": "test"}, clear=True),
            TwoInference(
                end_user_id="reseller-user", transport=httpx2.MockTransport(service)
            ) as client,
        ):
            self.assertTrue(client.health())


class AsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_api(self):
        async with AsyncTwoInference(**kwargs()) as client:
            health, ticket = await asyncio.gather(
                client.health(), client.enqueue(b"wave")
            )
            self.assertTrue(health)
            self.assertEqual(ticket, TICKET)
            self.assertEqual(await client.job(ID, 30), TICKET)
            self.assertEqual(
                (await client.transcribe(b"wave", word_timestamps=True))["text"],
                "Привет мир",
            )
            self.assertEqual((await client.audio(b"wave"))["text"], "Hi")
            events = await client.transcribe(b"wave", stream=True)
            async with aclosing(events):
                verify_events(self, [e async for e in events])
            events = await client.audio(b"wave", stream=True)
            self.assertEqual(
                [e["event"] async for e in events],
                ["transcript.text.delta", "transcript.text.done"],
            )
            events = await client.transcribe(
                b"wave", allow_queue_fallback=True, stream=True
            )
            self.assertEqual(
                [e async for e in events], [{"event": "queued", "data": TICKET}]
            )

    async def test_http_and_stream_errors(self):
        async with AsyncTwoInference(
            **kwargs(lambda _: httpx2.Response(503, json={"code": "busy"}))
        ) as client:
            with self.assertRaises(APIError) as error:
                await client.health()
            self.assertEqual(error.exception.code, "busy")
        async with AsyncTwoInference(
            **kwargs(lambda _: sse(": no terminal event\n\n"))
        ) as client:
            with self.assertRaises(ProtocolError):
                _ = [e async for e in await client.transcribe(b"wave", stream=True)]
