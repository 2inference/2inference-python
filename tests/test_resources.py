import json
import unittest

import httpx2
from test_client import ID, TICKET, kwargs, verify_events

from toinference import APIError, AsyncToInference, ToInference


def fixture(request):
    assert request.headers["authorization"] == "Bearer test"
    assert request.headers["x-end-user-id"] == "reseller-user"
    if request.url.path == "/test/vector":
        assert json.loads(request.content) == {"input": [1, 2]}
        return httpx2.Response(200, json=[0.1, 0.2])
    if request.url.path == "/test/image":
        assert request.content == b"image"
        return httpx2.Response(200, content=b"\x00\xff")
    if request.url.path == "/test/upload":
        assert b'name="mask"' in request.content
        assert b'name="image"' in request.content
        return httpx2.Response(204)
    return httpx2.Response(422, json={"code": "invalid_input"})


class Resources(unittest.TestCase):
    def test_asr(self):
        with ToInference(**kwargs()) as client:
            asr = client.asr
            self.assertEqual(
                asr.transcribe(b"wave", word_timestamps=True)["text"], "Привет мир"
            )
            verify_events(self, list(asr.transcribe(b"wave", stream=True)))
            self.assertEqual(asr.jobs.create(b"wave"), TICKET)
            self.assertEqual(asr.jobs.retrieve(ID, 30), TICKET)
            self.assertEqual(asr.transcribe_openai(b"wave")["text"], "Hi")

    def test_formats(self):
        with ToInference(**kwargs(fixture)) as client:
            result = client.request("POST", "/test/vector", json={"input": [1, 2]})
            self.assertEqual(result.json(), [0.1, 0.2])
            with client.stream("POST", "/test/image", content=b"image") as response:
                self.assertEqual(b"".join(response.iter_bytes()), b"\x00\xff")
            response = client.request(
                "POST", "/test/upload", files={"mask": b"a", "image": b"b"}
            )
            self.assertEqual(response.status_code, 204)
            with (
                self.assertRaises(APIError) as error,
                client.stream("GET", "/test/bad"),
            ):
                self.fail()
            self.assertEqual(error.exception.code, "invalid_input")
            for path in ["https://example.org/", "//example.org/", "/\\example.org/"]:
                with self.assertRaises(ValueError):
                    client.request("GET", path)
            with self.assertRaises(ValueError):
                client.request("POST", "/test", content=b"x", json={})


class AsyncResources(unittest.IsolatedAsyncioTestCase):
    async def test_asr(self):
        async with AsyncToInference(**kwargs()) as client:
            asr = client.asr
            result = await asr.transcribe(b"wave", word_timestamps=True)
            self.assertEqual(result["text"], "Привет мир")
            events = await asr.transcribe(b"wave", stream=True)
            verify_events(self, [e async for e in events])
            self.assertEqual(await asr.jobs.create(b"wave"), TICKET)
            self.assertEqual(await asr.jobs.retrieve(ID, 30), TICKET)
            self.assertEqual((await asr.transcribe_openai(b"wave"))["text"], "Hi")

    async def test_formats(self):
        async with AsyncToInference(**kwargs(fixture)) as client:
            result = await client.request(
                "POST", "/test/vector", json={"input": [1, 2]}
            )
            self.assertEqual(result.json(), [0.1, 0.2])
            async with client.stream(
                "POST", "/test/image", content=b"image"
            ) as response:
                self.assertEqual(
                    b"".join([b async for b in response.aiter_bytes()]), b"\x00\xff"
                )
            with self.assertRaises(APIError) as error:
                async with client.stream("GET", "/test/bad"):
                    self.fail()
            self.assertEqual(error.exception.code, "invalid_input")
            with self.assertRaises(ValueError):
                await client.request("GET", "https://example.org/")
