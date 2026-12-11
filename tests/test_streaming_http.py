"""A loopback service waits for the client to observe a delta before sending final."""

import asyncio
import threading
import unittest
from contextlib import aclosing, closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from toinference import AsyncTwoInference, TwoInference


@contextmanager
def gated_stream():
    observed = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'event: delta\ndata: {"delta":"first"}\n\n')
            self.wfile.flush()
            if observed.wait(5):
                self.wfile.write(b'event: final\ndata: {"text":"first"}\n\n')

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}
        )
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", observed
        finally:
            observed.set()
            server.shutdown()
            thread.join()


class LiveStreamingTests(unittest.TestCase):
    def test_sync(self):
        with (
            gated_stream() as (url, ack),
            TwoInference("test", base_url=url) as client,
            closing(client.transcribe(b"audio", stream=True)) as events,
        ):
            self.assertEqual(next(events)["data"]["delta"], "first")
            ack.set()
            self.assertEqual([e["event"] for e in events], ["final"])

    def test_async(self):
        async def consume(url, ack):
            async with (
                AsyncTwoInference("test", base_url=url) as client,
                aclosing(await client.transcribe(b"audio", stream=True)) as events,
            ):
                self.assertEqual((await anext(events))["data"]["delta"], "first")
                ack.set()
                self.assertEqual([e["event"] async for e in events], ["final"])

        with gated_stream() as (url, ack):
            asyncio.run(consume(url, ack))
