"""A fake OpenAI-compatible streaming /v1/completions server for CPU tests.

Streams `max_tokens` text chunks over HTTP chunked transfer encoding, like vLLM: first token after
`ttft_s`, then one every `itl_s`, then a usage event and `data: [DONE]`. Tracks the peak number of
requests in flight so tests can check the client's concurrency limit.
"""

import asyncio
import json


class FakeServer:
    def __init__(self, ttft_s=0.05, itl_s=0.01, status=200, usage=True, tokens_per_chunk=1):
        self.ttft_s, self.itl_s, self.status = ttft_s, itl_s, status
        self.usage, self.tokens_per_chunk = usage, tokens_per_chunk
        self.in_flight = self.peak_in_flight = 0
        self.bodies = []
        self._server = None

    @property
    def base_url(self):
        host, port = self._server.sockets[0].getsockname()[:2]
        return f"http://{host}:{port}"

    async def __aenter__(self):
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        return self

    async def __aexit__(self, *exc):
        self._server.close()
        await self._server.wait_closed()

    async def _handle(self, reader, writer):
        self.in_flight += 1
        self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
        try:
            await reader.readline()  # request line
            headers = {}
            while (line := await reader.readline()) not in (b"\r\n", b""):
                k, _, v = line.decode().partition(":")
                headers[k.strip().lower()] = v.strip()
            body = json.loads(await reader.readexactly(int(headers["content-length"])))
            self.bodies.append(body)

            if self.status != 200:
                msg = b'{"error": "bad request"}'
                writer.write(b"HTTP/1.1 %d Bad Request\r\nContent-Length: %d\r\n\r\n%s" % (self.status, len(msg), msg))
                await writer.drain()
                return

            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")

            async def send_event(obj):
                data = b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode()) + b"\n\n"
                writer.write(b"%x\r\n%s\r\n" % (len(data), data))
                await writer.drain()

            n = body["max_tokens"]
            sent = 0
            await asyncio.sleep(self.ttft_s)
            while sent < n:
                k = min(self.tokens_per_chunk, n - sent)
                await send_event({"choices": [{"index": 0, "text": " tok" * k}]})
                sent += k
                if sent < n:
                    await asyncio.sleep(self.itl_s)
            if self.usage:
                await send_event({"choices": [], "usage": {"prompt_tokens": len(body["prompt"]),
                                                           "completion_tokens": n}})
            await send_event(b"[DONE]")
            writer.write(b"0\r\n\r\n")
            await writer.drain()
        finally:
            self.in_flight -= 1
            writer.close()
