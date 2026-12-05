"""A fake OpenAI-compatible streaming /v1/completions server for CPU tests.

Streams `max_tokens` text chunks over HTTP chunked transfer encoding, like vLLM: first token after
`ttft_s`, then one every `itl_s`, then a usage event and `data: [DONE]`. Tracks the peak number of
requests in flight so tests can check the client's concurrency limit.
"""

import asyncio
import json
import re


class FakeServer:
    def __init__(self, ttft_s=0.05, itl_s=0.01, status=200, usage=True, tokens_per_chunk=1, responder=None):
        """responder(body) -> str: answer text for a request; it is streamed one word per chunk
        (chat requests get `delta.content` events). Without it, the server sends max_tokens x " tok"."""
        self.ttft_s, self.itl_s, self.status = ttft_s, itl_s, status
        self.usage, self.tokens_per_chunk = usage, tokens_per_chunk
        self.responder = responder
        self.in_flight = self.peak_in_flight = 0
        self.bodies, self.paths = [], []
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
            request_line = (await reader.readline()).decode()
            self.paths.append(request_line.split(" ")[1] if " " in request_line else "")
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

            await asyncio.sleep(self.ttft_s)
            if self.responder is not None:
                words = re.findall(r"\s*\S+", self.responder(body)) or [""]
                chat = "messages" in body
                for i, w in enumerate(words[: body["max_tokens"]]):
                    choice = {"index": 0, "delta": {"content": w}} if chat else {"index": 0, "text": w}
                    await send_event({"choices": [choice]})
                    if i < len(words) - 1:
                        await asyncio.sleep(self.itl_s)
                n = min(len(words), body["max_tokens"])
            else:
                n = body["max_tokens"]
                sent = 0
                while sent < n:
                    k = min(self.tokens_per_chunk, n - sent)
                    await send_event({"choices": [{"index": 0, "text": " tok" * k}]})
                    sent += k
                    if sent < n:
                        await asyncio.sleep(self.itl_s)
            if self.usage:
                await send_event({"choices": [], "usage": {"prompt_tokens": len(body.get("prompt", [])),
                                                           "completion_tokens": n}})
            await send_event(b"[DONE]")
            writer.write(b"0\r\n\r\n")
            await writer.drain()
        finally:
            self.in_flight -= 1
            writer.close()


class RawServer:
    """Replies to every request with scripted raw bytes, written piece by piece.

    `pieces` is a list of bytes (written and flushed one at a time) or floats (sleep that many
    seconds). Lets tests split HTTP chunks and SSE events at arbitrary byte positions, or close
    the connection mid-stream (the script simply ends).
    """

    def __init__(self, pieces):
        self.pieces = pieces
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
        try:
            headers = {}
            await reader.readline()
            while (line := await reader.readline()) not in (b"\r\n", b""):
                k, _, v = line.decode().partition(":")
                headers[k.strip().lower()] = v.strip()
            await reader.readexactly(int(headers.get("content-length", 0)))
            for p in self.pieces:
                if isinstance(p, (int, float)):
                    await asyncio.sleep(p)
                else:
                    writer.write(p)
                    await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()


OK_HEAD = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n"


def http_chunk(data: bytes) -> bytes:
    """One HTTP/1.1 chunk: hex size, CRLF, data, CRLF."""
    return b"%x\r\n%s\r\n" % (len(data), data)


def token_event(text=" tok", crlf=False) -> bytes:
    nl = b"\r\n" if crlf else b"\n"
    return b"data: " + json.dumps({"choices": [{"index": 0, "text": text}]}).encode() + nl + nl


def usage_event(n) -> bytes:
    return b"data: " + json.dumps({"choices": [], "usage": {"completion_tokens": n}}).encode() + b"\n\n"


DONE = b"data: [DONE]\n\n"
