"""Async load generator for any OpenAI-compatible streaming endpoint (vLLM serves one).

Closed-loop concurrency: `concurrency` workers each send a request, wait for its full streamed
answer, then take the next request from the queue. So at most `concurrency` requests are in
flight at once, which is what a fixed pool of users (or a batch job with N workers) looks like.

Standard library only (asyncio streams + a minimal HTTP/1.1 client), so it runs anywhere Python
does, with no extra installs. Each request uses its own connection (Connection: close); on
localhost that costs well under a millisecond, small next to TTFT.

Timing uses time.perf_counter() on the client. Each streamed SSE event that carries generated text
is one "chunk"; vLLM's /v1/completions normally sends one token per chunk, and the server's usage
report (stream_options.include_usage) gives the exact output token count to check that.
"""

import asyncio
import json
import time
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from inferscout.harness.workloads import Request


@dataclass
class RequestRecord:
    index: int
    prompt_len: int
    max_tokens: int
    start: float  # perf_counter when the request was sent
    chunk_times: list[float] = field(default_factory=list)  # perf_counter at each text-bearing chunk
    end: float | None = None  # perf_counter when the stream finished
    output_tokens: int | None = None  # from the server's usage report, if it sent one
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.chunk_times)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


async def _read_body_chunks(reader: asyncio.StreamReader, headers: dict):
    """Yield raw body bytes, undoing HTTP chunked transfer encoding if used."""
    if headers.get("transfer-encoding", "").lower() == "chunked":
        while True:
            size_line = await reader.readline()
            if not size_line:
                return
            size = int(size_line.split(b";")[0].strip(), 16)
            if size == 0:
                await reader.readline()  # trailing CRLF after the last chunk
                return
            data = await reader.readexactly(size)
            await reader.readexactly(2)  # CRLF after each chunk
            yield data
    elif "content-length" in headers:
        yield await reader.readexactly(int(headers["content-length"]))
    else:
        while data := await reader.read(65536):
            yield data


def _event_has_text(event: dict) -> bool:
    for choice in event.get("choices") or []:
        if choice.get("text") or (choice.get("delta") or {}).get("content"):
            return True
    return False


async def send_request(base_url: str, model: str, req: Request, timeout_s: float = 600.0,
                       extra_body: dict | None = None) -> RequestRecord:
    """Send one streaming /v1/completions request and timestamp every chunk of generated text."""
    url = urlsplit(base_url.rstrip("/") + "/v1/completions")
    body = {
        "model": model,
        "prompt": req.prompt_token_ids,
        "max_tokens": req.max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,  # vLLM extension: always generate exactly max_tokens
        "stream": True,
        "stream_options": {"include_usage": True},
        **(extra_body or {}),
    }
    payload = json.dumps(body).encode()
    head = (
        f"POST {url.path} HTTP/1.1\r\nHost: {url.netloc}\r\nContent-Type: application/json\r\n"
        f"Accept: text/event-stream\r\nContent-Length: {len(payload)}\r\nConnection: close\r\n\r\n"
    ).encode()

    rec = RequestRecord(index=req.index, prompt_len=req.prompt_len, max_tokens=req.max_tokens, start=0.0)
    writer = None
    try:
        async with asyncio.timeout(timeout_s):
            reader, writer = await asyncio.open_connection(url.hostname, url.port or 80)
            rec.start = time.perf_counter()
            writer.write(head + payload)
            await writer.drain()

            status_line = await reader.readline()
            parts = status_line.decode(errors="replace").split(" ", 2)
            status = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
            headers = {}
            while (line := await reader.readline()) not in (b"\r\n", b"\n", b""):
                k, _, v = line.decode(errors="replace").partition(":")
                headers[k.strip().lower()] = v.strip()

            if status != 200:
                raw = b"".join([c async for c in _read_body_chunks(reader, headers)])
                rec.error = f"HTTP {status}: {raw[:500].decode(errors='replace')}"
                return rec

            buf = b""
            done = False
            async for data in _read_body_chunks(reader, headers):
                now = time.perf_counter()  # all events in this read arrived together
                buf += data.replace(b"\r\n", b"\n")
                while b"\n\n" in buf and not done:
                    raw_event, buf = buf.split(b"\n\n", 1)
                    for line in raw_event.split(b"\n"):
                        if not line.startswith(b"data:"):
                            continue
                        msg = line[5:].strip()
                        if msg == b"[DONE]":
                            done = True
                            break
                        event = json.loads(msg)
                        if "error" in event and not event.get("choices"):
                            rec.error = f"stream error: {event['error']}"
                        if _event_has_text(event):
                            rec.chunk_times.append(now)
                        if event.get("usage"):
                            rec.output_tokens = event["usage"].get("completion_tokens")
                if done:
                    break
            rec.end = time.perf_counter()
            if not rec.chunk_times and rec.error is None:
                rec.error = "stream ended without any generated text"
    except TimeoutError:
        rec.error = f"timeout after {timeout_s} s"
    except (OSError, ValueError, asyncio.IncompleteReadError) as e:
        rec.error = f"{type(e).__name__}: {e}"
    finally:
        if writer is not None:
            writer.close()
    return rec


@dataclass
class RunResult:
    concurrency: int
    wall_start: float
    wall_end: float
    records: list[RequestRecord]


async def run_load(base_url: str, model: str, requests: list[Request], concurrency: int,
                   timeout_s: float = 600.0, extra_body: dict | None = None) -> RunResult:
    """Send all requests with at most `concurrency` in flight (closed loop)."""
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    queue: asyncio.Queue[Request] = asyncio.Queue()
    for r in requests:
        queue.put_nowait(r)
    records: list[RequestRecord] = []

    async def worker():
        while True:
            try:
                req = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            records.append(await send_request(base_url, model, req, timeout_s, extra_body))

    wall_start = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(min(concurrency, len(requests)) or 1)))
    wall_end = time.perf_counter()
    records.sort(key=lambda r: r.index)
    return RunResult(concurrency=concurrency, wall_start=wall_start, wall_end=wall_end, records=records)
