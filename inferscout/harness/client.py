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
    text: str = ""  # generated text, concatenated (used by the quality eval)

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


class SSEParser:
    """Incremental server-sent-events parser: feed raw bytes as they arrive, get complete data payloads.

    Follows the SSE format: lines end in LF or CRLF (a CRLF may be split across feeds), an event
    ends at a blank line, `data:` lines of one event are joined with "\n", lines starting with `:`
    are comments (keep-alives), other fields (event:, id:, retry:) are ignored, and events whose
    data is empty are dropped.
    """

    def __init__(self):
        self._buf = b""
        self._data: list[bytes] = []

    def feed(self, chunk: bytes) -> list[str]:
        self._buf += chunk
        out = []
        while (nl := self._buf.find(b"\n")) != -1:
            line, self._buf = self._buf[:nl], self._buf[nl + 1:]
            if line.endswith(b"\r"):
                line = line[:-1]
            if not line:  # blank line: dispatch the event
                if self._data:
                    data = b"\n".join(self._data).decode("utf-8", errors="replace")
                    if data.strip():
                        out.append(data)
                self._data = []
            elif line.startswith(b":"):
                continue
            else:
                field, _, value = line.partition(b":")
                if field == b"data":
                    self._data.append(value[1:] if value.startswith(b" ") else value)
        return out


def _event_text(event: dict) -> str:
    """Generated text in one event: `text` for /v1/completions, `delta.content` for chat."""
    parts = []
    for choice in event.get("choices") or []:
        if isinstance(choice, dict):
            parts.append(choice.get("text") or (choice.get("delta") or {}).get("content") or "")
    return "".join(parts)


async def send_request(base_url: str, model: str, req: Request, timeout_s: float = 600.0,
                       extra_body: dict | None = None) -> RequestRecord:
    """Send one streaming request and timestamp every chunk of generated text.

    Token-ID prompts go to /v1/completions with ignore_eos (fixed output length, for speed
    benchmarks); text prompts go to /v1/chat/completions and stop naturally (quality eval).

    Never raises for server or network problems: they end up in RequestRecord.error, so one bad
    request can't stop a sweep. A request only counts as OK if the stream ended with `data: [DONE]`.
    """
    chat = req.prompt_text is not None
    url = urlsplit(base_url.rstrip("/") + ("/v1/chat/completions" if chat else "/v1/completions"))
    body = {
        "model": model,
        "max_tokens": req.max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if chat:
        body["messages"] = [{"role": "user", "content": req.prompt_text}]
    else:
        body["prompt"] = req.prompt_token_ids
        body["ignore_eos"] = True  # vLLM extension: always generate exactly max_tokens
    body.update(extra_body or {})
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
            if not status_line:
                rec.error = "connection closed before any response"
                return rec
            parts = status_line.decode(errors="replace").split(" ", 2)
            status = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
            headers = {}
            while (line := await reader.readline()) not in (b"\r\n", b"\n", b""):
                k, _, v = line.decode(errors="replace").partition(":")
                headers[k.strip().lower()] = v.strip()

            if status != 200:
                raw = b"".join([c async for c in _read_body_chunks(reader, headers)])
                rec.error = f"HTTP {status}: {raw[:500].decode(errors='replace').strip()}"
                return rec

            parser = SSEParser()
            done = False
            async for data in _read_body_chunks(reader, headers):
                now = time.perf_counter()  # all events completed by this read arrived together
                for msg in parser.feed(data):
                    if msg.strip() == "[DONE]":
                        done = True
                        break
                    event = json.loads(msg)
                    if not isinstance(event, dict):
                        raise ValueError(f"stream event is not a JSON object: {msg[:100]}")
                    if "error" in event and not event.get("choices"):
                        rec.error = f"stream error: {event['error']}"
                    if text := _event_text(event):
                        rec.chunk_times.append(now)
                        rec.text += text
                    if isinstance(event.get("usage"), dict):
                        rec.output_tokens = event["usage"].get("completion_tokens")
                if done:
                    break
            rec.end = time.perf_counter()
            if rec.error is None and not done:
                rec.error = f"stream closed before [DONE] after {len(rec.chunk_times)} chunks"
            elif rec.error is None and not rec.chunk_times:
                rec.error = "stream ended without any generated text"
    except TimeoutError:
        rec.error = f"timeout after {timeout_s} s ({len(rec.chunk_times)} chunks received)"
    except asyncio.IncompleteReadError as e:
        rec.error = f"connection closed mid-stream ({len(e.partial)} of {e.expected} bytes of a chunk)"
    except Exception as e:  # noqa: BLE001 - a malformed response must fail this request, not the sweep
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


async def run_open_loop(base_url: str, model: str, requests: list[Request], send_times_s: list[float],
                        timeout_s: float = 600.0, extra_body: dict | None = None) -> RunResult:
    """Send request i at send_times_s[i] seconds after the start, whether or not earlier requests
    have finished (open loop, e.g. Poisson arrivals). Unlike run_load, the number in flight is not
    capped: if the server falls behind, requests pile up and TTFT grows, which is the point.

    RunResult.concurrency is 0 for open-loop runs. Each record's `start` is when it was actually
    sent, so a late send (event loop busy) shows up in the data instead of being hidden."""
    if len(send_times_s) != len(requests):
        raise ValueError("need one send time per request")
    wall_start = time.perf_counter()

    async def one(req: Request, at: float) -> RequestRecord:
        delay = wall_start + at - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        return await send_request(base_url, model, req, timeout_s, extra_body)

    records = list(await asyncio.gather(*(one(r, t) for r, t in zip(requests, send_times_s))))
    wall_end = time.perf_counter()
    records.sort(key=lambda r: r.index)
    return RunResult(concurrency=0, wall_start=wall_start, wall_end=wall_end, records=records)


def max_in_flight(records: list[RequestRecord]) -> int:
    """Largest number of requests that were sent but not yet finished at the same time."""
    events = []
    for r in records:
        end = r.end if r.end is not None else (r.chunk_times[-1] if r.chunk_times else r.start)
        events += [(r.start, 1), (end, -1)]
    cur = best = 0
    for _, d in sorted(events, key=lambda e: (e[0], e[1])):
        cur += d
        best = max(best, cur)
    return best
