"""Edge cases a real server (vLLM behind uvicorn) can produce, replayed byte for byte."""

import asyncio

import pytest

from inferscout.harness.client import SSEParser, run_load, send_request
from inferscout.harness.metrics import summarize
from inferscout.harness.workloads import Request
from tests.fake_openai_server import DONE, OK_HEAD, FakeServer, RawServer, http_chunk, token_event, usage_event

REQ = Request(0, [1, 2, 3], max_tokens=3)


def replay(pieces, timeout_s=5.0):
    async def go():
        async with RawServer(pieces) as srv:
            return await send_request(srv.base_url, "fake", REQ, timeout_s=timeout_s)
    return asyncio.run(go())


def chunked(body: bytes, cut_at: list[int]) -> list[bytes]:
    """Split body into HTTP chunks at the given byte offsets, then terminate the chunked stream."""
    edges = [0, *cut_at, len(body)]
    return [http_chunk(body[a:b]) for a, b in zip(edges, edges[1:]) if b > a] + [b"0\r\n\r\n"]


GOOD_BODY = token_event() * 3 + usage_event(3) + DONE


# ---------- the SSE parser on its own ----------

def test_parser_one_event_per_blank_line():
    p = SSEParser()
    assert p.feed(b"data: a\n\ndata: b\n\n") == ["a", "b"]


def test_parser_event_split_across_feeds_at_every_byte():
    body = token_event() + DONE
    for cut in range(1, len(body)):
        p = SSEParser()
        assert p.feed(body[:cut]) + p.feed(body[cut:]) == [token_event()[6:-2].decode(), "[DONE]"], cut


def test_parser_crlf_split_between_cr_and_lf():
    p = SSEParser()
    out = p.feed(b"data: a\r") + p.feed(b"\n\r") + p.feed(b"\ndata: b\r\n\r\n")
    assert out == ["a", "b"]


def test_parser_ignores_comments_empty_data_and_other_fields():
    p = SSEParser()
    stream = b": keep-alive\n\ndata:\n\nevent: message\nid: 7\nretry: 100\ndata: x\n\n:ping\n\n"
    assert p.feed(stream) == ["x"]


def test_parser_joins_multiline_data():
    assert SSEParser().feed(b"data: {\"a\":\ndata: 1}\n\n") == ['{"a":\n1}']


def test_parser_data_without_space():
    assert SSEParser().feed(b"data:[DONE]\n\n") == ["[DONE]"]


# ---------- byte-level splits over a real connection ----------

@pytest.mark.parametrize("cut", [3, 10, 25, 40, 60])
def test_chunk_boundary_splits_sse_line_and_json(cut):
    # cut 3 splits "data:", 25/40 split inside the JSON object, 60 splits between events
    rec = replay([OK_HEAD, *chunked(GOOD_BODY, [cut])])
    assert rec.ok, rec.error
    assert len(rec.chunk_times) == 3 and rec.output_tokens == 3


def test_every_byte_its_own_chunk():
    rec = replay([OK_HEAD, *chunked(GOOD_BODY, list(range(1, len(GOOD_BODY))))])
    assert rec.ok, rec.error
    assert len(rec.chunk_times) == 3


def test_all_events_in_one_chunk():
    rec = replay([OK_HEAD, http_chunk(GOOD_BODY), b"0\r\n\r\n"])
    assert rec.ok and len(rec.chunk_times) == 3


def test_tcp_writes_split_chunk_size_line():
    # The HTTP chunk-size line itself arrives in two TCP writes.
    c = http_chunk(GOOD_BODY)
    rec = replay([OK_HEAD, c[:1], 0.01, c[1:], b"0\r\n\r\n"])
    assert rec.ok, rec.error


def test_crlf_events_split_between_cr_and_lf():
    body = token_event(crlf=True) * 3 + b"data: [DONE]\r\n\r\n"
    cut = len(token_event(crlf=True)) - 1  # between the last \r and \n of event 1
    rec = replay([OK_HEAD, *chunked(body, [cut])])
    assert rec.ok, rec.error
    assert len(rec.chunk_times) == 3


def test_keepalive_comments_and_empty_data_lines():
    body = b": ping\n\n" + token_event() + b"data:\n\n" + b":\n\n" + token_event() * 2 + DONE
    rec = replay([OK_HEAD, *chunked(body, [5, 30])])
    assert rec.ok, rec.error
    assert len(rec.chunk_times) == 3


def test_events_after_done_are_ignored():
    rec = replay([OK_HEAD, *chunked(token_event() * 3 + DONE + token_event(), [])])
    assert rec.ok and len(rec.chunk_times) == 3


def test_not_chunked_close_delimited_body():
    rec = replay([b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n", GOOD_BODY[:30], 0.01, GOOD_BODY[30:]])
    assert rec.ok, rec.error
    assert len(rec.chunk_times) == 3


# ---------- failures must be recorded, never raised ----------

@pytest.mark.parametrize("status", [400, 500])
def test_non_200_recorded_with_body(status):
    body = b'{"error": {"message": "max_tokens too large"}}'
    rec = replay([b"HTTP/1.1 %d Error\r\nContent-Length: %d\r\n\r\n%s" % (status, len(body), body)])
    assert not rec.ok
    assert rec.error.startswith(f"HTTP {status}") and "max_tokens too large" in rec.error


def test_500_with_chunked_body():
    rec = replay([b"HTTP/1.1 500 Internal Server Error\r\nTransfer-Encoding: chunked\r\n\r\n",
                  http_chunk(b"Internal Server Error"), b"0\r\n\r\n"])
    assert rec.error.startswith("HTTP 500") and "Internal Server Error" in rec.error


def test_connection_closed_mid_stream_inside_chunk():
    c = http_chunk(token_event() * 2)
    rec = replay([OK_HEAD, c[: len(c) // 2]])  # server dies halfway through a chunk
    assert not rec.ok and rec.error


def test_connection_closed_mid_stream_between_chunks():
    # Tokens arrived, but the stream never finished: must not count as a successful request.
    rec = replay([OK_HEAD, http_chunk(token_event() * 2)])
    assert not rec.ok
    assert "before [DONE]" in rec.error
    assert len(rec.chunk_times) == 2  # partial timestamps kept for debugging


def test_connection_closed_before_any_response():
    rec = replay([])
    assert not rec.ok and rec.error


def test_garbage_json_event_recorded():
    rec = replay([OK_HEAD, *chunked(b"data: {not json\n\n" + DONE, [])])
    assert not rec.ok and rec.error


def test_non_object_json_event_recorded():
    rec = replay([OK_HEAD, *chunked(b"data: [1, 2]\n\n" + DONE, [])])
    assert not rec.ok and rec.error


def test_error_event_in_stream():
    body = token_event() + b'data: {"error": {"message": "engine died"}}\n\n' + DONE
    rec = replay([OK_HEAD, *chunked(body, [])])
    assert not rec.ok and "engine died" in rec.error


def test_timeout_mid_stream():
    rec = replay([OK_HEAD, http_chunk(token_event()), 2.0, http_chunk(DONE)], timeout_s=0.2)
    assert rec.error.startswith("timeout")
    assert len(rec.chunk_times) == 1


def test_bad_requests_do_not_stop_the_sweep():
    # A mixed run: the server fails every request mid-stream; the sweep finishes and reports it.
    async def go():
        async with RawServer([OK_HEAD, http_chunk(token_event())]) as srv:
            return await run_load(srv.base_url, "fake", [Request(i, [1], 3) for i in range(5)], concurrency=2)
    s = summarize(asyncio.run(go()))
    assert s["num_errors"] == 5 and s["num_ok"] == 0
    assert any("before [DONE]" in e for e in s["errors"])


def test_summary_counts_partial_failures():
    async def go():
        async with FakeServer(ttft_s=0.01, itl_s=0.001) as good:
            reqs = [Request(i, [1], 2) for i in range(3)]
            ok_run = await run_load(good.base_url, "fake", reqs, concurrency=3)
        bad = await send_request("http://127.0.0.1:1", "fake", Request(3, [1], 2))
        ok_run.records.append(bad)
        return ok_run
    s = summarize(asyncio.run(go()))
    assert (s["num_ok"], s["num_errors"], s["num_requests"]) == (3, 1, 4)


def test_cli_prints_failures_and_exits_nonzero(capsys):
    from inferscout.harness.run import main

    async def go():
        async with RawServer([OK_HEAD, http_chunk(token_event())]) as srv:
            return await asyncio.to_thread(main, ["--base-url", srv.base_url, "--model", "fake",
                                                  "--workload", "chat", "--concurrency", "2",
                                                  "--num-requests", "3", "--warmup", "0"])
    code = asyncio.run(go())
    out = capsys.readouterr().out
    assert code == 1
    assert "FAILED 3" in out and "before [DONE]" in out and "3 failed requests" in out
