import math

from inferscout.harness.diagnose import bucket_quantile, histogram_delta, parse_histograms, summarize_delta

SAMPLE = """# HELP vllm:time_to_first_token_seconds Histogram of time to first token in seconds.
# TYPE vllm:time_to_first_token_seconds histogram
vllm:time_to_first_token_seconds_bucket{le="0.01",model_name="m"} 1.0
vllm:time_to_first_token_seconds_bucket{le="0.05",model_name="m"} 3.0
vllm:time_to_first_token_seconds_bucket{le="0.1",model_name="m"} 4.0
vllm:time_to_first_token_seconds_bucket{le="+Inf",model_name="m"} 4.0
vllm:time_to_first_token_seconds_count{model_name="m"} 4.0
vllm:time_to_first_token_seconds_sum{model_name="m"} 0.16
vllm:num_requests_running{model_name="m"} 0.0
"""


def test_parse_histograms_reads_sum_count_buckets():
    h = parse_histograms(SAMPLE)["vllm:time_to_first_token_seconds"]
    assert h["count"] == 4 and math.isclose(h["sum"], 0.16)
    assert h["buckets"][0.05] == 3 and h["buckets"][float("inf")] == 4


def test_parse_ignores_gauges_and_comments():
    assert set(parse_histograms(SAMPLE)) == {"vllm:time_to_first_token_seconds"}


def test_label_sets_are_added():
    text = SAMPLE + 'vllm:time_to_first_token_seconds_count{model_name="other"} 2.0\n'
    assert parse_histograms(text)["vllm:time_to_first_token_seconds"]["count"] == 6


def test_delta_and_summary():
    before = parse_histograms(SAMPLE)
    after_text = SAMPLE.replace("_count{model_name=\"m\"} 4.0", "_count{model_name=\"m\"} 6.0") \
                       .replace("_sum{model_name=\"m\"} 0.16", "_sum{model_name=\"m\"} 0.26")
    d = histogram_delta(before, parse_histograms(after_text))
    s = summarize_delta(d)["server_ttft"]
    assert s["count"] == 2 and math.isclose(s["mean_ms"], 50.0)


def test_bucket_quantile_interpolates():
    b = {0.01: 1.0, 0.05: 3.0, 0.1: 4.0, float("inf"): 4.0}
    assert math.isclose(bucket_quantile(b, 0.5), 0.01 + 0.04 * (2 - 1) / 2)
    assert bucket_quantile(b, 1.0) == 0.1
    assert bucket_quantile({}, 0.5) is None
    assert bucket_quantile({0.1: 0.0, float("inf"): 0.0}, 0.5) is None


def test_bucket_quantile_in_inf_bucket_returns_last_edge():
    assert bucket_quantile({0.1: 1.0, float("inf"): 4.0}, 0.95) == 0.1
