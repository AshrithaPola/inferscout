import pytest

yaml = pytest.importorskip("yaml")

from inferscout.recommender.pricing import (PRICING_YAML, break_even, load_pricing_yaml, prices_from_yaml,  # noqa: E402
                                            verified_apis, verified_gpu_offers)

ALLOWED = {"verified", "not offered", "unverified - check before use"}


def test_every_entry_has_source_date_and_valid_status():
    d = load_pricing_yaml()
    for e in d["gpus"] + d["apis"]:
        assert e["status"] in ALLOWED, e
        assert e["source_url"].startswith("https://") and e["date_checked"], e
        price = e.get("usd_per_hour", e.get("output_usd_per_million"))
        assert (price is not None) == (e["status"] == "verified"), e  # numbers only where verified


def test_cheapest_verified_l4_and_no_verified_paid_t4():
    d = load_pricing_yaml()
    assert verified_gpu_offers(d, "l4")[0]["usd_per_hour"] == 0.44  # RunPod Community Cloud
    assert verified_gpu_offers(d, "t4") == []  # free Colab is $0 but not usable for an always-on server
    assert {a["model"] for a in verified_apis(d)} >= {"gpt-5-nano", "Meta-Llama-3.1-8B-Instruct-Turbo"}


def test_prices_label_each_gpu():
    p = prices_from_yaml(["t4", "l4"])
    assert p.gpu_source("l4").startswith("verified: RunPod") and p.gpu_source("t4") == "synthetic"
    assert p.source == "synthetic"  # because one GPU price is synthetic
    assert p.api_name == "OpenAI gpt-5-nano" and p.api_source.startswith("verified")
    l4_only = prices_from_yaml(["l4"], api_model="Qwen3.5-9B")
    assert l4_only.source == "verified" and l4_only.api_output_per_m == 0.15


def test_break_even_carries_per_gpu_source():
    p = prices_from_yaml(["t4", "l4"])
    assert break_even(p, "l4", 5, 200, 200)["price_source"].startswith("verified")
    assert break_even(p, "t4", 5, 200, 200)["price_source"] == "synthetic"


def test_unsourced_verified_entry_rejected(tmp_path):
    f = tmp_path / "bad.yaml"
    f.write_text("gpus:\n  - {gpu: l4, status: verified, usd_per_hour: 1.0}\napis: []\n")
    with pytest.raises(ValueError):
        load_pricing_yaml(f)


def test_committed_file_path():
    assert PRICING_YAML.name == "pricing.yaml"
