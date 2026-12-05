"""Cost per token and self-host vs API break-even.

Prices are inputs, never built in: pass a JSON file like data/pricing/synthetic_example_prices.json
(whose values are synthetic). Results carry the price file's "source" so a synthetic price can't
pass for a real one.

Break-even, with one always-on GPU (730 hours/month):
    self-host cost/month = gpu_hourly x 730                         (fixed, whatever the traffic)
    API cost/month       = requests x (p x input_price + n x output_price) / 1e6
    break-even requests/month = gpu_hourly x 730 / API cost per request
It only counts if one GPU can actually serve that many requests: capacity = requests/s x seconds
per month. If break-even > capacity, one GPU never pays off (more GPUs add the same cost per request).
Example (synthetic prices): GPU $0.35/h -> $255.50/month. A request with 200 prompt + 200 output
tokens costs 200 x 0.15/1e6 + 200 x 0.60/1e6 = $0.00015 on the API -> break-even at 1,703,333
requests/month = 0.65 requests/s average.
"""

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

HOURS_PER_MONTH = 730
SECONDS_PER_MONTH = HOURS_PER_MONTH * 3600


@dataclass(frozen=True)
class Prices:
    gpu_hourly_usd: dict[str, float]
    api_name: str
    api_input_per_m: float
    api_output_per_m: float
    source: str  # "synthetic" if any price used is synthetic
    gpu_sources: dict[str, str] = field(default_factory=dict)  # gpu -> "verified: <url> (<date>)" or "synthetic"
    api_source: str = ""

    def gpu_source(self, gpu: str) -> str:
        return self.gpu_sources.get(gpu.lower().removesuffix("-spec"), self.source)

    def with_api(self, api: dict) -> "Prices":
        return replace(self, api_name=f"{api['provider']} {api['model']}", api_input_per_m=api["input_usd_per_million"],
                       api_output_per_m=api["output_usd_per_million"],
                       api_source=f"verified: {api['source_url']} ({api['date_checked']})")

    @classmethod
    def load(cls, path: Path) -> "Prices":
        d = json.loads(Path(path).read_text())
        return cls(gpu_hourly_usd={k.lower(): float(v) for k, v in d["gpu_hourly_usd"].items()},
                   api_name=d["api"]["name"], api_input_per_m=d["api"]["input_usd_per_million_tokens"],
                   api_output_per_m=d["api"]["output_usd_per_million_tokens"], source=d.get("source", "unknown"))

    def gpu_hourly(self, gpu: str) -> float:
        key = gpu.lower().removesuffix("-spec")
        if key not in self.gpu_hourly_usd:
            raise KeyError(f"no hourly price for GPU '{gpu}' in the price file")
        return self.gpu_hourly_usd[key]


def cost_per_million_output_tokens(gpu_hourly_usd: float, output_tokens_per_s: float) -> float:
    """At full load. Example: $0.35/h at 1,000 tok/s -> 0.35 / 3.6M tokens x 1e6 = $0.0972 per 1M."""
    if output_tokens_per_s <= 0:
        return float("inf")
    return gpu_hourly_usd / (output_tokens_per_s * 3600) * 1e6


def api_cost_per_request(prices: Prices, prompt_tokens: float, output_tokens: float) -> float:
    return (prompt_tokens * prices.api_input_per_m + output_tokens * prices.api_output_per_m) / 1e6


def break_even(prices: Prices, gpu: str, requests_per_s_capacity: float,
               prompt_tokens: float, output_tokens: float) -> dict:
    hourly = prices.gpu_hourly(gpu)
    monthly = hourly * HOURS_PER_MONTH
    api_req = api_cost_per_request(prices, prompt_tokens, output_tokens)
    capacity = requests_per_s_capacity * SECONDS_PER_MONTH
    selfhost_req_full = monthly / capacity if capacity > 0 else float("inf")
    be = monthly / api_req if api_req > 0 else float("inf")
    reachable = be <= capacity
    if reachable:
        statement = (f"Self-hosting on one {gpu.upper()} (${monthly:,.2f}/month) is cheaper than {prices.api_name} above "
                     f"{be:,.0f} requests/month ({be / SECONDS_PER_MONTH:.2f} requests/s on average); one GPU serves up to "
                     f"{capacity:,.0f}/month at this config.")
    else:
        statement = (f"One {gpu.upper()} never breaks even against {prices.api_name}: break-even would need {be:,.0f} "
                     f"requests/month but it can serve only {capacity:,.0f}. At full load it costs "
                     f"${selfhost_req_full:.6f} per request vs ${api_req:.6f} on the API.")
    return {
        "gpu": gpu, "gpu_hourly_usd": hourly, "selfhost_monthly_usd": monthly,
        "api_name": prices.api_name, "api_cost_per_request_usd": api_req,
        "selfhost_cost_per_request_full_load_usd": selfhost_req_full,
        "capacity_requests_per_month": capacity, "break_even_requests_per_month": be,
        "break_even_reachable_on_one_gpu": reachable, "price_source": prices.gpu_source(gpu),
        "api_price_source": prices.api_source or prices.source, "statement": statement,
    }


# ---- data/pricing.yaml (real, sourced prices) ----

PRICING_YAML = Path(__file__).resolve().parents[2] / "data/pricing.yaml"
SYNTHETIC_PRICES = Path(__file__).resolve().parents[2] / "data/pricing/synthetic_example_prices.json"


def load_pricing_yaml(path: Path = PRICING_YAML) -> dict:
    import yaml  # only needed for the real price file

    d = yaml.safe_load(Path(path).read_text())
    for e in d.get("gpus", []) + d.get("apis", []):
        if e["status"] == "verified" and not e.get("source_url"):
            raise ValueError(f"verified price without source_url: {e}")
    return d


def verified_gpu_offers(d: dict, gpu: str) -> list[dict]:
    """Verified, priced offers usable for an always-on server, cheapest first."""
    offers = [e for e in d["gpus"] if e["gpu"] == gpu.lower() and e["status"] == "verified"
              and e.get("usable_for_serving") and e.get("usd_per_hour") is not None]
    return sorted(offers, key=lambda e: e["usd_per_hour"])


def verified_apis(d: dict) -> list[dict]:
    return [e for e in d["apis"] if e["status"] == "verified" and e.get("output_usd_per_million") is not None]


def prices_from_yaml(gpus: list[str], path: Path = PRICING_YAML, api_model: str | None = None,
                     fallback: Path = SYNTHETIC_PRICES) -> Prices:
    """Cheapest verified price per GPU; a GPU without one falls back to the synthetic example price,
    labeled "synthetic" in gpu_sources so the report can say exactly which number is not real."""
    d = load_pricing_yaml(path)
    synth = Prices.load(fallback)
    hourly, sources = {}, {}
    for g in gpus:
        g = g.lower().removesuffix("-spec")
        offers = verified_gpu_offers(d, g)
        if offers:
            o = offers[0]
            hourly[g] = o["usd_per_hour"]
            sources[g] = f"verified: {o['provider']} {o['product']}, {o['source_url']} ({o['date_checked']})"
        else:
            hourly[g] = synth.gpu_hourly(g)
            sources[g] = "synthetic"
    apis = verified_apis(d)
    api = next((a for a in apis if a["model"] == api_model), None) if api_model else (apis[0] if apis else None)
    base = Prices(gpu_hourly_usd=hourly, api_name=synth.api_name, api_input_per_m=synth.api_input_per_m,
                  api_output_per_m=synth.api_output_per_m,
                  source="synthetic" if "synthetic" in sources.values() or api is None else "verified",
                  gpu_sources=sources, api_source="synthetic")
    return base.with_api(api) if api else base
