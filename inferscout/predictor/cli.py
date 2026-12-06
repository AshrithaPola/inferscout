"""Print roofline predictions for a model on a GPU across concurrency levels.

    python -m inferscout.predictor.cli --model Qwen2.5-0.5B-Instruct-AWQ --gpu l4 --prompt 160 --output 192 -c 1 4 16 64

--gpu: t4 (measured fingerprint), t4-spec, l4 (measured if fingerprint_nvidia_l4.json exists, else spec)
or a fingerprint path. Values are floors (latency) and ceilings (throughput), not expected values.
"""

import argparse

from inferscout.predictor.gpu import load_gpu
from inferscout.predictor.model import load_model
from inferscout.predictor.roofline import Prediction, predict


def table(model: str, gpu: str, prompt: int, output: int, levels, util: float = 0.85) -> str:
    m, g = load_model(model), load_gpu(gpu)
    lines = [f"{m.name} on {g.name} ({g.source}); prompt {prompt}, output {output} tokens; "
             f"weights {m.weight_bytes / 2**30:.2f} GiB", "",
             "| C | TTFT (ms) | ITL p50 (ms) | TPOT (ms) | out tok/s | prefill share | decode | KV demand / capacity (tokens) |",
             "|---|---|---|---|---|---|---|---|"]
    last: Prediction | None = None
    for c in levels:
        p = predict(m, g, prompt, output, c, gpu_memory_utilization=util)
        lines.append(f"| {c} | {1e3 * p.ttft_s:.1f} | {1e3 * p.itl_p50_s:.2f} | {1e3 * p.tpot_s:.2f} | "
                     f"{p.output_tokens_per_s:,.0f} | {100 * p.prefill_share:.0f}% | {p.decode_bound} | "
                     f"{p.kv_demand_tokens:,} / {p.kv_capacity_tokens:,} |")
        last = p
    if last is not None:
        lines += ["", f"At concurrency {last.concurrency}:", *[f"- {e}" for e in last.explanations]]
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--gpu", default="t4")
    p.add_argument("--prompt", type=int, default=160)
    p.add_argument("--output", type=int, default=192)
    p.add_argument("-c", "--concurrency", type=int, nargs="+", default=[1, 4, 16, 64])
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    a = p.parse_args(argv)
    print(table(a.model, a.gpu, a.prompt, a.output, a.concurrency, a.gpu_memory_utilization))


if __name__ == "__main__":
    main()
