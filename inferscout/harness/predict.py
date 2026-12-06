"""Back-of-envelope predictions for a Phase 1 run, from a model config and the Phase 0 fingerprint.

Write these down BEFORE the run, then compare with the measurements. All are simple bounds:
- weight memory = params x dtype bytes
- KV-cache bytes per token = 2 (K and V) x layers x KV heads x head dim x dtype bytes
- KV-cache capacity = (vLLM's memory budget - weights - fixed overhead) / KV bytes per token
- ITL floor at concurrency 1 = weight bytes / measured bandwidth (every decode step reads all weights)
- TTFT floor = (2 x transformer-layer params x prompt tokens + output projection for the last token)
  / sustained fp16 FLOP/s (prefill is compute-bound; the input embedding lookup costs no FLOPs)

    python -m inferscout.harness.predict            # Qwen2.5-0.5B-Instruct on the T4 fingerprint
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

GIB = 2**30
MIB = 2**20
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FINGERPRINT = ROOT / "experiments/phase0/results/fingerprint_tesla_t4.json"

# Provisional step 5 numbers (learning log, 743271c): CUDA context 105 MiB + cuBLAS 48 MiB.
# Used only until the step 5 rerun writes cuda_context_bytes / cublas_bytes into the fingerprint.
PROVISIONAL_OVERHEAD_BYTES = (105 + 48) * MIB


@dataclass(frozen=True)
class ModelConfig:
    name: str
    params: int
    num_layers: int
    num_kv_heads: int
    head_dim: int
    dtype_bytes: int = 2  # fp16 (the T4 has no bf16)
    embedding_params: int = 0  # excluded from per-token prefill FLOPs: the input embedding is a lookup (see ttft_floor_s)


# Values from https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/config.json
# (hidden_size 896, num_attention_heads 14 -> head_dim 64, num_hidden_layers 24,
#  num_key_value_heads 2, vocab_size 151936, tie_word_embeddings true).
# params = 494,032,768 from the safetensors metadata at
# https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B-Instruct?expand[]=safetensors
# (fetched 2026-12-05; tied embeddings are stored once).
QWEN2_5_0_5B = ModelConfig(
    name="Qwen/Qwen2.5-0.5B-Instruct",
    params=494_032_768,
    num_layers=24,
    num_kv_heads=2,
    head_dim=896 // 14,
    embedding_params=151_936 * 896,
)


def weight_bytes(m: ModelConfig) -> int:
    return m.params * m.dtype_bytes


def kv_bytes_per_token(m: ModelConfig) -> int:
    return 2 * m.num_layers * m.num_kv_heads * m.head_dim * m.dtype_bytes


def kv_cache_tokens(m: ModelConfig, fp: dict, gpu_memory_utilization: float = 0.9,
                    overhead_bytes: int | None = None) -> dict:
    """Upper bound on KV-cache tokens. vLLM's budget is utilization x total GPU memory; it can't
    exceed what PyTorch can actually allocate (usable_memory_bytes, once step 5 is rerun).
    Activation memory during the profiling forward pass is NOT subtracted, so vLLM's real KV
    pool will be somewhat smaller: compare with the "KV cache" size vLLM prints at startup."""
    if overhead_bytes is None:
        if "cuda_context_bytes" in fp and "cublas_bytes" in fp:
            overhead_bytes = fp["cuda_context_bytes"] + fp["cublas_bytes"]
        else:
            overhead_bytes = PROVISIONAL_OVERHEAD_BYTES
    budget = gpu_memory_utilization * fp["total_memory_bytes"]
    if "usable_memory_bytes" in fp:
        budget = min(budget, fp["usable_memory_bytes"] + overhead_bytes)
    kv_bytes = budget - weight_bytes(m) - overhead_bytes
    return {
        "budget_bytes": int(budget),
        "overhead_bytes": overhead_bytes,
        "kv_cache_bytes": max(0, int(kv_bytes)),
        "kv_cache_tokens": max(0, int(kv_bytes // kv_bytes_per_token(m))),
    }


def itl_floor_s(m: ModelConfig, fp: dict) -> float:
    """Each decode step at batch 1 reads every weight once (KV reads ignored: tiny for short contexts)."""
    return weight_bytes(m) / (fp["memory_bandwidth_gbps"] * 1e9)


def ttft_floor_s(m: ModelConfig, fp: dict, prompt_tokens: int, tflops_key: str = "sustained_fp16_tflops") -> float:
    """2 FLOPs (multiply + add) per transformer-layer parameter per prompt token, plus the output
    projection (vocab x hidden = the tied embedding matrix) for the last token only. The input
    embedding is a table lookup and costs no FLOPs. Ignores attention FLOPs (they grow with prompt
    length squared; small below ~2k tokens for this size). The full roofline is in
    inferscout/predictor/roofline.py."""
    layer_params = m.params - m.embedding_params
    flops = 2 * layer_params * prompt_tokens + 2 * m.embedding_params
    return flops / (fp[tflops_key] * 1e12)


def predictions_markdown(m: ModelConfig, fp: dict, gpu_memory_utilization: float = 0.85,
                         prompt_lengths=(64, 160, 256, 1024, 1280, 1536)) -> str:
    kv = kv_cache_tokens(m, fp, gpu_memory_utilization)
    itl = itl_floor_s(m, fp)
    lines = [
        f"Model: `{m.name}`, {m.params:,} params, fp{8 * m.dtype_bytes}. "
        f"GPU: {fp['gpu_name']} fingerprint ({fp['memory_bandwidth_gbps']} GB/s, "
        f"{fp['sustained_fp16_tflops']} TFLOPS sustained / {fp['burst_fp16_tflops']} burst fp16).",
        "",
        "| Quantity | Prediction | How |",
        "|---|---|---|",
        f"| Weight memory | {weight_bytes(m) / GIB:.2f} GiB ({weight_bytes(m) / 1e9:.3f} GB) | {m.params:,} × {m.dtype_bytes} B |",
        f"| KV cache per token | {kv_bytes_per_token(m):,} B ({kv_bytes_per_token(m) / 1024:.0f} KiB) | "
        f"2 × {m.num_layers} layers × {m.num_kv_heads} KV heads × {m.head_dim} head dim × {m.dtype_bytes} B |",
        f"| vLLM memory budget at `--gpu-memory-utilization {gpu_memory_utilization}` | {kv['budget_bytes'] / GIB:.2f} GiB | "
        f"{gpu_memory_utilization} × {fp['total_memory_bytes'] / GIB:.2f} GiB total |",
        f"| KV-cache pool (upper bound) | {kv['kv_cache_bytes'] / GIB:.2f} GiB | "
        f"budget − weights − {kv['overhead_bytes'] / MIB:.0f} MiB context/cuBLAS; activations not subtracted |",
        f"| KV-cache capacity (upper bound) | {kv['kv_cache_tokens']:,} tokens ≈ "
        f"{kv['kv_cache_tokens'] // 1600:,} max-length rag requests (1600 tokens) | pool / KV bytes per token |",
        f"| ITL floor, concurrency 1 | {1000 * itl:.2f} ms (≤ {1 / itl:,.0f} tokens/s per user) | "
        f"weights / {fp['memory_bandwidth_gbps']} GB/s |",
        "",
        "TTFT floor at concurrency 1 (prefill only, no queueing): (2 × transformer-layer params × prompt tokens "
        "+ 2 × embedding params for the last token) / FLOP/s.",
        "",
        f"| Prompt tokens | Sustained ({fp['sustained_fp16_tflops']} TFLOPS) | Burst ({fp['burst_fp16_tflops']} TFLOPS) |",
        "|---|---|---|",
    ]
    for p in prompt_lengths:
        s = ttft_floor_s(m, fp, p)
        b = ttft_floor_s(m, fp, p, "burst_fp16_tflops")
        lines.append(f"| {p:,} | {1000 * s:.1f} ms | {1000 * b:.1f} ms |")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fingerprint", type=Path, default=DEFAULT_FINGERPRINT)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    a = p.parse_args(argv)
    fp = json.loads(a.fingerprint.read_text())
    print(predictions_markdown(QWEN2_5_0_5B, fp, a.gpu_memory_utilization))


if __name__ == "__main__":
    main()
