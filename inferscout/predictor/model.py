"""Model architecture -> parameter counts, bytes read and FLOPs, from a Hugging Face config.json.

Supports decoder-only Llama-style models (Qwen2, Llama): per layer, q/k/v/o attention projections
(Qwen2 adds biases on q/k/v), a gated MLP (gate, up, down), two RMSNorms; plus an embedding table,
a final norm and an output projection (lm_head), which is the embedding matrix when
tie_word_embeddings is true.

Check: for Qwen2.5-0.5B-Instruct this gives 494,032,768 parameters, exactly the count in its
safetensors metadata (tests/test_predictor.py).

Quantization (AWQ/GPTQ) applies to the linear layers inside the blocks only. Embeddings, lm_head,
biases and norms stay fp16. Bytes per quantized weight = bits/8 + one fp16 scale and one packed
zero point (bits/8 bytes) per group of `group_size` weights.
Example, 4-bit, group 128: 0.5 + 2/128 + 0.5/128 = 0.5195 bytes per weight.
"""

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "data/models"


@dataclass(frozen=True)
class ModelArch:
    name: str
    hidden: int
    intermediate: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int
    tied_embeddings: bool
    qkv_bias: bool
    weight_bits: int = 16  # bits of the block linear weights (16 = fp16, 4/8 = AWQ/GPTQ)
    group_size: int = 128
    quant_method: str = "fp16"
    kv_bytes: int = 2  # fp16 KV cache

    # ---- parameter counts ----
    @property
    def attn_dim(self) -> int:
        return self.heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def linear_params_per_layer(self) -> int:
        """Weights of the block's matmuls (the quantizable part)."""
        attn = self.hidden * self.attn_dim * 2 + self.hidden * self.kv_dim * 2  # q, o, k, v
        mlp = 3 * self.hidden * self.intermediate
        return attn + mlp

    @property
    def linear_params(self) -> int:
        return self.layers * self.linear_params_per_layer

    @property
    def embedding_params(self) -> int:
        return self.vocab * self.hidden

    @property
    def small_params(self) -> int:
        """Biases and norms: stay fp16, negligible bytes and FLOPs."""
        bias = (self.attn_dim + 2 * self.kv_dim) if self.qkv_bias else 0
        return self.layers * (bias + 2 * self.hidden) + self.hidden

    @property
    def total_params(self) -> int:
        lm_head = 0 if self.tied_embeddings else self.embedding_params
        return self.linear_params + self.embedding_params + lm_head + self.small_params

    # ---- bytes ----
    @property
    def bytes_per_linear_weight(self) -> float:
        if self.weight_bits >= 16:
            return 2.0
        return self.weight_bits / 8 + (2 + self.weight_bits / 8) / self.group_size

    @property
    def weight_bytes(self) -> float:
        """Memory the weights take on the GPU."""
        lm_head = 0 if self.tied_embeddings else self.embedding_params
        return (self.linear_params * self.bytes_per_linear_weight
                + 2 * (self.embedding_params + lm_head + self.small_params))

    @property
    def bytes_read_per_decode_step(self) -> float:
        """Weights read once per forward pass: all block linears + lm_head (the full embedding
        matrix when tied: the logits need every vocab row). The input embedding lookup reads only
        the batch's rows, which is negligible."""
        return self.linear_params * self.bytes_per_linear_weight + 2 * (self.embedding_params + self.small_params)

    @property
    def kv_bytes_per_token(self) -> int:
        return 2 * self.layers * self.kv_dim * self.kv_bytes

    # ---- FLOPs ----
    def matmul_flops(self, tokens: int, logits_rows: int) -> float:
        """2 FLOPs per weight per token for block linears; lm_head only for `logits_rows` positions
        (vLLM computes logits only for the last position of each sequence)."""
        return 2 * self.linear_params * tokens + 2 * self.embedding_params * logits_rows

    def attention_flops(self, query_tokens: int, context_tokens_total: int) -> float:
        """QK^T and AV: 4 x layers x attn_dim FLOPs per (query, key) pair.
        `context_tokens_total` = number of (query, key) pairs across all queries."""
        return 4 * self.layers * self.attn_dim * context_tokens_total


def from_hf_config(cfg: dict, name: str) -> ModelArch:
    q = cfg.get("quantization_config") or {}
    heads = cfg["num_attention_heads"]
    return ModelArch(
        name=name,
        hidden=cfg["hidden_size"],
        intermediate=cfg["intermediate_size"],
        layers=cfg["num_hidden_layers"],
        heads=heads,
        kv_heads=cfg.get("num_key_value_heads", heads),
        head_dim=cfg.get("head_dim") or cfg["hidden_size"] // heads,
        vocab=cfg["vocab_size"],
        tied_embeddings=bool(cfg.get("tie_word_embeddings", False)),
        qkv_bias=bool(cfg.get("attention_bias", cfg.get("model_type") == "qwen2")),
        weight_bits=int(q.get("bits", 16)),
        group_size=int(q.get("group_size", 128) or 128),
        quant_method=q.get("quant_method", "fp16"),
    )


def load_model(name_or_path: str) -> ModelArch:
    """Load from data/models/<name>.json (as saved with source_url), a path, or 'Qwen/<name>'."""
    p = Path(name_or_path)
    if not p.exists():
        p = MODELS_DIR / f"{name_or_path.split('/')[-1]}.json"
    d = json.loads(p.read_text())
    cfg = d.get("config", d)
    return from_hf_config(cfg, d.get("name", p.stem))


def available_models() -> list[str]:
    return sorted(json.loads(p.read_text())["name"] for p in MODELS_DIR.glob("*.json"))
