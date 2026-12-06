"""Workload profiles: what requests the harness sends.

A profile fixes the distribution of prompt and output lengths (in tokens) and how many requests
to send. Requests are generated from a fixed seed, so every run of a profile sends exactly the same
requests: differences between runs come from the server config, not from the inputs.

vLLM caches the KV of prompts it has already seen (automatic prefix caching, on by default). If the
same prompt is sent twice, the second prefill is skipped and TTFT drops several-fold, e.g. rag
TTFT ~185 ms for a new 1024-1536-token prompt vs ~30 ms for a repeated one on the T4. So the sweep
gives every concurrency level (and each warm-up) its own token contents with with_fresh_prompts(),
keeping the lengths and max_tokens, which are what the latency depends on.

Prompts are lists of random token IDs, sent to the OpenAI-compatible /v1/completions endpoint,
which accepts token IDs directly. That fixes the prompt length exactly without needing the model's
tokenizer on the client. Output length is fixed with max_tokens plus vLLM's ignore_eos=True, so
the model can't stop early and every config generates the same number of tokens.
"""

import random
from dataclasses import dataclass

DEFAULT_SEED = 1234

# Token IDs are drawn from this range. Below ~1000 are mostly special/control tokens and short
# byte pieces in Qwen/Llama vocabularies; 20000 is well inside every target vocab (>=128k).
TOKEN_ID_RANGE = (1000, 20000)


@dataclass(frozen=True)
class WorkloadProfile:
    name: str
    description: str
    prompt_tokens: tuple[int, int]  # inclusive (min, max), sampled uniformly
    output_tokens: tuple[int, int]  # inclusive (min, max), sampled uniformly
    num_requests: int  # requests per concurrency level
    concurrency_levels: tuple[int, ...]  # default sweep


@dataclass(frozen=True)
class Request:
    index: int
    prompt_token_ids: list[int]
    max_tokens: int
    # Text prompt instead of token IDs (quality eval). When set, the client sends a chat request
    # (/v1/chat/completions, so the server applies the model's chat template) and lets the model
    # stop at its end-of-sequence token instead of forcing max_tokens.
    prompt_text: str | None = None

    @property
    def prompt_len(self) -> int:
        """Prompt length in tokens; 0 for text prompts (the client doesn't tokenize)."""
        return len(self.prompt_token_ids)


PROFILES = {
    "chat": WorkloadProfile(
        name="chat",
        description="Interactive chat: short prompt, medium answer. Latency (TTFT, ITL) matters most.",
        prompt_tokens=(64, 256),
        output_tokens=(128, 256),
        num_requests=64,
        concurrency_levels=(1, 2, 4, 8, 16),
    ),
    "rag": WorkloadProfile(
        name="rag",
        description="Long-prompt RAG: retrieved context in the prompt, short answer. Prefill dominates, so TTFT matters most.",
        prompt_tokens=(1024, 1536),
        output_tokens=(32, 64),
        num_requests=32,
        concurrency_levels=(1, 2, 4, 8),
    ),
    "batch": WorkloadProfile(
        name="batch",
        description="Offline batch: many requests, nobody waiting on one. Total throughput (tokens/s) matters most.",
        prompt_tokens=(128, 512),
        output_tokens=(128, 256),
        num_requests=256,
        concurrency_levels=(16, 32, 64),
    ),
}


def generate_requests(profile: WorkloadProfile, num_requests: int | None = None,
                      seed: int = DEFAULT_SEED) -> list[Request]:
    """The same (profile, num_requests, seed) always gives the same requests."""
    rng = random.Random(f"{profile.name}:{seed}")  # per-profile stream: changing one profile doesn't shift another
    n = profile.num_requests if num_requests is None else num_requests
    requests = []
    for i in range(n):
        prompt_len = rng.randint(*profile.prompt_tokens)
        max_tokens = rng.randint(*profile.output_tokens)
        prompt = [rng.randint(*TOKEN_ID_RANGE) for _ in range(prompt_len)]
        requests.append(Request(index=i, prompt_token_ids=prompt, max_tokens=max_tokens))
    return requests


def with_fresh_prompts(requests: list[Request], salt: str) -> list[Request]:
    """Same index, prompt length and max_tokens; new random token IDs, deterministic in `salt`.

    Different salts give prompts that differ from the first token, so none of them can hit the
    server's prefix cache from an earlier level. Text prompts (quality eval) are returned unchanged.
    """
    rng = random.Random(f"fresh:{salt}")
    out = []
    for r in requests:
        if r.prompt_text is not None:
            out.append(r)
            continue
        out.append(Request(index=r.index, max_tokens=r.max_tokens,
                           prompt_token_ids=[rng.randint(*TOKEN_ID_RANGE) for _ in range(r.prompt_len)]))
    return out


def max_model_len_needed(profile: WorkloadProfile) -> int:
    """Longest prompt + output the profile can produce: the server's max_model_len must be at least this."""
    return profile.prompt_tokens[1] + profile.output_tokens[1]


def poisson_arrivals(n: int, rate_rps: float, seed: int = DEFAULT_SEED) -> list[float]:
    """Send times (seconds from the start of a level) for open-loop Poisson traffic: gaps between
    requests are independent and exponential with mean 1 / rate_rps. Deterministic in (n, rate,
    seed), so the simulator can predict the exact schedule the harness will send. The first request
    goes at t = 0."""
    if rate_rps <= 0:
        raise ValueError("rate_rps must be > 0")
    rng = random.Random(f"poisson:{seed}:{float(rate_rps)}")  # float(): 2 and 2.0 give the same schedule
    t, out = 0.0, []
    for _ in range(n):
        out.append(t)
        t += rng.expovariate(rate_rps)
    return out
