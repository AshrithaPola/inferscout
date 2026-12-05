"""Run an eval against any OpenAI-compatible server (vLLM) and score it.

    python -m inferscout.quality.runner --model Qwen/Qwen2.5-0.5B-Instruct --label fp16 \
        --out experiments/phase2/results/qwen2.5-0.5b_fp16_t4

Reuses the Phase 1 harness client (text prompts go to /v1/chat/completions, temperature 0).
Writes DIR/items.jsonl (one line per question) and DIR/summary.json.
"""

import argparse
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

from inferscout.harness.client import run_load
from inferscout.harness.workloads import Request
from inferscout.quality.data import DEFAULT_DATA, PROMPT_TEMPLATE, EvalItem, load_items
from inferscout.quality.scoring import extract_answer, is_correct
from inferscout.quality.stats import wilson_interval


def score_records(items: list[EvalItem], records) -> list[dict]:
    rows = []
    for item, rec in zip(items, records, strict=True):
        pred = extract_answer(rec.text) if rec.error is None else None
        rows.append({
            "id": item.id, "gold": item.answer, "predicted": pred,
            "correct": rec.error is None and is_correct(pred, item.answer),
            "error": rec.error, "output_tokens": rec.output_tokens, "text": rec.text,
        })
    return rows


def summarize_items(rows: list[dict], **meta) -> dict:
    """Accuracy over answered questions; failed requests are counted separately, not as wrong."""
    answered = [r for r in rows if r["error"] is None]
    correct = sum(r["correct"] for r in answered)
    lo, hi = wilson_interval(correct, len(answered))
    return {
        **meta,
        "num_items": len(rows),
        "num_answered": len(answered),
        "num_errors": len(rows) - len(answered),
        "num_correct": correct,
        "num_no_answer_found": sum(r["predicted"] is None for r in answered),
        "accuracy": correct / len(answered) if answered else None,
        "accuracy_ci95": [lo, hi],
    }


async def run_eval(base_url: str, model: str, items: list[EvalItem], concurrency: int = 8,
                   max_tokens: int = 512, timeout_s: float = 300.0) -> list[dict]:
    reqs = [Request(index=i, prompt_token_ids=[], max_tokens=max_tokens, prompt_text=it.prompt())
            for i, it in enumerate(items)]
    run = await run_load(base_url, model, reqs, concurrency, timeout_s=timeout_s)
    return score_records(items, run.records)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://localhost:8000")
    p.add_argument("--model", required=True)
    p.add_argument("--label", required=True, help="quantization setting, e.g. fp16, awq, gptq")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--limit", type=int)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    items = load_items(a.data, a.limit)
    rows = asyncio.run(run_eval(a.base_url, a.model, items, a.concurrency, a.max_tokens))
    s = summarize_items(rows, model=a.model, label=a.label, data=str(a.data), prompt_template=PROMPT_TEMPLATE,
                        max_tokens=a.max_tokens, measured_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "items.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (a.out / "summary.json").write_text(json.dumps(s, indent=2))
    lo, hi = s["accuracy_ci95"]
    acc = "n/a" if s["accuracy"] is None else f"{100 * s['accuracy']:.1f}% (95% CI {100 * lo:.1f}-{100 * hi:.1f})"
    print(f"[{a.label}] accuracy {acc} on {s['num_answered']}/{s['num_items']} answered; "
          f"{s['num_errors']} failed requests, {s['num_no_answer_found']} with no number found")
    return 1 if s["num_errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
