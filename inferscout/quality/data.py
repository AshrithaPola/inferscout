"""Eval items: a question with a single gold answer.

File format (JSONL, one object per line): {"id": str, "question": str, "answer": str, "source": str}.
The committed set is data/quality/gsm8k_test_sample200.jsonl (see data/quality/README.md).
"""

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data/quality/gsm8k_test_sample200.jsonl"

# Zero-shot prompt. Asking for a fixed last line makes the final answer easy to extract and keeps
# the comparison fair: every quantization setting gets exactly the same instruction.
PROMPT_TEMPLATE = (
    "Solve the following math problem step by step. "
    "End your response with a final line of the form 'Answer: <number>'.\n\n"
    "Problem: {question}"
)


@dataclass(frozen=True)
class EvalItem:
    id: str
    question: str
    answer: str
    source: str = ""

    def prompt(self) -> str:
        return PROMPT_TEMPLATE.format(question=self.question)


def load_items(path: Path = DEFAULT_DATA, limit: int | None = None) -> list[EvalItem]:
    items = []
    with open(path) as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                items.append(EvalItem(id=d["id"], question=d["question"], answer=str(d["answer"]),
                                      source=d.get("source", "")))
    ids = [i.id for i in items]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate ids in {path}")
    return items[:limit] if limit is not None else items
