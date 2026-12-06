"""Extract a final numeric answer from model output and score it against the gold answer.

Extraction order (first that matches wins):
1. the last "Answer: <number>" line (what the prompt asks for)
2. the last "#### <number>" (GSM8K's own format, which some models imitate)
3. the last \\boxed{<number>} (LaTeX style, common in math-tuned models)
4. the last number anywhere in the text (fallback)
Numbers are compared as exact decimals after removing commas, "$" and "%": "1,000" == "1000.00".
"""

import re
from decimal import Decimal, InvalidOperation

_NUM = r"-?\$?\s*\d[\d,]*(?:\.\d+)?%?"
_PATTERNS = [
    re.compile(r"answer\s*(?:is)?\s*[:=]?\s*\**\s*(" + _NUM + ")", re.IGNORECASE),
    re.compile(r"####\s*(" + _NUM + ")"),
    re.compile(r"\\boxed\{\s*(" + _NUM + r")\s*\}"),
]
_ANY_NUM = re.compile(_NUM)


def normalize_number(s: str) -> Decimal | None:
    s = s.replace(",", "").replace("$", "").replace("%", "").replace(" ", "").rstrip(".")
    try:
        return Decimal(s).normalize()
    except InvalidOperation:
        return None


def extract_answer(text: str) -> str | None:
    for pat in _PATTERNS:
        matches = pat.findall(text)
        if matches:
            return matches[-1].strip()
    matches = _ANY_NUM.findall(text)
    return matches[-1].strip() if matches else None


def is_correct(predicted: str | None, gold: str) -> bool:
    if predicted is None:
        return False
    p, g = normalize_number(predicted), normalize_number(gold)
    return p is not None and g is not None and p == g
