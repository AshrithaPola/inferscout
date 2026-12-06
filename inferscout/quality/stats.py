"""Small-sample statistics for accuracy: Wilson interval and paired comparison (McNemar).

Why paired: every quantization setting answers the SAME questions. Comparing two separate
accuracy numbers throws that away; counting only the questions where the two settings disagree
is much more sensitive. Example with 200 questions: baseline 50.0%, candidate 46.0% (an 8-question
drop). Separate 95% intervals (~±7 points each) overlap completely, but if the 8 extra failures
are all "baseline right, candidate wrong" with no questions going the other way, McNemar's exact
p-value is 2 x 0.5^8 = 0.0078: the drop is real.
"""

import math


def wilson_interval(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion; well-behaved at small n and near 0% / 100%."""
    if n == 0:
        return (0.0, 1.0)
    p = correct / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact McNemar test. b = baseline right & candidate wrong, c = the reverse."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_diff_interval(b: int, c: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% normal-approximation interval for (candidate - baseline) accuracy on n paired items."""
    if n == 0:
        return (-1.0, 1.0)
    d = (c - b) / n
    var = ((b + c) - (c - b) ** 2 / n) / (n * n)
    half = z * math.sqrt(max(var, 0.0))
    return (d - half, d + half)
