from __future__ import annotations

import math
import random
from collections import Counter
from typing import Callable, Iterable, Sequence


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("mean() of empty sequence")
    return sum(values) / len(values)


def accuracy(y_true: Sequence, y_pred: Sequence) -> float:
    if len(y_true) != len(y_pred):
        raise ValueError("length mismatch")
    if not y_true:
        raise ValueError("empty input")
    return sum(1 for a, b in zip(y_true, y_pred) if a == b) / len(y_true)


def cohen_kappa(y_true: Sequence, y_pred: Sequence) -> float:
    """Cohen's kappa for two raters over categorical labels."""
    if len(y_true) != len(y_pred):
        raise ValueError("length mismatch")
    n = len(y_true)
    if n == 0:
        raise ValueError("empty input")
    po = accuracy(y_true, y_pred)
    c_true = Counter(y_true)
    c_pred = Counter(y_pred)
    pe = sum((c_true[k] / n) * (c_pred.get(k, 0) / n) for k in c_true)
    if math.isclose(1.0 - pe, 0.0):
        return 1.0 if math.isclose(po, 1.0) else 0.0
    return (po - pe) / (1.0 - pe)


def _rankdata(values: Sequence[float]) -> list[float]:
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def spearman_corr(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) != len(y):
        raise ValueError("length mismatch")
    if len(x) < 2:
        raise ValueError("need at least 2 points")
    rx = _rankdata(x)
    ry = _rankdata(y)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - my) ** 2 for b in ry))
    if den_x == 0 or den_y == 0:
        return 0.0
    return num / (den_x * den_y)


def bootstrap_ci(
    values: Sequence[float],
    stat: Callable[[Sequence[float]], float] = mean,
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI. Deterministic given seed."""
    if not values:
        raise ValueError("empty input")
    rng = random.Random(seed)
    n = len(values)
    stats: list[float] = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        stats.append(stat(sample))
    stats.sort()
    lo_idx = max(0, int((alpha / 2) * n_boot) - 1)
    hi_idx = min(n_boot - 1, int((1 - alpha / 2) * n_boot))
    return stats[lo_idx], stats[hi_idx]


def mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    if len(y_true) != len(y_pred):
        raise ValueError("length mismatch")
    if not y_true:
        raise ValueError("empty input")
    return sum(abs(a - b) for a, b in zip(y_true, y_pred)) / len(y_true)


def exact_agreement(y_true: Sequence, y_pred: Sequence) -> float:
    return accuracy(y_true, y_pred)


def summarize_human_agreement(human: Iterable[float], judge: Iterable[float]) -> dict[str, float]:
    h = list(human)
    j = list(judge)
    return {
        "n": len(h),
        "spearman": round(spearman_corr(h, j), 4) if len(h) >= 2 else 0.0,
        "mae": round(mae(h, j), 4),
        "exact_agreement": round(exact_agreement(h, j), 4),
    }
