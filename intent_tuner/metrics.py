import random
from math import comb


def accuracy(gold, pred):
    return sum(g == p for g, p in zip(gold, pred)) / len(gold)


def bootstrap_ci(gold, pred, samples=2000, seed=0):
    rng = random.Random(seed)
    hits = [g == p for g, p in zip(gold, pred)]
    n = len(hits)
    means = sorted(sum(rng.choices(hits, k=n)) / n for _ in range(samples))
    return means[int(0.025 * samples)], means[int(0.975 * samples)]


def mcnemar_p(gold, a, b):
    """Exact two-sided McNemar test on the examples where only one of two systems is right."""
    only_a = sum(x == g and y != g for g, x, y in zip(gold, a, b))
    only_b = sum(y == g and x != g for g, x, y in zip(gold, a, b))
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def threshold_for_precision(gold, pred, conf, target):
    """Lowest confidence cut at which the answers kept are at least `target` accurate."""
    ranked = sorted(zip(conf, (g == p for g, p in zip(gold, pred))), reverse=True)
    best, right = None, 0
    for i, (c, ok) in enumerate(ranked, 1):
        right += ok
        is_last_of_tie = i == len(ranked) or ranked[i][0] != c
        if is_last_of_tie and right / i >= target:
            best = c
    return best


def selective(gold, pred, conf, threshold):
    """(coverage, accuracy on the covered part) when only confident answers are automated."""
    kept = [g == p for g, p, c in zip(gold, pred, conf) if c >= threshold]
    return len(kept) / len(gold), (sum(kept) / len(kept) if kept else 0.0)
