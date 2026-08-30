"""Paired comparison of two runs on the same questions.

With ~130 scored questions a difference of a few points can be noise. The
bootstrap resamples the questions with replacement and looks at how the mean
difference spreads: when its 95% interval holds 0, the runs are not told apart.
"""
import numpy as np


def paired_bootstrap(a, b, samples=10000, seed=0):
    """Mean of b - a over paired values, its 95% bootstrap interval, and how many pairs went up / down."""
    diffs = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    if diffs.size == 0:
        return None
    rng = np.random.default_rng(seed)
    means = diffs[rng.integers(0, diffs.size, size=(samples, diffs.size))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"n": int(diffs.size), "a": float(np.mean(a)), "b": float(np.mean(b)), "delta": float(diffs.mean()),
            "low": float(low), "high": float(high),
            "better": int((diffs > 0).sum()), "worse": int((diffs < 0).sum())}
