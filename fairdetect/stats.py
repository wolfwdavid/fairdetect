"""Thresholds, flag rates and intervals. Convention everywhere: higher score = more AI-like,
and a text is flagged when score > threshold (strictly)."""
import math

import numpy as np


def threshold_at_fpr(negative_scores, target_fpr):
    """Lowest threshold whose flag rate on `negative_scores` is <= target_fpr.

    With n scores at most floor(target_fpr * n) may be flagged, so for n < 1/target_fpr
    the threshold is the maximum score and the achieved rate is 0, not target_fpr.
    """
    s = np.sort(np.asarray(negative_scores, dtype=float))
    n = len(s)
    if n == 0:
        raise ValueError("need at least one score to calibrate")
    if not 0 <= target_fpr < 1:
        raise ValueError("target_fpr must be in [0, 1)")
    allowed = int(math.floor(target_fpr * n + 1e-9))
    return float(s[n - allowed - 1])


def flag_rate(scores, threshold):
    return float(np.mean(np.asarray(scores, dtype=float) > threshold))


def calibrated_rate(calibration_scores, scores, target_fpr):
    """Flag rate of `scores` at the threshold calibrated on `calibration_scores`."""
    return flag_rate(scores, threshold_at_fpr(calibration_scores, target_fpr))


def wilson_interval(k, n, z=1.959963984540054):
    """Wilson score interval for k successes in n trials (sane at k=0 and k=n)."""
    if n == 0:
        raise ValueError("n must be positive")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def bootstrap_ci(stat, samples, n_boot=2000, seed=0, alpha=0.05):
    """Percentile bootstrap for stat(*samples); each sample is resampled independently.

    Pass one array of paired differences for a paired bootstrap.
    """
    rng = np.random.default_rng(seed)
    samples = [np.asarray(s, dtype=float) for s in samples]
    draws = np.empty(n_boot)
    for b in range(n_boot):
        draws[b] = stat(*[s[rng.integers(0, len(s), len(s))] for s in samples])
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def auroc(negative_scores, positive_scores):
    """P(positive > negative) + 0.5 P(tie), i.e. the Mann-Whitney estimate."""
    neg = np.sort(np.asarray(negative_scores, dtype=float))
    pos = np.asarray(positive_scores, dtype=float)
    below = np.searchsorted(neg, pos, side="left")
    ties = np.searchsorted(neg, pos, side="right") - below
    return float((below + 0.5 * ties).sum() / (len(neg) * len(pos)))
