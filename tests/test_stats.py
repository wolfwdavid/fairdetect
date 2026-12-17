import numpy as np
import pytest

from fairdetect.stats import (auroc, bootstrap_ci, calibrated_rate, flag_rate,
                              threshold_at_fpr, wilson_interval)


def test_threshold_hits_target_exactly_when_n_divides():
    scores = np.arange(100)  # 0..99
    t = threshold_at_fpr(scores, 0.05)
    assert t == 94
    assert flag_rate(scores, t) == pytest.approx(0.05)


def test_threshold_never_exceeds_target():
    rng = np.random.default_rng(0)
    for n in (7, 88, 91, 1330):
        scores = rng.normal(size=n)
        for target in (0.0, 0.01, 0.05, 0.29, 0.5):
            assert flag_rate(scores, threshold_at_fpr(scores, target)) <= target + 1e-12


def test_small_sample_cannot_reach_one_percent():
    # 88 essays: floor(0.01 * 88) = 0 flags allowed, so the threshold is the max score.
    scores = np.random.default_rng(1).normal(size=88)
    t = threshold_at_fpr(scores, 0.01)
    assert t == scores.max()
    assert flag_rate(scores, t) == 0.0


def test_ties_are_not_flagged():
    scores = [0.1, 0.9, 0.9, 0.9, 0.9]
    t = threshold_at_fpr(scores, 0.2)  # one flag allowed, but the top four are tied
    assert t == 0.9
    assert flag_rate(scores, t) == 0.0


def test_threshold_is_order_invariant_and_validates():
    scores = [3.0, 1.0, 2.0, 5.0, 4.0]
    assert threshold_at_fpr(scores, 0.2) == threshold_at_fpr(sorted(scores), 0.2) == 4.0
    with pytest.raises(ValueError):
        threshold_at_fpr([], 0.05)
    with pytest.raises(ValueError):
        threshold_at_fpr(scores, 1.0)


def test_calibrated_rate_on_shifted_group():
    calib = np.arange(100)
    assert calibrated_rate(calib, calib + 10, 0.05) == pytest.approx(0.15)
    assert calibrated_rate(calib, calib - 10, 0.05) == 0.0


def test_wilson_interval_known_values_and_edges():
    lo, hi = wilson_interval(0, 88)
    assert lo == 0.0 and hi == pytest.approx(0.0418, abs=5e-4)  # not the degenerate [0, 0]
    lo, hi = wilson_interval(50, 100)
    assert (lo, hi) == pytest.approx((0.4038, 0.5962), abs=5e-4)
    assert wilson_interval(10, 10)[1] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        wilson_interval(0, 0)


def test_bootstrap_is_seeded_and_brackets_the_estimate():
    x = np.random.default_rng(2).normal(loc=1.0, size=200)
    a = bootstrap_ci(np.mean, [x], n_boot=500, seed=7)
    assert a == bootstrap_ci(np.mean, [x], n_boot=500, seed=7)
    assert a != bootstrap_ci(np.mean, [x], n_boot=500, seed=8)
    assert a[0] < x.mean() < a[1]
    # roughly mean +- 1.96 * sd / sqrt(n)
    assert a[1] - a[0] == pytest.approx(2 * 1.96 * x.std() / np.sqrt(200), rel=0.2)


def test_bootstrap_coverage_of_a_proportion():
    # ~95% of intervals should contain the true rate 0.2.
    rng = np.random.default_rng(3)
    hits = 0
    for trial in range(200):
        x = (rng.random(150) < 0.2).astype(float)
        lo, hi = bootstrap_ci(np.mean, [x], n_boot=300, seed=trial)
        hits += lo <= 0.2 <= hi
    assert 0.88 <= hits / 200 <= 0.99


def test_bootstrap_two_sample_gap_with_recalibration():
    rng = np.random.default_rng(4)
    native, other = rng.normal(0, 1, 400), rng.normal(1, 1, 400)

    def gap(calib, group):
        return calibrated_rate(calib, group, 0.05) - 0.05

    lo, hi = bootstrap_ci(gap, [native, other], n_boot=400, seed=0)
    assert 0 < lo < gap(native, other) < hi < 1


def test_bootstrap_of_constant_is_degenerate():
    assert bootstrap_ci(np.mean, [np.zeros(50)], n_boot=100) == (0.0, 0.0)


def test_auroc():
    assert auroc([0, 1, 2], [3, 4]) == 1.0
    assert auroc([3, 4], [0, 1, 2]) == 0.0
    assert auroc([1, 1], [1, 1]) == 0.5
    assert auroc([0, 2], [1, 3]) == pytest.approx(0.75)
