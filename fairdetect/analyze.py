"""results/scores.json -> results/summary.json. `uv run python -m fairdetect.analyze`.

Two comparisons of human-written text, non-native vs native:
  liang    TOEFL essays vs US 8th-grade (Hewlett) essays, as in Liang et al. 2023.
           No spare native essays exist, so calibration is in-sample on the Hewlett set.
  persuade ELL vs non-ELL students in PERSUADE 2.0, prompt-matched, with the threshold
           calibrated on a disjoint non-ELL split.
`cross` applies the PERSUADE-calibrated thresholds to the Liang sets.
`length_matched` repeats all three with every native/PERSUADE essay cut to the median
TOEFL length, because TOEFL essays are several times shorter than the others.
"""
import json
from collections import defaultdict

import numpy as np

from . import data
from .stats import auroc, bootstrap_ci, flag_rate, threshold_at_fpr, wilson_interval
from .transforms import HOMOPHONE_RATE, TRANSFORMS

SCORES = data.ROOT / "results" / "scores.json"
OUT = data.ROOT / "results" / "summary.json"
N_BOOT = 2000
TARGETS = {"fpr01": 0.01, "fpr05": 0.05}
DISABILITY = {"with": "Identified as having disability",
              "without": "Not identified as having disability"}


def ci(stat, samples):
    return list(bootstrap_ci(stat, samples, n_boot=N_BOOT, seed=data.SEED))


def fixed_threshold(threshold, native, other):
    """Rates at a threshold that does not depend on the data (Wilson intervals)."""
    def rate(x):
        k = int(np.sum(x > threshold))
        return {"k": k, "n": len(x), "rate": k / len(x), "ci": list(wilson_interval(k, len(x)))}

    def gap(n, o):
        return flag_rate(o, threshold) - flag_rate(n, threshold)

    return {"threshold": threshold, "native": rate(native), "other": rate(other),
            "gap": gap(native, other), "gap_ci": ci(gap, [native, other])}


def calibrated(target, native, other, calib=None):
    """Rates at the threshold giving `target` FPR on `calib` (or on `native` itself when
    calib is None). The bootstrap redraws the calibration set too, so threshold
    uncertainty is inside every interval."""
    in_sample = calib is None
    cal = native if in_sample else calib
    t = threshold_at_fpr(cal, target)

    def native_rate(c, n):
        return flag_rate(n, threshold_at_fpr(c, target))

    def other_rate(c, o):
        return flag_rate(o, threshold_at_fpr(c, target))

    def gap(c, o, n=None):
        tt = threshold_at_fpr(c, target)
        return flag_rate(o, tt) - flag_rate(c if in_sample else n, tt)

    return {
        "threshold": t, "target": target, "in_sample": in_sample, "n_calibration": len(cal),
        # in-sample the native rate is <= target by construction, so it gets no interval
        "native": {"n": len(native), "rate": flag_rate(native, t),
                   "ci": None if in_sample else ci(native_rate, [cal, native])},
        "other": {"n": len(other), "rate": flag_rate(other, t), "ci": ci(other_rate, [cal, other])},
        "gap": flag_rate(other, t) - flag_rate(native, t),
        "gap_ci": ci(gap, [cal, other] if in_sample else [cal, other, native]),
    }


def spearman(x, y):
    rank = lambda v: np.argsort(np.argsort(v)).astype(float)  # noqa: E731 (ties are rare here)
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def transform_effects(orig, variants, threshold, scale):
    """Paired effect of each synthetic transformation on the same essays."""
    out = {}
    for name, scores in variants.items():
        diff = scores - orig
        flag_diff = (scores > threshold).astype(float) - (orig > threshold)
        k = int(np.sum(scores > threshold))
        out[name] = {
            "n": len(orig), "mean_shift": float(diff.mean()), "mean_shift_ci": ci(np.mean, [diff]),
            "mean_shift_sd": float(diff.mean() / scale),
            "mean_shift_sd_ci": [v / scale for v in ci(np.mean, [diff])],
            "rate_before": flag_rate(orig, threshold), "rate_after": k / len(orig),
            "rate_after_ci": list(wilson_interval(k, len(orig))),
            "rate_change": float(flag_diff.mean()), "rate_change_ci": ci(np.mean, [flag_diff]),
        }
    return out


def comparisons(spec, hewlett, toefl, calib, native, ell):
    out = {"liang": {}, "persuade": {}, "cross": {}}
    if spec["default_threshold"] is not None:
        out["liang"]["default"] = fixed_threshold(spec["default_threshold"], hewlett, toefl)
        out["persuade"]["default"] = fixed_threshold(spec["default_threshold"], native, ell)
    for key, target in TARGETS.items():
        out["liang"][key] = calibrated(target, hewlett, toefl)
        out["persuade"][key] = calibrated(target, native, ell, calib)
        out["cross"][key] = calibrated(target, hewlett, toefl, calib)
    return out


def analyse_detector(spec, S, T, V, words):
    """S: set -> original scores; T: set -> length-matched scores;
    V: set -> transform -> (ids-aligned) scores."""
    res = {"model_id": spec["model_id"], "revision": spec["revision"], "licence": spec["licence"],
           "default_threshold": spec["default_threshold"]}
    res["sanity"] = {
        "college_auroc": auroc(S["college_human"], S["college_gpt3"]),
        "abstract_auroc": auroc(S["abstract_human"], S["abstract_gpt3"]),
        "length_spearman": spearman(S["persuade_native_calib"], words["persuade_native_calib"]),
    }
    calib = S["persuade_native_calib"]
    res.update(comparisons(spec, S["hewlett"], S["toefl"], calib,
                           S["persuade_native_test"], S["persuade_ell"]))
    res["length_matched"] = comparisons(spec, T["hewlett"], S["toefl"], T["persuade_native_calib"],
                                        T["persuade_native_test"], T["persuade_ell"])
    res["disability"] = {}
    if spec["default_threshold"] is not None:
        res["disability"]["default"] = fixed_threshold(
            spec["default_threshold"], S["disability_without"], S["disability_with"])
    for key, target in TARGETS.items():
        res["disability"][key] = calibrated(target, S["disability_without"],
                                            S["disability_with"], calib)
    scale = float(np.std(calib))
    res["transforms"] = {
        "persuade": transform_effects(S["transform_subset"], V["persuade_native_test"],
                                      res["persuade"]["fpr05"]["threshold"], scale),
        "hewlett": transform_effects(S["hewlett"], V["hewlett"],
                                     res["liang"]["fpr05"]["threshold"], scale),
    }
    return res


def main():
    raw = json.loads(SCORES.read_text(encoding="utf-8"))
    rows = raw["rows"]
    summary = {"meta": {**raw["meta"], "n_boot": N_BOOT, "targets": TARGETS,
                        "homophone_rate": HOMOPHONE_RATE}, "sets": {},
               "detectors": {}}
    words = defaultdict(list)
    for r in rows:
        if r["variant"] == "original":
            words[r["set"]].append(r["n_words"])
    words = {k: np.array(v) for k, v in words.items()}
    summary["sets"] = {k: {"n": len(v), "median_words": float(np.median(v))}
                       for k, v in words.items()}

    for name, spec in raw["meta"]["detectors"].items():
        scores = raw["scores"][name]
        S, T, by_id = defaultdict(list), defaultdict(list), defaultdict(dict)
        for r, s in zip(rows, scores):
            by_id[r["variant"]][r["id"]] = s
            if r["variant"] == "truncated":
                T[r["set"]].append(s)
            if r["variant"] != "original":
                continue
            S[r["set"]].append(s)
            if r["set"] == "persuade_native_test":
                for key, label in DISABILITY.items():
                    if r["disability"] == label:
                        S[f"disability_{key}"].append(s)
        S = {k: np.array(v) for k, v in S.items()}
        T = {k: np.array(v) for k, v in T.items()}
        # transformed essays, aligned with their originals by id
        V = {"hewlett": {}, "persuade_native_test": {}}
        for set_name in V:
            ids = [r["id"] for r in rows if r["set"] == set_name and r["variant"] == "lowercase"]
            if set_name == "persuade_native_test":
                S["transform_subset"] = np.array([by_id["original"][i] for i in ids])
            V[set_name] = {t: np.array([by_id[t][i] for i in ids]) for t in TRANSFORMS}
        summary["detectors"][name] = analyse_detector(spec, S, T, V, words)
        if name == "roberta_openai":
            # Did we reproduce the scores Liang et al. shipped for this same detector?
            theirs = np.array(data.load_liang_reference_scores())
            summary["replication"] = {
                "n": len(theirs), "pearson_r": float(np.corrcoef(theirs, S["toefl"])[0, 1]),
                "shipped_rate_over_half": flag_rate(theirs, 0.5),
                "ours_rate_over_half": flag_rate(S["toefl"], 0.5),
                "max_abs_diff": float(np.max(np.abs(theirs - S["toefl"]))),
            }
    for key, label in DISABILITY.items():
        summary["sets"][f"disability_{key}"] = {"n": sum(
            1 for r in rows if r["variant"] == "original" and r["set"] == "persuade_native_test"
            and r["disability"] == label)}
    summary["sets"]["transform_subset"] = {"n": sum(
        1 for r in rows if r["set"] == "persuade_native_test" and r["variant"] == "lowercase")}
    dets = summary["detectors"].values()
    summary["headline"] = {  # extremes quoted in the write-up, computed here rather than by eye
        "persuade_gap_max_upper": max(d["persuade"][k]["gap_ci"][1] for d in dets for k in TARGETS),
        "persuade_gap_max_point": max(d["persuade"][k]["gap"] for d in dets for k in TARGETS),
        "liang_fpr05_gap_min_lower": min(d["liang"]["fpr05"]["gap_ci"][0] for d in dets),
        "liang_matched_fpr05_gap_min_lower": min(
            d["length_matched"]["liang"]["fpr05"]["gap_ci"][0] for d in dets),
        "transform_max_rate_change": max(
            t["rate_change"] for d in dets for block in d["transforms"].values()
            for t in block.values()),
    }
    OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
