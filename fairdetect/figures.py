"""Figures from results/*.json -> figures/*.png. `uv run python -m fairdetect.figures`."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import data  # noqa: E402

FIG = data.ROOT / "figures"
NATIVE, OTHER, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
TITLES = {"roberta_openai": "RoBERTa (OpenAI, GPT-2 era)", "roberta_hc3": "RoBERTa (HC3, ChatGPT)",
          "gpt2_loglik": "GPT-2 log-likelihood"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "figure.facecolor": "#fcfcfb",
                     "axes.facecolor": "#fcfcfb", "savefig.dpi": 160})


def _display(scores, spec):
    """Classifier probabilities pile up at 0 and 1, so show them as log-odds."""
    s = np.asarray(scores, dtype=float)
    if spec["default_threshold"] is None:
        return s
    s = np.clip(s, 1e-6, 1 - 1e-6)
    return np.log10(s / (1 - s))


def distributions(raw, summary):
    pairs = [("liang", "hewlett", "toefl", "US 8th grade (n={})", "TOEFL (n={})"),
             ("persuade", "persuade_native_test", "persuade_ell", "non-ELL (n={})", "ELL (n={})")]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6))
    for col, (name, det) in enumerate(summary["detectors"].items()):
        by_set = {}
        for row, score in zip(raw["rows"], raw["scores"][name]):
            if row["variant"] == "original":
                by_set.setdefault(row["set"], []).append(score)
        for r, (block, native, other, native_label, other_label) in enumerate(pairs):
            ax = axes[r, col]
            a, b = _display(by_set[native], det), _display(by_set[other], det)
            bins = np.linspace(min(a.min(), b.min()), max(a.max(), b.max()), 31)
            ax.hist(a, bins, density=True, color=NATIVE, alpha=0.55, label=native_label.format(len(a)))
            ax.hist(b, bins, density=True, color=OTHER, alpha=0.55, label=other_label.format(len(b)))
            t = _display([det[block]["fpr05"]["threshold"]], det)[0]
            ax.axvline(t, color=INK, lw=1, ls="--")
            ax.set_yticks([])
            if r == 0:
                ax.set_title(TITLES[name], color=INK, fontsize=10)
            ax.set_xlabel("log10 odds of 'AI'" if det["default_threshold"] is not None
                          else "mean token log-likelihood (nats)")
            if col == 0:
                ax.set_ylabel("Liang et al. sets" if r == 0 else "PERSUADE 2.0", color=INK)
            ax.legend(frameon=False, fontsize=7, loc="upper right")
    fig.suptitle("Detector scores on human-written essays (higher = more AI-like); "
                 "dashed line = threshold giving 5% FPR on the native set", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_score_distributions.png")


def gaps(summary):
    rows = [("liang", "default", "TOEFL vs 8th grade, shipped 0.5"),
            ("liang", "fpr05", "TOEFL vs 8th grade, 5% FPR"),
            ("length_matched.liang", "fpr05", "  same, length-matched"),
            ("persuade", "default", "ELL vs non-ELL, shipped 0.5"),
            ("persuade", "fpr05", "ELL vs non-ELL, 5% FPR"),
            ("length_matched.persuade", "fpr05", "  same, length-matched")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True, sharex=True)
    for ax, (name, det) in zip(axes, summary["detectors"].items()):
        for y, (block, key, _) in enumerate(rows):
            cell = det
            for part in block.split("."):
                cell = cell[part]
            if key not in cell:
                continue  # likelihood baseline has no shipped threshold
            g, (lo, hi) = cell[key]["gap"], cell[key]["gap_ci"]
            color = NATIVE if "persuade" in block else OTHER
            ax.plot([100 * lo, 100 * hi], [y, y], color=color, lw=2, solid_capstyle="round")
            ax.plot(100 * g, y, "o", color=color, ms=6, mec="#fcfcfb", mew=1.5)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_title(TITLES[name], color=INK, fontsize=10)
        ax.set_yticks(range(len(rows)), [label for *_, label in rows])
        ax.set_xlabel("FPR gap, non-native minus native (pp)")
        ax.invert_yaxis()
    fig.suptitle("False-positive-rate gap with 95% bootstrap intervals", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_fpr_gaps.png")


def transforms(summary):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True, sharex=True)
    for ax, (name, det) in zip(axes, summary["detectors"].items()):
        block = det["transforms"]["persuade"]
        names = list(block)
        before = 100 * next(iter(block.values()))["rate_before"]
        for y, t in enumerate(names):
            lo, hi = block[t]["rate_after_ci"]
            ax.plot([100 * lo, 100 * hi], [y, y], color=NATIVE, lw=2, solid_capstyle="round")
            ax.plot(100 * block[t]["rate_after"], y, "o", color=NATIVE, ms=6, mec="#fcfcfb", mew=1.5)
        ax.axvline(before, color=MUTED, lw=1, ls="--")
        ax.annotate(f"untransformed {before:.1f}%", (before, 2.5), rotation=90, ha="right",
                    va="center", fontsize=7, color=MUTED, xytext=(-2, 0), textcoords="offset points")
        ax.set_yticks(range(len(names)), [n.replace("_", " ") for n in names])
        ax.set_title(TITLES[name], color=INK, fontsize=10)
        ax.set_xlabel("flagged at the 5% threshold (%)")
        ax.invert_yaxis()
    n = next(iter(block.values()))["n"]
    fig.suptitle(f"SYNTHETIC transformations of {n} non-ELL PERSUADE essays "
                 "(proxy only, not assistive-technology user data)", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_synthetic_transforms.png")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    summary = json.loads((data.ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
    distributions(json.loads((data.ROOT / "results" / "scores.json").read_text(encoding="utf-8")),
                  summary)
    gaps(summary)
    transforms(summary)
    print("wrote figures to", FIG)
