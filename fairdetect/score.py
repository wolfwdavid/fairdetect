"""Score every text (and the synthetic variants) with every detector -> results/scores.json.

`uv run python -m fairdetect.score`. Texts are not written to results, only ids and scores.
Scores already in the file are reused, so a re-run only scores new texts.
"""
import json
import random
import statistics
import sys
import time

import torch
import transformers

from . import data, transforms
from .detectors import DETECTORS, MAX_TOKENS, score_texts

OUT = data.ROOT / "results" / "scores.json"
TRANSFORM_SUBSET = 200  # PERSUADE non-ELL test essays that also get transformed


def truncation_length(items):
    """Median TOEFL essay length in words: the length the native sets are cut to."""
    return int(statistics.median(len(i["text"].split()) for i in items if i["set"] == "toefl"))


def build_rows(items, seed=data.SEED):
    """Original texts, a length-matched copy of every native/PERSUADE essay (cut to the
    median TOEFL length), and transformed variants of the Hewlett set and a PERSUADE subset."""
    rows = [{**item, "variant": "original"} for item in items]
    n_words = truncation_length(items)
    rows += [{**item, "variant": "truncated", "text": " ".join(item["text"].split()[:n_words])}
             for item in items if item["set"] == "hewlett" or item["set"].startswith("persuade")]
    pool = sorted(i["id"] for i in items if i["set"] == "persuade_native_test")
    chosen = set(random.Random(seed).sample(pool, min(TRANSFORM_SUBSET, len(pool))))
    for item in items:
        if item["set"] == "hewlett" or item["id"] in chosen:
            rows += [{**item, "variant": name, "text": transforms.apply(name, item["text"], seed)}
                     for name in transforms.TRANSFORMS]
    return rows


def main():
    torch.manual_seed(data.SEED)
    items = data.load_items()
    rows = build_rows(items)
    texts = [r.pop("text") for r in rows]
    keys = [f"{r['id']}|{r['variant']}" for r in rows]
    for row, text in zip(rows, texts):
        row["n_words"] = len(text.split())
    result = {
        "meta": {
            "seed": data.SEED, "max_tokens": MAX_TOKENS, "torch": torch.__version__,
            "transformers": transformers.__version__, "detectors": DETECTORS,
            "liang_commit": data.LIANG_COMMIT,
            "liang_sha256": {k: v[1] for k, v in data.LIANG_FILES.items()},
            "persuade_csv_sha256": data.PERSUADE_SHA256,
            "persuade_fraction": data.PERSUADE_FRACTION,
            "truncation_words": truncation_length(items),
        },
        "rows": rows, "scores": {},
    }
    cache = {}
    if OUT.exists():
        old = json.loads(OUT.read_text(encoding="utf-8"))
        old_keys = [f"{r['id']}|{r['variant']}" for r in old["rows"]]
        cache = {name: dict(zip(old_keys, scores)) for name, scores in old["scores"].items()}
    OUT.parent.mkdir(exist_ok=True)
    for name in DETECTORS:
        known = cache.get(name, {})
        todo = [i for i, k in enumerate(keys) if k not in known]
        start = time.time()
        new = score_texts(
            name, [texts[i] for i in todo],
            progress=lambda done, total: done % 320 == 0 and print(
                f"{name} {done}/{total} {time.time() - start:.0f}s", file=sys.stderr, flush=True)
        ) if todo else []
        known.update({keys[i]: s for i, s in zip(todo, new)})
        result["scores"][name] = [known[k] for k in keys]
        OUT.write_text(json.dumps(result), encoding="utf-8")
        print(f"{name}: {len(todo)} new texts in {time.time() - start:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
