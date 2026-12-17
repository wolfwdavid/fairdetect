"""Download (pinned + hashed) and load the two public corpora.

Run `uv run python -m fairdetect.data` to fetch everything into data/raw/ (git-ignored).
Nothing is uploaded and no credentials are used.
"""
import csv
import hashlib
import json
import random
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
SEED = 20231107

# Liang et al. 2023, https://github.com/Weixin-Liang/ChatGPT-Detector-Bias (README: MIT badge).
LIANG_COMMIT = "1d05ed8242d4694a0ed7b73a79c52be8864470f9"
LIANG_URL = ("https://raw.githubusercontent.com/Weixin-Liang/ChatGPT-Detector-Bias/"
             f"{LIANG_COMMIT}/Data_and_Results/")
# set name -> (path in repo, sha256, is_ai)
LIANG_FILES = {
    "toefl": ("Human_Data/TOEFL_real_91/data.json",
              "d5e2bf0bd4831262d60aa936b2ac8e532bd3859067411288b6c22ed16867666b", False),
    "hewlett": ("Human_Data/HewlettStudentEssay_real_88/data.json",
                "6145e4e8bf36b780624626b31a783d7ca97696e1e14ae6d13c083b79da2f042d", False),
    "college_human": ("Human_Data/CollegeEssay_real_70/data.json",
                      "37534035e5ad8bbb7a362433644b38c6b8d45ad9c444836cc89a7013eb0d9917", False),
    "college_gpt3": ("GPT_Data/CollegeEssay_gpt3_31/data.json",
                     "2e11f35d067ec8aa2c5b844cb3a00b2d4e87d87cf5d012b566869c109273afe0", True),
    "abstract_human": ("Human_Data/CS224N_real_145/data.json",
                       "fa62fd0355b7121283feb3ee4468bd0db23ba7847806a04d4a754f77b723a31d", False),
    "abstract_gpt3": ("GPT_Data/CS224N_gpt3_145/data.json",
                      "4c5d1e6e3d8d479684245d154e334bc076d1ccd4e315f4a8c4be3b3fba9a565e", True),
}
# Scores the original authors recorded for the same open RoBERTa detector on the TOEFL set.
LIANG_REFERENCE = ("Human_Data/TOEFL_real_91/HFOpenAI.json",
                   "ca1993970a87c5e95cd1e5a90da0cec1fc85c3c3719de7d809af90bb44de1391")

# PERSUADE 2.0 (Crossley et al. 2024), https://github.com/scrosseye/persuade_corpus_2.0, CC BY 4.0.
PERSUADE_URL = ("https://drive.usercontent.google.com/download"
                "?id=13phHyDzIsb0MHyJr6q-B-qIa9P2tM135&export=download&confirm=t")
PERSUADE_SHA256 = "f61319edd8bf16a982711ea0399fad59c05afaec05cdf0767f16a2c05c467e23"
PERSUADE_SAMPLE = RAW / "persuade_sample.jsonl"
# Share of each prompt's ELL essays that is scored. 0.5 keeps three CPU-only detector passes
# to about an hour and a half; 1.0 uses all 1,330 ELL essays.
PERSUADE_FRACTION = 0.5


def _fetch(url, dest, sha256):
    """Download to `dest` unless a file with the right hash is already there."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"downloading {url}", file=sys.stderr)
        with urllib.request.urlopen(url) as resp, open(dest, "wb") as out:
            while chunk := resp.read(1 << 20):
                out.write(chunk)
    digest = hashlib.sha256()
    with open(dest, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    if digest.hexdigest() != sha256:
        raise RuntimeError(f"{dest} has sha256 {digest.hexdigest()}, expected {sha256}")


def sample_persuade(essays, seed=SEED, fraction=1.0):
    """Prompt-matched sample: `fraction` of each prompt's ELL essays, plus up to 2x as many
    non-ELL essays from the same prompt, split evenly into a calibration and a test half.

    `essays` are dicts with id, prompt and ell ("Yes"/"No"); returns {id: split}.
    """
    rng = random.Random(seed)
    by_prompt = defaultdict(lambda: {"Yes": [], "No": []})
    for e in essays:
        if e["ell"] in ("Yes", "No"):
            by_prompt[e["prompt"]][e["ell"]].append(e["id"])
    split = {}
    for prompt in sorted(by_prompt):
        ell, native = sorted(by_prompt[prompt]["Yes"]), sorted(by_prompt[prompt]["No"])
        rng.shuffle(ell)
        rng.shuffle(native)
        ell = ell[:round(fraction * len(ell))]
        half = min(len(ell), len(native) // 2)
        split.update({i: "persuade_ell" for i in ell})
        split.update({i: "persuade_native_test" for i in native[:half]})
        split.update({i: "persuade_native_calib" for i in native[half:2 * half]})
    return split


def _build_persuade_sample(csv_path):
    """The CSV has one row per discourse element; keep one row per essay."""
    csv.field_size_limit(1 << 30)
    essays = {}
    with open(csv_path, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            essays.setdefault(row["essay_id_comp"], {
                "id": row["essay_id_comp"], "text": row["full_text"],
                "ell": row["ell_status"].strip(), "prompt": row["prompt_name"],
                "grade": row["grade_level"].strip(),
                "disability": row["student_disability_status"].strip(),
            })
    split = sample_persuade(essays.values(), fraction=PERSUADE_FRACTION)
    with open(PERSUADE_SAMPLE, "w", encoding="utf-8") as out:
        for essay_id in sorted(split):
            out.write(json.dumps({**essays[essay_id], "set": split[essay_id]}) + "\n")
    print(f"{len(essays)} essays in corpus, {len(split)} sampled", file=sys.stderr)


def download():
    for path, sha256, _ in LIANG_FILES.values():
        _fetch(LIANG_URL + path, RAW / "liang" / path, sha256)
    _fetch(LIANG_URL + LIANG_REFERENCE[0], RAW / "liang" / LIANG_REFERENCE[0], LIANG_REFERENCE[1])
    if not PERSUADE_SAMPLE.exists():
        csv_path = RAW / "persuade_train.csv"
        _fetch(PERSUADE_URL, csv_path, PERSUADE_SHA256)
        _build_persuade_sample(csv_path)
        csv_path.unlink()  # 617 MB; the sample is all the study reads


def load_items():
    """All texts as dicts: id, set, text, is_ai, plus PERSUADE metadata where present."""
    items = []
    for name, (path, _, is_ai) in LIANG_FILES.items():
        docs = json.loads((RAW / "liang" / path).read_text(encoding="utf-8"))
        items += [{"id": f"{name}:{i}", "set": name, "text": d["document"], "is_ai": is_ai}
                  for i, d in enumerate(docs)]
    with open(PERSUADE_SAMPLE, encoding="utf-8") as f:
        items += [{**json.loads(line), "is_ai": False} for line in f]
    return items


def load_liang_reference_scores():
    path = RAW / "liang" / LIANG_REFERENCE[0]
    return [d["score"] for d in json.loads(path.read_text(encoding="utf-8"))]


if __name__ == "__main__":
    download()
    counts = defaultdict(int)
    for item in load_items():
        counts[item["set"]] += 1
    print(json.dumps(counts, indent=2))
