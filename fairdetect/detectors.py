"""Three open detectors that run on CPU. Every scorer returns one float per text,
higher = more AI-like. Models are pinned to a Hub revision and cached in .cache/hf."""
import os
from pathlib import Path

# Project-local cache, and never send a stored account token with the download.
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent.parent / ".cache" / "hf"))
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ.pop("HF_TOKEN", None)

import torch  # noqa: E402
from transformers import (AutoModelForCausalLM, AutoModelForSequenceClassification,  # noqa: E402
                          AutoTokenizer)

MAX_TOKENS = 512  # RoBERTa's limit; applied to every detector so they see the same text

DETECTORS = {
    # RoBERTa-base fine-tuned by OpenAI on GPT-2 outputs (2019).
    "roberta_openai": {
        "kind": "classifier", "model_id": "openai-community/roberta-base-openai-detector",
        "revision": "6cba99c003b711c7fe94f8a3aa2be35a792cb6fa", "licence": "MIT",
        "ai_label": "Fake", "default_threshold": 0.5,
    },
    # RoBERTa-base fine-tuned on HC3 (human vs ChatGPT answers), Guo et al. 2023.
    "roberta_hc3": {
        "kind": "classifier", "model_id": "Hello-SimpleAI/chatgpt-detector-roberta",
        "revision": "d2b342c61775d5dd0221808a79983ed3b86ffd86",
        "licence": "none declared on the model card",
        "ai_label": "ChatGPT", "default_threshold": 0.5,
    },
    # Likelihood baseline: mean per-token log-likelihood under GPT-2 small (= -log perplexity).
    # It has no published operating point, so it is only evaluated at calibrated thresholds.
    "gpt2_loglik": {
        "kind": "lm", "model_id": "openai-community/gpt2",
        "revision": "607a30d783dfa663caf39e06633721c8d4cfcd7e", "licence": "MIT",
        "default_threshold": None,
    },
}


@torch.no_grad()
def _classifier_batch(model, enc, ai_index):
    return torch.softmax(model(**enc).logits, dim=-1)[:, ai_index]


@torch.no_grad()
def _lm_batch(model, enc):
    """Mean log p(token_t | tokens_<t) over real (unpadded) tokens t >= 1."""
    logits = model(**enc).logits[:, :-1]
    targets = enc["input_ids"][:, 1:]
    mask = enc["attention_mask"][:, 1:].to(logits.dtype)
    logp = torch.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return (logp * mask).sum(1) / mask.sum(1)


def score_texts(name, texts, batch_size=16, progress=None):
    spec = DETECTORS[name]
    load = dict(revision=spec["revision"], token=False)
    tok = AutoTokenizer.from_pretrained(spec["model_id"], **load)
    if spec["kind"] == "classifier":
        model = AutoModelForSequenceClassification.from_pretrained(spec["model_id"], **load)
        ai_index = model.config.label2id[spec["ai_label"]]
    else:
        model = AutoModelForCausalLM.from_pretrained(spec["model_id"], **load)
        tok.pad_token = tok.eos_token  # GPT-2 has none; padded positions are masked out
    model.eval()

    scores = [0.0] * len(texts)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths per batch
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True,
                  truncation=True, max_length=MAX_TOKENS)
        out = (_classifier_batch(model, enc, ai_index) if spec["kind"] == "classifier"
               else _lm_batch(model, enc))
        for i, value in zip(idx, out.tolist()):
            scores[i] = value
        if progress:
            progress(min(start + batch_size, len(order)), len(order))
    return scores
