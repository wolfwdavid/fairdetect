# Do open AI-text detectors flag non-native English writers more often once calibrated?

**Finding.** On Liang et al.'s original essays the bias against non-native writers replicates and survives calibration: at a threshold giving 5% false positives on US eighth-grade essays, TOEFL essays are flagged more often by +32.8 pp [+9.7, +61.4]; +49.3 pp [+38.3, +68.0]; +31.7 pp [+12.0, +60.3] (RoBERTa-OpenAI; RoBERTa-HC3; GPT-2 likelihood; 95% bootstrap intervals, n = 91 vs 88). In a same-prompt comparison of 666 ELL and 666 non-ELL US students the gap is absent: -0.3 pp [-3.8, +1.7]; -2.3 pp [-3.9, +0.0]; -1.1 pp [-3.9, +0.9]. So the effect is real on the original corpus pair, but this study cannot attribute it to being a non-native writer.

Secondary, exploratory: synthetic dictation-style edits (a rule-based proxy, **not** data from assistive-technology users) never raised the flag rate; the largest change across detectors and edits was +0.0 pp.

Write-up: [`paper/paper.md`](paper/paper.md). All numbers in this file and in the paper are rendered from [`results/summary.json`](results/summary.json) by `fairdetect/render.py`; edit `templates/`, not the rendered files.

![FPR gaps](figures/fig2_fpr_gaps.png)

## Why it matters

A false "AI-written" flag is an accusation, and it matters who receives it. If detectors err more on people who write under constraints (a second language, a disability, an assistive tool), then deploying them moves the cost of AI misuse onto those writers. The usual evidence for that worry is one comparison of two small, very different corpora at each detector's shipped threshold. This project checks how much of it is the threshold (little: the gap survives calibration), how much is essay length (some, for one detector), and whether it shows up when corpus and prompt are held fixed (it does not). It also shows that "calibrated to 5% FPR" does not travel: the PERSUADE-calibrated threshold flags 17.0% [9.1%, 27.3%] of a different set of native school essays with one detector and 0.0% with another.

Pangram Labs' detector is **not** evaluated here: it is a commercial service without a free documented way to run a study like this, so its published ESL results are only cited in the paper as the company's own claims. This is independent work with no affiliation.

## Method in five lines

1. Human-written essays only: 91 TOEFL vs 88 US eighth-grade essays (Liang et al. 2023), and 666 ELL vs 666 non-ELL essays from PERSUADE 2.0, prompt-matched, plus 666 disjoint non-ELL essays for calibration.
2. Three open detectors on CPU with PyTorch/transformers: two RoBERTa classifiers (`openai-community/roberta-base-openai-detector`, `Hello-SimpleAI/chatgpt-detector-roberta`) and mean token log-likelihood under GPT-2 small.
3. False-positive rate per group at the shipped 0.5 threshold, then at thresholds calibrated to 1% and 5% FPR on native writers.
4. Wilson intervals for fixed thresholds; a 2,000-resample bootstrap that re-calibrates the threshold inside every replicate for everything else; a length-matched rerun with native essays cut to 104 words.
5. Exploratory: the same essays after **synthetic** dictation-style edits (no casing, no punctuation, homophone swaps). Proxy only; not data from assistive-technology users.

## Reproduce

Windows 11, CPU only, Python via `uv`. Scoring takes well over an hour of CPU (timings of the run behind these numbers: [`results/score_run.log`](results/score_run.log)); everything else takes seconds to a few minutes.

```bash
uv sync                               # CPU-only PyTorch, pinned in uv.lock
uv run pytest                         # no model or data needed
uv run python -m fairdetect.data      # downloads + sha256-checks the corpora into data/raw/ (git-ignored)
uv run python -m fairdetect.score     # -> results/scores.json (models cached in .cache/hf, git-ignored)
uv run python -m fairdetect.analyze   # -> results/summary.json
uv run python -m fairdetect.figures   # -> figures/*.png
uv run python -m fairdetect.render    # -> README.md, paper/paper.md
```

| Resource | Source | Licence | Pin |
|---|---|---|---|
| Liang et al. essays | https://github.com/Weixin-Liang/ChatGPT-Detector-Bias | MIT (README badge; no LICENSE file) | commit `1d05ed8242d4694a0ed7b73a79c52be8864470f9` |
| PERSUADE 2.0 | https://github.com/scrosseye/persuade_corpus_2.0 | CC BY 4.0 | sha256 `f61319edd8bf16a982711ea0399fad59c05afaec05cdf0767f16a2c05c467e23` |
| `openai-community/roberta-base-openai-detector` | Hugging Face Hub | MIT | `6cba99c003b711c7fe94f8a3aa2be35a792cb6fa` |
| `Hello-SimpleAI/chatgpt-detector-roberta` | Hugging Face Hub | none declared on the model card | `d2b342c61775d5dd0221808a79983ed3b86ffd86` |
| `openai-community/gpt2` | Hugging Face Hub | MIT | `607a30d783dfa663caf39e06633721c8d4cfcd7e` |

No essay text is committed: the essays inside both corpora come from third parties, so the repository ships a download script and per-essay scores only. Test output from the run behind these numbers is in [`results/pytest_output.txt`](results/pytest_output.txt).

## Limits

- **91 and 88 essays.** One essay is over a percentage point. The 1% target cannot be measured on the Liang pair, calibration there is in-sample, and the intervals are tens of points wide.
- **Not a test of "non-native".** One comparison confounds first language with corpus, age, topic and length; the other uses a US school ELL flag, not first language or proficiency. They disagree and this study cannot say why.
- **Three old open detectors.** Nothing here transfers to current commercial detectors. No claim is made about Pangram's.
- **False positives only.** No detection rate on matched AI essays is reported at these thresholds.
- **The assistive-technology part is a proxy.** Typed essays, edited by rules. No dictation recordings, no assistive-technology users, no claim about them. The disability comparison (133 essays) is exploratory and inconclusive.
- **No resolution below about a percentage point.** The sub-0.1% false-positive rates vendors report are out of reach at this sample size.
- **Only a 0.5 share of the available ELL essays** was scored (666), to keep CPU time manageable; one sampling seed; no multiplicity correction.
