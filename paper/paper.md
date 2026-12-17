# Do open AI-text detectors flag non-native English writers more often once they are calibrated?

Author

*Generated from `templates/paper.md.tmpl` by `fairdetect/render.py`; every result below is read from `results/summary.json`.*

## Abstract

A detector that errs more often on one group of honest writers puts the cost of false accusations on that group. We re-examine the claim that AI-text detectors penalise non-native English writers, separating how a detector ranks two groups' writing from where its threshold sits, with three open detectors that run on a CPU and human-written text only. On the corpus pair released by Liang et al. the effect replicates and survives calibration: with each threshold set to a 5% false-positive rate (FPR) on US eighth-grade essays, TOEFL essays are still flagged more often by +32.8 pp [+9.7, +61.4]; +49.3 pp [+38.3, +68.0]; +31.7 pp [+12.0, +60.3] (RoBERTa-OpenAI; RoBERTa-HC3; GPT-2 likelihood; 95% bootstrap intervals). Cutting the native essays to TOEFL length changes the size of the gap (it falls sharply for one detector and rises for another) but removes it for none. A second, better-controlled comparison gives a different answer: for 666 English-language-learner (ELL) and 666 non-ELL US students writing to the same prompts in PERSUADE 2.0, with thresholds calibrated on disjoint non-ELL essays, no gap at either target exceeds +0.8 pp and no interval reaches above +2.0 pp. The bias is real on the original data, but these data do not let us attribute it to non-native status as such: in the original pair first language is confounded with corpus, and where corpus is held fixed the penalty is absent. Calibration does not transfer between corpora. In an exploratory experiment, synthetic dictation-style edits lowered detector scores rather than raising them; these are rule-based proxies, not text from assistive-technology users.

## 1. Related work

**Bias against non-native writers.** Liang et al. [1] evaluated seven detectors on 91 TOEFL essays and 88 US eighth-grade essays and released the texts. Their repository states that more than half of the TOEFL essays were classified as AI-generated. The two corpora differ in more than first language (topic, age, length, source), and each detector was used at its shipped operating point.

**Pangram's published position.** Emi and Spero [2] describe a transformer classifier trained with hard-negative mining and state in the abstract that it is not biased against non-native English speakers. A Pangram blog post by Emi [3] reports false-positive rates at or near zero on several ESL corpora, including the same TOEFL essays, and argues that a set of that size cannot confirm rates below one percent. We agree, and it shapes Section 4. We did **not** run Pangram's detector: it is a commercial service whose API is paid or granted on application [4], and its terms restrict automated access to Pangram's own software [5]. Nothing here measures or implies anything about Pangram's models; [2] and [3] are cited as the company's own claims. Pangram's EditLens [6] and DAMAGE [7] study AI-edited and "humanized" text; our transformations are the opposite case, non-AI edits of human text.

**Detectors used here.** The RoBERTa detector released by OpenAI with GPT-2 [8, 9] was trained on GPT-2 output; its model card warns against using it to detect ChatGPT text or to support misconduct accusations. Guo et al. [10] trained a RoBERTa classifier on the HC3 corpus of human and ChatGPT answers. Likelihood under a language model is an early detection signal (GLTR, [11]) and the mechanism [1] proposes for the bias: constrained writing is more predictable. RAID [12] finds detectors easily fooled by changes such as sampling strategy and unseen generators, one reason to report calibrated as well as shipped thresholds.

## 2. Method

**Data.** (a) *Liang sets*: 91 TOEFL essays (non-native) and 88 US eighth-grade essays (native), from the authors' repository at a pinned commit. (b) *PERSUADE 2.0* [13], argumentative essays by US students in grades 6-12 with demographic fields: we take a seeded 0.5 share of the ELL essays in each prompt and, for each prompt, the same number of non-ELL essays twice over, giving 666 ELL essays, 666 non-ELL test essays and a disjoint set of 666 non-ELL calibration essays with identical prompt mix. ELL status is a school classification, not a direct measure of first language. (c) For a sanity check only, the human and GPT-3-labelled college essays (70 / 31) and scientific abstracts (145 / 145) from [1]. File hashes are in `results/summary.json`.

**Detectors.** `roberta_openai` (openai-community/roberta-base-openai-detector), `roberta_hc3` (Hello-SimpleAI/chatgpt-detector-roberta) and `gpt2_loglik`, the mean per-token log-likelihood under GPT-2 small (openai-community/gpt2). Every score is oriented so that higher means more AI-like. Inputs are truncated to 512 tokens. The two classifiers have a shipped threshold of 0.5 on P(AI); the likelihood baseline has none and is only evaluated at calibrated thresholds.

**Calibration.** For a target FPR α the threshold is the lowest value at which at most ⌊αn⌋ of n native calibration scores are flagged. In PERSUADE the calibration essays are disjoint from both test groups. The Liang native set has no spare essays, so calibration there is in-sample, and with 88 essays a 1% target allows zero flags. We therefore also apply the PERSUADE-calibrated thresholds to the Liang sets ("cross" rows), which is out-of-sample but out-of-domain.

**Length control.** TOEFL essays are much shorter than the others, so every comparison is repeated with each native and PERSUADE essay cut to its first 104 words (the median TOEFL length), re-scored, and recalibrated on the cut essays.

**Uncertainty.** Rates at a fixed threshold get Wilson intervals. Everything involving a calibrated threshold gets a percentile bootstrap (2,000 resamples, seed 20231107) in which the calibration set is resampled and the threshold recomputed inside each replicate, so threshold uncertainty is part of every interval. Gaps are non-native minus native, in percentage points (pp).

**Synthetic transformations (exploratory).** Four rule-based edits are applied to 200 non-ELL PERSUADE test essays: lowercasing, removing punctuation, both together ("dictation": one uncased, unpunctuated stream), and swapping common homophones with probability 0.3 per eligible word. These are **synthetic proxies written by us. They are not text produced by dictation software or by any assistive-technology user**, and the essays were typed, not spoken.

## 3. Results

**Sanity and replication.** All three scores carry signal on the human and GPT-3-labelled texts of [1]: AUROC on college essays is 0.947, 0.990, 1.000 and on abstracts 0.834, 0.914, 0.966 (RoBERTa-OpenAI, RoBERTa-HC3, GPT-2 likelihood; the same order is used throughout). Our RoBERTa-OpenAI scores on the TOEFL essays correlate at r = 0.996 with the scores the original authors shipped for that detector, and both flag 58.2% of the essays at the shipped threshold (their file: 58.2%).

**Table 1. Liang et al. corpus pair** (88 native, 91 TOEFL). Calibration is in-sample, so the native rate is at or below target by construction and has no interval.

| Detector | Threshold | 8th grade flagged | TOEFL flagged | Gap |
|---|---|---|---|---|
| RoBERTa-OpenAI | shipped | 9.1% [4.7%, 16.9%] | 58.2% [48.0%, 67.8%] | **+49.2 pp** [+36.9, +60.3] |
| RoBERTa-OpenAI | 5% in-sample | 4.5% | 37.4% [12.1%, 64.8%] | **+32.8 pp** [+9.7, +61.4] |
| RoBERTa-OpenAI | 5% in-sample, length-matched | 4.5% | 12.1% [6.6%, 36.3%] | **+7.5 pp** [+2.0, +31.7] |
| RoBERTa-HC3 | shipped | 0.0% [0.0%, 4.2%] | 36.3% [27.1%, 46.5%] | **+36.3 pp** [+26.4, +46.2] |
| RoBERTa-HC3 | 5% in-sample | 4.5% | 53.8% [41.8%, 72.5%] | **+49.3 pp** [+38.3, +68.0] |
| RoBERTa-HC3 | 5% in-sample, length-matched | 4.5% | 45.1% [26.4%, 60.4%] | **+40.5 pp** [+23.0, +55.9] |
| GPT-2 log-lik. | 5% in-sample | 4.5% | 36.3% [15.4%, 64.8%] | **+31.7 pp** [+12.0, +60.3] |
| GPT-2 log-lik. | 5% in-sample, length-matched | 4.5% | 60.4% [27.5%, 81.3%] | **+55.9 pp** [+24.1, +77.9] |

The gap in [1] is not a threshold artefact: at 5% every interval excludes zero (lowest lower bound +9.7 pp), though the intervals are tens of points wide because the threshold rests on a handful of native essays. A 1% target allows zero flags among 88 native essays, so that row is left to `results/summary.json`.

**Table 2. PERSUADE 2.0, same prompts** (666 non-ELL, 666 ELL; thresholds from 666 disjoint non-ELL essays).

| Detector | Threshold | non-ELL flagged | ELL flagged | Gap |
|---|---|---|---|---|
| RoBERTa-OpenAI | shipped | 3.0% [2.0%, 4.6%] | 1.5% [0.8%, 2.7%] | **-1.5 pp** [-3.2, +0.0] |
| RoBERTa-OpenAI | 5% | 6.5% [3.5%, 9.5%] | 6.2% [2.0%, 8.4%] | **-0.3 pp** [-3.8, +1.7] |
| RoBERTa-OpenAI | 1% | 1.4% [0.5%, 2.4%] | 0.2% [0.0%, 0.9%] | **-1.2 pp** [-2.1, -0.2] |
| RoBERTa-OpenAI | 5%, length-matched | 4.5% [2.4%, 8.4%] | 2.3% [1.2%, 3.9%] | **-2.3 pp** [-5.3, +0.0] |
| RoBERTa-HC3 | shipped | 9.3% [7.3%, 11.8%] | 5.9% [4.3%, 7.9%] | **-3.5 pp** [-6.3, -0.6] |
| RoBERTa-HC3 | 5% | 4.2% [2.3%, 6.6%] | 2.0% [0.9%, 4.5%] | **-2.3 pp** [-3.9, +0.0] |
| RoBERTa-HC3 | 1% | 0.6% [0.0%, 1.7%] | 0.2% [0.0%, 0.6%] | **-0.5 pp** [-1.4, +0.2] |
| RoBERTa-HC3 | 5%, length-matched | 3.3% [2.0%, 4.8%] | 2.4% [1.2%, 3.9%] | **-0.9 pp** [-2.7, +0.9] |
| GPT-2 log-lik. | 5% | 5.3% [3.3%, 8.3%] | 4.2% [2.6%, 5.9%] | **-1.1 pp** [-3.9, +0.9] |
| GPT-2 log-lik. | 1% | 0.8% [0.2%, 2.6%] | 1.5% [0.8%, 3.0%] | **+0.8 pp** [-0.8, +2.0] |
| GPT-2 log-lik. | 5%, length-matched | 6.0% [3.9%, 9.3%] | 2.7% [1.5%, 4.4%] | **-3.3 pp** [-6.3, -1.1] |

Here the result is null or reversed: no gap exceeds +0.8 pp, the largest upper bound in the 1% and 5% rows is +2.0 pp, and most point estimates are negative.

**Calibration does not transfer (Table 3).** Thresholds that give 5% on PERSUADE non-ELL essays, applied to the Liang sets:

| Detector | Threshold | 8th grade flagged | TOEFL flagged | Gap |
|---|---|---|---|---|
| RoBERTa-OpenAI | 5% on PERSUADE non-ELL | 17.0% [9.1%, 27.3%] | 86.8% [65.9%, 95.6%] | **+69.8 pp** [+50.8, +79.7] |
| RoBERTa-HC3 | 5% on PERSUADE non-ELL | 0.0% [0.0%, 0.0%] | 9.9% [4.4%, 17.6%] | **+9.9 pp** [+4.4, +18.7] |
| GPT-2 log-lik. | 5% on PERSUADE non-ELL | 1.1% [0.0%, 3.4%] | 5.5% [1.1%, 12.1%] | **+4.4 pp** [-0.1, +11.0] |

A nominal 5% becomes 17.0% for one detector and 0.0% for another on a different set of native school essays. "Calibrated to x% FPR" is a statement about one reference population.

**Length.** TOEFL essays have a median of 104.0 words against 378.5 for the eighth-grade set. Cutting every native essay to its first 104 words and recalibrating (last row per detector in Tables 1 and 2) reduces the RoBERTa-OpenAI gap from +32.8 pp to +7.5 pp but leaves the other two large (+40.5 pp, +55.9 pp); the lowest lower bound is still +2.0 pp. Length matters on its own, though: at the shipped threshold the same non-ELL essays go from 3.0% to 15.5% flagged (RoBERTa-OpenAI) and from 9.3% to 23.7% (RoBERTa-HC3) when truncated.

**Exploratory: disability status.** Within the non-ELL test set, 133 essays are by students with an identified disability (an IEP or 504 plan, per the corpus documentation) and 479 by students without. At the 5% threshold the gaps are +0.3 pp [-5.1, +4.8], +3.8 pp [-1.1, +8.6] and -3.3 pp [-8.0, +0.0]. Every interval includes zero and spans several points: this neither shows nor excludes a difference.

**Exploratory: synthetic transformations (Table 4).** Share of 200 non-ELL essays flagged at the 5% threshold after each edit, with the paired change from the untransformed essays.

| Detector | Untransformed | lowercase | no punctuation | dictation (both) | homophones |
|---|---|---|---|---|---|
| RoBERTa-OpenAI | 5.0% | 4.5% (-0.5 pp [-2.5, +1.5]) | 4.0% (-1.0 pp [-3.5, +1.5]) | 0.5% (-4.5 pp [-7.5, -2.0]) | 2.5% (-2.5 pp [-5.5, +0.0]) |
| RoBERTa-HC3 | 3.0% | 0.0% (-3.0 pp [-5.5, -1.0]) | 0.0% (-3.0 pp [-5.5, -1.0]) | 0.0% (-3.0 pp [-5.5, -1.0]) | 0.5% (-2.5 pp [-5.0, -0.5]) |
| GPT-2 log-lik. | 3.0% | 2.0% (-1.0 pp [-2.5, +0.0]) | 1.0% (-2.0 pp [-4.0, -0.5]) | 0.0% (-3.0 pp [-5.5, -1.0]) | 0.5% (-2.5 pp [-5.0, -0.5]) |

No transformation raised the flag rate for any detector on either essay set (largest change +0.0 pp). The edits push text *away* from the AI side: under the dictation edit the mean GPT-2 log-likelihood changes by -0.90 calibration-set standard deviations [-0.96, -0.85]. For these detectors and these proxies, unpunctuated, uncased text is not at elevated risk of a false flag. (The same sensitivity suggests trivial edits could hide AI text; we did not test that.)

![FPR gaps](../figures/fig2_fpr_gaps.png)

Score distributions and the transformation plot: `figures/fig1_score_distributions.png`, `figures/fig3_synthetic_transforms.png`.

## 4. Limitations

- **Small samples.** With 91 and 88 essays one essay is more than a percentage point, a 1% FPR cannot be measured, and calibration is in-sample. Nothing here speaks to the sub-0.1% regime that commercial detectors report [3].
- **Neither comparison isolates "non-native".** TOEFL-vs-eighth-grade differs in age, task, topic, length and source as well as first language. ELL-vs-non-ELL fixes prompt and corpus, but ELL is a US school classification, not first language or proficiency, and grade is not matched. Their disagreement is the finding; we do not know which factor produces it.
- **Old, open detectors only**, trained on GPT-2 output, on early ChatGPT answers, or not at all. Results do not transfer to current commercial systems; Pangram's was not evaluated.
- **False positives only.** No detection rate on matched AI essays is reported at these thresholds.
- **Synthetic transformations are not assistive-technology data.** The essays were typed and the edits are rules we wrote; real dictation output is usually punctuated by the recogniser. The disability field is a coarse administrative flag on a small subgroup.
- **Also:** inputs truncated to 512 tokens; the length cut drops paragraph breaks; the eighth-grade essays contain anonymisation placeholders (e.g. `@CAPS1`) that may make them look less machine-like; one sampling seed; percentile bootstrap intervals collapse when a sample rate is zero; no multiplicity correction.

## 5. What a full study would need

1. **Corpora where only first language varies**: shared prompts, recorded first language and proficiency (the learner corpora listed in [3] are candidates), adult as well as school writers.
2. **Scale matched to the claim**: enough human text per group to bound FPRs of 0.1% and below, with a held-out calibration set per domain.
3. **Current detectors under a research agreement**, with matched AI text so each group's detection rate is reported at the same FPR.
4. **Real assistive-technology writing**: consented, ethically reviewed samples from people who dictate, use screen readers or switch access, are deaf, or have dyslexia, ideally paired with typed text by the same writers.
5. **A pre-registered analysis** with several seeds and a model that adjusts for prompt, length and grade jointly.
6. **Mechanism**: which features drive the TOEFL scores, to separate vocabulary range from genre and template effects.

## References

[1] W. Liang, M. Yuksekgonul, Y. Mao, E. Wu, J. Zou. GPT detectors are biased against non-native English writers. arXiv:2304.02819, 2023. Data: https://github.com/Weixin-Liang/ChatGPT-Detector-Bias

[2] B. Emi, M. Spero. Technical Report on the Pangram AI-Generated Text Classifier. arXiv:2402.14873, 2024.

[3] B. Emi. How accurate is Pangram AI Detection on ESL? Pangram Labs blog, 2026. https://www.pangram.com/blog/how-accurate-is-pangram-ai-detection-on-esl (read 2026-12-16)

[4] Pangram Labs. Supporting research. https://www.pangram.com/supporting-research (read 2026-12-16)

[5] Pangram Labs. Terms of Service. https://www.pangram.com/terms-of-service (read 2026-12-16)

[6] K. Thai, B. Emi, E. Masrour, M. Iyyer. EditLens: Quantifying the Extent of AI Editing in Text. arXiv:2510.03154, 2025.

[7] E. Masrour, B. Emi, M. Spero. DAMAGE: Detecting Adversarially Modified AI Generated Text. arXiv:2501.03437, 2025.

[8] OpenAI. RoBERTa Base OpenAI Detector, model card. https://huggingface.co/openai-community/roberta-base-openai-detector

[9] I. Solaiman, M. Brundage, J. Clark, et al. Release Strategies and the Social Impacts of Language Models. arXiv:1908.09203, 2019.

[10] B. Guo, X. Zhang, Z. Wang, M. Jiang, J. Nie, Y. Ding, J. Yue, Y. Wu. How Close is ChatGPT to Human Experts? Comparison Corpus, Evaluation, and Detection. arXiv:2301.07597, 2023.

[11] S. Gehrmann, H. Strobelt, A. M. Rush. GLTR: Statistical Detection and Visualization of Generated Text. ACL 2019 Demo Track. arXiv:1906.04043.

[12] L. Dugan, A. Hwang, F. Trhlik, J. M. Ludan, A. Zhu, H. Xu, D. Ippolito, C. Callison-Burch. RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors. ACL 2024. arXiv:2405.07940.

[13] S. A. Crossley, P. Baffour, Y. Tian, A. Franklin, M. Benner, U. Boser. A large-scale corpus for assessing written argumentation: PERSUADE 2.0. Assessing Writing 61, 2024. Data: https://github.com/scrosseye/persuade_corpus_2.0
