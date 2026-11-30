# Tokenizer study: analysis

Written by `scripts/analyze.py` from the files in `results/`. The questions, tests and
decision rules were fixed beforehand in `research_questions.md`.

## Replicated configurations

`unigram_8000` and `bpe_16000` were given further seeds, having had the highest validation
chrF++ at seed 1 when that choice was made. Values are mean ± sample standard
deviation.

| Configuration | Seeds | Valid chrF++ | Valid BLEU | Test chrF++ | Test BLEU |
|---|---|---|---|---|---|
| unigram_8000 | 3 | 44.21 ± 0.26 | 17.95 ± 0.23 | 43.50 ± 0.06 | 16.39 ± 0.16 |
| bpe_16000 | 3 | 44.17 ± 0.29 | 17.86 ± 0.75 | 43.30 ± 0.20 | 16.18 ± 0.48 |

Seed noise on test chrF++: s = 0.15. A difference is called supported only if
its bootstrap p-value is below the threshold and it exceeds 2s = 0.30.

Paired bootstrap of the seed-1 outputs, `bpe_16000` minus `unigram_8000`:

| Split | Δ chrF++ | p | Δ BLEU | p |
|---|---|---|---|---|
| valid | -0.25 | 0.125 | -1.03 | 0.002 |
| test | -0.07 | 0.228 | -0.93 | <0.001 |

## RQ1: Unigram against BPE at equal vocabulary size

Test set, seed 1, threshold p < 0.0167.

| Vocabulary | BPE chrF++ | Unigram chrF++ | Δ (Unigram - BPE) | p | Verdict |
|---|---|---|---|---|---|
| 8k | 43.40 | 43.47 | +0.07 | 0.231 | no difference detected |
| 16k | 43.40 | 43.43 | +0.03 | 0.320 | no difference detected |
| 32k | 42.59 | 43.10 | +0.51 | <0.001 | supported |

## RQ2: vocabulary size

Test set, seed 1, threshold p < 0.0083.

| Algorithm | Sizes | chrF++ | Δ | p | Verdict |
|---|---|---|---|---|---|
| bpe | 8k → 16k | 43.40 → 43.40 | -0.00 | 0.409 | no difference detected |
| bpe | 16k → 32k | 43.40 → 42.59 | -0.81 | <0.001 | supported |
| bpe | 8k → 32k | 43.40 → 42.59 | -0.81 | <0.001 | supported |
| unigram | 8k → 16k | 43.47 → 43.43 | -0.04 | 0.286 | no difference detected |
| unigram | 16k → 32k | 43.43 → 43.10 | -0.32 | 0.014 | no difference detected |
| unigram | 8k → 32k | 43.47 → 43.10 | -0.37 | 0.011 | no difference detected |

Sizes ranked by test chrF++:

- bpe: 8k > 16k > 32k
- unigram: 8k > 16k > 32k

The two algorithms rank the sizes in the same order. On validation the orders are
bpe: 16k > 8k > 32k; unigram: 8k > 32k > 16k. An order between sizes whose difference is not supported
carries no weight.

## RQ3: source-side fertility and chrF++

| Tokenizer | Source fertility | Valid chrF++ | Test chrF++ |
|---|---|---|---|
| bpe_8000 | 2.200 | 43.85 | 43.40 |
| bpe_16000 | 1.902 | 44.17 | 43.40 |
| bpe_32000 | 1.686 | 43.45 | 42.59 |
| unigram_8000 | 2.161 | 44.42 | 43.47 |
| unigram_16000 | 1.897 | 43.98 | 43.43 |
| unigram_32000 | 1.672 | 44.08 | 43.10 |

Spearman rank correlation with a two-sided exact permutation test:

| Split | n | rho | p |
|---|---|---|---|
| test | 6 | +0.66 | 0.175 |
| valid | 6 | +0.20 | 0.714 |

## What the data answer

- **RQ1.** Supported differences: Unigram higher at 32k by 0.51. No difference was detected at the other 2 size(s). Each of these comparisons uses one seed
  per configuration, and `s` was estimated on unigram_8000 and bpe_16000,
  not on every size compared.
- **RQ2.** Supported differences in 2 of 6 tests: bpe 16k → 32k (-0.81), bpe 8k → 32k (-0.81). The algorithms rank the sizes alike on test and differently on validation.
- **RQ3.** No rank correlation between source fertility and test chrF++ was detected (rho = +0.66, p = 0.175, n = 6). With six points the test has little power.

Expectations written before the results:

- No significant BPE/Unigram difference: contradicted at one or more sizes.
- Quality improves with vocabulary size at least up to 16k: bpe -0.00 from 8k to 16k (no difference detected); unigram -0.04 from 8k to 16k (no difference detected).

Limits: one training corpus, one seed for most configurations, and a seed noise
estimate from two configurations only. The bootstrap covers the choice of test
sentences, not the randomness of training.

## chrF++ and BLEU

The verdicts above use chrF++, as planned. The same test-set comparisons on BLEU, for
comparison only:

| Comparison | Δ chrF++ | p | Δ BLEU | p |
|---|---|---|---|---|
| Unigram - BPE at 8k | +0.07 | 0.231 | -0.33 | 0.059 |
| Unigram - BPE at 16k | +0.03 | 0.320 | +0.67 | <0.001 |
| Unigram - BPE at 32k | +0.51 | <0.001 | -1.00 | <0.001 |
| bpe 8k → 16k | -0.00 | 0.409 | -1.26 | <0.001 |
| bpe 16k → 32k | -0.81 | <0.001 | +0.36 | 0.050 |
| bpe 8k → 32k | -0.81 | <0.001 | -0.90 | <0.001 |
| unigram 8k → 16k | -0.04 | 0.286 | -0.26 | 0.077 |
| unigram 16k → 32k | -0.32 | 0.014 | -1.31 | <0.001 |
| unigram 8k → 32k | -0.37 | 0.011 | -1.57 | <0.001 |

Of the 3 differences supported on chrF++, BLEU shows the same direction below the same threshold for 1: bpe 8k → 32k. It does not for: Unigram - BPE at 32k, bpe 16k → 32k.

chrF++ matches characters and short word n-grams and weights recall above precision;
BLEU matches whole words and counts precision. A difference seen by one metric only
is weaker evidence about translation quality than one seen by both.

## Validation loss during training

Seed 1. The loss is the negative log-likelihood per target token and can only be
compared within one tokenizer. Dropout was chosen on one configuration, so where the
loss rises again before the end, the comparison of sizes depends on that choice.

| Tokenizer | Lowest at update | Lowest loss | Loss at 30,000 |
|---|---|---|---|
| bpe_8000 | 23,000 | 2.198 | 2.217 |
| bpe_16000 | 18,000 | 2.521 | 2.590 |
| bpe_32000 | 11,000 | 2.793 | 3.013 |
| unigram_8000 | 22,000 | 2.177 | 2.182 |
| unigram_16000 | 16,000 | 2.470 | 2.554 |
| unigram_32000 | 11,000 | 2.724 | 2.952 |

## Length penalty grid

The grid was extended upward after most runs chose its end (see the plan). Every
number above uses the extended grid; the change from the first grid was:

| Run | Length penalty | Valid chrF++ | Test chrF++ | Test BLEU |
|---|---|---|---|---|
| bpe_8000-d0.1-s1 | 2 → 2.4 | 43.73 → 43.85 | 43.27 → 43.40 | 16.87 → 16.90 |
| bpe_16000-d0.1-s1 | 2 → 3.6 | 44.13 → 44.17 | 43.28 → 43.40 | 16.65 → 15.64 |
| bpe_16000-d0.1-s2 | 2 → 2 | 44.47 → 44.47 | 43.43 → 43.43 | 16.33 → 16.33 |
| bpe_16000-d0.1-s3 | 2 → 2.8 | 43.63 → 43.89 | 42.95 → 43.07 | 16.51 → 16.56 |
| bpe_32000-d0.1-s1 | 2 → 2.8 | 43.30 → 43.45 | 42.44 → 42.59 | 16.28 → 16.00 |
| unigram_8000-d0.1-s1 | 2 → 3.2 | 44.31 → 44.42 | 43.28 → 43.47 | 16.63 → 16.57 |
| unigram_8000-d0.1-s2 | 2 → 3.6 | 44.22 → 44.29 | 43.49 → 43.57 | 16.99 → 16.32 |
| unigram_8000-d0.1-s3 | 2 → 3.2 | 43.78 → 43.93 | 43.35 → 43.46 | 16.69 → 16.27 |
| unigram_16000-d0.1-s1 | 2 → 3.2 | 43.82 → 43.98 | 43.36 → 43.43 | 16.72 → 16.31 |
| unigram_32000-d0.1-s1 | 1.8 → 3.6 | 43.95 → 44.08 | 42.97 → 43.10 | 16.26 → 15.00 |

The penalty is chosen by chrF++, so test BLEU can fall where chrF++ rises.

## Teacher for distillation

Configuration `unigram_8000` has the higher mean validation chrF++ over
seeds (unigram_8000 44.21, bpe_16000 44.17). Its best seed on validation is the teacher by the rule of the study, before the check below: `unigram_8000-d0.1-s1`
(validation chrF++ 44.42; test chrF++ 43.47,
test BLEU 16.57). Test scores played no part in this choice.

The two means differ by 0.04, less than the seed noise: the
rule decides, but the data do not prefer one configuration.

**Teacher check** (planned separately, before the run it concerns):
`unigram_8000-d0.3-s1` reached validation chrF++ 45.05
against 44.42 for `unigram_8000-d0.1-s1`, a difference of
+0.63 where at least 0.5 was required.
**The teacher is `unigram_8000-d0.3-s1`.**

## Reference systems

Inference only, with the same metric settings. These systems are pretrained on far more
data than this study uses and are shown for orientation, not as competitors. Licenses are
as declared on the model pages.

| System | Model | License | Valid BLEU | Valid chrF++ | Test BLEU | Test chrF++ |
|---|---|---|---|---|---|---|
| nllb-200-distilled-600M | `facebook/nllb-200-distilled-600M` | cc-by-nc-4.0 | 30.26 | 54.47 | 28.45 | 53.48 |
| opus-mt-tr-en | `Helsinki-NLP/opus-mt-tr-en` | apache-2.0 | 26.63 | 52.31 | 25.03 | 50.85 |

## Scores by source length

Test set, grouped by the number of whitespace words of the Turkish source. Each group is
scored as its own corpus; the first system is the teacher.

chrF++:

| System | 1-10 | 11-20 | 21-30 | 31-40 | 41+ |
|---|---|---|---|---|---|
| sentences | 1166 | 1142 | 521 | 137 | 34 |
| unigram_8000-d0.3-s1 | 41.18 | 43.04 | 46.69 | 45.96 | 42.09 |
| nllb-200-distilled-600M | 50.22 | 52.77 | 55.43 | 55.57 | 56.63 |
| opus-mt-tr-en | 50.43 | 49.96 | 52.18 | 51.75 | 49.83 |

BLEU:

| System | 1-10 | 11-20 | 21-30 | 31-40 | 41+ |
|---|---|---|---|---|---|
| sentences | 1166 | 1142 | 521 | 137 | 34 |
| unigram_8000-d0.3-s1 | 16.37 | 15.83 | 18.70 | 17.30 | 14.96 |
| nllb-200-distilled-600M | 26.85 | 27.71 | 29.45 | 29.93 | 31.86 |
| opus-mt-tr-en | 26.99 | 23.94 | 25.23 | 25.52 | 24.21 |
