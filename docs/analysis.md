# Tokenizer study: analysis

Written by `scripts/analyze.py` from the files in `results/`. The questions, tests and
decision rules were fixed beforehand in `research_questions.md`.

## Replicated configurations

`unigram_8000` and `bpe_16000` have the highest validation chrF++ at seed 1 and were trained
with further seeds. Values are mean ± sample standard deviation.

| Configuration | Seeds | Valid chrF++ | Valid BLEU | Test chrF++ | Test BLEU |
|---|---|---|---|---|---|
| unigram_8000 | 3 | 44.10 ± 0.28 | 18.25 ± 0.12 | 43.37 ± 0.11 | 16.77 ± 0.19 |
| bpe_16000 | 3 | 44.08 ± 0.42 | 18.16 ± 0.50 | 43.22 ± 0.24 | 16.50 ± 0.16 |

Seed noise on test chrF++: s = 0.19. A difference is called supported only if
its bootstrap p-value is below the threshold and it exceeds 2s = 0.38.

Paired bootstrap of the seed-1 outputs, `bpe_16000` minus `unigram_8000`:

| Split | Δ chrF++ | p | Δ BLEU | p |
|---|---|---|---|---|
| valid | -0.18 | 0.185 | -0.07 | 0.331 |
| test | +0.00 | 0.415 | +0.03 | 0.342 |

## RQ1: Unigram against BPE at equal vocabulary size

Test set, seed 1, threshold p < 0.0167.

| Vocabulary | BPE chrF++ | Unigram chrF++ | Δ (Unigram - BPE) | p | Verdict |
|---|---|---|---|---|---|
| 8k | 43.27 | 43.28 | +0.01 | 0.407 | no difference detected |
| 16k | 43.28 | 43.36 | +0.08 | 0.213 | no difference detected |
| 32k | 42.44 | 42.97 | +0.53 | <0.001 | supported |

## RQ2: vocabulary size

Test set, seed 1, threshold p < 0.0083.

| Algorithm | Sizes | chrF++ | Δ | p | Verdict |
|---|---|---|---|---|---|
| bpe | 8k → 16k | 43.27 → 43.28 | +0.01 | 0.391 | no difference detected |
| bpe | 16k → 32k | 43.28 → 42.44 | -0.84 | <0.001 | supported |
| bpe | 8k → 32k | 43.27 → 42.44 | -0.83 | <0.001 | supported |
| unigram | 8k → 16k | 43.28 → 43.36 | +0.08 | 0.190 | no difference detected |
| unigram | 16k → 32k | 43.36 → 42.97 | -0.39 | 0.009 | no difference detected |
| unigram | 8k → 32k | 43.28 → 42.97 | -0.30 | 0.023 | no difference detected |

Sizes ranked by test chrF++:

- bpe: 16k > 8k > 32k
- unigram: 16k > 8k > 32k

The two algorithms rank the sizes in the same order. On validation the orders are
bpe: 16k > 8k > 32k; unigram: 8k > 32k > 16k. An order between sizes whose difference is not supported
carries no weight.

## RQ3: source-side fertility and chrF++

| Tokenizer | Source fertility | Valid chrF++ | Test chrF++ |
|---|---|---|---|
| bpe_8000 | 2.200 | 43.73 | 43.27 |
| bpe_16000 | 1.902 | 44.13 | 43.28 |
| bpe_32000 | 1.686 | 43.30 | 42.44 |
| unigram_8000 | 2.161 | 44.31 | 43.28 |
| unigram_16000 | 1.897 | 43.82 | 43.36 |
| unigram_32000 | 1.672 | 43.95 | 42.97 |

Spearman rank correlation with a two-sided exact permutation test:

| Split | n | rho | p |
|---|---|---|---|
| test | 6 | +0.37 | 0.497 |
| valid | 6 | +0.20 | 0.714 |

## What the data answer

- **RQ1.** Supported differences: Unigram higher at 32k by 0.53. No difference was detected at the other 2 size(s). Each of these comparisons uses one seed
  per configuration, and `s` was estimated on unigram_8000 and bpe_16000,
  not on every size compared.
- **RQ2.** Supported differences in 2 of 6 tests: bpe 16k → 32k (-0.84), bpe 8k → 32k (-0.83). The algorithms rank the sizes alike on test and differently on validation.
- **RQ3.** No rank correlation between source fertility and test chrF++ was detected (rho = +0.37, p = 0.497, n = 6). With six points the test has little power.

Expectations written before the results:

- No significant BPE/Unigram difference: contradicted at one or more sizes.
- Quality improves with vocabulary size at least up to 16k: bpe +0.01 from 8k to 16k (no difference detected); unigram +0.08 from 8k to 16k (no difference detected).

Limits: one training corpus, one seed for most configurations, and a seed noise
estimate from two configurations only. The bootstrap covers the choice of test
sentences, not the randomness of training.

## chrF++ and BLEU

The verdicts above use chrF++, as planned. The same test-set comparisons on BLEU, for
comparison only:

| Comparison | Δ chrF++ | p | Δ BLEU | p |
|---|---|---|---|---|
| Unigram - BPE at 8k | +0.01 | 0.407 | -0.24 | 0.106 |
| Unigram - BPE at 16k | +0.08 | 0.213 | +0.07 | 0.279 |
| Unigram - BPE at 32k | +0.53 | <0.001 | -0.03 | 0.349 |
| bpe 8k → 16k | +0.01 | 0.391 | -0.22 | 0.131 |
| bpe 16k → 32k | -0.84 | <0.001 | -0.37 | 0.040 |
| bpe 8k → 32k | -0.83 | <0.001 | -0.59 | 0.003 |
| unigram 8k → 16k | +0.08 | 0.190 | +0.09 | 0.228 |
| unigram 16k → 32k | -0.39 | 0.009 | -0.46 | 0.009 |
| unigram 8k → 32k | -0.30 | 0.023 | -0.37 | 0.045 |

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

## Teacher for distillation

Configuration `unigram_8000` has the higher mean validation chrF++ over
seeds (unigram_8000 44.10, bpe_16000 44.08). Its best seed on validation is the teacher: `unigram_8000-d0.1-s1`
(validation chrF++ 44.31; test chrF++ 43.28,
test BLEU 16.63). Test scores played no part in this choice.

The two means differ by 0.03, less than the seed noise: the
rule decides, but the data do not prefer one configuration.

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
| unigram_8000-d0.1-s1 | 40.46 | 42.68 | 45.81 | 44.81 | 39.70 |
| nllb-200-distilled-600M | 50.22 | 52.77 | 55.43 | 55.57 | 56.63 |
| opus-mt-tr-en | 50.43 | 49.96 | 52.18 | 51.75 | 49.83 |

BLEU:

| System | 1-10 | 11-20 | 21-30 | 31-40 | 41+ |
|---|---|---|---|---|---|
| sentences | 1166 | 1142 | 521 | 137 | 34 |
| unigram_8000-d0.1-s1 | 15.79 | 15.99 | 18.24 | 17.10 | 12.98 |
| nllb-200-distilled-600M | 26.85 | 27.71 | 29.45 | 29.93 | 31.86 |
| opus-mt-tr-en | 26.99 | 23.94 | 25.23 | 25.52 | 24.21 |
