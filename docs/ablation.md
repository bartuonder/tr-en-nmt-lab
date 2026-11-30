# Tokenizer study results

Written by `scripts/make_report.py` from the files in `results/`. Validation is
newsdev2016 and test is newstest2016. The length penalty of each run is chosen on
validation data; the questions and rules are in `research_questions.md`.

## Runs

| Tokenizer | Seed | Dropout | Params (M) | Fertility tr / en | Updates | Epochs | Length penalty | Valid BLEU | Valid chrF++ | Test BLEU | Test chrF++ | Train (h) | Peak VRAM (GiB) | Restarts | First grid: penalty, valid / test chrF++ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bpe_8000 | 1 | 0.1 | 35.6 | 2.200 / 1.681 | 30,000 | 30.8 | 2.4 | 17.93 | 43.85 | 16.90 | 43.40 | 0.56 | 3.64 | 1 | 2, 43.73 / 43.27 |
| bpe_16000 | 1 | 0.1 | 39.7 | 1.902 / 1.480 | 30,000 | 34.9 | 3.6 | 17.16 | 44.17 | 15.64 | 43.40 | 0.62 | 4.49 | 0 | 2, 44.13 / 43.28 |
| bpe_16000 | 2 | 0.1 | 39.7 | 1.902 / 1.480 | 30,000 | 34.9 | 2 | 18.65 | 44.47 | 16.33 | 43.43 | 0.62 | 4.49 | 1 | 2, 44.47 / 43.43 |
| bpe_16000 | 3 | 0.1 | 39.7 | 1.902 / 1.480 | 30,000 | 34.9 | 2.8 | 17.78 | 43.89 | 16.56 | 43.07 | 0.62 | 4.49 | 1 | 2, 43.63 / 42.95 |
| bpe_32000 | 1 | 0.1 | 47.9 | 1.686 / 1.349 | 30,000 | 38.0 | 2.8 | 17.44 | 43.45 | 16.00 | 42.59 | 0.74 | 6.46 | 1 | 2, 43.30 / 42.44 |
| unigram_8000 | 1 | 0.1 | 35.6 | 2.161 / 1.690 | 30,000 | 31.3 | 3.2 | 18.19 | 44.42 | 16.57 | 43.47 | 0.56 | 3.59 | 0 | 2, 44.31 / 43.28 |
| unigram_8000 | 2 | 0.1 | 35.6 | 2.161 / 1.690 | 30,000 | 31.3 | 3.6 | 17.75 | 44.29 | 16.32 | 43.57 | 0.56 | 3.57 | 0 | 2, 44.22 / 43.49 |
| unigram_8000 | 3 | 0.1 | 35.6 | 2.161 / 1.690 | 30,000 | 31.3 | 3.2 | 17.91 | 43.93 | 16.27 | 43.46 | 0.56 | 3.59 | 0 | 2, 43.78 / 43.35 |
| unigram_16000 | 1 | 0.1 | 39.7 | 1.897 / 1.500 | 30,000 | 35.1 | 3.2 | 17.83 | 43.98 | 16.31 | 43.43 | 0.62 | 4.49 | 0 | 2, 43.82 / 43.36 |
| unigram_32000 | 1 | 0.1 | 47.9 | 1.672 / 1.371 | 30,000 | 37.8 | 3.6 | 16.17 | 44.08 | 15.00 | 43.10 | 0.74 | 6.34 | 0 | 1.8, 43.95 / 42.97 |

## Configurations

Mean ± sample standard deviation where a configuration has several seeds.

| Tokenizer | Seeds | Valid chrF++ | Valid BLEU | Test chrF++ | Test BLEU |
|---|---|---|---|---|---|
| bpe_8000 | 1 | 43.85 | 17.93 | 43.40 | 16.90 |
| bpe_16000 | 3 | 44.17 ± 0.29 | 17.86 ± 0.75 | 43.30 ± 0.20 | 16.18 ± 0.48 |
| bpe_32000 | 1 | 43.45 | 17.44 | 42.59 | 16.00 |
| unigram_8000 | 3 | 44.21 ± 0.26 | 17.95 ± 0.23 | 43.50 ± 0.06 | 16.39 ± 0.16 |
| unigram_16000 | 1 | 43.98 | 17.83 | 43.43 | 16.31 |
| unigram_32000 | 1 | 44.08 | 16.17 | 43.10 | 15.00 |

## Best configuration on validation

At seed 1, **unigram_8000** has the highest validation chrF++ (44.42), 0.25 above bpe_16000 (44.17). A single seed does not show whether this difference is reliable.

## Metric signatures

- BLEU: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`
- chrF2++: `nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0`

## Figures

![](figures/ablation_chrf_by_vocabulary.png)

![](figures/ablation_learning_curves.png)
