# Tokenizer study results

Written by `scripts/make_report.py` from the files in `results/`. Validation is
newsdev2016 and test is newstest2016. The length penalty of each run is chosen on
validation data; the questions and rules are in `research_questions.md`.

## Runs

| Tokenizer | Seed | Dropout | Params (M) | Fertility tr / en | Updates | Epochs | Length penalty | Valid BLEU | Valid chrF++ | Test BLEU | Test chrF++ | Train (h) | Peak VRAM (GiB) | Restarts |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bpe_8000 | 1 | 0.1 | 35.6 | 2.200 / 1.681 | 30,000 | 30.8 | 2 | 17.93 | 43.73 | 16.87 | 43.27 | 0.56 | 3.64 | 1 |
| bpe_16000 | 1 | 0.1 | 39.7 | 1.902 / 1.480 | 30,000 | 34.9 | 2 | 18.19 | 44.13 | 16.65 | 43.28 | 0.62 | 4.49 | 0 |
| bpe_16000 | 2 | 0.1 | 39.7 | 1.902 / 1.480 | 30,000 | 34.9 | 2 | 18.65 | 44.47 | 16.33 | 43.43 | 0.62 | 4.49 | 1 |
| bpe_16000 | 3 | 0.1 | 39.7 | 1.902 / 1.480 | 30,000 | 34.9 | 2 | 17.64 | 43.63 | 16.51 | 42.95 | 0.62 | 4.49 | 1 |
| bpe_32000 | 1 | 0.1 | 47.9 | 1.686 / 1.349 | 30,000 | 38.0 | 2 | 17.67 | 43.30 | 16.28 | 42.44 | 0.74 | 6.46 | 1 |
| unigram_8000 | 1 | 0.1 | 35.6 | 2.161 / 1.690 | 30,000 | 31.3 | 2 | 18.27 | 44.31 | 16.63 | 43.28 | 0.56 | 3.59 | 0 |
| unigram_8000 | 2 | 0.1 | 35.6 | 2.161 / 1.690 | 30,000 | 31.3 | 2 | 18.36 | 44.22 | 16.99 | 43.49 | 0.56 | 3.57 | 0 |
| unigram_8000 | 3 | 0.1 | 35.6 | 2.161 / 1.690 | 30,000 | 31.3 | 2 | 18.12 | 43.78 | 16.69 | 43.35 | 0.56 | 3.59 | 0 |
| unigram_16000 | 1 | 0.1 | 39.7 | 1.897 / 1.500 | 30,000 | 35.1 | 2 | 18.02 | 43.82 | 16.72 | 43.36 | 0.62 | 4.49 | 0 |
| unigram_32000 | 1 | 0.1 | 47.9 | 1.672 / 1.371 | 30,000 | 37.8 | 1.8 | 17.52 | 43.95 | 16.26 | 42.97 | 0.74 | 6.34 | 0 |

## Configurations

Mean ± sample standard deviation where a configuration has several seeds.

| Tokenizer | Seeds | Valid chrF++ | Valid BLEU | Test chrF++ | Test BLEU |
|---|---|---|---|---|---|
| bpe_8000 | 1 | 43.73 | 17.93 | 43.27 | 16.87 |
| bpe_16000 | 3 | 44.08 ± 0.42 | 18.16 ± 0.50 | 43.22 ± 0.24 | 16.50 ± 0.16 |
| bpe_32000 | 1 | 43.30 | 17.67 | 42.44 | 16.28 |
| unigram_8000 | 3 | 44.10 ± 0.28 | 18.25 ± 0.12 | 43.37 ± 0.11 | 16.77 ± 0.19 |
| unigram_16000 | 1 | 43.82 | 18.02 | 43.36 | 16.72 |
| unigram_32000 | 1 | 43.95 | 17.52 | 42.97 | 16.26 |

## Best configuration on validation

At seed 1, **unigram_8000** has the highest validation chrF++ (44.31), 0.18 above bpe_16000 (44.13). A single seed does not show whether this difference is reliable.

## Metric signatures

- BLEU: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`
- chrF2++: `nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0`

## Figures

![](figures/ablation_chrf_by_vocabulary.png)

![](figures/ablation_learning_curves.png)
