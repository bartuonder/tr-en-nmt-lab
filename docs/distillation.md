# Distillation

Written by `scripts/distill_report.py` from the files in `results/`. The settings were
fixed beforehand in `research_questions.md`. One seed per student.

## Systems

| System | Layers | Model size | Params (M) | Training data | Length penalty | Valid BLEU | Valid chrF++ | Test BLEU | Test chrF++ | Test chrF++ - teacher | Epochs | Train (h) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| unigram_8000-d0.3-s1 | 6+6 | 512 | 35.6 | real | 3.6 | 18.83 | 45.05 | 16.89 | 44.00 | +0.00 | 52.2 | 0.94 |
| kd-3x3-d256-unigram_8000-d0.1-s1 | 3+3 | 256 | 6.0 | distilled | 1.4 | 16.15 | 41.65 | 14.85 | 40.91 | -3.09 | 30.8 | 0.24 |
| real-3x3-d256-unigram_8000-d0.1-s1 | 3+3 | 256 | 6.0 | real | 2.8 | 14.41 | 40.92 | 13.14 | 40.26 | -3.75 | 31.3 | 0.25 |
| kd-6x2-d512-unigram_8000-d0.1-s1 | 6+2 | 512 | 23.0 | distilled | 1.4 | 17.98 | 43.67 | 16.62 | 42.88 | -1.12 | 30.8 | 0.36 |
| real-6x2-d512-unigram_8000-d0.1-s1 | 6+2 | 512 | 23.0 | real | 2.4 | 17.97 | 43.68 | 16.33 | 43.13 | -0.87 | 31.3 | 0.36 |
| kd-6x1-d512-unigram_8000-d0.1-s1 | 6+1 | 512 | 19.9 | distilled | 1.2 | 16.74 | 41.11 | 15.42 | 40.51 | -3.49 | 30.8 | 0.31 |
| real-6x1-d512-unigram_8000-d0.1-s1 | 6+1 | 512 | 19.9 | real | 2 | 15.18 | 40.14 | 13.72 | 39.61 | -4.39 | 31.3 | 0.31 |

## Distilled against real data

Paired bootstrap on the test set, distilled minus real.

| Student | Δ chrF++ | p | Δ BLEU | p |
|---|---|---|---|---|
| 3x3-d256 | +0.66 | <0.001 | +1.70 | <0.001 |
| 6x2-d512 | -0.25 | 0.038 | +0.29 | 0.063 |
| 6x1-d512 | +0.91 | <0.001 | +1.70 | <0.001 |

## Distilled students against the teacher

Paired bootstrap on the test set, student minus teacher.

| Student | Δ chrF++ | p | Δ BLEU | p |
|---|---|---|---|---|
| 3x3-d256 | -3.09 | <0.001 | -2.05 | <0.001 |
| 6x2-d512 | -1.12 | <0.001 | -0.28 | 0.059 |
| 6x1-d512 | -3.49 | <0.001 | -1.48 | <0.001 |
