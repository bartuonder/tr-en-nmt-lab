# Export and benchmark

Written by `scripts/benchmark_report.py` from the files in `results/m7/`. The variants,
the reference and the readings of RQ4 were fixed beforehand in
`research_questions.md`.

- Hardware: NVIDIA GeForce RTX 4070 SUPER, driver 621.40; under WSL2. Software: ctranslate2 4.9.0, torch 2.14.1+cu126.
- The converter handled the model; no fallback export path was used. Each variant is
  measured in its own process.
- Compute types reported by CTranslate2: float16 as float16, float32 as float32, int8 as int8_float32, int8_float16 as int8_float16.
- Latency: one sentence at a time, beam 5, raw text to raw text, 200 validation
  sentences, 20 warm-up sentences, 3 passes, device synchronized.
- Throughput: the 1001 validation sentences in file order at batch sizes 1, 8, 32, 128,
  median of 3 repeats after one warm-up batch.
- VRAM: highest device memory sampled during a phase minus the amount in use before the
  process touched the GPU. Other programs on the machine can disturb it. It includes
  memory that the allocator of an engine keeps from earlier phases.
- Size: the CTranslate2 model directory, or the PyTorch weight file (fp32 weights for
  both PyTorch variants).
- CTranslate2 runs with `patience=2` (see "Conversion check").

## Quality, size and latency

![Quality against latency](figures/pareto.png)

| Model | Engine | Params (M) | Size (MB) | Length penalty | Test BLEU | Test chrF++ | p50 (ms) | p95 (ms) |
|---|---|---|---|---|---|---|---|---|
| teacher 6+6 d512 | pytorch-fp32 | 35.6 | 142.6 | 3.6 | 16.89 | 44.00 | 139.6 | 433.6 |
| teacher 6+6 d512 | pytorch-bf16 | 35.6 | 142.6 | 3.6 | 16.92 | 44.00 | 185.7 | 517.9 |
| teacher 6+6 d512 | ct2-float32 | 35.6 | 144.8 | 3.6 | 16.45 | 44.12 | 67.3 | 217.1 |
| teacher 6+6 d512 | ct2-float16 | 35.6 | 72.5 | 3.6 | 16.42 | 44.22 | 74.5 | 231.0 |
| teacher 6+6 d512 | ct2-int8 | 35.6 | 38.4 | 3.6 | 16.54 | 44.22 | 79.4 | 288.6 |
| teacher 6+6 d512 | ct2-int8_float16 | 35.6 | 37.2 | 3.6 | 16.44 | 44.18 | 85.7 | 256.8 |
| student 3+3 d256 | pytorch-fp32 | 6.0 | 24.1 | 1.4 | 14.85 | 40.91 | 97.4 | 323.4 |
| student 3+3 d256 | pytorch-bf16 | 6.0 | 24.1 | 1.4 | 14.82 | 40.90 | 111.7 | 382.2 |
| student 3+3 d256 | ct2-float32 | 6.0 | 25.2 | 1.4 | 14.89 | 41.12 | 41.8 | 170.4 |
| student 3+3 d256 | ct2-float16 | 6.0 | 12.7 | 1.4 | 14.87 | 41.10 | 42.9 | 161.8 |
| student 3+3 d256 | ct2-int8 | 6.0 | 7.4 | 1.4 | 14.89 | 41.11 | 53.1 | 211.5 |
| student 3+3 d256 | ct2-int8_float16 | 6.0 | 6.8 | 1.4 | 14.84 | 41.07 | 53.0 | 226.7 |
| student 6+2 d512 | pytorch-fp32 | 23.0 | 92.1 | 1.4 | 16.62 | 42.88 | 82.0 | 264.3 |
| student 6+2 d512 | pytorch-bf16 | 23.0 | 92.1 | 1.4 | 16.64 | 42.92 | 86.9 | 306.1 |
| student 6+2 d512 | ct2-float32 | 23.0 | 94.3 | 1.4 | 16.55 | 42.91 | 31.0 | 137.9 |
| student 6+2 d512 | ct2-float16 | 23.0 | 47.3 | 1.4 | 16.60 | 42.91 | 40.1 | 167.3 |
| student 6+2 d512 | ct2-int8 | 23.0 | 25.6 | 1.4 | 16.59 | 42.92 | 45.0 | 197.2 |
| student 6+2 d512 | ct2-int8_float16 | 23.0 | 24.4 | 1.4 | 16.57 | 42.92 | 39.9 | 159.3 |
| student 6+1 d512 | pytorch-fp32 | 19.9 | 79.5 | 1.2 | 15.42 | 40.51 | 49.4 | 180.2 |
| student 6+1 d512 | pytorch-bf16 | 19.9 | 79.5 | 1.2 | 15.46 | 40.50 | 56.8 | 195.3 |
| student 6+1 d512 | ct2-float32 | 19.9 | 81.7 | 1.2 | 15.42 | 40.61 | 21.3 | 121.6 |
| student 6+1 d512 | ct2-float16 | 19.9 | 40.9 | 1.2 | 15.42 | 40.63 | 20.1 | 88.9 |
| student 6+1 d512 | ct2-int8 | 19.9 | 22.4 | 1.2 | 15.45 | 40.63 | 25.0 | 101.3 |
| student 6+1 d512 | ct2-int8_float16 | 19.9 | 21.3 | 1.2 | 15.51 | 40.69 | 24.2 | 112.1 |

All numbers are also in `results/m7/benchmark.csv`.

## Throughput and memory

Tokens are generated output pieces.

| Model | Engine | Sent/s, batch 1 | Sent/s, batch 8 | Sent/s, batch 32 | Sent/s, batch 128 | Tokens/s, batch 1 | Tokens/s, batch 8 | Tokens/s, batch 32 | Tokens/s, batch 128 | VRAM single (GiB) | VRAM batch 1 | VRAM batch 8 | VRAM batch 32 | VRAM batch 128 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| teacher 6+6 d512 | pytorch-fp32 | 5.5 | 18.6 | 57.0 | 97.3 | 184 | 621 | 1908 | 3254 | 0.50 | 0.51 | 0.63 | 1.00 | 3.15 |
| teacher 6+6 d512 | pytorch-bf16 | 4.3 | 17.1 | 52.1 | 131.3 | 145 | 570 | 1739 | 4408 | 0.50 | 0.51 | 0.56 | 0.74 | 1.93 |
| teacher 6+6 d512 | ct2-float32 | 12.6 | 40.4 | 121.6 | 226.9 | 426 | 1371 | 4121 | 7689 | 0.38 | 0.44 | 0.47 | 0.69 | 1.38 |
| teacher 6+6 d512 | ct2-float16 | 13.2 | 53.8 | 147.5 | 327.0 | 448 | 1823 | 4996 | 11065 | 0.29 | 0.32 | 0.35 | 0.45 | 0.79 |
| teacher 6+6 d512 | ct2-int8 | 9.5 | 39.0 | 127.3 | 240.7 | 321 | 1317 | 4288 | 8115 | 0.28 | 0.31 | 0.34 | 0.53 | 1.22 |
| teacher 6+6 d512 | ct2-int8_float16 | 8.7 | 41.2 | 120.8 | 358.2 | 295 | 1395 | 4088 | 12123 | 0.26 | 0.29 | 0.32 | 0.42 | 0.76 |
| student 3+3 d256 | pytorch-fp32 | 8.5 | 31.5 | 76.2 | 184.4 | 288 | 1067 | 2578 | 6239 | 0.29 | 0.29 | 0.33 | 0.45 | 1.11 |
| student 3+3 d256 | pytorch-bf16 | 6.8 | 23.3 | 58.6 | 147.9 | 233 | 791 | 2001 | 5040 | 0.29 | 0.29 | 0.31 | 0.37 | 0.75 |
| student 3+3 d256 | ct2-float32 | 15.4 | 65.6 | 156.3 | 354.8 | 524 | 2230 | 5311 | 12056 | 0.25 | 0.25 | 0.25 | 0.34 | 0.56 |
| student 3+3 d256 | ct2-float16 | 16.5 | 67.5 | 169.3 | 536.2 | 544 | 2236 | 5591 | 17689 | 0.23 | 0.23 | 0.26 | 0.29 | 0.42 |
| student 3+3 d256 | ct2-int8 | 13.6 | 59.6 | 163.8 | 420.8 | 451 | 1980 | 5426 | 13937 | 0.22 | 0.22 | 0.25 | 0.31 | 0.53 |
| student 3+3 d256 | ct2-int8_float16 | 13.7 | 60.8 | 148.3 | 441.4 | 450 | 2002 | 4873 | 14450 | 0.23 | 0.23 | 0.23 | 0.29 | 0.42 |
| student 6+2 d512 | pytorch-fp32 | 11.5 | 36.3 | 102.0 | 188.7 | 372 | 1177 | 3309 | 6124 | 0.39 | 0.39 | 0.45 | 0.63 | 1.55 |
| student 6+2 d512 | pytorch-bf16 | 8.1 | 35.7 | 77.8 | 202.2 | 266 | 1163 | 2534 | 6617 | 0.40 | 0.40 | 0.42 | 0.52 | 1.06 |
| student 6+2 d512 | ct2-float32 | 19.0 | 80.0 | 178.8 | 384.1 | 629 | 2648 | 5922 | 12721 | 0.34 | 0.34 | 0.38 | 0.47 | 0.84 |
| student 6+2 d512 | ct2-float16 | 17.1 | 81.6 | 226.0 | 496.0 | 566 | 2685 | 7519 | 16434 | 0.29 | 0.29 | 0.29 | 0.32 | 0.51 |
| student 6+2 d512 | ct2-int8 | 15.1 | 66.6 | 189.8 | 442.4 | 495 | 2184 | 6256 | 14610 | 0.25 | 0.25 | 0.28 | 0.37 | 0.72 |
| student 6+2 d512 | ct2-int8_float16 | 15.7 | 59.6 | 223.4 | 570.7 | 520 | 1975 | 7403 | 18865 | 0.26 | 0.26 | 0.26 | 0.32 | 0.48 |
| student 6+1 d512 | pytorch-fp32 | 14.0 | 39.8 | 116.7 | 261.7 | 470 | 1337 | 3922 | 8792 | 0.38 | 0.38 | 0.40 | 0.53 | 1.18 |
| student 6+1 d512 | pytorch-bf16 | 11.9 | 47.2 | 114.5 | 253.9 | 403 | 1580 | 3863 | 8573 | 0.38 | 0.38 | 0.38 | 0.46 | 0.89 |
| student 6+1 d512 | ct2-float32 | 27.5 | 121.1 | 249.8 | 487.1 | 902 | 3973 | 8194 | 15977 | 0.31 | 0.31 | 0.34 | 0.41 | 0.66 |
| student 6+1 d512 | ct2-float16 | 37.6 | 132.6 | 250.0 | 698.6 | 1234 | 4352 | 8208 | 23016 | 0.26 | 0.26 | 0.26 | 0.29 | 0.48 |
| student 6+1 d512 | ct2-int8 | 28.9 | 106.5 | 280.8 | 548.3 | 949 | 3492 | 9224 | 18000 | 0.25 | 0.25 | 0.25 | 0.31 | 0.63 |
| student 6+1 d512 | ct2-int8_float16 | 22.8 | 95.2 | 239.1 | 608.0 | 751 | 3140 | 7885 | 20043 | 0.23 | 0.26 | 0.26 | 0.29 | 0.45 |

## How stable the timings are

The GPU clock was not fixed and the machine also drives a desktop. Between the passes
of one variant, p50 differs by 19% of its value in the median variant
and by up to 45%. Between repeats of a throughput measurement the largest
difference per variant is 25% in the median and up to 40%.
The median graphics clock during the latency phase ranges from 840 to 2850 MHz.
**Latency and throughput differences of this order or smaller are not resolved**, and
variants are not ordered by them. In the figure, a bar spans the p50 of the passes, and
a ring marks a variant for which no variant of at least its chrF++ is resolvably faster.
Throughput is listed without a ranking.

| Model | Engine | p50 per pass (ms) | p50 spread | Largest throughput spread | Median clock (MHz) |
|---|---|---|---|---|---|
| teacher 6+6 d512 | pytorch-fp32 | 135.4 136.0 144.9 | 7% | 27% | 2130 |
| teacher 6+6 d512 | pytorch-bf16 | 191.8 179.7 195.4 | 8% | 17% | 1695 |
| teacher 6+6 d512 | ct2-float32 | 66.4 66.8 68.8 | 4% | 27% | 2850 |
| teacher 6+6 d512 | ct2-float16 | 72.3 71.7 83.3 | 16% | 25% | 2775 |
| teacher 6+6 d512 | ct2-int8 | 92.3 70.1 77.0 | 28% | 23% | 2805 |
| teacher 6+6 d512 | ct2-int8_float16 | 85.5 87.4 85.0 | 3% | 31% | 2565 |
| student 3+3 d256 | pytorch-fp32 | 106.5 100.5 87.9 | 19% | 18% | 840 |
| student 3+3 d256 | pytorch-bf16 | 104.6 119.5 109.6 | 13% | 18% | 1005 |
| student 3+3 d256 | ct2-float32 | 41.1 38.9 46.3 | 18% | 34% | 2475 |
| student 3+3 d256 | ct2-float16 | 37.7 43.6 48.3 | 25% | 25% | 2415 |
| student 3+3 d256 | ct2-int8 | 59.4 50.7 49.4 | 19% | 25% | 2415 |
| student 3+3 d256 | ct2-int8_float16 | 51.7 51.3 54.9 | 7% | 22% | 2160 |
| student 6+2 d512 | pytorch-fp32 | 71.7 80.3 92.8 | 26% | 23% | 1620 |
| student 6+2 d512 | pytorch-bf16 | 97.7 87.3 79.6 | 21% | 27% | 1770 |
| student 6+2 d512 | ct2-float32 | 34.7 30.2 29.5 | 17% | 14% | 2835 |
| student 6+2 d512 | ct2-float16 | 34.4 46.5 43.4 | 30% | 25% | 2130 |
| student 6+2 d512 | ct2-int8 | 41.8 40.7 54.2 | 30% | 20% | 2175 |
| student 6+2 d512 | ct2-int8_float16 | 37.9 38.4 44.1 | 16% | 37% | 2505 |
| student 6+1 d512 | pytorch-fp32 | 52.1 54.4 44.2 | 21% | 14% | 1530 |
| student 6+1 d512 | pytorch-bf16 | 52.2 55.7 66.5 | 25% | 21% | 1365 |
| student 6+1 d512 | ct2-float32 | 28.8 19.1 19.7 | 45% | 20% | 2565 |
| student 6+1 d512 | ct2-float16 | 22.5 18.5 19.0 | 20% | 32% | 2520 |
| student 6+1 d512 | ct2-int8 | 30.1 24.2 24.1 | 24% | 40% | 2520 |
| student 6+1 d512 | ct2-int8_float16 | 25.7 22.8 25.0 | 12% | 37% | 2550 |

## RQ4: quality lost per latency saved

Reference: the teacher in CTranslate2 float32. A negative loss is a gain. A loss counts
as detected if the paired bootstrap gives p < 0.05 / 23 = 0.0022. The bootstrap does not
cover the randomness of student training (one seed each).

Each model decodes with its own length penalty. The PyTorch decoder searches longer at
a higher penalty, so latency differences between models are not due to size alone; how
much the penalty contributes, in either engine, was not measured. A latency difference
is resolved if the two p50 values differ by more than the larger range of their passes;
the last measure is given only for resolved savings.

| Model | Engine | chrF++ lost | p50 saved (ms) | Latency ratio | Latency resolved | chrF++ lost per 10 ms saved | p | Loss detected |
|---|---|---|---|---|---|---|---|---|
| teacher 6+6 d512 | pytorch-fp32 | +0.12 | -72.3 | 2.07 | yes | - | 0.003 | no |
| teacher 6+6 d512 | pytorch-bf16 | +0.12 | -118.4 | 2.76 | yes | - | 0.005 | no |
| teacher 6+6 d512 | ct2-float16 | -0.09 | -7.2 | 1.11 | no | - | <0.001 | no |
| teacher 6+6 d512 | ct2-int8 | -0.09 | -12.1 | 1.18 | no | - | 0.021 | no |
| teacher 6+6 d512 | ct2-int8_float16 | -0.06 | -18.4 | 1.27 | yes | - | 0.093 | no |
| student 3+3 d256 | pytorch-fp32 | +3.21 | -30.1 | 1.45 | yes | - | <0.001 | yes |
| student 3+3 d256 | pytorch-bf16 | +3.22 | -44.4 | 1.66 | yes | - | <0.001 | yes |
| student 3+3 d256 | ct2-float32 | +3.00 | 25.5 | 0.62 | yes | 1.175 | <0.001 | yes |
| student 3+3 d256 | ct2-float16 | +3.03 | 24.4 | 0.64 | yes | 1.240 | <0.001 | yes |
| student 3+3 d256 | ct2-int8 | +3.02 | 14.2 | 0.79 | yes | 2.122 | <0.001 | yes |
| student 3+3 d256 | ct2-int8_float16 | +3.05 | 14.3 | 0.79 | yes | 2.131 | <0.001 | yes |
| student 6+2 d512 | pytorch-fp32 | +1.25 | -14.7 | 1.22 | no | - | <0.001 | yes |
| student 6+2 d512 | pytorch-bf16 | +1.21 | -19.7 | 1.29 | yes | - | <0.001 | yes |
| student 6+2 d512 | ct2-float32 | +1.22 | 36.3 | 0.46 | yes | 0.336 | <0.001 | yes |
| student 6+2 d512 | ct2-float16 | +1.21 | 27.2 | 0.60 | yes | 0.447 | <0.001 | yes |
| student 6+2 d512 | ct2-int8 | +1.21 | 22.3 | 0.67 | yes | 0.541 | <0.001 | yes |
| student 6+2 d512 | ct2-int8_float16 | +1.20 | 27.4 | 0.59 | yes | 0.440 | <0.001 | yes |
| student 6+1 d512 | pytorch-fp32 | +3.61 | 17.9 | 0.73 | yes | 2.018 | <0.001 | yes |
| student 6+1 d512 | pytorch-bf16 | +3.62 | 10.5 | 0.84 | no | - | <0.001 | yes |
| student 6+1 d512 | ct2-float32 | +3.52 | 46.0 | 0.32 | yes | 0.765 | <0.001 | yes |
| student 6+1 d512 | ct2-float16 | +3.49 | 47.2 | 0.30 | yes | 0.740 | <0.001 | yes |
| student 6+1 d512 | ct2-int8 | +3.49 | 42.3 | 0.37 | yes | 0.824 | <0.001 | yes |
| student 6+1 d512 | ct2-int8_float16 | +3.43 | 43.1 | 0.36 | yes | 0.796 | <0.001 | yes |

Expectations:

- **int8 loses little quality:** holds. Largest drop against float32 of the same model: -0.05 chrF++
  (student 3+3 d256, ct2-int8_float16); the margin is 0.5.
- **student 6+2 d512 keeps most of the quality:** does not hold. It loses 1.22 chrF++ at 0.46 times the reference latency.
- **student 6+1 d512 keeps most of the quality:** does not hold. It loses 3.52 chrF++ at 0.32 times the reference latency.
- **The 3+3 student loses the most:** does not hold. chrF++ lost in float32: student 3+3 d256 3.00, student 6+2 d512 1.22, student 6+1 d512 3.52.

## Conversion check

Output identical to PyTorch fp32 with the same beam size and length penalty, on sampled
validation sentences. The largest difference between the engines in the log-probability
of a whole output (float32) is 2.8e-05.

The two decoders stop a beam search by different rules. PyTorch stops once no open
prefix can beat the worst of its finished hypotheses; CTranslate2 stops after a number
of finished hypotheses set by `patience`. Greedy decoding involves neither rule. The
padding and start tokens are also removed before the softmax in CTranslate2 and after it
in PyTorch; the model gives them at most 2.5e-03 on these outputs.

| Model | Setting | Quantization | Beam | Length penalty | Patience | Identical |
|---|---|---|---|---|---|---|
| teacher 6+6 d512 | greedy | float32 | 1 | 3.6 | 2 | 200/200 |
| teacher 6+6 d512 | beam penalty 1 | float32 | 5 | 1 | 2 | 196/200 |
| teacher 6+6 d512 | selected | float32 | 5 | 3.6 | 2 | 125/200 |
| teacher 6+6 d512 | selected default patience | float32 | 5 | 3.6 | 1 | 95/200 |
| teacher 6+6 d512 | selected | float16 | 5 | 3.6 | 2 | 110/200 |
| teacher 6+6 d512 | selected | int8 | 5 | 3.6 | 2 | 93/200 |
| teacher 6+6 d512 | selected | int8_float16 | 5 | 3.6 | 2 | 93/200 |
| student 3+3 d256 | greedy | float32 | 1 | 1.4 | 2 | 200/200 |
| student 3+3 d256 | beam penalty 1 | float32 | 5 | 1 | 2 | 198/200 |
| student 3+3 d256 | selected | float32 | 5 | 1.4 | 2 | 184/200 |
| student 3+3 d256 | selected default patience | float32 | 5 | 1.4 | 1 | 147/200 |
| student 3+3 d256 | selected | float16 | 5 | 1.4 | 2 | 171/200 |
| student 3+3 d256 | selected | int8 | 5 | 1.4 | 2 | 140/200 |
| student 3+3 d256 | selected | int8_float16 | 5 | 1.4 | 2 | 140/200 |
| student 6+2 d512 | greedy | float32 | 1 | 1.4 | 2 | 200/200 |
| student 6+2 d512 | beam penalty 1 | float32 | 5 | 1 | 2 | 200/200 |
| student 6+2 d512 | selected | float32 | 5 | 1.4 | 2 | 188/200 |
| student 6+2 d512 | selected default patience | float32 | 5 | 1.4 | 1 | 167/200 |
| student 6+2 d512 | selected | float16 | 5 | 1.4 | 2 | 180/200 |
| student 6+2 d512 | selected | int8 | 5 | 1.4 | 2 | 156/200 |
| student 6+2 d512 | selected | int8_float16 | 5 | 1.4 | 2 | 156/200 |
| student 6+1 d512 | greedy | float32 | 1 | 1.2 | 2 | 200/200 |
| student 6+1 d512 | beam penalty 1 | float32 | 5 | 1 | 2 | 198/200 |
| student 6+1 d512 | selected | float32 | 5 | 1.2 | 2 | 194/200 |
| student 6+1 d512 | selected default patience | float32 | 5 | 1.2 | 1 | 167/200 |
| student 6+1 d512 | selected | float16 | 5 | 1.2 | 2 | 182/200 |
| student 6+1 d512 | selected | int8 | 5 | 1.2 | 2 | 148/200 |
| student 6+1 d512 | selected | int8_float16 | 5 | 1.2 | 2 | 144/200 |
