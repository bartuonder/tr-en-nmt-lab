# Serving and load test

Written by `serving/loadtest/report.py` from the files in `results/m8/`. Modes,
settings and how differences are read were fixed beforehand in
`research_questions.md`. Setup instructions are in `serving/README.md`.

- Hardware: NVIDIA GeForce RTX 4070 SUPER, driver 621.40;
  servers in Docker containers under WSL2, load generator on the same machine.
- Models: student = `kd-6x2-d512-unigram_8000-d0.1-s1` (int8_float16); teacher = `unigram_8000-d0.3-s1` (int8_float16).
- Load: closed-loop clients, one validation sentence per request, 10 s warm-up excluded, 60 s measured,
  3 repeats, each with a freshly started server; the order of the modes
  rotates between repeats.
- Both batching modes combine at most 32 sentences and wait at most 5 ms.

## Identical answers

200 sampled validation sentences. "One by one" and "fixed requests" of 16
sentences give every mode the same batches and are compared with an offline translation
of those batches. "Concurrent" sends 16 requests at a time, so that
batches depend on timing; it is compared with the one-by-one output.

| Model | Compute type | Mode | One by one | Fixed requests | Concurrent |
|---|---|---|---|---|---|
| student | int8_float16 | FastAPI, no batching | 200/200 | 200/200 | 200/200 |
| student | int8_float16 | FastAPI, micro-batching | 200/200 | 200/200 | 195/200 |
| student | int8_float16 | Triton, dynamic batching | 200/200 | 200/200 | 195/200 |
| teacher | int8_float16 | FastAPI, no batching | 200/200 | 200/200 | 200/200 |
| teacher | int8_float16 | FastAPI, micro-batching | 200/200 | 200/200 | 179/200 |
| teacher | int8_float16 | Triton, dynamic batching | 200/200 | 200/200 | 187/200 |
| student | float32 | FastAPI, no batching | 200/200 | 200/200 | 200/200 |
| student | float32 | FastAPI, micro-batching | 200/200 | 200/200 | 200/200 |
| student | float32 | Triton, dynamic batching | 200/200 | 200/200 | 200/200 |

**Every mode gave the offline output wherever it translated the same batches.**

With `int8_float16` the output of a sentence depends on which sentences share its
batch, so servers that batch concurrent requests do not always repeat the
one-by-one translation. Serve `float32` where identical output matters more than
memory and throughput.

## Load test

Median over the repeats, with the lowest and highest repeat. GPU memory is the highest
device memory sampled during a measurement above the amount in use before the server
started.

### Student

| Mode | Clients | Requests/s | p50 (ms) | p95 (ms) | p99 (ms) | Error rate | GPU memory (GiB) | Sentences per batch |
|---|---|---|---|---|---|---|---|---|
| FastAPI, no batching | 1 | 15.1 (14.3 to 16.2) | 47 (44 to 49) | 174 (169 to 201) | 277 (274 to 309) | 0.0000 (0.0000 to 0.0000) | 0.26 (0.26 to 0.26) | 1.0 (1.0 to 1.0) |
| FastAPI, micro-batching | 1 | 12.4 (10.6 to 15.0) | 57 (52 to 68) | 209 (159 to 249) | 315 (290 to 364) | 0.0000 (0.0000 to 0.0000) | 0.26 (0.26 to 0.26) | 1.0 (1.0 to 1.0) |
| Triton, dynamic batching | 1 | 15.9 (14.5 to 17.4) | 50 (48 to 52) | 153 (109 to 167) | 279 (176 to 287) | 0.0000 (0.0000 to 0.0000) | 0.50 (0.50 to 0.57) | 1.0 (1.0 to 1.0) |
| FastAPI, no batching | 4 | 17.7 (16.9 to 17.9) | 196 (194 to 205) | 438 (427 to 444) | 611 (537 to 621) | 0.0000 (0.0000 to 0.0000) | 0.26 (0.26 to 0.26) | 1.0 (1.0 to 1.0) |
| FastAPI, micro-batching | 4 | 32.4 (31.4 to 35.5) | 95 (92 to 96) | 287 (247 to 309) | 387 (383 to 435) | 0.0000 (0.0000 to 0.0000) | 0.26 (0.26 to 0.26) | 3.9 (3.8 to 3.9) |
| Triton, dynamic batching | 4 | 33.1 (31.0 to 44.5) | 94 (81 to 100) | 280 (145 to 305) | 447 (294 to 460) | 0.0000 (0.0000 to 0.0000) | 0.50 (0.50 to 0.53) | 4.0 (4.0 to 4.0) |
| FastAPI, no batching | 16 | 17.0 (16.1 to 18.0) | 922 (851 to 945) | 1410 (1314 to 1442) | 1668 (1527 to 2188) | 0.0000 (0.0000 to 0.0000) | 0.26 (0.26 to 0.26) | 1.0 (1.0 to 1.0) |
| FastAPI, micro-batching | 16 | 72.2 (68.8 to 76.4) | 197 (189 to 210) | 422 (401 to 440) | 534 (481 to 548) | 0.0000 (0.0000 to 0.0000) | 0.29 (0.29 to 0.48) | 8.7 (8.4 to 9.1) |
| Triton, dynamic batching | 16 | 62.8 (45.5 to 87.7) | 228 (152 to 320) | 444 (348 to 666) | 618 (508 to 865) | 0.0000 (0.0000 to 0.0000) | 0.53 (0.50 to 0.55) | 8.1 (6.9 to 16.0) |
| FastAPI, no batching | 64 | 17.0 (16.7 to 17.1) | 3634 (3602 to 3862) | 4967 (4849 to 5132) | 5376 (5343 to 5729) | 0.0000 (0.0000 to 0.0000) | 0.26 (0.26 to 0.26) | 1.0 (1.0 to 1.0) |
| FastAPI, micro-batching | 64 | 181.4 (177.7 to 195.1) | 333 (302 to 337) | 571 (503 to 607) | 697 (579 to 718) | 0.0000 (0.0000 to 0.0000) | 0.32 (0.32 to 0.51) | 30.5 (30.1 to 30.8) |
| Triton, dynamic batching | 64 | 174.5 (172.5 to 176.0) | 330 (330 to 354) | 602 (583 to 622) | 780 (713 to 792) | 0.0000 (0.0000 to 0.0000) | 0.56 (0.47 to 0.56) | 31.8 (31.8 to 31.8) |

### Teacher

| Mode | Clients | Requests/s | p50 (ms) | p95 (ms) | p99 (ms) | Error rate | GPU memory (GiB) | Sentences per batch |
|---|---|---|---|---|---|---|---|---|
| FastAPI, no batching | 1 | 8.4 (8.1 to 8.8) | 92 (87 to 96) | 272 (269 to 318) | 421 (407 to 454) | 0.0000 (0.0000 to 0.0000) | 0.29 (0.26 to 0.29) | 1.0 (1.0 to 1.0) |
| FastAPI, micro-batching | 1 | 8.0 (7.6 to 8.0) | 99 (97 to 102) | 310 (286 to 322) | 447 (422 to 582) | 0.0000 (0.0000 to 0.0000) | 0.29 (0.26 to 0.29) | 1.0 (1.0 to 1.0) |
| Triton, dynamic batching | 1 | 7.6 (7.1 to 8.1) | 104 (96 to 112) | 335 (311 to 355) | 455 (431 to 456) | 0.0000 (0.0000 to 0.0000) | 0.53 (0.50 to 0.53) | 1.0 (1.0 to 1.0) |
| FastAPI, no batching | 4 | 9.1 (8.0 to 10.1) | 400 (364 to 467) | 806 (668 to 887) | 965 (870 to 1253) | 0.0000 (0.0000 to 0.0000) | 0.29 (0.29 to 0.29) | 1.0 (1.0 to 1.0) |
| FastAPI, micro-batching | 4 | 20.1 (19.9 to 21.9) | 169 (152 to 172) | 394 (381 to 416) | 572 (554 to 677) | 0.0000 (0.0000 to 0.0000) | 0.29 (0.29 to 0.29) | 3.9 (3.6 to 3.9) |
| Triton, dynamic batching | 4 | 20.4 (19.1 to 21.1) | 167 (158 to 177) | 416 (400 to 417) | 629 (532 to 669) | 0.0000 (0.0000 to 0.0000) | 0.53 (0.53 to 0.53) | 4.0 (4.0 to 4.0) |
| FastAPI, no batching | 16 | 10.1 (9.6 to 10.3) | 1572 (1555 to 1679) | 2264 (2101 to 2272) | 2513 (2250 to 2697) | 0.0000 (0.0000 to 0.0000) | 0.26 (0.26 to 0.26) | 1.0 (1.0 to 1.0) |
| FastAPI, micro-batching | 16 | 46.0 (42.2 to 57.8) | 321 (239 to 362) | 610 (523 to 629) | 754 (680 to 769) | 0.0000 (0.0000 to 0.0000) | 0.32 (0.32 to 0.32) | 8.8 (8.4 to 12.2) |
| Triton, dynamic batching | 16 | 61.6 (61.3 to 66.9) | 224 (215 to 226) | 467 (405 to 480) | 632 (606 to 754) | 0.0000 (0.0000 to 0.0000) | 0.56 (0.56 to 0.56) | 16.0 (16.0 to 16.0) |
| FastAPI, no batching | 64 | 9.5 (9.2 to 9.9) | 6751 (6415 to 6807) | 8536 (8010 to 8584) | 8824 (8520 to 9483) | 0.0000 (0.0000 to 0.0000) | 0.26 (0.26 to 0.26) | 1.0 (1.0 to 1.0) |
| FastAPI, micro-batching | 64 | 121.4 (118.7 to 125.2) | 485 (470 to 488) | 830 (825 to 877) | 1041 (1015 to 1138) | 0.0000 (0.0000 to 0.0000) | 0.42 (0.38 to 0.42) | 31.2 (31.0 to 31.5) |
| Triton, dynamic batching | 64 | 112.3 (110.2 to 113.7) | 534 (518 to 537) | 878 (872 to 953) | 1076 (1026 to 1186) | 0.0000 (0.0000 to 0.0000) | 0.65 (0.65 to 0.65) | 31.8 (31.8 to 31.9) |

Failed requests in all measured windows: 0 of 198100. Measurements in
which the load generator reported high CPU use: 0.

## Which differences the repeats separate

Two entries are ranked on a measure only if their medians differ by more than the
larger of their ranges over the repeats; "-" means that no pair is separated. This is
a rule of reading, not a significance test. "a > b" reads "a is better than b", for
latencies as well.

Between the modes of a model:

| Model | Clients | Requests/s | p50 (ms) | p99 (ms) |
|---|---|---|---|---|
| student | 1 | - | - | - |
| student | 4 | micro > none, triton > none | micro > none, triton > none | micro > none |
| student | 16 | micro > none, triton > none | micro > none, triton > none | micro > none, triton > none |
| student | 64 | micro > none, triton > none | micro > none, triton > none | micro > none, triton > none |
| teacher | 1 | - | - | - |
| teacher | 4 | micro > none, triton > none | micro > none, triton > none | micro > none |
| teacher | 16 | micro > none, triton > none, triton > micro | micro > none, triton > none | micro > none, triton > none |
| teacher | 64 | micro > none, triton > none, micro > triton | micro > none, triton > none, micro > triton | micro > none, triton > none |

Between the models in the same mode (the better one is named):

| Models | Mode | Clients | Requests/s | p50 (ms) | p99 (ms) |
|---|---|---|---|---|---|
| student vs teacher | none | 1 | student | student | student |
| student vs teacher | none | 4 | student | student | - |
| student vs teacher | none | 16 | student | student | student |
| student vs teacher | none | 64 | student | student | student |
| student vs teacher | micro | 1 | - | student | - |
| student vs teacher | micro | 4 | student | student | student |
| student vs teacher | micro | 16 | student | student | student |
| student vs teacher | micro | 64 | student | student | student |
| student vs teacher | triton | 1 | student | student | student |
| student vs teacher | triton | 4 | - | student | student |
| student vs teacher | triton | 16 | - | - | - |
| student vs teacher | triton | 64 | student | student | student |

## Limits

- One GPU and one server instance; the load generator competes with the server for the
  CPU of the same machine, and requests cross the Docker Desktop network layer.
- The GPU clock was not fixed, and the machine also drives a desktop.
- Closed-loop clients wait for each answer, so a slow server receives fewer requests;
  the latencies do not describe a fixed arrival rate.
- One batching setting per server and one translator instance; neither server was tuned.
- Requests hold one sentence. Longer requests would batch differently.
