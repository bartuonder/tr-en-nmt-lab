# Research questions and analysis plan

Each part was written before the runs it concerns produced results: RQ1 to RQ3 before the
tokenizer study, RQ4 before any distillation or export result. Later changes are listed under
"Deviations" with their date and reason.

## Research questions

- **RQ1.** At equal vocabulary size, does Unigram differ from BPE in chrF++ for Turkish to
  English beyond seed variance?
- **RQ2.** How does vocabulary size (8k, 16k, 32k) affect quality, and is the effect consistent
  across both algorithms?
- **RQ3.** Does source-side fertility predict chrF++ across the six configurations?
- **RQ4.** How much quality (chrF++) does a distilled or quantized student lose per unit of
  latency saved, relative to the teacher?

## Expectations

Guesses, written before any result:

- no significant difference between BPE and Unigram;
- quality improves with vocabulary size at least up to 16k.

No expectation is stated for RQ3. Fertility falls as the vocabulary grows, so in this design the
two are closely tied.

For RQ4, written before any distillation or export result:

- int8 quantization loses little quality;
- the 6+1 and 6+2 students keep most of the quality at a fraction of the latency;
- the 3+3 student with model size 256 loses the most.

## Design

- Six configurations: BPE and Unigram, each with 8k, 16k and 32k pieces. The tokenizer is the
  only variable. All runs use `configs/train.yaml` with the same number of updates, 8000 padded
  tokens per batch and seed 1.
- The vocabulary size changes the number of parameters (35.6M, 39.7M, 47.9M) and the number of
  epochs reached in a fixed number of updates. Both are reported with every result.
- **Dropout** is chosen from {0.1, 0.3} with `bpe_16000`, seed 1, by validation chrF++. The value
  is then fixed for all runs, and the winning run is the `bpe_16000` run of the study. The other
  run is never evaluated on the test set.
- **Update budget:** 30,000. If, in the selected dropout run, the best validation loss (negative
  log-likelihood per token) of the last 5,000 updates is more than 1 % below the best value before
  them, every run is extended to 40,000 updates before the six-run sweep, and the dropout choice
  is made again at 40,000.
- **Checkpoint:** the validation (every 1,000 updates) with the highest greedy BLEU on a fixed
  500-sentence validation subset. No checkpoint averaging.
- **Decoding:** beam size 5, full precision. The length penalty is chosen for each run from
  {0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0} by chrF++ on the full validation set; ties go to the
  smaller value, and choices at an end of the grid are reported.

## Metrics and data

- Primary: chrF++ (sacreBLEU, `word_order=2`). Secondary: BLEU (sacreBLEU default, 13a). Both on
  detokenized output against the raw references, with signatures stored.
- Validation: newsdev2016 (1,001 sentences). Test: newstest2016 (3,000 sentences). The test set is
  translated once for each final configuration and seed and is never used for a choice.
  Validation scores are used for choices and are therefore optimistic.

## Seeds and model selection

- The two configurations with the highest validation chrF++ at seed 1 are also trained with seeds
  2 and 3. Their results are reported as mean and sample standard deviation.
- **Teacher for distillation:** of those two, the configuration with the higher mean validation
  chrF++; the checkpoint is the one of its seed with the highest validation chrF++.

## Tests and decision rules

- Comparisons use a paired bootstrap over test sentences (sacreBLEU, 1,000 resamples) on the
  seed-1 outputs. It reflects the sampling of test sentences only, not the randomness of training.
- **Seed noise** `s` is the pooled sample standard deviation of test chrF++ over the two
  replicated configurations: `s = sqrt((s_a² + s_b²) / 2)`. It rests on three seeds of two
  configurations and is a rough estimate.
- A difference between two configurations is called **supported** only if the bootstrap p-value is
  below the threshold of its question and the absolute chrF++ difference exceeds `2s`. Otherwise
  it is reported as "no difference detected", which is not a statement of equivalence.
- **RQ1:** Unigram against BPE at each vocabulary size; three tests, threshold 0.05 / 3.
- **RQ2:** within each algorithm 8k against 16k, 16k against 32k and 8k against 32k; six tests,
  threshold 0.05 / 6. The effect is called consistent if both algorithms rank the three sizes in
  the same order.
- **RQ3:** Spearman's rank correlation between source-side fertility on the validation set
  (`results/tokenizer_stats.json`) and chrF++ over the six configurations, with a two-sided exact
  permutation p-value, read at the 0.05 level. With six points the test has little power, and a
  correlation cannot be attributed to fertility rather than to vocabulary size.
- All comparisons are reported, whatever their outcome.

## Secondary analyses

- Scores by source length in whitespace words (1-10, 11-20, 21-30, 31-40, 41 and more) on the
  test set.
- Error analysis of 50 randomly sampled validation sentences from the teacher's output.
- Reference systems `Helsinki-NLP/opus-mt-tr-en` and NLLB-200 distilled 600M, inference only.
  They are pretrained on far more data and are not part of the research questions.

## Pipeline validation before the study

IWSLT14 German to English is trained for 40,000 updates; its length penalty is chosen on its
validation set by BLEU. Published test BLEU for the fairseq `transformer_iwslt_de_en` baseline,
computed on lowercased tokenized text, is 34.5 ([BayesFormer](https://arxiv.org/abs/2206.00826)),
34.6 ([R-Drop](https://arxiv.org/abs/2106.14448)) and 34.7
([LRTuner](https://arxiv.org/abs/2105.14526)). The study proceeds if the test sacreBLEU is at least
32.5, two points below the lowest of these. A tokenized BLEU approximation is reported next to it.

## Teacher check (before distillation)

Written 2026-11-30, before the run it concerns. `unigram_8000` is trained with dropout 0.3,
seed 1, for 50,000 updates, and compared on the validation set with `unigram_8000-d0.1-s1`,
both with the extended length penalty grid (see "Deviations"). If the new run is higher by at
least **0.5 chrF++**, it becomes the teacher; otherwise `unigram_8000-d0.1-s1` stays. The test
set is translated only for the chosen teacher. The two runs differ in update budget as well as
dropout, so the comparison chooses a teacher and does not isolate the effect of dropout.

## Distillation (RQ4)

Written 2026-11-30, before any distillation result.

- **Students:** 3+3 layers with model size 256 and feed-forward size 512; 6+2 and 6+1 layers
  with model size 512 and feed-forward size 1024. Four heads, the teacher's tokenizer, dropout
  0.1, seed 1, 30,000 updates, otherwise `configs/train.yaml`.
- **Distilled data:** the teacher's beam-5 translations, with its validation-chosen length
  penalty, of every cleaned training source.
- **Control:** each of the three students is also trained on the real training data with the
  same settings.
- Students are evaluated like the teacher: length penalty chosen on validation, test translated
  once. Distilled against real data, and teacher against each distilled student, are compared
  with the paired bootstrap. There is one seed per student.

## Export and benchmark (RQ4)

Written 2026-11-30, before any export or benchmark result.

- **Variants:** the teacher and the three distilled students, each in PyTorch (fp32, and bf16
  autocast) and in CTranslate2 (float32, float16, int8, int8_float16).
- **Reference:** the teacher in CTranslate2 float32, so that engine differences do not count as
  a latency saving of a student.
- **Conversion check:** on 200 randomly sampled validation sentences (seed 0), CTranslate2
  float32 and PyTorch fp32 give identical output for at least 95 % of sentences; otherwise the
  difference is investigated and explained.
- **Quality:** test chrF++ (primary) and BLEU, beam 5. Each model uses the length penalty
  chosen on validation for its PyTorch fp32 version in all its variants.
- **Latency:** one sentence at a time, beam 5, including tokenization and detokenization, on 200
  validation sentences, three passes after a warm-up; p50 and p95 over all timings.
- **RQ4 measure:** for every variant other than the reference, chrF++ lost per 10 ms of p50
  latency saved. It is undefined where nothing is saved; the loss and the latency ratio are then
  reported alone. A loss is called detected if the paired bootstrap on the test set gives
  p < 0.05 divided by the number of comparisons. The bootstrap does not cover the randomness of
  student training.
- **Reading the expectations:** "int8 loses little" holds if every int8 and int8_float16 variant
  is within 0.5 chrF++ of the float32 variant of the same model. "6+1 and 6+2 keep most of the
  quality" holds for a student if its float32 variant loses less than 1.0 chrF++ against the
  reference with at most 0.75 times its p50 latency. "3+3 loses the most" holds if it has the
  largest float32 loss of the three students.

## Serving measurements

Written 2026-11-30, before any server was built or load tested.

- **Models:** the 6+2 distilled student in CTranslate2 int8_float16 is served by default; the
  teacher in the same type is measured for comparison.
- **Modes:** FastAPI answering one request at a time, FastAPI with micro-batching, and Triton
  with dynamic batching. Both batching modes combine at most 32 sentences and wait at most 5 ms.
- **Identical answers:** on 200 sampled validation sentences, the three modes and an offline
  translation must give identical output whenever each translates the same batches: sentences
  sent one by one, and in fixed requests of 16. A probe made before this was written showed that
  int8_float16 output depends on which sentences share a batch, so with 16 concurrent clients,
  where batches depend on timing, the number of identical answers is reported and not required.
- **Load:** closed-loop clients, one sentence per request drawn from the validation set, at
  concurrency 1, 4, 16 and 64; 10 s of warm-up excluded, then 60 s measured; three repeats, each
  with a freshly started server. Reported: requests per second, p50, p95 and p99 latency, error
  rate, and device memory above the amount in use before the server started.
- **Reading differences:** each number is the median of the three repeats, shown with their
  range. Two modes or models are ranked on a measure only if their medians differ by more than
  the larger of the two ranges. The same applies to benchmark latencies: two variants are ordered
  only if their p50 latencies differ by more than the larger range of their passes.

## Earlier runs

Short runs on the study data (800 and 2,000 updates) were made earlier to measure speed and
memory. Their validation scores come from barely trained models and played no part in this plan.

## Deviations

No rule above has been changed.

- 2026-11-30, after the results: descriptive additions to `analysis.md` that the plan did not
  list (the order of sizes on validation, the update with the lowest validation loss of each
  run, notes on how far single-seed comparisons and a close teacher choice carry, and the same
  comparisons on BLEU). No test, threshold or selection depends on them.
- 2026-11-30, **length penalty grid extended.** Nine of the ten study runs chose 2.0, the upper
  end of the grid. The grid is extended by {2.4, 2.8, 3.2, 3.6, 4.0, 5.0, 6.0} and every run of
  the study, the dropout runs and the IWSLT14 run is selected again on its validation set with
  the same rule. The test set of a run is translated again only if its penalty changes. Results
  on the original grid are kept in each results file. No model is retrained, so the
  configurations with further seeds stay those chosen on the original grid. Outcome: no run
  chose an end of the extended grid. The analysis lists each change, with test BLEU next to
  chrF++ because the two moved apart.
- 2026-11-30, before any export or benchmark result: **CTranslate2 search setting.** A probe on
  validation sentences with `unigram_8000-d0.1-s1`, which compared outputs and computed no
  quality score, showed that the two decoders stop a beam search by different rules. At high
  length penalties many CTranslate2 outputs then differ from PyTorch although both compute the
  same probabilities. Of the `patience` values tried, 2 gave the most identical outputs, so
  every CTranslate2 variant uses it instead of the library default of 1. The share of identical
  outputs stayed below 95 % at some penalties; the conversion check therefore also reports
  greedy decoding, which involves no stopping rule.
- 2026-11-30, after the benchmark: the report also shows how far repeated timings of one variant
  lie apart and the graphics clock, because both varied widely, and notes that models decode
  with different length penalties. Descriptive only; no rule or threshold changed.
- 2026-11-30, after the benchmark, at review: **latency differences within the spread are not
  ranked.** The Pareto figure and the RQ4 table treat two p50 latencies as different only if they
  differ by more than the larger range of the two variants' passes. The RQ4 measure is shown only
  where the saving is resolved in this sense. No measurement was repeated and the readings of the
  expectations are unchanged.
