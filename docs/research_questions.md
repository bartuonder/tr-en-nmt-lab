# Tokenizer study: research questions and analysis plan

Written before any run of the study produced results. Later changes are listed under
"Deviations" with their date and reason.

## Research questions

- **RQ1.** At equal vocabulary size, does Unigram differ from BPE in chrF++ for Turkish to
  English beyond seed variance?
- **RQ2.** How does vocabulary size (8k, 16k, 32k) affect quality, and is the effect consistent
  across both algorithms?
- **RQ3.** Does source-side fertility predict chrF++ across the six configurations?

## Expectations

Guesses, written before any result:

- no significant difference between BPE and Unigram;
- quality improves with vocabulary size at least up to 16k.

No expectation is stated for RQ3. Fertility falls as the vocabulary grows, so in this design the
two are closely tied.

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

## Earlier runs

Short runs on the study data (800 and 2,000 updates) were made earlier to measure speed and
memory. Their validation scores come from barely trained models and played no part in this plan.

## Deviations

No rule above has been changed.

- 2026-11-30, after the results: descriptive additions to `analysis.md` that the plan did not
  list (the order of sizes on validation, the update with the lowest validation loss of each
  run, notes on how far single-seed comparisons and a close teacher choice carry, and the same
  comparisons on BLEU). No test, threshold or selection depends on them.
