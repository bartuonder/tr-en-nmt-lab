<!-- Written from docs/templates/report.md by scripts/make_report.py. Edit the template. -->

# Turkish to English translation with a from-scratch Transformer: tokenizers, distillation, export and serving

## Summary

An encoder-decoder Transformer was implemented from scratch and trained on the WMT16 Turkish to
English data. A pre-registered tokenizer study compared BPE and Unigram segmentation at three
vocabulary sizes; the best model then served as the teacher for three smaller students, which
were exported to CTranslate2, benchmarked and served behind two servers under load. The main
outcomes are:

- Larger vocabularies did not help. The only supported advantage of one segmentation algorithm,
  Unigram over BPE at 32k on chrF++, disappears in BLEU, which favours BPE there.
- Distillation helped the 3+3 and 6+1 students and not the 6+2 student.
- Quantization to int8 cost little quality. The other two expectations about the students did
  not hold.
- The converted models compute the same probabilities as the PyTorch models, but beam search
  output differs because the two decoders stop differently.
- Batching multiplied the throughput of the servers, at the price of output that depends on the
  batch when int8 weights are used.
- Two post-hoc checks changed nothing: checkpoint averaging on a separate run gave no detected
  gain, and the learned metric COMET ranks the systems almost as chrF++ does.

## 1. Introduction

Turkish is agglutinative: much of what English expresses with separate words is carried by
suffixes. Subword segmentation therefore matters for the source side, and the amount of parallel
data publicly used for this pair is small. This work treats the translation system as an
engineering whole. It asks four questions, fixed in writing before the runs that answer them
(`docs/research_questions.md`):

- **RQ1.** At equal vocabulary size, does Unigram differ from BPE in chrF++ beyond seed variance?
- **RQ2.** How does vocabulary size affect quality, and consistently across both algorithms?
- **RQ3.** Does source-side fertility predict chrF++?
- **RQ4.** How much quality does a distilled or quantized student lose per unit of latency saved?

## 2. Data and evaluation

Training data is the SETimes news corpus as distributed for WMT16 (Bojar et al., 2016;
Tiedemann, 2012). Of 205,756 pairs,
205,109 remain after removing
642 pairs outside a word-ratio filter and
5 overlong ones. Validation is newsdev2016
(1,001 sentences) and test is newstest2016
(3,000 sentences), both unfiltered and verified to be identical
to the official files. The FLORES benchmark, an optional second test set, was not evaluated.

All scores are sacreBLEU (Post, 2018) BLEU (Papineni et al., 2002) with the default 13a
tokenization and chrF++ (Popović, 2017) with word order two, on detokenized output against the raw
references. chrF++ is the primary metric. Hyperparameters, including the length penalty, were
chosen on validation data only. Systems are compared with a paired bootstrap over test sentences
(Koehn, 2004), which covers the sampling of sentences but not the randomness of training.

## 3. Model, training and decoding

The model is a pre-layer-norm Transformer (Vaswani et al., 2017; Xiong et al., 2020) with
6 encoder and
6 decoder layers, model size
512, feed-forward size
1024, 4 attention
heads, sinusoidal positions and one embedding matrix shared by source, target and output (Press
and Wolf, 2017). With a vocabulary of 8k pieces it has 35.6 million
parameters. A joint SentencePiece tokenizer (Kudo and Richardson, 2018) is trained on both sides
of the training data, using BPE (Sennrich et al., 2016) or Unigram segmentation (Kudo, 2018).

Training uses AdamW with β of 0.9 and
0.98, weight decay
0.0001, a peak learning rate of
0.0005 after
4,000 warm-up updates with inverse square
root decay, label smoothing 0.1, gradient
clipping, batches of at most 8,000 padded tokens and bf16
autocast on one NVIDIA GeForce RTX 4070 SUPER. The checkpoint with the highest greedy BLEU on a fixed
validation subset is kept. Decoding is a batched beam search with a key-value cache, beam
5; the length penalty is the exponent applied to the length when
hypotheses are ranked.

Runs are launched by a study runner under a watchdog, which restarts a run that stops writing
from its last checkpoint; on the development machine GPU training occasionally stalled without
an error, and the recorded study runs include 4 such restarts. As a
check of the pipeline, the same code trained on IWSLT14 German to English reaches a test BLEU of
33.56 (lowercased) and
34.47 on a tokenized approximation, about the level of
published small Transformer results (references in `research_questions.md`).

## 4. Tokenizer study

Six configurations, BPE and Unigram with 8k, 16k and 32k pieces, were trained with identical
settings and 30,000 updates; the two best on validation received two
further seeds. Dropout was chosen beforehand on one configuration (validation chrF++
44.17 for 0.1 against
44.03 for 0.3). The
vocabulary size changes the parameter count and, at a fixed number of updates, the number of
epochs.

| Tokenizer | Seeds | Params (M) | Pieces per Turkish word | Valid chrF++ | Test chrF++ | Test BLEU |
|---|---|---|---|---|---|---|
| `bpe_8000` | 1 | 35.6 | 2.200 | 43.85 | 43.40 | 16.90 |
| `bpe_16000` | 3 | 39.7 | 1.902 | 44.17 ± 0.29 | 43.30 ± 0.20 | 16.18 ± 0.48 |
| `bpe_32000` | 1 | 47.9 | 1.686 | 43.45 | 42.59 | 16.00 |
| `unigram_8000` | 3 | 35.6 | 2.161 | 44.21 ± 0.26 | 43.50 ± 0.06 | 16.39 ± 0.16 |
| `unigram_16000` | 1 | 39.7 | 1.897 | 43.98 | 43.43 | 16.31 |
| `unigram_32000` | 1 | 47.9 | 1.672 | 44.08 | 43.10 | 15.00 |

The planned tests on the outputs of the first seed, with their thresholds adjusted for the number of tests
and a requirement that a difference exceed twice the seed noise
(0.15 chrF++), give:

| Comparison | Δ chrF++ | p | Verdict (chrF++) | Δ BLEU | p (BLEU) |
|---|---|---|---|---|---|
| Unigram - BPE at 8k | +0.07 | 0.231 | no difference detected | -0.33 | 0.059 |
| Unigram - BPE at 16k | +0.03 | 0.320 | no difference detected | +0.67 | <0.001 |
| Unigram - BPE at 32k | +0.51 | <0.001 | supported | -1.00 | <0.001 |
| bpe: 16k - 8k | -0.00 | 0.409 | no difference detected | -1.26 | <0.001 |
| bpe: 32k - 16k | -0.81 | <0.001 | supported | +0.36 | 0.050 |
| bpe: 32k - 8k | -0.81 | <0.001 | supported | -0.90 | <0.001 |
| unigram: 16k - 8k | -0.04 | 0.286 | no difference detected | -0.26 | 0.077 |
| unigram: 32k - 16k | -0.32 | 0.014 | no difference detected | -1.31 | <0.001 |
| unigram: 32k - 8k | -0.37 | 0.011 | no difference detected | -1.57 | <0.001 |

**RQ1.** No difference was detected at 8k and 16k. At 32k Unigram is higher by
0.51 chrF++. **The advantage disappears in BLEU**: there Unigram is
1.00 points lower (p <0.001). The result
therefore depends on the metric and should not be read as better translations.

**RQ2.** Going from 16k to 32k pieces lowered chrF++ for BPE:
-0.81 between the first seeds, which the planned test compares, and
-0.71 between the means of the table, which averages three seeds at
16k and has one at 32k. Between 8k and 16k nothing was detected for either algorithm.
Both algorithms rank the sizes alike on test and differently on validation. All runs overfit
before the end, the larger vocabularies earliest, so the comparison is conditional on the chosen
dropout and budget.

**RQ3.** The rank correlation between source fertility and test chrF++ over the six
configurations is +0.66
(p 0.175); with six points the test has little power,
and fertility is tied to vocabulary size.

The first grid of length penalties ended too low: most runs chose its upper end. It was extended
after those results, as recorded under "Deviations"; no run chooses an end of the new grid.
Because the penalty is selected by chrF++, test BLEU fell for most runs, by up to
1.26 points.

## 5. Teacher check

Before distillation one further run was planned and its decision rule written down:
`unigram_8000` with dropout 0.3 and
50,000 updates replaces the teacher chosen by the study if it is at least
0.5 chrF++ higher on validation. It scored
45.05 against
44.42, a difference of
+0.63, and became the teacher (test chrF++
44.00, BLEU 16.89).
**The two runs differ in both dropout and update count, so the gain cannot be attributed to
either of them.**

## 6. Distillation

For sequence-level distillation (Kim and Rush, 2016) the teacher translated all
205,109 training sources with beam search; its output scores
44.1 BLEU against the original targets, which
describes how far it departs from them and not its quality. Three students were trained on this
data: a narrow model with 3+3 layers and model size
256, and two models of size
512 with a deep encoder and a
shallow decoder, 6+2 and 6+1 (Kasai et al., 2021). Each was also trained on the real
data with the same settings. Students train for 30,000 updates with dropout
0.1; these settings were fixed before the teacher check and
were not tuned.

| System | Params (M) | Trained on | BLEU | chrF++ | COMET (post-hoc) |
|---|---|---|---|---|---|
| teacher 6+6, d512 | 35.6 | WMT16 | 16.89 | 44.00 | 0.7044 |
| student 3+3, d256 | 6.0 | WMT16 sources, teacher output | 14.85 | 40.91 | 0.6683 |
| student 3+3, d256 | 6.0 | WMT16 | 13.14 | 40.26 | 0.6440 |
| student 6+2, d512 | 23.0 | WMT16 sources, teacher output | 16.62 | 42.88 | 0.6948 |
| student 6+2, d512 | 23.0 | WMT16 | 16.33 | 43.13 | 0.6945 |
| student 6+1, d512 | 19.9 | WMT16 sources, teacher output | 15.42 | 40.51 | 0.6642 |
| student 6+1, d512 | 19.9 | WMT16 | 13.72 | 39.61 | 0.6425 |
| `facebook/nllb-200-distilled-600M` (reference) | - | pretrained on far more data | 28.45 | 53.48 | 0.8428 |
| `Helsinki-NLP/opus-mt-tr-en` (reference) | - | pretrained on far more data | 25.03 | 50.85 | 0.8307 |

| Student | chrF++ distilled | chrF++ real data | Δ chrF++ (p) | Δ BLEU (p) |
|---|---|---|---|---|
| 3+3, d256 | 40.91 | 40.26 | +0.66 (<0.001) | +1.70 (<0.001) |
| 6+2, d512 | 42.88 | 43.13 | -0.25 (0.038) | +0.29 (0.063) |
| 6+1, d512 | 40.51 | 39.61 | +0.91 (<0.001) | +1.70 (<0.001) |

Distillation helped the 3+3 and the 6+1 student on both metrics. For the 6+2 student neither
metric shows a clear gain. Distilled students also choose much smaller length penalties than
their counterparts trained on real data. There is one seed per student.

## 7. Export, quantization and latency (RQ4)

The models were converted with the CTranslate2 specification API. Quantization scales arrays in
place in this library, which at first corrupted the source model; the converter copies every
tensor, and tests cover it.

**Equivalence.** On 200 validation sentences:

| Model | Selected penalty | Greedy | Beam, penalty 1 | Beam, selected penalty | Same, default patience |
|---|---|---|---|---|---|
| teacher 6+6 | 3.6 | 200/200 | 196/200 | 125/200 | 95/200 |
| student 3+3 d256 | 1.4 | 200/200 | 198/200 | 184/200 | 147/200 |
| student 6+2 d512 | 1.4 | 200/200 | 200/200 | 188/200 | 167/200 |
| student 6+1 d512 | 1.2 | 200/200 | 198/200 | 194/200 | 167/200 |

Greedy output was identical for every model, and the log-probability of whole outputs differs by
at most 2.8e-05. **With beam search the share of identical
outputs missed the 95 % target for 3 of
4 models** (125 to 194 of
200 identical at the selected penalties). The cause is the stopping
rule: the PyTorch decoder stops once no open prefix can beat the worst finished hypothesis at
the current length, so a high penalty makes it search longer, while CTranslate2 stops after a
number of finished hypotheses set by its patience setting. The patience that agreed best on
validation sentences was used for all variants. Agreement falls as the penalty grows.

**Quality, size and latency.**

![Quality against latency](figures/pareto.png)

| Model | Engine | Size (MB) | chrF++ | BLEU | p50 ms (range of passes) |
|---|---|---|---|---|---|
| teacher 6+6 | PyTorch fp32 | 143 | 44.00 | 16.89 | 140 (135 to 145) |
| teacher 6+6 | CTranslate2 float32 | 145 | 44.12 | 16.45 | 67 (66 to 69) |
| teacher 6+6 | CTranslate2 int8_float16 | 37 | 44.18 | 16.44 | 86 (85 to 87) |
| student 3+3 d256 | PyTorch fp32 | 24 | 40.91 | 14.85 | 97 (88 to 106) |
| student 3+3 d256 | CTranslate2 float32 | 25 | 41.12 | 14.89 | 42 (39 to 46) |
| student 3+3 d256 | CTranslate2 int8_float16 | 7 | 41.07 | 14.84 | 53 (51 to 55) |
| student 6+2 d512 | PyTorch fp32 | 92 | 42.88 | 16.62 | 82 (72 to 93) |
| student 6+2 d512 | CTranslate2 float32 | 94 | 42.91 | 16.55 | 31 (30 to 35) |
| student 6+2 d512 | CTranslate2 int8_float16 | 24 | 42.92 | 16.57 | 40 (38 to 44) |
| student 6+1 d512 | PyTorch fp32 | 80 | 40.51 | 15.42 | 49 (44 to 54) |
| student 6+1 d512 | CTranslate2 float32 | 82 | 40.61 | 15.42 | 21 (19 to 29) |
| student 6+1 d512 | CTranslate2 int8_float16 | 21 | 40.69 | 15.51 | 24 (23 to 26) |

int8_float16 cut model size about four times but was slower than float32 for one-sentence latency
in these measurements, by more than the spread of the passes for
3 of 4 models.

Latency measurements on this machine are noisy: between the passes of one variant p50 differs by
19 % in the median variant and by up to
45 %. Variants are ordered only where they differ by more. Within
that limit CTranslate2 float32 was faster than PyTorch fp32 for every model, although part of that
gap may come from the lower GPU clocks seen during the PyTorch runs, which was not checked. The
float16 and int8 types reduced size and memory but did not speed up single sentences, and the
latency of one sentence followed the number of decoder layers more than the parameter count.

**RQ4.** Against the teacher in CTranslate2 float32:

| Student (CTranslate2 float32) | chrF++ lost | Latency ratio | Saving resolved | chrF++ lost per 10 ms saved |
|---|---|---|---|---|
| student 3+3 d256 | 3.00 | 0.62 | yes | 1.17 |
| student 6+2 d512 | 1.22 | 0.46 | yes | 0.34 |
| student 6+1 d512 | 3.52 | 0.32 | yes | 0.77 |

Three expectations had been written down. **"int8 quantization loses little quality" held**: the
largest drop against float32 of the same model was 0.05 chrF++, within
the margin of 0.5. **The other two did not hold.** The
6+2 and 6+1 students did not keep most of the quality: they lose
1.22 and
3.52 chrF++, above the
margin of 1.0, although they met the
latency condition. And the 3+3 student did not lose the most: the 6+1 student did. Part of the
latency gap between teacher and students comes from their length penalties, which change how long
the PyTorch search runs; how much was not measured.

## 8. Serving

Two servers load the same bundle (model, tokenizer and decoding settings): a FastAPI service,
either answering one request at a time or combining waiting requests into micro-batches, and
Triton Inference Server with a Python backend and dynamic batching. Both batching modes combine at
most 32 sentences and wait at most 5 ms.

**Identical answers.** Whenever the three modes translate the same batches (sentences sent one by
one, or in fixed requests), they give exactly the offline translation. With concurrent clients,
batches depend on timing, and with int8_float16 the output of a sentence depends on its batch:
179 to 195 of 200 answers matched
the one-by-one output in the batching modes, while a float32 control matched everywhere.

**Load.** Closed-loop clients sent one sentence per request. Median over
3 repeats, each with a freshly started server; the range is in parentheses.

| Model | Clients | Mode | Requests/s | p50 (ms) | p99 (ms) |
|---|---|---|---|---|---|
| student | 1 | FastAPI, no batching | 15 (14 to 16) | 47 (44 to 49) | 277 (274 to 309) |
| student | 1 | FastAPI, micro-batching | 12 (11 to 15) | 57 (52 to 68) | 315 (290 to 364) |
| student | 1 | Triton, dynamic batching | 16 (14 to 17) | 50 (48 to 52) | 279 (176 to 287) |
| student | 64 | FastAPI, no batching | 17 (17 to 17) | 3634 (3602 to 3862) | 5376 (5343 to 5729) |
| student | 64 | FastAPI, micro-batching | 181 (178 to 195) | 333 (302 to 337) | 697 (579 to 718) |
| student | 64 | Triton, dynamic batching | 174 (173 to 176) | 330 (330 to 354) | 780 (713 to 792) |
| teacher | 1 | FastAPI, no batching | 8 (8 to 9) | 92 (87 to 96) | 421 (407 to 454) |
| teacher | 1 | FastAPI, micro-batching | 8 (8 to 8) | 99 (97 to 102) | 447 (422 to 582) |
| teacher | 1 | Triton, dynamic batching | 8 (7 to 8) | 104 (96 to 112) | 455 (431 to 456) |
| teacher | 64 | FastAPI, no batching | 10 (9 to 10) | 6751 (6415 to 6807) | 8824 (8520 to 9483) |
| teacher | 64 | FastAPI, micro-batching | 121 (119 to 125) | 485 (470 to 488) | 1041 (1015 to 1138) |
| teacher | 64 | Triton, dynamic batching | 112 (110 to 114) | 534 (518 to 537) | 1076 (1026 to 1186) |

With one client the modes are not separated. With many clients both batching modes are far
ahead of answering one request at a time, and most differences between micro-batching and Triton
lie within the spread of the repeats. All 198,100 measured requests were
answered (0 failures).

## 9. Further analysis

**chrF++ and BLEU.** The two metrics disagree on the only supported algorithm difference and on
the effect of the length penalty. chrF++ matches characters and weights recall; BLEU matches
words and precision. Conclusions that hold in only one of them are weak.

**Sentence length** (test chrF++, teacher and reference systems):

| Source words | 1-10 | 11-20 | 21-30 | 31-40 | 41+ |
|---|---|---|---|---|---|
| sentences | 1166 | 1142 | 521 | 137 | 34 |
| `unigram_8000-d0.3-s1` | 41.18 | 43.04 | 46.69 | 45.96 | 42.09 |
| `nllb-200-distilled-600M` | 50.22 | 52.77 | 55.43 | 55.57 | 56.63 |
| `opus-mt-tr-en` | 50.43 | 49.96 | 52.18 | 51.75 | 49.83 |

**Error analysis** (teacher, validation set). 50 sentences drawn with a fixed
seed were labelled in a single pass and spot-checked; validation was used so that no decision
could be influenced by test sentences. 37 have a major error (meaning
wrong or an important part lost), 9 a minor one and
4 are acceptable. A sentence can have several categories.

| Category | Meaning | Sentences | of which major |
|---|---|---|---|
| LEX | wrong word or word sense | 35 | 32 |
| FORM | non-word, broken spelling or ungrammatical output | 17 | 15 |
| ROLE | wrong argument roles or clause structure | 16 | 12 |
| HALL | content that is not in the source | 12 | 12 |
| OMIT | source content missing | 11 | 10 |
| MORPH | tense, mood, negation, case, person or number | 7 | 7 |
| NAME | name, title, term or number rendered wrongly | 6 | 4 |

Most failures are lexical: words and idioms outside political news become unrelated words. Fluent
but wrong output is common, and the news portal of the training data leaks into some outputs,
which end in an attribution to SETimes that the source does not contain (lines 318 and
489 of the validation set). Errors in what Turkish marks by suffixes persist, such as a reversed polarity
(line
367), a lost imperative
(484) or a lost question
(634). The labels and an observation per
sentence are in `error_annotations.json`. These readings are not tested hypotheses.

**Post-hoc: checkpoint averaging.** Planned in `averaging_plan.md` after the results above.
The teacher's run kept only its best and last checkpoints, so this is **a separate run** with the
teacher's configuration and seed that also saved the weights every 1,000
updates. GPU training is not bitwise reproducible; the teacher and everything built on it are
unchanged. Averages of the last 3,
5 and 10 checkpoints were compared with
the final checkpoint, each with its own length penalty chosen on validation, and validation
chrF++ chose the average of 5.

| Checkpoint of the separate run | Length penalty | Valid BLEU | Valid chrF++ | Test BLEU | Test chrF++ |
|---|---|---|---|---|---|
| final checkpoint | 3.2 | 18.60 | 44.68 | 17.12 | 44.02 |
| average of the last 3 | 4 | 18.73 | 44.67 | - | - |
| average of the last 5 (chosen) | 4 | 18.84 | 44.87 | 17.30 | 44.13 |
| average of the last 10 | 4 | 18.60 | 44.67 | - | - |
| best by greedy BLEU (context) | 2.4 | 19.16 | 45.02 | - | - |

Against the final checkpoint, the chosen average differs on test by
+0.10 chrF++
(p 0.086) and
+0.18 BLEU
(p 0.065), and on validation by
+0.19 chrF++
(p 0.105) and
+0.24 BLEU
(p 0.100). All four p-values are above
0.05: **no gain from averaging was detected.** On validation the run's
best checkpoint by greedy BLEU, the rule the study uses, scores
45.02 chrF++, above every average.

**Post-hoc: a learned metric (COMET).** This comparison was added after all results above were
known and belongs to none of the planned questions. COMET (Rei et al., 2020) scores a source, an
output and a reference with a neural model; the model used is `Unbabel/wmt22-comet-da` (Rei et
al., 2022), applied to the same 9 stored test outputs as chrF++ and BLEU.
A system's score is the mean over sentences.

| System | chrF++ (rank) | BLEU (rank) | COMET (rank) |
|---|---|---|---|
| `nllb-200-distilled-600M` | 53.48 (1) | 28.45 (1) | 0.8428 (1) |
| `opus-mt-tr-en` | 50.85 (2) | 25.03 (2) | 0.8307 (2) |
| teacher 6+6 | 44.00 (3) | 16.89 (3) | 0.7044 (3) |
| student 6+2, distilled | 42.88 (5) | 16.62 (4) | 0.6948 (4) |
| student 6+2, real data | 43.13 (4) | 16.33 (5) | 0.6945 (5) |
| student 3+3, distilled | 40.91 (6) | 14.85 (7) | 0.6683 (6) |
| student 6+1, distilled | 40.51 (7) | 15.42 (6) | 0.6642 (7) |
| student 3+3, real data | 40.26 (8) | 13.14 (9) | 0.6440 (8) |
| student 6+1, real data | 39.61 (9) | 13.72 (8) | 0.6425 (9) |

All three metrics put the two pretrained references first and the teacher next. Over all systems
the rank correlation of COMET is 0.983 with chrF++ and
0.967 with BLEU, against 0.950 between chrF++
and BLEU. COMET and chrF++ differ on the order of 1 of the
36 pairs of systems: the two 6+2 students, whose COMET scores differ by only
0.0003. COMET and BLEU differ on 2 pairs,
because BLEU places the 6+1 students above the 3+3 students.

| Student | Δ chrF++ (p) | Δ BLEU (p) | Δ COMET (p) |
|---|---|---|---|
| 3+3, d256 | +0.66 (<0.001) | +1.70 (<0.001) | +0.0243 (<0.001) |
| 6+2, d512 | -0.25 (0.038) | +0.29 (0.063) | +0.0003 (0.352) |
| 6+1, d512 | +0.91 (<0.001) | +1.70 (<0.001) | +0.0217 (<0.001) |

COMET does not change the picture of distillation: it favours the distilled 3+3 and 6+1 students
over their controls and detects no difference for 6+2 (p 0.352).

Read these scores with care. COMET is itself a trained model: it can fail in ways the string
metrics do not, its values have no direct meaning, and they cannot be compared with scores of
another model or version. Its coverage of Turkish rests on its multilingual encoder, which lists
Turkish; whether human judgements of Turkish to English, or any material of this test set, were
part of its training was not examined. The paired bootstrap resamples sentences only.

## 10. Limitations

- The training corpus is small and comes from one news source.
- One GPU was used; distributed training was verified only with two processes on the CPU, and
  scaling was not measured.
- Most configurations of the tokenizer study have one seed; the seed noise estimate rests on two
  configurations. Dropout was chosen on one configuration.
- The teacher check confounds dropout with update count. Students have one seed each.
- Training on the GPU is not bitwise reproducible.
- Latency and throughput come from a desktop machine under WSL2 without a fixed GPU clock; the
  load generator shared the machine with the servers. CPU inference was not measured.
- Neither server was tuned; one batching setting was used.
- The error analysis covers a small validation sample labelled in one pass; severity is a
  judgement, and agreement between annotators was not measured.
- Checkpoint averaging was tried on one separate run, with one spacing of checkpoints.
- COMET was added after the results, uses one model version, and was not validated for this
  language pair here.
- Licenses of parts of the data could not be established (`data/README.md`).

## 11. Conclusion

On a small corpus, no larger vocabulary beat 8k pieces on the test set, and the choice between
BPE and Unigram did not matter in a way both metrics agree on. Distillation helps
weak students more than strong ones. For serving, a custom CTranslate2 converter keeps quality
while roughly halving latency or better, and batching matters far more for throughput than the
choice between the two servers. Two properties found along the way matter for anyone repeating
this: the beam stopping rule is part of a model's behaviour, and quantized output can depend on
the batch.

## References

- Bojar, O. et al. (2016). Findings of the 2016 Conference on Machine Translation. WMT.
- Kasai, J. et al. (2021). Deep Encoder, Shallow Decoder: Reevaluating Non-autoregressive Machine
  Translation. ICLR.
- Kim, Y. and Rush, A. (2016). Sequence-Level Knowledge Distillation. EMNLP.
- Koehn, P. (2004). Statistical Significance Tests for Machine Translation Evaluation. EMNLP.
- Kudo, T. (2018). Subword Regularization: Improving Neural Network Translation Models with
  Multiple Subword Candidates. ACL.
- Kudo, T. and Richardson, J. (2018). SentencePiece: A Simple and Language Independent Subword
  Tokenizer and Detokenizer for Neural Text Processing. EMNLP (system demonstrations).
- NLLB Team (2022). No Language Left Behind: Scaling Human-Centered Machine Translation.
- Papineni, K. et al. (2002). BLEU: a Method for Automatic Evaluation of Machine Translation. ACL.
- Popović, M. (2017). chrF++: words helping character n-grams. WMT.
- Post, M. (2018). A Call for Clarity in Reporting BLEU Scores. WMT.
- Press, O. and Wolf, L. (2017). Using the Output Embedding to Improve Language Models. EACL.
- Rei, R., Stewart, C., Farinha, A. C. and Lavie, A. (2020). COMET: A Neural Framework for MT
  Evaluation. EMNLP.
- Rei, R. et al. (2022). COMET-22: Unbabel-IST 2022 Submission for the Metrics Shared Task. WMT.
- Sennrich, R., Haddow, B. and Birch, A. (2016). Neural Machine Translation of Rare Words with
  Subword Units. ACL.
- Tiedemann, J. (2012). Parallel Data, Tools and Interfaces in OPUS. LREC.
- Tiedemann, J. and Thottingal, S. (2020). OPUS-MT: Building open translation services for the
  World. EAMT.
- Vaswani, A. et al. (2017). Attention Is All You Need. NeurIPS.
- Xiong, R. et al. (2020). On Layer Normalization in the Transformer Architecture. ICML.
