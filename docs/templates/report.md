<!-- Written from docs/templates/report.md by scripts/make_report.py. Edit the template. -->

# Turkish to English translation with a from-scratch Transformer: tokenizers, distillation, export and serving

## Summary

A Transformer written from scratch was trained on the WMT16 Turkish to English data. A
pre-registered study compared BPE and Unigram tokenizers at three vocabulary sizes; the best model
taught three smaller students, which were exported to CTranslate2, benchmarked and served under
load. The main outcomes:

- Larger vocabularies did not help. The only supported advantage of one segmentation algorithm,
  Unigram over BPE at 32k on chrF++, disappears in BLEU, which favours BPE there.
- Distillation helped the 3+3 and 6+1 students and not the 6+2 student.
- Quantization to int8 cost little quality; the other two expectations about the students did not
  hold.
- Converted models compute the same probabilities as the PyTorch models, but beam search output
  differs because the two decoders stop differently.
- Batching multiplied server throughput, at the price of output that depends on the batch with
  int8 weights.
- Post hoc, checkpoint averaging on a separate run gave no detected gain, and the learned metric
  COMET ranks the systems almost as chrF++ does.

## 1. Introduction

Turkish is agglutinative: much of what English says with separate words is carried by suffixes, so
subword segmentation matters on the source side, and the parallel data used here is small. This
work treats the translation system as an engineering whole and asks four questions,
fixed in writing before the runs that answer them (`research_questions.md`):

- **RQ1.** At equal vocabulary size, does Unigram differ from BPE in chrF++ beyond seed variance?
- **RQ2.** How does vocabulary size affect quality, and consistently across both algorithms?
- **RQ3.** Does source-side fertility predict chrF++?
- **RQ4.** How much quality does a distilled or quantized student lose per unit of latency saved?

## 2. Data and evaluation

Training data is the SETimes news corpus as distributed for WMT16 (Bojar et al., 2016;
Tiedemann, 2012). Of {{ data#splits.train.before.pairs | , }} pairs,
{{ data#splits.train.after.pairs | , }} remain after removing
{{ data#splits.train.removed.length_ratio }} pairs outside a word-ratio filter and
{{ data#splits.train.removed.too_long }} overlong ones. Validation is newsdev2016
({{ data#splits.valid.counts.pairs | , }} sentences) and test is newstest2016
({{ data#splits.test.counts.pairs | , }} sentences), both unfiltered and verified to be identical
to the official files. The FLORES benchmark, an optional second test set, was not evaluated.

Scores are sacreBLEU (Post, 2018) BLEU (Papineni et al., 2002) with 13a tokenization and chrF++
(Popović, 2017) with word order two, on detokenized output against the raw references. chrF++ is
primary. Hyperparameters, including the length penalty, were chosen on validation data only.
Systems are compared with a paired bootstrap over test sentences (Koehn, 2004), which covers the
sampling of sentences but not the randomness of training.

## 3. Model, training and decoding

The model is a pre-layer-norm Transformer (Vaswani et al., 2017; Xiong et al., 2020) with
{{ teacher#training.config.model.encoder_layers }} encoder and
{{ teacher#training.config.model.decoder_layers }} decoder layers, model size
{{ teacher#training.config.model.d_model }}, feed-forward size
{{ teacher#training.config.model.ffn_dim }}, {{ teacher#training.config.model.heads }} attention
heads, sinusoidal positions and one embedding matrix shared by source, target and output (Press
and Wolf, 2017). With a vocabulary of 8k pieces it has {{ teacher#parameters | M }} million
parameters. A joint SentencePiece tokenizer (Kudo and Richardson, 2018) is trained on both sides
of the training data, using BPE (Sennrich et al., 2016) or Unigram segmentation (Kudo, 2018).

Training uses AdamW (β {{ teacher#training.config.optimizer.beta1 }} and
{{ teacher#training.config.optimizer.beta2 }}, weight decay
{{ teacher#training.config.optimizer.weight_decay }}), a peak learning rate of
{{ teacher#training.config.optimizer.peak_lr }} after
{{ teacher#training.config.optimizer.warmup_updates | , }} warm-up updates with inverse square
root decay, label smoothing {{ teacher#training.config.optimizer.label_smoothing }}, gradient
clipping, batches of at most {{ teacher#training.config.max_tokens | , }} padded tokens and bf16
autocast on one {{ environment#gpu.name }}. The checkpoint with the highest greedy BLEU on a fixed
validation subset is kept. Decoding is a batched beam search with a key-value cache and beam
{{ teacher#decode.beam_size }}; the length penalty is the exponent applied to the length when
hypotheses are ranked. A watchdog restarts a run that stops writing, from its last checkpoint:
GPU training on this machine occasionally stalled without an error, and the study runs include
{{ fact:training_restarts }} such restarts. As a pipeline check, the same code reaches a test BLEU
of {{ iwslt#test.metrics.bleu.score | .2f }} (lowercased;
{{ iwslt#test.tokenized_bleu.score | .2f }} on a tokenized approximation) on IWSLT14 German to
English, about the level of published small Transformers (references in `research_questions.md`).

## 4. Tokenizer study

Six configurations, BPE and Unigram with 8k, 16k and 32k pieces, were trained with identical
settings and {{ tokenizer_run#updates | , }} updates; the two best on validation received two
further seeds. Dropout was chosen beforehand on one configuration (validation chrF++
{{ dropout#candidates[0].valid_chrf | .2f }} for {{ dropout#candidates[0].dropout }} against
{{ dropout#candidates[1].valid_chrf | .2f }} for {{ dropout#candidates[1].dropout }}). The
vocabulary size changes the parameter count and, at a fixed number of updates, the number of
epochs.

{{ table:tokenizers }}

**RQ1.** The planned tests use the outputs of the first seed, adjust their thresholds for the
number of tests and require a difference above twice the seed noise
({{ analysis#seed_noise | .2f }} chrF++); all of them are listed, with BLEU, in `analysis.md`.
No chrF++ difference was detected at 8k and 16k, although BLEU favours Unigram at 16k by
{{ fact:unigram16k_bleu | .2f }} points (p {{ fact:unigram16k_bleu_p }}). At 32k Unigram is higher
by {{ fact:unigram32k_chrf | .2f }} chrF++ (p {{ fact:unigram32k_chrf_p }}). **The advantage
disappears in BLEU**: there Unigram is {{ fact:unigram32k_bleu | abs.2f }} points lower
(p {{ fact:unigram32k_bleu_p }}). The result depends on the metric and should not be read as better
translations.

**RQ2.** Going from 16k to 32k pieces lowered chrF++ for BPE:
{{ fact:bpe_16k_32k | .2f }} between the first seeds, which the planned test compares, and
{{ fact:bpe_16k_32k_means | .2f }} between the means of the table, which averages three seeds at
16k and has one at 32k. Between 8k and 16k no chrF++ difference was detected for either
algorithm, while BPE lost {{ fact:bpe_8k_16k_bleu | abs.2f }} BLEU
(p {{ fact:bpe_8k_16k_bleu_p }}). Both algorithms rank the sizes alike on test and differently on validation. All runs overfit before the
end, the larger vocabularies earliest, so the comparison is conditional on dropout and budget.

**RQ3.** The rank correlation between source fertility and test chrF++ over the six
configurations is {{ analysis#research_questions.rq3.test.rho | +.2f }}
(p {{ analysis#research_questions.rq3.test.p | .3f }}); with six points the test has little power,
and fertility is tied to vocabulary size.

The first grid of length penalties ended too low, as most runs chose its upper end; it was
extended afterwards (recorded under "Deviations" in `research_questions.md`), and no run chooses
an end of the new grid. Because the penalty is selected by chrF++, test BLEU fell for most runs,
by up to {{ fact:bleu_drop_longer_grid | .2f }} points.

## 5. Teacher check

Before distillation one further run was planned and its decision rule written down:
`unigram_8000` with dropout {{ teacher#training.config.model.dropout }} and
{{ teacher#updates | , }} updates replaces the teacher chosen by the study if it is at least
{{ teacher_check#margin_required }} chrF++ higher on validation. It scored
{{ teacher_check#candidate_valid_chrf | .2f }} against
{{ teacher_check#baseline_valid_chrf | .2f }}, a difference of
{{ teacher_check#difference | +.2f }}, and became the teacher (test chrF++
{{ teacher#test.metrics.chrf.score | .2f }}, BLEU {{ teacher#test.metrics.bleu.score | .2f }}).
**The two runs differ in both dropout and update count, so the gain cannot be attributed to
either of them.**

## 6. Distillation

For sequence-level distillation (Kim and Rush, 2016) the teacher translated all
{{ distill#sentences | , }} training sources with beam search; its output scores
{{ distill#bleu_against_original_targets | .1f }} BLEU against the original targets, which
describes how far it departs from them and not its quality. The students are a narrow model with
3+3 layers and model size {{ students#systems[system=kd-3x3-d256-unigram_8000-d0.1-s1].d_model }},
and two of size {{ students#systems[system=kd-6x2-d512-unigram_8000-d0.1-s1].d_model }} with a
deep encoder and a shallow decoder, 6+2 and 6+1 (Kasai et al., 2021). Each was also trained on the
real data with the same settings: {{ student#updates | , }} updates and dropout
{{ student#training.config.model.dropout }}, fixed before the teacher check and not tuned.

{{ table:systems }}

{{ table:distillation }}

Distillation helped the 3+3 and the 6+1 student on both metrics; for the 6+2 student neither
shows a clear gain. Distilled students also choose much smaller length penalties than their
counterparts trained on real data. There is one seed per student.

## 7. Export, quantization and latency (RQ4)

The models were converted with the CTranslate2 specification API. Quantization scales arrays in
place in this library, which at first corrupted the source model; the converter copies every
tensor, and tests cover it.

**Equivalence** on {{ fact:equivalence_sentences }} validation sentences:

{{ table:equivalence }}

Greedy output was identical for every model, and the log-probability of whole outputs differs by
at most {{ fact:log_probability_difference | .1e }}. **With beam search the share of identical
outputs missed the 95 % target for {{ fact:models_below_target }} of
{{ fact:benchmarked_models }} models** ({{ fact:selected_min }} to {{ fact:selected_max }} of
{{ fact:equivalence_sentences }} identical at the selected penalties). The cause is the stopping
rule: the PyTorch decoder stops once no open prefix can beat the worst finished hypothesis at the
current length, so a high penalty makes it search longer, while CTranslate2 stops after a number
of finished hypotheses set by its patience setting. The patience that agreed best on validation
sentences was used for all variants. Agreement falls as the penalty grows.

**Quality, size and latency.**

![Quality against latency](figures/pareto.png)

{{ table:benchmark }}

int8_float16 cut model size about four times but was slower than float32 for one-sentence latency
in these measurements, by more than the spread of the passes for
{{ fact:int8_float16_slower }} of {{ fact:benchmarked_models }} models. Latency on this machine is
noisy: between the passes of one variant p50 differs by {{ fact:pass_spread_median | pct }} % in
the median variant and by up to {{ fact:pass_spread_max | pct }} %, and variants are ordered only
where they differ by more. Within that limit CTranslate2 float32 was faster than PyTorch fp32 for
every model, although part of that gap may come from lower GPU clocks seen during the PyTorch
runs, which was not checked. The float16 and int8 types reduced size and memory but did not speed
up single sentences, and the latency of one sentence followed the number of decoder layers more
than the parameter count.

**RQ4.** Against the teacher in CTranslate2 float32:

{{ table:rq4 }}

Three expectations had been written down. **"int8 quantization loses little quality" held**: the
largest drop against float32 of the same model was {{ fact:int8_worst | abs.2f }} chrF++, within
the margin of {{ rq4#expectations.int8_loses_little.margin }}. **The other two did not hold.** The
6+2 and 6+1 students did not keep most of the quality: they lose
{{ rq4#expectations.shallow_decoders_keep_quality.students[0].chrf_loss | .2f }} and
{{ rq4#expectations.shallow_decoders_keep_quality.students[1].chrf_loss | .2f }} chrF++, above the
margin of {{ rq4#expectations.shallow_decoders_keep_quality.margin }}, although they met the
latency condition. And the 3+3 student did not lose the most: the 6+1 student did. Part of the
latency gap between teacher and students comes from their length penalties, which change how long
the PyTorch search runs; how much was not measured.

## 8. Serving

Two servers load the same bundle (model, tokenizer and decoding settings): a FastAPI service,
answering one request at a time or combining waiting requests into micro-batches, and Triton
Inference Server with a Python backend and dynamic batching. Both batching modes combine at most
{{ fact:serving_max_batch }} sentences and wait at most {{ fact:serving_max_wait_ms | g }} ms.

**Identical answers.** When the three modes translate the same batches (sentences sent one by one,
or in fixed requests), they give exactly the offline translation. With concurrent clients, batches
depend on timing, and with int8_float16 the output of a sentence depends on its batch:
{{ fact:concurrent_min }} to {{ fact:concurrent_max }} of {{ identity#sentences }} answers matched
the one-by-one output in the batching modes, while a float32 control matched everywhere.

**Load.** Closed-loop clients sent one sentence per request. The table shows the highest number of
clients, as the median over {{ fact:load_repeats }} repeats, each with a freshly started server,
with the range in parentheses.

{{ table:serving_many_clients }}

Both batching modes are far ahead of answering one request at a time, and most differences between
micro-batching and Triton lie within the spread of the repeats. With one client the modes are not
separated (`serving.md`). All {{ fact:load_requests | , }} measured requests were answered
({{ fact:load_failures }} failures).

## 9. Further analysis

**chrF++ and BLEU** disagree on the only supported algorithm difference and on the effect of the
length penalty. chrF++ matches characters and weights recall; BLEU matches words and precision.
Conclusions that hold in only one of them are weak.

**Sentence length** (test chrF++, teacher and reference systems):

{{ table:lengths }}

**Error analysis** (teacher, validation set). {{ errors#sentences }} sentences drawn with a fixed
seed were labelled in a single pass and spot-checked; validation was used so that no decision
could be influenced by test sentences. {{ errors#severity.major }} have a major error (meaning
wrong or an important part lost), {{ errors#severity.minor }} a minor one and
{{ errors#severity.ok }} are acceptable. A sentence can have several categories.

{{ table:errors }}

Lexical errors are the most frequent category; in many of them a word or idiom becomes an
unrelated word. The news portal of the training data also leaks into some outputs, which end in an attribution to SETimes that the source does not contain (lines {{ labels#annotations[line=318].line }} and
{{ labels#annotations[line=489].line }} of the validation set). Errors also occur in what Turkish marks by suffixes, such as a reversed polarity
(line
{{ labels#annotations[line=367].line }}), a lost imperative
({{ labels#annotations[line=484].line }}) or a lost question
({{ labels#annotations[line=634].line }}). The labels and an observation per
sentence are in `error_annotations.json`. These readings are hypotheses that were not tested.

**Post-hoc: checkpoint averaging** (planned in `averaging_plan.md`). The teacher's run kept only
its best and last checkpoints, so this is **a separate run** with the teacher's configuration and
seed that also saved the weights every {{ averaging#spacing | , }} updates; GPU training is not
bitwise reproducible, and the teacher and everything built on it are unchanged. Of the averages of
the last {{ averaging#candidates[0] }}, {{ averaging#candidates[1] }} and
{{ averaging#candidates[2] }} checkpoints, each with its own length penalty, validation chrF++
chose {{ averaging#chosen_count }}
({{ averaging#systems[name=average-3].valid.metrics.chrf.score | .2f }},
{{ averaging#systems[name=average-5].valid.metrics.chrf.score | .2f }} and
{{ averaging#systems[name=average-10].valid.metrics.chrf.score | .2f }}). From the final
checkpoint to that average, validation chrF++ goes from
{{ averaging#systems[name=final].valid.metrics.chrf.score | .2f }} to
{{ averaging#systems[name=average-5].valid.metrics.chrf.score | .2f }}
(p {{ averaging#comparisons.valid.chrf_p | .3f }}) and BLEU from
{{ averaging#systems[name=final].valid.metrics.bleu.score | .2f }} to
{{ averaging#systems[name=average-5].valid.metrics.bleu.score | .2f }}
(p {{ averaging#comparisons.valid.bleu_p | .3f }}); test chrF++ goes from
{{ averaging#systems[name=final].test.metrics.chrf.score | .2f }} to
{{ averaging#systems[name=average-5].test.metrics.chrf.score | .2f }}
(p {{ averaging#comparisons.test.chrf_p | .3f }}) and BLEU from
{{ averaging#systems[name=final].test.metrics.bleu.score | .2f }} to
{{ averaging#systems[name=average-5].test.metrics.bleu.score | .2f }}
(p {{ averaging#comparisons.test.bleu_p | .3f }}). All four p-values are above
{{ fact:significance_level }}: **no gain from averaging was detected.** The run's best checkpoint
by greedy BLEU, the rule the study uses, scores
{{ averaging_run#valid.metrics.chrf.score | .2f }} validation chrF++, above every average.

**Post-hoc: a learned metric (COMET).** Added after all results above were known; it belongs to
none of the planned questions. COMET (Rei et al., 2020) scores source, output and reference with a
neural model, here `Unbabel/wmt22-comet-da` (Rei et al., 2022), applied to the same
{{ fact:scored_systems }} stored test outputs; a system's score is the mean over sentences (shown
in Section 6). All three metrics put the two pretrained references first and the
teacher next. The rank correlation of COMET over all systems is
{{ fact:rank_comet_chrf | .3f }} with chrF++ and {{ fact:rank_comet_bleu | .3f }} with BLEU,
against {{ fact:rank_chrf_bleu | .3f }} between chrF++ and BLEU. COMET and chrF++ order
{{ fact:pairs_comet_chrf }} of the {{ fact:system_pairs }} pairs of systems differently, the two
6+2 students, whose COMET scores differ by only {{ fact:comet_6x2_delta | .4f }}; COMET and BLEU
differ on {{ fact:pairs_comet_bleu }} pairs, because BLEU places the 6+1 students above the 3+3
students. The picture of distillation does not change: COMET favours the distilled 3+3 and 6+1
students over their controls and detects no difference for 6+2 (p {{ fact:comet_6x2_p }}). COMET
is itself a trained model: it can fail in ways string metrics do not, and its values have no
direct meaning and cannot be compared across models or versions. Its coverage of Turkish rests on
its multilingual encoder, which lists Turkish; whether human judgements of Turkish to English, or
any material of this test set, were part of its training was not examined. The paired bootstrap
resamples sentences only.

## 10. Limitations

- Small training corpus from one news source; one test set.
- One GPU; distributed training was verified only with two processes on the CPU, and scaling was
  not measured. Training on the GPU is not bitwise reproducible.
- Most tokenizer configurations have one seed, the seed noise estimate rests on two
  configurations, and dropout was chosen on one.
- The teacher check confounds dropout with update count. Students have one seed each.
- Latency and throughput come from a desktop machine under WSL2 without a fixed GPU clock, with the
  load generator on the same machine. CPU inference was not measured; neither server was tuned,
  and one batching setting was used.
- The error analysis covers a small validation sample labelled in one pass; severity is a
  judgement, and agreement between annotators was not measured.
- Checkpoint averaging was tried on one separate run with one spacing. COMET was added after the
  results, uses one model version and was not validated for this language pair here.
- Licenses of parts of the data could not be established (`data/README.md`).

## 11. Conclusion

On a small corpus, no larger vocabulary beat 8k pieces on the test set, and the choice between
BPE and Unigram did not matter in a way both metrics agree on. Distillation helped the two
students that were weakest on real data and not the strongest one, with one seed each. For
serving, a custom CTranslate2 converter in float32 kept chrF++ and answered single sentences in
{{ fact:float32_ratio_low | pct }} to {{ fact:float32_ratio_high | pct }} % of the PyTorch latency,
although the teacher's test BLEU changed by {{ fact:teacher_float32_bleu_change | +.2f }}; the
smaller int8_float16 files, which are served, took
{{ fact:int8_float16_ratio_low | pct }} to {{ fact:int8_float16_ratio_high | pct }} %. Batching
mattered far more for throughput than the choice between the two servers. Two properties found
along the way matter for anyone repeating this: the beam stopping rule is part of a model's
behaviour, and quantized output can depend on the batch.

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
