<!-- Written from docs/templates/README.md by scripts/make_report.py. Edit the template. -->

# Turkish to English neural machine translation

A compact research-engineering study of Turkish to English translation with an encoder-decoder
Transformer written from scratch in PyTorch, trained on the small WMT16 corpus. It asks how the
tokenizer affects quality, how much quality distillation and quantization trade for speed, and
what it takes to serve the result: training with a watchdog and resumable studies, a custom
CTranslate2 converter, FastAPI and Triton servers, load tests, and results files behind every
number below.

The full account is in the [technical report](docs/report.md). The exported student and teacher
models are on Hugging Face as
[`Bartu0nder/tr-en-nmt`](https://huggingface.co/Bartu0nder/tr-en-nmt).

## Key findings

- **Tokenizer.** Vocabularies of 32k pieces did worse than smaller ones with BPE: from 16k to
  32k, -0.81 chrF++ between the first seeds, the pair the planned test
  compares (-0.71 between the means of the table below, which
  averages three seeds at 16k and has one at 32k). On chrF++, Unigram beat BPE only at 32k, by
  +0.51 (p <0.001), and **that advantage
  disappears in BLEU**, where Unigram is 1.00 points *lower*
  (p <0.001) at that size, while it is higher at 16k.
- **Teacher.** A longer run with higher dropout gained
  +0.63 validation chrF++ over the planned teacher and replaced it.
  **Dropout and update count changed together, so the gain cannot be attributed to either.**
- **Distillation.** It helped the two weakest students against the same models trained on real
  data, and made no clear difference for the 6+2 student.
- **Two of the three expectations written before the RQ4 results did not hold.** int8
  quantization cost little, as expected. But the 6+2 and 6+1 students did not keep most of the
  teacher's quality, and the 3+3 student did not lose the most.
- **Export.** CTranslate2 reproduces the PyTorch model: greedy output was identical on all
  sampled sentences. **Beam output missed the 95 % target for
  3 of 4 models, because the two
  decoders stop a beam search by different rules.**
- **Serving.** With many clients, batching served about ten times the requests of answering one
  request at a time (181 and
  174 against 17 requests per
  second for the served student). Quantized output depends on which sentences share a batch.

- **Checkpoint averaging (post-hoc).** On a separate run of the teacher's configuration,
  averaging the last 5 checkpoints (chosen on validation) changed test
  chrF++ by +0.10 against the final checkpoint
  (p 0.086): no gain was detected.

## Results

Test set: newstest2016. BLEU and chrF++ are sacreBLEU scores on detokenized output; COMET scores
the same outputs.

### Systems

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

The reference systems are shown for orientation: they were pretrained on far more data. COMET
(`Unbabel/wmt22-comet-da`, a learned metric) was added after the other results; how it compares
with chrF++ and BLEU, and its caveats, are in the [report](docs/report.md).

### Tokenizer study

| Tokenizer | Seeds | Params (M) | Pieces per Turkish word | Valid chrF++ | Test chrF++ | Test BLEU |
|---|---|---|---|---|---|---|
| `bpe_8000` | 1 | 35.6 | 2.200 | 43.85 | 43.40 | 16.90 |
| `bpe_16000` | 3 | 39.7 | 1.902 | 44.17 ± 0.29 | 43.30 ± 0.20 | 16.18 ± 0.48 |
| `bpe_32000` | 1 | 47.9 | 1.686 | 43.45 | 42.59 | 16.00 |
| `unigram_8000` | 3 | 35.6 | 2.161 | 44.21 ± 0.26 | 43.50 ± 0.06 | 16.39 ± 0.16 |
| `unigram_16000` | 1 | 39.7 | 1.897 | 43.98 | 43.43 | 16.31 |
| `unigram_32000` | 1 | 47.9 | 1.672 | 44.08 | 43.10 | 15.00 |

Mean and standard deviation over seeds where a configuration has several. Tests and verdicts are
in [docs/analysis.md](docs/analysis.md).

### Quality, size and latency

![Quality against latency](docs/figures/pareto.png)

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

Latency is one sentence at a time on the GPU. The clock was not fixed: between passes of one
variant, p50 differs by 19 % in the median variant and by up to
45 %, so variants closer than that are not ranked. All variants,
throughput and memory are in [docs/benchmark.md](docs/benchmark.md).

### Serving

Median over 3 repeats, with the lowest and highest repeat.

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

Details, including the identity check between the servers, are in
[docs/serving.md](docs/serving.md).

## Repository layout

    configs/     data, tokenizer, model, training, study and serving settings (YAML)
    src/nmt/     data, tokenizer, model, decoding, training, evaluation, distillation, export
    scripts/     one script per pipeline step
    serving/     FastAPI service, Triton model repository, compose file, load test
    tests/       unit and integration tests
    metrics/     the COMET scoring, with its own environment and lockfile
    results/     JSON and CSV written by the runs behind every reported number
    docs/        report, analysis documents, figures and document templates
    release/     model card, upload script and demo application

## Quickstart

Requires Linux (or WSL2), [uv](https://docs.astral.sh/uv/) and `make`; Python 3.11 or 3.12.

    make setup      # CUDA build of PyTorch; add TORCH_GROUP=cpu on a machine without a GPU
    make lint
    make test
    make smoke      # trains a small model on a synthetic task on the CPU and checks its output

With `TORCH_GROUP=cpu`, give the same setting to every `make` command.

## Reproducing the results

The recorded results were produced with one NVIDIA GeForce RTX 4070 SUPER under WSL2. Every command
runs from the repository root. Times are those recorded in `results/`.

| Step, in this order | Needs | Time |
|---|---|---|
| `make data` | network access | not recorded |
| `make tokenizers` | data | not recorded |
| `make iwslt14` | network access, GPU | 0.8 h of training (1 run), plus evaluation |
| `make ablation` | tokenizers, GPU | 6.8 h of training (11 runs), plus evaluation |
| `make eval` | study runs, network access, GPU | not recorded |
| `make teacher` | study runs, GPU | 0.9 h of training (1 run), plus evaluation |
| `make distill` | teacher, GPU | 20 min of translation, then 1.8 h of training (6 runs), plus evaluation |
| `make export` | teacher and students | not recorded |
| `make benchmark` | exports, idle GPU | not recorded |
| `make bundle` | exports | not recorded |
| `make serve` | bundle, Docker with GPU | not recorded |
| `make loadtest` | both service images, idle GPU | over 1.4 h (18 server runs and the identity check) |
| `make averaging` | tokenizers, GPU | 0.9 h of training (1 run), plus evaluation |
| `make comet` | stored test outputs, GPU, network | not recorded |
| `make report` | all results and scores | not recorded |

- Long steps belong in a detached session (for example `tmux`). Studies, distillation, the
  benchmark and the load test continue where they stopped when started again.
- A study does not evaluate a run again while its results file is complete. To reproduce from
  scratch, move `results/` aside first; some tests check the recorded results and need it.
- Each report records the commit it ran from and marks it `-dirty` if tracked files differ.
  Commit regenerated documents before running further reports.
- `make comet` uses a separate environment (`metrics/`). The metric needs older library releases
  that have published security advisories; it loads only the verified model files, offline.
- `make iwslt14` is a check of the training pipeline on IWSLT14 German to English and is not
  needed for the later steps.
- `make report` rebuilds the documents, including this README, and
  `uv run python scripts/check_consistency.py` checks them against the results.
- `make environment` records the software, hardware and Weights & Biases run ids in
  `results/environment.json`. Each training run also records its commit, command, versions and
  run id in its results file. Weights & Biases is used offline.

## Serving

[serving/README.md](serving/README.md) describes the FastAPI and Triton servers, their metrics,
the load test, and a demo that needs no data:

    make bundle                      # needs the trained and exported models
    make serve SERVER=fastapi        # or SERVER=triton

A small web demo translates in the browser with the same bundle. It runs locally and is not
hosted:

    NMT_BUNDLE=runs/serving/student uv run --group release python release/space/app.py

Open the address it prints. `NMT_BUNDLE` can name any bundle directory, such as
`runs/serving/teacher`.

## Development

    uv run pre-commit install    # run ruff on every commit, with the locked version

## Limitations

- **Small data.** About two hundred thousand news sentence pairs from one source; quality is far
  below systems pretrained on more data, and the results may not transfer to larger corpora.
- **One GPU.** Training code is prepared for several processes but was verified only with two
  processes on the CPU; **multi-GPU scaling was not measured.**
- **Tokenizer study scope.** One corpus, one direction, one seed for most configurations, and
  dropout chosen on a single configuration. Tests cover the sampling of test sentences, not the
  randomness of training.
- The teacher differs from the study's choice in both dropout and update count; students have one
  seed each and untuned settings.
- Latency and load measurements come from one desktop machine under WSL2 without a fixed GPU
  clock; the load generator ran on the same machine. CPU inference was not measured.
- Servers have no authentication or TLS.
- There is one test set; the FLORES benchmark was not evaluated.
- COMET and checkpoint averaging were added after the results were known. COMET is one learned
  model, not validated for this language pair here; averaging was tried on one separate run.

## License and data

The code is released under the [MIT license](LICENSE). The model files are released under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), as stated in the
[model card](release/model_card.md); the weights are not stored in this repository.

The corpus is not redistributed. What its distributors state, and where no statement was found,
is listed in [data/README.md](data/README.md): the SETimes parallel corpus is published as
CC-BY-SA by its compiler, while no terms were found for the original articles or for the WMT16
development and test sets, and the license chosen for the model files does not settle those
questions. The reference models carry their own licenses
(`facebook/nllb-200-distilled-600M` is non-commercial).
