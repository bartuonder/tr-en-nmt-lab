# Turkish to English neural machine translation

A from-scratch encoder-decoder Transformer for Turkish to English translation, with a tokenizer
study, sequence-level distillation, export to CTranslate2, serving and load tests.

## Quickstart

Requires Linux (or WSL2), [uv](https://docs.astral.sh/uv/) and `make`; Python 3.11 or 3.12.

    make setup      # CUDA build of PyTorch; add TORCH_GROUP=cpu on a machine without a GPU
    make lint
    make test
    make smoke      # trains a small model on a synthetic task on the CPU and checks its output

With `TORCH_GROUP=cpu`, give the same setting to every `make` command.

## Reproducing the results

The recorded results were produced with one NVIDIA GeForce RTX 4070 SUPER (12 GB) under WSL2.
Every command runs from the repository root. Times are those recorded in `results/`.

<!-- durations:begin -->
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
| `make report` | all results | not recorded |
<!-- durations:end -->

- Long steps belong in a detached session (for example `tmux`). Studies, distillation, the
  benchmark and the load test continue where they stopped when started again.
- A study does not evaluate a run again while its results file is complete. To reproduce from
  scratch, move `results/` aside first; some tests check the recorded results and need it.
- Each report records the commit it ran from and marks it `-dirty` if tracked files differ.
  Commit regenerated documents before running further reports.
- `make iwslt14` is a check of the training pipeline on IWSLT14 German to English and is not
  needed for the later steps.
- `make environment` records the software, hardware and Weights & Biases run ids in
  `results/environment.json`. Each training run also records its commit, command, versions and
  run id in its results file. Weights & Biases is used offline.

## Serving

See [serving/README.md](serving/README.md): FastAPI and Triton servers, their load test and a
demo that needs no data.

## Development

    uv run pre-commit install    # run ruff on every commit, with the locked version
