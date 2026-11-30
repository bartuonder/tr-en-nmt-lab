"""Score the stored test translations of every system with COMET.

Run from the repository root:

    uv run --project metrics --locked python metrics/score_comet.py

The model files are downloaded at fixed revisions into ``data/comet`` and verified; scoring
itself runs offline. The outputs scored are those behind the chrF++ and BLEU results.
"""

import argparse
import csv
import json
import os
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nmt.files import atomic_path, read_lines, sha256_file, write_json
from nmt.provenance import git_commit

# Repository, revision and the SHA-256 of every file used.
MODEL = (
    "Unbabel/wmt22-comet-da",
    "2760a223ac957f30acfb18c8aa649b01cf1d75f2",
    {
        "checkpoints/model.ckpt": (
            "e213091cde220f97b89f8bdfa750c458cfea741ad62affb455b59900210ff2af"
        ),
        "hparams.yaml": "265ef22345ea5b9ffa020a7fe5be613a95ff931c44bf8d09a26d96c6c6048f60",
    },
)
ENCODER = (
    "FacebookAI/xlm-roberta-large",
    "c23d21b0620b635a76227c604d44e43a9f0ee389",
    {
        "config.json": "ec7c3a99c58a38ebb702a2297f1c4586944e841b5eb29d201ff87e0f9c9abe0e",
        "sentencepiece.bpe.model": (
            "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865"
        ),
        "tokenizer.json": "a898ea75433890f6610f4e470b8ebeb0c21dce5c8dd61f892eb09eb5919d2e2c",
        "tokenizer_config.json": (
            "994f46754c5bf4014f1aa92d34b1374319c3a6b3f702105cd5b742beaecd18ce"
        ),
    },
)
# The setting of the model's hyperparameters that names the encoder to load.
ENCODER_KEY = "pretrained_model"
ENCODER_NAME = "xlm-roberta-large"
PACKAGES = ("unbabel-comet", "torch", "transformers", "pytorch-lightning")


def stored_systems(results: Path) -> list[dict[str, Any]]:
    """The teacher, the students and the reference systems with their scored test outputs."""
    teacher = json.loads((results / "teacher.json").read_text(encoding="utf-8"))["teacher"]
    files = [results / "runs" / f"{teacher}.json"]
    files += sorted((results / "students").glob("*.json"))
    files += sorted((results / "references").glob("*.json"))
    systems = []
    for path in files:
        content = json.loads(path.read_text(encoding="utf-8"))
        systems.append({"system": content["name"], "test": content["test"]})
    return systems


def verified(path: str, expected: str) -> Path:
    file = Path(path)
    if not file.is_file() or sha256_file(file) != expected:
        raise ValueError(f"{file} is missing or is not the file the results describe")
    return file


def fetch(directory: Path, source: tuple[str, str, dict[str, str]]) -> None:
    """Download the files of a repository at its revision, then verify them."""
    repository, revision, files = source
    if not all((directory / name).is_file() for name in files):
        from huggingface_hub import snapshot_download

        snapshot_download(
            repository, revision=revision, allow_patterns=list(files), local_dir=directory
        )
    for name, checksum in files.items():
        verified(str(directory / name), checksum)


def loading_directory(model: Path, encoder: Path, out: Path) -> Path:
    """A directory that loads the model with the local encoder, leaving the downloads as they are.

    The model names its encoder by a public name, which would be resolved online and unpinned.
    """
    hparams = (model / "hparams.yaml").read_text(encoding="utf-8")
    old = f"{ENCODER_KEY}: {ENCODER_NAME}\n"
    if old not in hparams:
        raise ValueError(f"{model / 'hparams.yaml'} does not name {ENCODER_NAME}")
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out / "hparams.yaml").write_text(
        hparams.replace(old, f"{ENCODER_KEY}: {encoder.resolve()}\n"), encoding="utf-8"
    )
    checkpoint = out / "checkpoints" / "model.ckpt"
    if not checkpoint.is_symlink():
        checkpoint.symlink_to((model / "checkpoints" / "model.ckpt").resolve())
    return checkpoint


def score(checkpoint: Path, systems: list[dict[str, Any]], batch_size: int, gpus: int) -> dict:
    """Segment scores of every system, keyed by its name."""
    from comet import load_from_checkpoint

    model = load_from_checkpoint(str(checkpoint), reload_hparams=True, local_files_only=True)
    scores = {}
    for system in systems:
        output = model.predict(
            system["segments"], batch_size=batch_size, gpus=gpus, progress_bar=False
        )
        scores[system["system"]] = [float(value) for value in output.scores]
        print(f"{system['system']}: {sum(scores[system['system']]) / len(output.scores):.4f}")
    return scores


def write_segments(path: Path, scores: dict[str, list[float]]) -> None:
    with (
        atomic_path(path) as temporary,
        temporary.open("w", encoding="utf-8", newline="") as handle,
    ):
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(scores)
        writer.writerows([f"{v:.6f}" for v in row] for row in zip(*scores.values(), strict=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--data", type=Path, default=Path("data/comet"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--gpus", type=int, default=1, help="0 scores on the CPU")
    args = parser.parse_args()
    commit = git_commit()
    # No token or usage data is sent, and caches stay inside the repository.
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HOME"] = str((args.data / "hf-cache").resolve())
    fetch(args.data / "model", MODEL)
    fetch(args.data / "encoder", ENCODER)
    os.environ["HF_HUB_OFFLINE"] = "1"
    # The checkpoint holds tensors and plain values only; nothing else may be unpickled.
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    checkpoint = loading_directory(args.data / "model", args.data / "encoder", args.data / "load")

    systems = stored_systems(args.results)
    inputs = {(s["test"]["source"], s["test"]["source_sha256"]) for s in systems}
    references = {(s["test"]["reference"], s["test"]["reference_sha256"]) for s in systems}
    if len(inputs) != 1 or len(references) != 1:
        raise ValueError("the systems were scored on different test files")
    source_path, reference_path = verified(*inputs.pop()), verified(*references.pop())
    source, reference = read_lines(source_path), read_lines(reference_path)
    for system in systems:
        stored = system["test"]
        outputs = read_lines(verified(stored["hypotheses"], stored["hypotheses_sha256"]))
        system["segments"] = [
            {"src": s, "mt": m, "ref": r}
            for s, m, r in zip(source, outputs, reference, strict=True)
        ]
    scores = score(checkpoint, systems, args.batch_size, args.gpus)

    segments = args.results / "comet" / "segments.csv"
    write_segments(segments, scores)
    import torch

    write_json(
        args.results / "comet" / "scores.json",
        {
            "git_commit": commit,
            "model": {"repository": MODEL[0], "revision": MODEL[1], "files": MODEL[2]},
            "encoder": {"repository": ENCODER[0], "revision": ENCODER[1], "files": ENCODER[2]},
            "packages": {name: metadata.version(name) for name in PACKAGES},
            "device": torch.cuda.get_device_name(0) if args.gpus else "cpu",
            "batch_size": args.batch_size,
            "source": str(source_path),
            "source_sha256": sha256_file(source_path),
            "reference": str(reference_path),
            "reference_sha256": sha256_file(reference_path),
            "segments": str(segments),
            "segments_sha256": sha256_file(segments),
            "systems": [
                {
                    "system": system["system"],
                    "hypotheses": system["test"]["hypotheses"],
                    "hypotheses_sha256": system["test"]["hypotheses_sha256"],
                    "sentences": len(system["segments"]),
                    "score": sum(scores[system["system"]]) / len(scores[system["system"]]),
                }
                for system in systems
            ],
        },
    )


if __name__ == "__main__":
    main()
