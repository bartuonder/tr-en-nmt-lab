"""Which models are exported and benchmarked, and how."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nmt.config import load_config
from nmt.export import QUANTIZATIONS
from nmt.files import sha256_file
from nmt.runtime import Device
from nmt.study import StudyConfig, plan_runs

PYTORCH_ENGINES = ("pytorch-fp32", "pytorch-bf16")
ENGINES = (*PYTORCH_ENGINES, *(f"ct2-{quantization}" for quantization in QUANTIZATIONS))


@dataclass
class BenchmarkConfig:
    # Names the teacher run (written by the teacher check).
    teacher: str = "results/teacher.json"
    teacher_results: str = "results/runs"
    students: str = "configs/studies/students.yaml"
    # Only students whose run name starts with this are benchmarked.
    student_prefix: str = "kd-"
    export_dir: str = "runs/export"
    output_dir: str = "runs/benchmark"
    results_dir: str = "results/m7"
    engines: list[str] = field(default_factory=lambda: list(ENGINES))
    # CTranslate2 stops a beam search by its own rule; this setting brings it closest to ours.
    patience: float = 2.0
    valid_source: str = "data/wmt16_tr_en/valid.tr"
    test_source: str = "data/wmt16_tr_en/test.tr"
    test_reference: str = "data/wmt16_tr_en/test.en"
    # Validation sentences used for the conversion check and for latency.
    sample_sentences: int = 200
    sample_seed: int = 0
    warmup_sentences: int = 20
    latency_passes: int = 3
    batch_sizes: list[int] = field(default_factory=lambda: [1, 8, 32, 128])
    throughput_repeats: int = 3
    # Batch size when translating the test set to score it.
    quality_batch: int = 64
    device: Device = "auto"


def benchmark_models(config: BenchmarkConfig) -> list[dict[str, Any]]:
    """Return the results of the teacher and then of the students, in study order."""
    teacher = json.loads(Path(config.teacher).read_text(encoding="utf-8"))["teacher"]
    paths = [Path(config.teacher_results) / f"{teacher}.json"]
    study = load_config(StudyConfig, Path(config.students))
    paths += [
        Path(study.results_dir) / f"{run.name}.json"
        for run in plan_runs(study)
        if run.name.startswith(config.student_prefix)
    ]
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]


def checked_checkpoint(model: dict[str, Any]) -> Path:
    """Return the checkpoint of a results entry after verifying that it is the scored one."""
    path = Path(model["checkpoint"]["path"])
    if sha256_file(path) != model["checkpoint"]["sha256"]:
        raise ValueError(f"{path} is not the checkpoint that was scored for {model['name']}")
    return path


def export_path(config: BenchmarkConfig, model: dict[str, Any], quantization: str) -> Path:
    # The checksum keeps exports of different checkpoints apart.
    name = f"{model['name']}-{model['checkpoint']['sha256'][:8]}"
    return Path(config.export_dir) / name / quantization
