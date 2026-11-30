import json
from pathlib import Path

import pytest
import torch
import yaml

from nmt.benchmark import measure_variant, variant_path
from nmt.benchmark_config import (
    ENGINES,
    BenchmarkConfig,
    benchmark_models,
    checked_checkpoint,
    export_path,
)
from nmt.checkpoint import model_checkpoint, save_checkpoint
from nmt.decode import DecodeConfig
from nmt.engines import TorchEngine
from nmt.equivalence import translate_all
from nmt.evaluate import score
from nmt.export import export_model
from nmt.files import read_lines, sha256_file, write_json, write_lines
from nmt.gpu_monitor import GpuMonitor
from nmt.model import ModelConfig, Transformer, count_parameters
from nmt.tokenizer import Tokenizer

SOURCE = ["hükümet açıklama yaptı", "çok güzel bir şehir .", "ekonomi büyüme dedi", "üç gün"] * 3
REFERENCE = ["the government said", "a nice city .", "economy growth", "three days"] * 3
NAMES = ["teacher", "kd-small-x", "real-small-x"]


@pytest.fixture
def setup(tmp_path: Path, tokenizer: Tokenizer) -> BenchmarkConfig:
    """A teacher and one distilled student as their evaluations record them."""
    write_lines(tmp_path / "valid.tr", SOURCE)
    write_lines(tmp_path / "test.en", REFERENCE)
    study = {
        "name": "students",
        "train_config": "unused.yaml",
        "tokenizers": ["x"],
        "dropouts": [0.1],
        "seeds": [1],
        "updates": 1,
        "results_dir": str(tmp_path / "students"),
        "variants": [{"name": "kd-small"}, {"name": "real-small"}],
    }
    (tmp_path / "students.yaml").write_text(yaml.safe_dump(study))
    config = BenchmarkConfig(
        teacher=str(tmp_path / "teacher.json"),
        teacher_results=str(tmp_path / "runs"),
        students=str(tmp_path / "students.yaml"),
        export_dir=str(tmp_path / "export"),
        output_dir=str(tmp_path / "output"),
        results_dir=str(tmp_path / "m7"),
        valid_source=str(tmp_path / "valid.tr"),
        test_source=str(tmp_path / "valid.tr"),
        test_reference=str(tmp_path / "test.en"),
        sample_sentences=5,
        warmup_sentences=2,
        latency_passes=2,
        batch_sizes=[4, 1],
        throughput_repeats=2,
        device="cpu",
    )
    write_json(Path(config.teacher), {"teacher": "teacher"})
    decode = {"beam_size": 2, "length_penalty": 1.5, "max_length": 10}
    for seed, name in enumerate(["teacher", "kd-small-x-d0.1-s1"]):
        torch.manual_seed(seed)
        shape = ModelConfig(
            vocab_size=tokenizer.vocab_size,
            d_model=16,
            ffn_dim=24,
            heads=2,
            encoder_layers=2 - seed,
            decoder_layers=1,
            max_positions=64,
        )
        model = Transformer(shape).eval()
        checkpoint = tmp_path / f"{name}.pt"
        save_checkpoint(checkpoint, model_checkpoint(model))
        outputs = TorchEngine(model, tokenizer, DecodeConfig(**decode)).translate_batch(SOURCE)
        hypotheses = tmp_path / f"{name}.hyp"
        write_lines(hypotheses, outputs.texts)
        directory = "runs" if seed == 0 else "students"
        write_json(
            tmp_path / directory / f"{name}.json",
            {
                "name": name,
                "tokenizer": str(tokenizer.model_path),
                "parameters": count_parameters(model),
                "checkpoint": {"path": str(checkpoint), "sha256": sha256_file(checkpoint)},
                "decode": decode | {"precision": "fp32"},
                "selection": {"length_penalty": decode["length_penalty"]},
                "training": {"config": {"model": shape.__dict__}},
                "test": {
                    "metrics": score(outputs.texts, REFERENCE),
                    "hypotheses": str(hypotheses),
                    "hypotheses_sha256": sha256_file(hypotheses),
                },
            },
        )
    return config


def prepare(config: BenchmarkConfig, quantization: str) -> None:
    from nmt.checkpoint import load_model

    for result in benchmark_models(config):
        model, _ = load_model(checked_checkpoint(result))
        tokenizer = Tokenizer(Path(result["tokenizer"]))
        export_model(model, tokenizer, export_path(config, result, quantization), quantization)


def test_the_teacher_and_the_distilled_students_are_benchmarked(setup: BenchmarkConfig) -> None:
    names = [model["name"] for model in benchmark_models(setup)]

    assert names == ["teacher", "kd-small-x-d0.1-s1"]


def test_a_pytorch_variant_reuses_the_evaluated_test_output(setup: BenchmarkConfig) -> None:
    result = measure_variant(setup, "teacher", "pytorch-fp32")

    assert json.loads(variant_path(setup, "teacher", "pytorch-fp32").read_text()) == result
    model = benchmark_models(setup)[0]
    assert result["quality"]["reused_from_evaluation"] is True
    assert result["quality"]["hypotheses"] == model["test"]["hypotheses"]
    assert result["quality"]["metrics"] == model["test"]["metrics"]
    assert result["layers"] == {"encoder": 2, "decoder": 1, "d_model": 16}
    assert result["decode"] == {"beam_size": 2, "length_penalty": 1.5, "max_length": 10}
    latency = result["latency"]
    assert latency["sentences"] == 5 and latency["passes"] == 2
    assert 0 < latency["p50_ms"] <= latency["p95_ms"]
    assert [row["batch_size"] for row in result["throughput"]] == [1, 4]
    for row in result["throughput"]:
        assert row["sentences"] == len(SOURCE) and len(row["seconds"]) == 2
        assert row["sentences_per_second"] > 0 and row["output_tokens"] > 0
        assert row["gpu"] is None
    assert result["throughput"][0]["output_tokens"] == result["throughput"][1]["output_tokens"]
    assert result["size_bytes"] == Path(model["checkpoint"]["path"]).stat().st_size
    assert result["torch_peak_reserved_gib"] is None


@pytest.mark.parametrize("engine", ["pytorch-bf16", "ct2-int8"])
def test_other_variants_translate_the_test_set(
    setup: BenchmarkConfig, tokenizer: Tokenizer, engine: str
) -> None:
    if engine.startswith("ct2"):
        prepare(setup, "int8")

    result = measure_variant(setup, "kd-small-x-d0.1-s1", engine)

    quality = result["quality"]
    outputs = read_lines(Path(quality["hypotheses"]))
    assert quality["reused_from_evaluation"] is False
    assert len(outputs) == len(SOURCE)
    assert quality["metrics"] == score(outputs, REFERENCE)
    if engine.startswith("ct2"):
        assert result["compute_type"].startswith("int8")
        assert result["patience"] == setup.patience
        assert result["size_bytes"] > 0


def test_translating_the_test_set_in_batches_matches_one_batch(
    setup: BenchmarkConfig, tokenizer: Tokenizer
) -> None:
    from nmt.checkpoint import load_model

    result = benchmark_models(setup)[0]
    model, _ = load_model(checked_checkpoint(result))
    engine = TorchEngine(model, tokenizer, DecodeConfig(2, 1.5, 10))

    assert translate_all(engine, SOURCE, 5) == engine.translate_batch(SOURCE).texts


def test_another_checkpoint_is_refused(setup: BenchmarkConfig) -> None:
    model = benchmark_models(setup)[0]
    Path(model["checkpoint"]["path"]).write_bytes(b"changed")

    with pytest.raises(ValueError, match="checkpoint"):
        measure_variant(setup, "teacher", "pytorch-fp32")


def test_there_are_six_engines() -> None:
    assert len(ENGINES) == 6 and ENGINES[:2] == ("pytorch-fp32", "pytorch-bf16")


def test_the_monitor_reports_nothing_without_a_gpu() -> None:
    monitor = GpuMonitor(enabled=False)

    monitor.reset()

    assert monitor.summary() is None and monitor.device() is None
    monitor.close()
