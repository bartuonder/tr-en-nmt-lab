"""Measure quality, latency, throughput, memory and size of one model on one engine.

Each variant runs in its own process, so that memory use does not carry over.
"""

import argparse
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import ctranslate2
import numpy as np
import torch

from nmt.benchmark_config import (
    PYTORCH_ENGINES,
    BenchmarkConfig,
    benchmark_models,
    checked_checkpoint,
    export_path,
)
from nmt.checkpoint import load_model
from nmt.config import add_config_args, load_config
from nmt.decode import DecodeConfig
from nmt.engines import CT2Engine, Engine, TorchEngine
from nmt.equivalence import sample_lines, translate_all
from nmt.evaluate import score
from nmt.files import read_lines, sha256_file, write_json, write_lines
from nmt.gpu_monitor import GIB, GpuMonitor
from nmt.provenance import git_commit
from nmt.runtime import prefer_expandable_segments, resolve_device
from nmt.tokenizer import Tokenizer


def variant_path(config: BenchmarkConfig, model: str, engine: str) -> Path:
    return Path(config.results_dir) / "variants" / f"{model}--{engine}.json"


def load_engine(
    config: BenchmarkConfig, model: dict[str, Any], engine: str, device: torch.device
) -> tuple[Engine, Callable[[], None], dict[str, Any]]:
    """Return the engine, a function that waits for the device, and a description of both."""
    tokenizer = Tokenizer(Path(model["tokenizer"]))
    decode = DecodeConfig(
        model["decode"]["beam_size"],
        model["selection"]["length_penalty"],
        model["decode"]["max_length"],
    )
    checkpoint = checked_checkpoint(model)
    description: dict[str, Any] = {"decode": asdict(decode)}
    if engine in PYTORCH_ENGINES:
        network, _ = load_model(checkpoint, device)
        precision = engine.removeprefix("pytorch-")
        runner = TorchEngine(network, tokenizer, decode, precision)
        # The weight file holds the parameters in fp32 whatever the autocast precision.
        description |= {"size_bytes": checkpoint.stat().st_size, "torch": torch.__version__}
        synchronize = torch.cuda.synchronize if device.type == "cuda" else _nothing
        return runner, synchronize, description
    quantization = engine.removeprefix("ct2-")
    directory = export_path(config, model, quantization)
    runner = CT2Engine(directory, tokenizer, decode, device.type, quantization, config.patience)
    description |= {
        "size_bytes": sum(path.stat().st_size for path in directory.iterdir()),
        "model_sha256": sha256_file(directory / "model.bin"),
        "ctranslate2": ctranslate2.__version__,
        # What the library actually computes in, which can differ from the request.
        "compute_type": runner.translator.compute_type,
        "patience": config.patience,
    }
    # translate_batch returns only when the results are on the host.
    return runner, _nothing, description


def measure_latency(
    engine: Engine, synchronize: Callable[[], None], lines: Sequence[str], passes: int
) -> dict[str, Any]:
    """Time one sentence at a time, from raw text to raw text."""
    timings = []
    for number in range(passes):
        timings.append([])
        for line in lines:
            synchronize()
            start = time.perf_counter()
            engine.translate_batch([line])
            synchronize()
            timings[-1].append((time.perf_counter() - start) * 1000)
        print(f"latency pass {number + 1}: p50 {np.median(timings[-1]):.1f} ms", flush=True)
    every = np.concatenate(timings)
    return {
        "sentences": len(lines),
        "passes": passes,
        "p50_ms": float(np.percentile(every, 50)),
        "p95_ms": float(np.percentile(every, 95)),
        "mean_ms": float(every.mean()),
        "p50_ms_per_pass": [float(np.median(values)) for values in timings],
    }


def measure_throughput(
    engine: Engine,
    synchronize: Callable[[], None],
    lines: Sequence[str],
    batch_size: int,
    repeats: int,
) -> dict[str, Any]:
    """Translate the lines in file order in batches of ``batch_size``, ``repeats`` times."""
    engine.translate_batch(lines[:batch_size])
    seconds, tokens = [], 0
    for number in range(repeats):
        synchronize()
        start = time.perf_counter()
        tokens = sum(
            engine.translate_batch(lines[first : first + batch_size]).output_tokens
            for first in range(0, len(lines), batch_size)
        )
        synchronize()
        seconds.append(time.perf_counter() - start)
        print(f"batch {batch_size} repeat {number + 1}: {seconds[-1]:.1f} s", flush=True)
    median = float(np.median(seconds))
    return {
        "batch_size": batch_size,
        "sentences": len(lines),
        "output_tokens": tokens,
        "seconds": seconds,
        "sentences_per_second": len(lines) / median,
        "output_tokens_per_second": tokens / median,
    }


def measure_quality(
    config: BenchmarkConfig, model: dict[str, Any], name: str, engine: Engine
) -> dict[str, Any]:
    """Score the test set. PyTorch fp32 is the model's own evaluation, which is reused."""
    references = read_lines(Path(config.test_reference))
    if name == "pytorch-fp32":
        stored = model["test"]
        path = Path(stored["hypotheses"])
        if sha256_file(path) != stored["hypotheses_sha256"]:
            raise ValueError(f"{path} is not the output that was scored")
        outputs = read_lines(path)
    else:
        sources = read_lines(Path(config.test_source))
        outputs = translate_all(engine, sources, config.quality_batch)
        path = Path(config.output_dir) / f"{model['name']}--{name}" / "test.hyp"
        write_lines(path, outputs)
    return {
        "reused_from_evaluation": name == "pytorch-fp32",
        "metrics": score(outputs, references),
        "reference": config.test_reference,
        "reference_sha256": sha256_file(Path(config.test_reference)),
        "hypotheses": str(path),
        "hypotheses_sha256": sha256_file(path),
    }


def measure_variant(config: BenchmarkConfig, model_name: str, engine_name: str) -> dict[str, Any]:
    commit = git_commit()
    model = {m["name"]: m for m in benchmark_models(config)}[model_name]
    device = resolve_device(config.device)
    # Before anything touches the GPU, so that the baseline excludes this process.
    monitor = GpuMonitor(enabled=device.type == "cuda")
    try:
        engine, synchronize, description = load_engine(config, model, engine_name, device)
        valid = read_lines(Path(config.valid_source))
        sample = sample_lines(valid, config.sample_sentences, config.sample_seed)
        for line in sample[: config.warmup_sentences]:
            engine.translate_batch([line])
        monitor.reset()
        latency = measure_latency(engine, synchronize, sample, config.latency_passes)
        latency["gpu"] = monitor.summary()
        throughput = []
        # Increasing, because cached memory from a larger batch would hide a smaller peak.
        for batch_size in sorted(config.batch_sizes):
            monitor.reset()
            row = measure_throughput(
                engine, synchronize, valid, batch_size, config.throughput_repeats
            )
            throughput.append(row | {"gpu": monitor.summary()})
        reserved = None
        if engine_name in PYTORCH_ENGINES and device.type == "cuda":
            reserved = torch.cuda.max_memory_reserved() / GIB
        result = {
            "git_commit": commit,
            "model": model_name,
            "engine": engine_name,
            "checkpoint_sha256": model["checkpoint"]["sha256"],
            "parameters": model["parameters"],
            "layers": _layers(model),
            "device": monitor.device() or {"name": device.type},
            **description,
            "settings": asdict(config),
            "valid_sha256": sha256_file(Path(config.valid_source)),
            "latency": latency,
            "throughput": throughput,
            "torch_peak_reserved_gib": reserved,
            "quality": measure_quality(config, model, engine_name, engine),
        }
    finally:
        monitor.close()
    write_json(variant_path(config, model_name, engine_name), result)
    return result


def _layers(model: dict[str, Any]) -> dict[str, int]:
    config = model["training"]["config"]["model"]
    return {
        "encoder": config["encoder_layers"],
        "decoder": config["decoder_layers"],
        "d_model": config["d_model"],
    }


def _nothing() -> None:
    pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--engine", required=True)
    add_config_args(parser)
    args = parser.parse_args()
    prefer_expandable_segments()
    config = load_config(BenchmarkConfig, args.config, args.overrides)
    result = measure_variant(config, args.model, args.engine)
    print(
        f"{args.model} {args.engine}: chrF++ {result['quality']['metrics']['chrf']['score']:.2f}, "
        f"p50 {result['latency']['p50_ms']:.1f} ms",
        flush=True,
    )


if __name__ == "__main__":
    main()
