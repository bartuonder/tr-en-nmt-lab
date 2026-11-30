import json
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from nmt.decode import DecodeConfig
from nmt.engines import CT2Engine
from nmt.serving import INFO_FILE, TOKENIZER_FILE, Translator, read_info
from nmt.serving_bundle import ServingConfig, build_bundle
from nmt.tokenizer import Tokenizer

LINES = ["hükümet açıklama yaptı", "çok güzel bir şehir .", "üç gün", "ekonomi büyüme dedi ."]


def copy_of(bundle: Path, tmp_path: Path) -> Path:
    return Path(shutil.copytree(bundle, tmp_path / "bundle"))


def test_a_bundle_describes_the_model_and_its_decoding(bundle: Path) -> None:
    info = read_info(bundle)

    assert info.model == "tiny" and info.compute_type == "float32"
    assert (info.beam_size, info.length_penalty, info.max_length) == (3, 1.5, 12)
    assert info.patience == 2.0 and info.max_input_tokens == 64
    assert set(info.files) == {
        "config.json",
        "model.bin",
        "shared_vocabulary.json",
        TOKENIZER_FILE,
    }
    assert {path.name for path in bundle.iterdir()} == {*info.files, INFO_FILE}


def test_the_translator_matches_the_benchmarked_engine(bundle: Path) -> None:
    translator = Translator(bundle, "cpu")
    engine = CT2Engine(
        bundle,
        Tokenizer(bundle / TOKENIZER_FILE),
        DecodeConfig(beam_size=3, length_penalty=1.5, max_length=12),
        "cpu",
        "float32",
        patience=2.0,
    )

    assert translator.translate(LINES) == engine.translate_batch(LINES).texts
    assert translator.device == "cpu" and translator.compute_type == "float32"


def test_building_again_changes_nothing_and_another_model_is_not_overwritten(
    serving_config: ServingConfig, bundle: Path
) -> None:
    before = {path.name: path.stat().st_mtime_ns for path in bundle.iterdir()}

    assert build_bundle(serving_config, "student") == bundle
    assert {path.name: path.stat().st_mtime_ns for path in bundle.iterdir()} == before
    with pytest.raises(ValueError, match="another bundle"):
        build_bundle(replace(serving_config, compute_type="int8_float16"), "student")


def test_a_cpu_computes_in_a_type_it_has(serving_config: ServingConfig, tmp_path: Path) -> None:
    config = replace(
        serving_config, compute_type="int8_float16", bundles_dir=str(tmp_path / "bundles")
    )

    translator = Translator(build_bundle(config, "teacher"), "cpu")

    assert translator.info.compute_type == "int8_float16"
    assert translator.compute_type == "int8_float32"
    assert len(translator.translate(LINES)) == len(LINES)


def test_a_missing_export_is_reported(serving_config: ServingConfig, tmp_path: Path) -> None:
    config = replace(serving_config, compute_type="int8", bundles_dir=str(tmp_path))

    with pytest.raises(ValueError, match="export_models"):
        build_bundle(config, "student")


@pytest.mark.parametrize("damage", ["change", "remove"])
def test_a_damaged_bundle_is_refused(bundle: Path, tmp_path: Path, damage: str) -> None:
    directory = copy_of(bundle, tmp_path)
    if damage == "change":
        (directory / "model.bin").write_bytes(b"other")
    else:
        (directory / TOKENIZER_FILE).unlink()

    with pytest.raises(ValueError, match="differs"):
        Translator(directory, "cpu")


def test_a_directory_without_a_description_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not a serving bundle"):
        Translator(tmp_path, "cpu")


def test_untranslatable_sentences_are_described(bundle: Path) -> None:
    translator = Translator(bundle, "cpu")

    assert translator.problem("üç gün") is None
    assert translator.problem("  ") == "empty sentence"
    assert "more than 64" in translator.problem("gün " * 80)


def test_the_bundle_description_is_plain_json(bundle: Path) -> None:
    content = json.loads((bundle / INFO_FILE).read_text())

    assert content["length_penalty"] == 1.5


def test_the_serving_runtime_does_not_import_torch() -> None:
    code = "import sys; import nmt.serving; sys.exit('torch' in sys.modules)"

    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
