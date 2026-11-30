import math
from pathlib import Path

import numpy as np
import pytest
import torch

from nmt.decode import DecodeConfig
from nmt.engines import CT2Engine, TorchEngine
from nmt.equivalence import check_model, sample_lines, translate_all
from nmt.export import QUANTIZATIONS, build_spec, export_model
from nmt.model import ModelConfig, Transformer
from nmt.tokenizer import BOS_ID, EOS_ID, PAD_ID, Tokenizer

LINES = [
    "İstanbul'da çok güzel bir şehir .",
    "hükümet açıklama yaptı",
    "öğrenciler üç gün önce görüştü .",
    "ekonomi büyüme dedi",
    "başbakan Avrupa Birliği müzakereleri sürecek dedi .",
    "Ümit'le",
    "Iğdır güzel",
    "çok çok güzel .",
]
GREEDY = DecodeConfig(beam_size=1, length_penalty=1.0, max_length=16)


@pytest.fixture(scope="module")
def model(tokenizer: Tokenizer) -> Transformer:
    """An untrained model with unequal layer counts, so that mixed-up weights would show."""
    torch.manual_seed(0)
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=32,
        ffn_dim=48,
        heads=4,
        encoder_layers=3,
        decoder_layers=2,
        dropout=0.0,
        max_positions=64,
    )
    return Transformer(config).eval()


@pytest.fixture(scope="module")
def exports(
    model: Transformer, tokenizer: Tokenizer, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Path]:
    directory = tmp_path_factory.mktemp("export")
    return {
        quantization: export_model(model, tokenizer, directory / quantization, quantization)
        for quantization in ("float32", "int8")
    }


def ct2(exports: dict, tokenizer: Tokenizer, decode: DecodeConfig, kind: str = "float32"):
    return CT2Engine(exports[kind], tokenizer, decode, "cpu", kind)


def test_greedy_output_matches_pytorch(
    model: Transformer, tokenizer: Tokenizer, exports: dict
) -> None:
    ours = TorchEngine(model, tokenizer, GREEDY).translate_batch(LINES)

    theirs = ct2(exports, tokenizer, GREEDY).translate_batch(LINES)

    assert theirs.texts == ours.texts
    assert theirs.output_tokens == ours.output_tokens > 0


@pytest.mark.parametrize("length_penalty", [0.0, 1.0, 2.0])
def test_beam_scores_follow_from_the_pytorch_probabilities(
    model: Transformer, tokenizer: Tokenizer, exports: dict, length_penalty: float
) -> None:
    # CTranslate2 removes blocked tokens before the softmax and the PyTorch decoder after it,
    # which matters for an untrained model. Scores are therefore compared on its definition.
    engine = ct2(exports, tokenizer, GREEDY)
    results = engine.translator.translate_batch(
        engine.source_tokens(LINES),
        beam_size=3,
        length_penalty=length_penalty,
        max_decoding_length=16,
        # The default of 1 would also remove the end token at the first position.
        min_decoding_length=0,
        return_scores=True,
        suppress_sequences=[["<pad>"], ["<s>"]],
    )

    for line, result in zip(LINES, results, strict=True):
        ids = [engine.ids[piece] for piece in result.hypotheses[0]]
        assert PAD_ID not in ids and BOS_ID not in ids
        # A hypothesis shorter than the limit ended with the end token, which counts.
        labels = ids if len(ids) == 16 else [*ids, EOS_ID]
        source = torch.tensor([[*tokenizer.encode([line])[0], EOS_ID]])
        with torch.no_grad():
            logits = model(source, torch.tensor([[BOS_ID, *labels[:-1]]]))[0].float()
        logits[:, [PAD_ID, BOS_ID]] = -math.inf
        total = logits.log_softmax(-1)[torch.arange(len(labels)), labels].sum()
        expected = float(total) / len(labels) ** length_penalty
        assert result.scores[0] == pytest.approx(expected, abs=1e-3)


def test_beam_search_runs_through_the_engine_interface(
    model: Transformer, tokenizer: Tokenizer, exports: dict
) -> None:
    decode = DecodeConfig(beam_size=3, length_penalty=1.5, max_length=16)

    translated = ct2(exports, tokenizer, decode).translate_batch(LINES)

    assert len(translated.texts) == len(LINES)
    assert 0 < translated.output_tokens <= 16 * len(LINES)


def test_the_conversion_check_reports_every_setting(
    model: Transformer, tokenizer: Tokenizer, exports: dict
) -> None:
    decode = DecodeConfig(beam_size=3, length_penalty=1.5, max_length=16)

    result = check_model(model, tokenizer, exports, decode, LINES, patience=2.0, batch_size=3)

    rows = {(row["setting"], row["quantization"]): row for row in result["comparisons"]}
    assert set(rows) == {
        ("greedy", "float32"),
        ("beam_penalty_1", "float32"),
        ("selected", "float32"),
        ("selected_default_patience", "float32"),
        ("selected", "int8"),
    }
    assert rows["greedy", "float32"]["identical"] == len(LINES)
    assert rows["greedy", "float32"]["beam_size"] == 1
    assert rows["selected_default_patience", "float32"]["patience"] == 1.0
    assert rows["beam_penalty_1", "float32"]["length_penalty"] == 1.0
    # Same weights in the same precision give the same probabilities.
    assert result["max_log_probability_difference"] < 1e-3
    assert 0 <= result["max_blocked_probability"] <= 1
    assert result["log_probability_sentences"] == 3


def test_a_changed_weight_is_detected(
    model: Transformer, tokenizer: Tokenizer, exports: dict
) -> None:
    changed = Transformer(model.config).eval()
    changed.load_state_dict(model.state_dict())
    with torch.no_grad():
        changed.decoder[1].cross_attention.value.weight *= 1.5

    result = check_model(changed, tokenizer, exports, GREEDY, LINES, patience=1.0)

    assert result["max_log_probability_difference"] > 1e-2


@pytest.mark.parametrize("quantization", QUANTIZATIONS)
def test_converting_leaves_the_model_unchanged(
    model: Transformer, tokenizer: Tokenizer, tmp_path: Path, quantization: str
) -> None:
    before = {name: value.clone() for name, value in model.state_dict().items()}
    positions = model.positions.clone()

    export_model(model, tokenizer, tmp_path / quantization, quantization)

    assert all(torch.equal(value, before[name]) for name, value in model.state_dict().items())
    assert torch.equal(model.positions, positions)


def test_the_shared_embedding_is_quantized_once_and_stored_once(
    model: Transformer, tokenizer: Tokenizer, exports: dict
) -> None:
    spec = build_spec(model, tokenizer.vocabulary())
    spec.validate()
    spec.optimize(quantization="int8")

    decoder = spec.decoder
    tables = [spec.encoder.embeddings[0], decoder.embeddings, decoder.projection]
    weights = [table.weight for table in tables]
    # Later entries are stored as references to the first one.
    assert sum(isinstance(weight, str) for weight in weights) == 2
    first = next(table for table in tables if not isinstance(table.weight, str))
    stored = np.asarray(first.weight.numpy())
    assert stored.dtype == np.int8
    # Quantizing an already quantized table would give a scale of about one.
    assert np.abs(stored).max() == 127
    assert float(np.min(first.weight_scale.numpy())) > 10
    sizes = {kind: sum(f.stat().st_size for f in path.iterdir()) for kind, path in exports.items()}
    assert sizes["int8"] < 0.6 * sizes["float32"]


def test_an_existing_export_is_not_overwritten(
    model: Transformer, tokenizer: Tokenizer, exports: dict
) -> None:
    with pytest.raises(RuntimeError, match="already exists"):
        export_model(model, tokenizer, exports["float32"], "float32")


def test_unknown_quantizations_and_vocabularies_are_refused(
    model: Transformer, tokenizer: Tokenizer, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="int4"):
        export_model(model, tokenizer, tmp_path / "x", "int4")
    with pytest.raises(ValueError, match="pieces"):
        build_spec(model, tokenizer.vocabulary()[:-1])
    assert set(QUANTIZATIONS) == {"float32", "float16", "int8", "int8_float16"}


def test_batching_keeps_the_input_order(
    model: Transformer, tokenizer: Tokenizer, exports: dict
) -> None:
    engine = ct2(exports, tokenizer, GREEDY)

    alone = [engine.translate_batch([line]).texts[0] for line in LINES]

    assert translate_all(engine, LINES, 3) == alone


def test_samples_are_repeatable_and_keep_file_order() -> None:
    lines = [f"line {number:02d}" for number in range(50)]

    first = sample_lines(lines, 10, seed=0)

    assert first == sample_lines(lines, 10, seed=0) == sorted(first)
    assert first != sample_lines(lines, 10, seed=1)
    assert len(sample_lines(lines, 80, seed=0)) == 50
