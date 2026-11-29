import json
from pathlib import Path

import pytest
import sacrebleu
import torch

from nmt.checkpoint import model_checkpoint, save_checkpoint
from nmt.decode import DecodeConfig, beam_search
from nmt.evaluate import EvaluateConfig, evaluate, paired_bootstrap, score, translate
from nmt.files import read_lines, sha256_file, write_lines
from nmt.model import ModelConfig, Transformer, count_parameters
from nmt.tokenizer import Tokenizer

REFERENCES = [
    "The minister said the talks will continue next week.",
    "Students met in the city three days ago.",
    "Economic growth is expected to slow this year.",
    "He did not comment on the statement.",
] * 15
WORSE = [" ".join(line.split()[:-3]) for line in REFERENCES]


def small_model(tokenizer: Tokenizer) -> Transformer:
    torch.manual_seed(0)
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=32,
        ffn_dim=64,
        heads=2,
        encoder_layers=1,
        decoder_layers=1,
    )
    model = Transformer(config).eval()
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                module.weight *= 3
    return model


def test_identical_output_scores_one_hundred() -> None:
    metrics = score(REFERENCES, REFERENCES)

    assert metrics["bleu"]["score"] == pytest.approx(100)
    assert metrics["chrf"]["score"] == pytest.approx(100)


def test_scores_are_those_of_sacrebleu() -> None:
    metrics = score(WORSE, REFERENCES)

    assert metrics["bleu"]["score"] == sacrebleu.corpus_bleu(WORSE, [REFERENCES]).score
    expected = sacrebleu.corpus_chrf(WORSE, [REFERENCES], word_order=2).score
    assert metrics["chrf"]["score"] == pytest.approx(expected)
    assert metrics["chrf"]["name"] == "chrF2++"


def test_signatures_record_the_metric_settings() -> None:
    metrics = score(WORSE, REFERENCES)

    assert {"tok:13a", "case:mixed", "smooth:exp"} <= set(metrics["bleu"]["signature"].split("|"))
    assert {"nc:6", "nw:2", "case:mixed"} <= set(metrics["chrf"]["signature"].split("|"))


def test_lowercased_scoring_is_marked_in_the_signature() -> None:
    upper = [line.upper() for line in REFERENCES]

    metrics = score(upper, REFERENCES, lowercase=True)

    assert metrics["bleu"]["score"] == pytest.approx(100)
    assert "case:lc" in metrics["bleu"]["signature"]
    assert score(upper, REFERENCES)["bleu"]["score"] < 50


@pytest.mark.parametrize("hypotheses", [[], REFERENCES[:-1]])
def test_missing_hypotheses_are_an_error(hypotheses: list[str]) -> None:
    with pytest.raises(ValueError, match="hypotheses"):
        score(hypotheses, REFERENCES)


def test_a_clearly_better_system_is_significant() -> None:
    result = paired_bootstrap(WORSE, REFERENCES, REFERENCES)

    for metric in ("bleu", "chrf"):
        assert result[metric]["system"] > result[metric]["baseline"]
        assert result[metric]["p_value"] < 0.05
        assert "bs:1000" in result[metric]["signature"]
        low, high = result[metric]["system_ci"]
        assert low <= result[metric]["system"] + 1e-6 and result[metric]["system"] - 1e-6 <= high


def test_identical_systems_are_not_significant() -> None:
    result = paired_bootstrap(WORSE, WORSE, REFERENCES)

    for metric in ("bleu", "chrf"):
        assert result[metric]["p_value"] == 1.0
        assert result[metric]["system"] == result[metric]["baseline"]


def test_the_bootstrap_is_repeatable() -> None:
    mixed = [a if i % 3 else b for i, (a, b) in enumerate(zip(WORSE, REFERENCES, strict=True))]

    assert paired_bootstrap(WORSE, mixed, REFERENCES) == paired_bootstrap(WORSE, mixed, REFERENCES)


def test_translations_keep_the_input_order_for_any_batch_size(
    tokenizer: Tokenizer, corpus: list[Path]
) -> None:
    model, decode = small_model(tokenizer), DecodeConfig(beam_size=2, max_length=8)
    lines = read_lines(corpus[0])[:17]

    together = translate(model, tokenizer, lines, decode, max_tokens=2000)
    small_batches = translate(model, tokenizer, lines, decode, max_tokens=30)
    alone = [translate(model, tokenizer, [line], decode, max_tokens=2000)[0] for line in lines]

    assert together == small_batches == alone
    assert len(set(together)) > 1


def test_evaluation_writes_hypotheses_and_a_traceable_result(
    tokenizer: Tokenizer, corpus: list[Path], tmp_path: Path
) -> None:
    model = small_model(tokenizer)
    checkpoint = tmp_path / "model.pt"
    save_checkpoint(
        checkpoint,
        model_checkpoint(model, tokenizer_sha256=sha256_file(tokenizer.model_path), update=3),
    )
    source, reference = tmp_path / "x.tr", tmp_path / "x.en"
    write_lines(source, read_lines(corpus[0])[:6])
    write_lines(reference, read_lines(corpus[1])[:6])
    config = EvaluateConfig(
        checkpoint=str(checkpoint),
        tokenizer=str(tokenizer.model_path),
        source=str(source),
        reference=str(reference),
        output_prefix=str(tmp_path / "out" / "valid"),
        decode=DecodeConfig(beam_size=2, max_length=8),
        device="cpu",
    )

    result = evaluate(config)

    hypotheses = read_lines(tmp_path / "out" / "valid.hyp")
    assert len(hypotheses) == 6
    assert json.loads((tmp_path / "out" / "valid.json").read_text()) == result
    assert result["metrics"] == score(hypotheses, read_lines(reference))
    assert result["parameters"] == count_parameters(model)
    assert result["update"] == 3
    assert result["checkpoint_sha256"] == sha256_file(checkpoint)
    assert result["reference_sha256"] == sha256_file(reference)
    assert result["decode"] == {"beam_size": 2, "length_penalty": 1.0, "max_length": 8}
    assert result["git_commit"]


def test_a_tokenizer_other_than_the_training_one_is_rejected(
    tokenizer: Tokenizer, tmp_path: Path
) -> None:
    checkpoint = tmp_path / "model.pt"
    save_checkpoint(
        checkpoint, model_checkpoint(small_model(tokenizer), tokenizer_sha256="0" * 64, update=1)
    )
    write_lines(tmp_path / "x.tr", ["city"])
    config = EvaluateConfig(
        checkpoint=str(checkpoint),
        tokenizer=str(tokenizer.model_path),
        source=str(tmp_path / "x.tr"),
        output_prefix=str(tmp_path / "out"),
        device="cpu",
    )

    with pytest.raises(ValueError, match="tokenizer"):
        evaluate(config)


def test_batches_are_limited_in_sentences_as_well_as_tokens(
    tokenizer: Tokenizer, corpus: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    model, decode = small_model(tokenizer), DecodeConfig(beam_size=2, max_length=8)
    lines = read_lines(corpus[0])[:17]
    expected = translate(model, tokenizer, lines, decode)
    rows = []
    search = beam_search

    def counting(model: Transformer, source: torch.Tensor, config: DecodeConfig) -> list:
        rows.append(source.size(0))
        return search(model, source, config)

    monkeypatch.setattr("nmt.evaluate.beam_search", counting)

    limited = translate(model, tokenizer, lines, decode, max_sentences=3)

    assert limited == expected
    assert max(rows) <= 3 and sum(rows) == len(lines)


@pytest.mark.parametrize("lines", [[], [""]])
def test_empty_input_can_be_translated(tokenizer: Tokenizer, lines: list[str]) -> None:
    decode = DecodeConfig(beam_size=1, max_length=4)

    assert len(translate(small_model(tokenizer), tokenizer, lines, decode)) == len(lines)
