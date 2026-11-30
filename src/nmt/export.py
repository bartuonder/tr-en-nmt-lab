"""Convert a checkpoint to CTranslate2 through its model specification API."""

from collections.abc import Sequence
from pathlib import Path

from ctranslate2.converters import Converter
from ctranslate2.converters.utils import fuse_linear
from ctranslate2.specs import attention_spec, common_spec, transformer_spec
from torch import Tensor, nn

from nmt.model import FeedForward, MultiHeadAttention, Transformer
from nmt.tokenizer import BOS_ID, EOS_ID, UNK_ID, Tokenizer

QUANTIZATIONS = ("float32", "float16", "int8", "int8_float16")


def build_spec(model: Transformer, vocabulary: Sequence[str]) -> transformer_spec.TransformerSpec:
    """Describe the model for CTranslate2. ``vocabulary`` lists the pieces in id order."""
    config = model.config
    if len(vocabulary) != config.vocab_size:
        raise ValueError(f"{len(vocabulary)} pieces for a vocabulary of {config.vocab_size}")
    spec = transformer_spec.TransformerSpec.from_config(
        (config.encoder_layers, config.decoder_layers),
        config.heads,
        pre_norm=True,
        activation=common_spec.Activation.RELU,
    )
    spec.encoder.embeddings[0].weight = _copy(model.embedding.weight)
    spec.encoder.position_encodings.encodings = _copy(model.positions)
    for target, layer in zip(spec.encoder.layer, model.encoder, strict=True):
        _self_attention(target.self_attention, layer.self_attention, layer.self_attention_norm)
        _feed_forward(target.ffn, layer.feed_forward, layer.feed_forward_norm)
    _layer_norm(spec.encoder.layer_norm, model.encoder_norm)

    spec.decoder.embeddings.weight = _copy(model.embedding.weight)
    spec.decoder.position_encodings.encodings = _copy(model.positions)
    # The output layer shares the embedding matrix and has no bias. CTranslate2 stores equal
    # tensors once.
    spec.decoder.projection.weight = _copy(model.embedding.weight)
    for target, layer in zip(spec.decoder.layer, model.decoder, strict=True):
        _self_attention(target.self_attention, layer.self_attention, layer.self_attention_norm)
        _cross_attention(target.attention, layer.cross_attention, layer.cross_attention_norm)
        _feed_forward(target.ffn, layer.feed_forward, layer.feed_forward_norm)
    _layer_norm(spec.decoder.layer_norm, model.decoder_norm)

    pieces = list(vocabulary)
    spec.register_source_vocabulary(pieces)
    spec.register_target_vocabulary(pieces)
    spec.config.unk_token = pieces[UNK_ID]
    spec.config.bos_token = pieces[BOS_ID]
    spec.config.eos_token = pieces[EOS_ID]
    spec.config.decoder_start_token = pieces[BOS_ID]
    # Sources are passed with their end token, as the PyTorch model receives them.
    spec.config.add_source_bos = False
    spec.config.add_source_eos = False
    # PyTorch's default, which differs from the one CTranslate2 assumes.
    spec.config.layer_norm_epsilon = model.encoder_norm.eps
    return spec


def export_model(
    model: Transformer, tokenizer: Tokenizer, output_dir: Path, quantization: str
) -> Path:
    """Write the model to ``output_dir``, which must not exist yet."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"unknown quantization {quantization!r}; one of {QUANTIZATIONS}")
    spec = build_spec(model, tokenizer.vocabulary())
    _SpecConverter(spec).convert(str(output_dir), quantization=quantization)
    return output_dir


class _SpecConverter(Converter):
    def __init__(self, spec: transformer_spec.TransformerSpec) -> None:
        self._spec = spec

    def _load(self) -> transformer_spec.TransformerSpec:
        return self._spec


def _copy(tensor: Tensor) -> Tensor:
    # Quantization scales arrays in place, so a specification must not share memory with the
    # model or between two of its own entries.
    return tensor.detach().cpu().clone()


def _linear(target: common_spec.LinearSpec, source: nn.Linear) -> None:
    target.weight = _copy(source.weight)
    target.bias = _copy(source.bias)


def _fused(target: common_spec.LinearSpec, sources: Sequence[nn.Linear]) -> None:
    parts = [common_spec.LinearSpec() for _ in sources]
    for part, source in zip(parts, sources, strict=True):
        _linear(part, source)
    fuse_linear(target, parts)


def _layer_norm(target: common_spec.LayerNormSpec, source: nn.LayerNorm) -> None:
    target.gamma = _copy(source.weight)
    target.beta = _copy(source.bias)


def _self_attention(
    target: attention_spec.MultiHeadAttentionSpec,
    source: MultiHeadAttention,
    norm: nn.LayerNorm,
) -> None:
    _layer_norm(target.layer_norm, norm)
    _fused(target.linear[0], [source.query, source.key, source.value])
    _linear(target.linear[1], source.output)


def _cross_attention(
    target: attention_spec.MultiHeadAttentionSpec,
    source: MultiHeadAttention,
    norm: nn.LayerNorm,
) -> None:
    _layer_norm(target.layer_norm, norm)
    _linear(target.linear[0], source.query)
    _fused(target.linear[1], [source.key, source.value])
    _linear(target.linear[2], source.output)


def _feed_forward(
    target: transformer_spec.FeedForwardSpec, source: FeedForward, norm: nn.LayerNorm
) -> None:
    _layer_norm(target.layer_norm, norm)
    first, _, _, second = source
    _linear(target.linear_0, first)
    _linear(target.linear_1, second)
