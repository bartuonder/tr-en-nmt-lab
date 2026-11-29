"""Pre-LN encoder-decoder Transformer with one embedding matrix for input and output."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from nmt.tokenizer import PAD_ID


@dataclass
class ModelConfig:
    vocab_size: int = 8000
    d_model: int = 512
    ffn_dim: int = 1024
    heads: int = 4
    encoder_layers: int = 6
    decoder_layers: int = 6
    # One rate for embeddings, attention weights, the feed-forward layer and residuals.
    dropout: float = 0.3
    max_positions: int = 1024


def sinusoidal_positions(length: int, dim: int) -> Tensor:
    position = torch.arange(length, dtype=torch.float64).unsqueeze(1)
    frequency = torch.exp(torch.arange(0, dim, 2, dtype=torch.float64) * (-math.log(10000) / dim))
    table = torch.zeros(length, dim, dtype=torch.float64)
    table[:, 0::2] = torch.sin(position * frequency)
    table[:, 1::2] = torch.cos(position * frequency)
    return table.float()


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.dropout = dropout
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.output = nn.Linear(d_model, d_model)

    def keys_values(self, x: Tensor) -> tuple[Tensor, Tensor]:
        return self._split(self.key(x)), self._split(self.value(x))

    def forward(
        self,
        x: Tensor,
        key: Tensor,
        value: Tensor,
        mask: Tensor | None = None,
        causal: bool = False,
    ) -> Tensor:
        """Attend from ``x`` to keys and values split into heads. True in ``mask`` attends."""
        attended = F.scaled_dot_product_attention(
            self._split(self.query(x)),
            key,
            value,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=causal,
        )
        return self.output(attended.transpose(1, 2).flatten(2))

    def _split(self, x: Tensor) -> Tensor:
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)


class FeedForward(nn.Sequential):
    def __init__(self, d_model: int, hidden: int, dropout: float) -> None:
        super().__init__(
            nn.Linear(d_model, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
        )


@dataclass
class LayerCache:
    """Keys and values of one decoder layer, split into heads."""

    memory_key: Tensor
    memory_value: Tensor
    key: Tensor | None = None
    value: Tensor | None = None

    def extend(self, key: Tensor, value: Tensor) -> tuple[Tensor, Tensor]:
        if self.key is not None:
            key = torch.cat([self.key, key], dim=2)
            value = torch.cat([self.value, value], dim=2)
        self.key, self.value = key, value
        return key, value


@dataclass
class DecoderState:
    memory_mask: Tensor
    layers: list[LayerCache]
    length: int = 0

    def select(self, rows: Tensor, memory: bool = True) -> None:
        """Keep the given batch rows, in order; repeats are allowed.

        Pass ``memory=False`` if every row keeps its source sentence, as when beams reorder.
        """
        if memory:
            self.memory_mask = self.memory_mask.index_select(0, rows)
        for layer in self.layers:
            if layer.key is not None:
                layer.key = layer.key.index_select(0, rows)
                layer.value = layer.value.index_select(0, rows)
            if memory:
                layer.memory_key = layer.memory_key.index_select(0, rows)
                layer.memory_value = layer.memory_value.index_select(0, rows)


class EncoderLayer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        d = config.d_model
        self.self_attention_norm = nn.LayerNorm(d)
        self.self_attention = MultiHeadAttention(d, config.heads, config.dropout)
        self.feed_forward_norm = nn.LayerNorm(d)
        self.feed_forward = FeedForward(d, config.ffn_dim, config.dropout)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        normed = self.self_attention_norm(x)
        key, value = self.self_attention.keys_values(normed)
        x = x + self.dropout(self.self_attention(normed, key, value, mask))
        return x + self.dropout(self.feed_forward(self.feed_forward_norm(x)))


class DecoderLayer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        d = config.d_model
        self.self_attention_norm = nn.LayerNorm(d)
        self.self_attention = MultiHeadAttention(d, config.heads, config.dropout)
        self.cross_attention_norm = nn.LayerNorm(d)
        self.cross_attention = MultiHeadAttention(d, config.heads, config.dropout)
        self.feed_forward_norm = nn.LayerNorm(d)
        self.feed_forward = FeedForward(d, config.ffn_dim, config.dropout)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor, cache: LayerCache, memory_mask: Tensor, step: bool) -> Tensor:
        """With ``step``, ``x`` is the next position and follows those already in ``cache``."""
        normed = self.self_attention_norm(x)
        key, value = self.self_attention.keys_values(normed)
        if step:
            key, value = cache.extend(key, value)
        # A single new position may attend to every cached one, so it takes no causal mask.
        x = x + self.dropout(self.self_attention(normed, key, value, causal=not step))
        normed = self.cross_attention_norm(x)
        attended = self.cross_attention(normed, cache.memory_key, cache.memory_value, memory_mask)
        x = x + self.dropout(attended)
        return x + self.dropout(self.feed_forward(self.feed_forward_norm(x)))


class Transformer(nn.Module):
    """Inputs are id tensors of shape (batch, length), padded on the right with ``PAD_ID``."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        d = config.d_model
        if d % config.heads or d % 2:
            raise ValueError(f"d_model={d} must be even and divisible by heads={config.heads}")
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, d)
        self.encoder = nn.ModuleList(EncoderLayer(config) for _ in range(config.encoder_layers))
        self.encoder_norm = nn.LayerNorm(d)
        self.decoder = nn.ModuleList(DecoderLayer(config) for _ in range(config.decoder_layers))
        self.decoder_norm = nn.LayerNorm(d)
        self.dropout = nn.Dropout(config.dropout)
        positions = sinusoidal_positions(config.max_positions, d)
        self.register_buffer("positions", positions, persistent=False)
        self._initialize()

    def forward(self, source: Tensor, target_input: Tensor) -> Tensor:
        """Return logits of shape (batch, target length, vocabulary)."""
        memory, memory_mask = self.encode(source)
        return self.decode(target_input, memory, memory_mask)

    def encode(self, source: Tensor) -> tuple[Tensor, Tensor]:
        """Return the encoder output and the mask of its non-padding positions."""
        mask = (source != PAD_ID)[:, None, None, :]
        x = self._embed(source)
        for layer in self.encoder:
            x = layer(x, mask)
        return self.encoder_norm(x), mask

    def decode(self, target_input: Tensor, memory: Tensor, memory_mask: Tensor) -> Tensor:
        # The causal mask alone is enough: padding is on the right, so it is never attended to.
        state = self.start_decoding(memory, memory_mask)
        x = self._embed(target_input)
        for layer, cache in zip(self.decoder, state.layers, strict=True):
            x = layer(x, cache, state.memory_mask, step=False)
        return self._project(self.decoder_norm(x))

    def start_decoding(self, memory: Tensor, memory_mask: Tensor) -> DecoderState:
        """Compute the cross-attention keys and values once for the whole translation."""
        layers = [LayerCache(*layer.cross_attention.keys_values(memory)) for layer in self.decoder]
        return DecoderState(memory_mask, layers)

    def decode_step(self, tokens: Tensor, state: DecoderState) -> Tensor:
        """Append one token per row and return the logits of the following token."""
        x = self._embed(tokens.unsqueeze(1), start=state.length)
        for layer, cache in zip(self.decoder, state.layers, strict=True):
            x = layer(x, cache, state.memory_mask, step=True)
        state.length += 1
        return self._project(self.decoder_norm(x[:, 0]))

    def _embed(self, ids: Tensor, start: int = 0) -> Tensor:
        end = start + ids.size(1)
        if end > self.config.max_positions:
            raise ValueError(f"length {end} exceeds max_positions={self.config.max_positions}")
        x = self.embedding(ids) * math.sqrt(self.config.d_model)
        return self.dropout(x + self.positions[start:end])

    def _project(self, x: Tensor) -> Tensor:
        return F.linear(x, self.embedding.weight)

    def _initialize(self) -> None:
        # With embeddings scaled by sqrt(d) on input, this std keeps both inputs and tied
        # output logits near unit variance.
        nn.init.normal_(self.embedding.weight, std=self.config.d_model**-0.5)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)


def count_parameters(module: nn.Module) -> int:
    """Count parameters, with shared tensors counted once."""
    return sum(p.numel() for p in module.parameters())


def parameter_report(model: Transformer) -> dict[str, int]:
    return {
        "embedding": count_parameters(model.embedding),
        "encoder": count_parameters(model.encoder) + count_parameters(model.encoder_norm),
        "decoder": count_parameters(model.decoder) + count_parameters(model.decoder_norm),
        "total": count_parameters(model),
    }
