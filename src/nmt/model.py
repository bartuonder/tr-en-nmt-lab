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

    def forward(self, x: Tensor, memory: Tensor, memory_mask: Tensor) -> Tensor:
        normed = self.self_attention_norm(x)
        key, value = self.self_attention.keys_values(normed)
        x = x + self.dropout(self.self_attention(normed, key, value, causal=True))
        key, value = self.cross_attention.keys_values(memory)
        normed = self.cross_attention_norm(x)
        x = x + self.dropout(self.cross_attention(normed, key, value, memory_mask))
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
        x = self._embed(target_input)
        for layer in self.decoder:
            x = layer(x, memory, memory_mask)
        return self._project(self.decoder_norm(x))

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
