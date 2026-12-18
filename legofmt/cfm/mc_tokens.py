"""Learned marching-cube tokens in place of the ``nn.Embedding`` of a categorical id (``model_conf.mc_tokens`` /
``mm_conf.mc_tokens``).

``scripts/export_mc_tokens.py`` encodes every configuration with lego-vocab's frozen ``MarchingCubeFieldAE`` into a
padded table ``tokens [n, T, d_mc]`` (``padding [n, T]``, True where a configuration has no token). The flow
(``CFMTrafo_x``) takes an id's ``T`` projected tokens (``MCTokens``) as extra conditioning rows of its sequence
(``mc_mode: rows``) or as the cross-attention context of ``mc_xattn_layers`` layers (``xattn``), or their attention pooling with a learned
query (``MCTokenEmbed``) as the id row's embedding (``pool``), or the last two together (``pool+xattn``). The
multiplicity model, which needs one vector, always pools.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class MCTokens(nn.Module):
    """``ids (B,) -> (tokens (B, T, h_dim), padding (B, T))``: the frozen tokens of each id, projected."""

    def __init__(self, spec: dict, h_dim: int) -> None:
        super().__init__()
        tokens, padding = torch.as_tensor(spec["tokens"]).float(), torch.as_tensor(spec["padding"]).bool()
        if tokens.dim() != 3 or padding.shape != tokens.shape[:2]:
            raise ValueError(f"mc_tokens: expected tokens [n, T, d] and padding [n, T], got "
                             f"{tuple(tokens.shape)} and {tuple(padding.shape)}.")
        if padding.all(1).any():
            raise ValueError("mc_tokens: every id needs at least one unpadded token.")
        # frozen, and carried by the config (model_conf / mm_conf.mc_tokens), so not saved in the state_dict
        self.register_buffer("tokens", tokens, persistent=False)
        self.register_buffer("padding", padding, persistent=False)
        self.num_embeddings, self.T = tokens.shape[:2]   # the call sites clamp the id with it, as for nn.Embedding
        self.proj = nn.Sequential(nn.LayerNorm(tokens.shape[-1]), nn.Linear(tokens.shape[-1], h_dim))

    def forward(self, ids: Tensor) -> tuple[Tensor, Tensor]:
        return self.proj(self.tokens[ids]), self.padding[ids]


class MCTokenEmbed(MCTokens):
    """``ids (...) -> (..., h_dim)``: attention pooling over the projected tokens of each id."""

    def __init__(self, spec: dict, h_dim: int, n_heads: int = 4) -> None:
        super().__init__(spec, h_dim)
        self.query = nn.Parameter(torch.randn(h_dim) * h_dim ** -0.5)   # 1-D: muon_factory leaves it to AdamW
        self.attn = nn.MultiheadAttention(h_dim, n_heads, batch_first=True)

    def forward(self, ids: Tensor) -> Tensor:
        flat = ids.reshape(-1)
        kv, pad = super().forward(flat)                                          # (B, T, h_dim), (B, T)
        out = self.attn(self.query.to(kv.dtype).expand(len(flat), 1, -1), kv, kv,
                        key_padding_mask=pad, need_weights=False)[0]
        return out[:, 0].reshape(*ids.shape, -1)


def make_cat_emb(cat_cond: dict, h_dim: int) -> nn.Module:
    """The multiplicity model's id embedding of a ``cat_cond`` spec: the pooled learned marching-cube tokens if it
    carries ``mc_tokens``, else an ``nn.Embedding``."""
    if cat_cond.get("mc_tokens") is not None:
        return MCTokenEmbed(cat_cond["mc_tokens"], h_dim, int(cat_cond.get("mc_heads", 4)))
    return nn.Embedding(int(cat_cond["n"]), h_dim)
