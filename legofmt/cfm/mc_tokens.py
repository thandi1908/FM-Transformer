"""Learned marching-cube tokens as the embedding of a categorical id (``model_conf.mc_tokens`` /
``mm_conf.mc_tokens``).

``scripts/export_mc_tokens.py`` encodes every configuration with lego-vocab's frozen ``MarchingCubeFieldAE`` into a
padded table ``tokens [n, T, d_mc]`` (``padding [n, T]``, True where a configuration has no token). Here a learned
query attention-pools an id's tokens into one ``h_dim`` vector, used where ``nn.Embedding(n, h_dim)(id)`` was.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class MCTokenEmbed(nn.Module):
    """``ids (...) -> (..., h_dim)``: attention pooling over the frozen tokens of each id."""

    def __init__(self, spec: dict, h_dim: int, n_heads: int = 4) -> None:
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
        self.num_embeddings = tokens.shape[0]   # the call sites clamp the id with it, as for nn.Embedding
        self.proj = nn.Sequential(nn.LayerNorm(tokens.shape[-1]), nn.Linear(tokens.shape[-1], h_dim))
        self.query = nn.Parameter(torch.randn(h_dim) * h_dim ** -0.5)   # 1-D: muon_factory leaves it to AdamW
        self.attn = nn.MultiheadAttention(h_dim, n_heads, batch_first=True)

    def forward(self, ids: Tensor) -> Tensor:
        flat = ids.reshape(-1)
        kv = self.proj(self.tokens[flat])                                        # (B, T, h_dim)
        out = self.attn(self.query.to(kv.dtype).expand(len(flat), 1, -1), kv, kv,
                        key_padding_mask=self.padding[flat], need_weights=False)[0]
        return out[:, 0].reshape(*ids.shape, -1)


def make_cat_emb(cat_cond: dict, h_dim: int) -> nn.Module:
    """The id embedding of a ``cat_cond`` spec: learned marching-cube tokens if it carries ``mc_tokens``, else an
    ``nn.Embedding``."""
    if cat_cond.get("mc_tokens") is not None:
        return MCTokenEmbed(cat_cond["mc_tokens"], h_dim, int(cat_cond.get("mc_heads", 4)))
    return nn.Embedding(int(cat_cond["n"]), h_dim)
