"""Modality tokenizers: one per modality *type*, selected by the schema's ``type`` field.

Every tokenizer turns a (normalised) batch of one modality into ``n_tokens`` tokens of width d_model, and back:

    vals, valid = tok.patchify(x)          # (B, T, P) values, (B, T, P) bool   (P = values per token)
    emb         = tok.embed(vals, valid)   # (B, T, D)    validity is an explicit input: NaN is never imputed
    pred        = tok.head(h)              # (B, T, P) or logits
    loss        = tok.loss(pred, vals, valid, hidden)   # mean over hidden & valid entries
    x_hat       = tok.unpatchify(pred)     # back to the stored per-record shape

Built-in types
    sequence     1-D arrays on a fixed grid (spectra, light curves, waveforms, histories): patches of length `patch`
    scalars      named catalogue values / metadata: one token per feature
    categorical  integer labels: one token per feature, embedding in, softmax out
    set          variable-length collections (particles, hits, stars, detections): one token per item;
                 `ordered: true` (default) uses the stored item order as position (e.g. pT-sorted constituents);
                 `anchor_features` stay visible when an item is masked so it remains identifiable
    image        [C, H, W] arrays: non-overlapping patch x patch tokens
Add a type by subclassing ``Tokenizer`` and ``@MODALITY_TYPES.register("name")``.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..registry import MODALITY_TYPES
from ..schema import ModalitySpec


class Tokenizer(nn.Module):
    positional = True

    def __init__(self, spec: ModalitySpec, d_model: int):
        super().__init__()
        self.spec = spec
        self.d = d_model
        self.n_tokens, self.p = self._layout()
        self.proj = nn.Linear(2 * self.p, d_model)
        self.out = nn.Linear(d_model, self.p)
        self.mask_emb = nn.Parameter(torch.zeros(d_model))
        self.type_emb = nn.Parameter(torch.zeros(d_model))
        self.pos = nn.Parameter(torch.zeros(self.n_tokens, d_model)) if self.positional else None
        for p in (self.mask_emb, self.type_emb) + ((self.pos,) if self.pos is not None else ()):
            nn.init.normal_(p, std=0.02)

    # subclasses define the token layout and (un)patchify
    def _layout(self) -> tuple[int, int]:
        raise NotImplementedError

    def patchify(self, x):
        raise NotImplementedError

    def unpatchify(self, vals):
        raise NotImplementedError

    def empty(self, batch_size: int, device):
        """A fully-missing batch of this modality (stored shape)."""
        return torch.full((batch_size, *self.spec.feature_shape()), float("nan"), device=device)

    def embed(self, vals, valid):
        v = torch.where(valid, vals, torch.zeros_like(vals))
        return self.proj(torch.cat([v, valid.to(v.dtype)], -1))

    def hidden_embed(self, vals, valid):
        """Embedding used for hidden tokens (default: the learned mask vector)."""
        return self.mask_emb.to(vals.dtype).expand(*vals.shape[:2], self.d)

    def finish(self, e):
        e = e + self.type_emb
        return e + self.pos if self.pos is not None else e

    def head(self, h):
        return self.out(h)

    def loss(self, pred, vals, valid, hidden):
        w = (hidden[..., None] & valid).to(pred.dtype)
        n = w.sum()
        if n == 0:
            return pred.sum() * 0.0
        return (((pred.float() - vals.float()) ** 2) * w).sum() / n


def _pad_last(x, multiple):
    pad = (-x.shape[-1]) % multiple
    return F.pad(x, (0, pad), value=float("nan")) if pad else x


@MODALITY_TYPES.register("sequence")
class SequenceTokenizer(Tokenizer):
    def _layout(self):
        L, P = int(self.spec.length), int(self.spec.patch)
        return math.ceil(L / P), P

    def patchify(self, x):
        x = _pad_last(x, self.p).reshape(x.shape[0], self.n_tokens, self.p)
        valid = torch.isfinite(x)
        return torch.where(valid, x, torch.zeros_like(x)), valid

    def unpatchify(self, vals):
        return vals.reshape(vals.shape[0], -1)[:, : int(self.spec.length)]


@MODALITY_TYPES.register("scalars")
class ScalarTokenizer(Tokenizer):
    def _layout(self):
        return len(self.spec.names), 1

    def patchify(self, x):
        x = x[..., None]
        valid = torch.isfinite(x)
        return torch.where(valid, x, torch.zeros_like(x)), valid

    def unpatchify(self, vals):
        return vals[..., 0]


@MODALITY_TYPES.register("categorical")
class CategoricalTokenizer(Tokenizer):
    def _layout(self):
        return len(self.spec.names), 1

    def __init__(self, spec, d_model):
        super().__init__(spec, d_model)
        del self.proj, self.out
        self.emb = nn.ModuleList([nn.Embedding(int(c) + 1, d_model) for c in spec.classes])   # last index = missing
        self.outs = nn.ModuleList([nn.Linear(d_model, int(c)) for c in spec.classes])

    def empty(self, batch_size, device):
        return torch.full((batch_size, len(self.spec.names)), -1, dtype=torch.long, device=device)

    def patchify(self, x):
        x = x.long()
        valid = (x >= 0)[..., None]
        return x[..., None], valid

    def embed(self, vals, valid):
        cols = []
        for j, (e, c) in enumerate(zip(self.emb, self.spec.classes)):
            idx = torch.where(valid[:, j, 0], vals[:, j, 0], torch.full_like(vals[:, j, 0], int(c)))
            cols.append(e(idx))
        return torch.stack(cols, 1)

    def hidden_embed(self, vals, valid):
        return self.mask_emb.expand(*vals.shape[:2], self.d)

    def head(self, h):
        return [o(h[:, j]) for j, o in enumerate(self.outs)]           # list of (B, classes)

    def loss(self, pred, vals, valid, hidden):
        tot, n = 0.0, 0
        for j, logits in enumerate(pred):
            sel = hidden[:, j] & valid[:, j, 0]
            if sel.any():
                tot = tot + F.cross_entropy(logits[sel].float(), vals[sel, j, 0], reduction="sum")
                n += int(sel.sum())
        return tot / n if n else pred[0].sum() * 0.0

    def unpatchify(self, pred):
        return torch.stack([p.argmax(-1) for p in pred], 1)

    def unpatchify_values(self, vals):
        return vals[..., 0]

    def probs(self, pred):
        return [p.float().softmax(-1) for p in pred]


@MODALITY_TYPES.register("set")
class SetTokenizer(Tokenizer):
    def __init__(self, spec, d_model):
        self.positional = bool(spec.extra.get("ordered", True))
        super().__init__(spec, d_model)
        feats = spec.features
        self.anchor = [feats.index(a) for a in spec.extra.get("anchor_features", [])]
        self.anchor_proj = nn.Linear(2 * len(self.anchor), d_model) if self.anchor else None

    def _layout(self):
        return int(self.spec.max_items), len(self.spec.features)

    def patchify(self, x):
        valid = torch.isfinite(x)
        return torch.where(valid, x, torch.zeros_like(x)), valid

    def unpatchify(self, vals):
        return vals

    def hidden_embed(self, vals, valid):
        e = self.mask_emb.to(vals.dtype).expand(*vals.shape[:2], self.d)
        if self.anchor_proj is None:
            return e
        a, av = vals[..., self.anchor], valid[..., self.anchor]
        return e + self.anchor_proj(torch.cat([torch.where(av, a, torch.zeros_like(a)), av.to(a.dtype)], -1))


@MODALITY_TYPES.register("image")
class ImageTokenizer(Tokenizer):
    def _layout(self):
        C, H, W = (int(s) for s in self.spec.shape)
        P = int(self.spec.patch)
        if H % P or W % P:
            raise ValueError(f"{self.spec.name}: image {H}x{W} not divisible by patch {P}")
        self.grid = (H // P, W // P)
        return self.grid[0] * self.grid[1], C * P * P

    def patchify(self, x):
        B, C, H, W = x.shape
        P = int(self.spec.patch)
        x = x.reshape(B, C, H // P, P, W // P, P).permute(0, 2, 4, 1, 3, 5).reshape(B, -1, C * P * P)
        valid = torch.isfinite(x)
        return torch.where(valid, x, torch.zeros_like(x)), valid

    def unpatchify(self, vals):
        C, H, W = (int(s) for s in self.spec.shape)
        P = int(self.spec.patch)
        B = vals.shape[0]
        return vals.reshape(B, H // P, W // P, C, P, P).permute(0, 3, 1, 4, 2, 5).reshape(B, C, H, W)


def build_tokenizer(spec: ModalitySpec, d_model: int) -> Tokenizer:
    return MODALITY_TYPES.get(spec.type)(spec, d_model)
