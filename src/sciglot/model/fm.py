"""Masked multimodal foundation model, assembled from a Schema.

All visible modalities are tokenised (sciglot.model.tokenizers) into one fixed-length sequence; hidden tokens
(masked for training, withheld by a preset, or entirely missing) are replaced by learned mask vectors; a transformer
encoder mixes everything; per-modality heads reconstruct. Training = masked multimodal modelling with a configurable
curriculum (``MaskingConfig``). At inference, ``predict(batch, preset)`` reconstructs everything that was not shown —
e.g. physical properties from observables — and ``embed`` returns the hidden states other models (the VLM) consume.

Roles: ``both`` (shown and reconstructed), ``input`` (shown, never a loss target), ``target`` (never shown,
always reconstructed — e.g. truth labels), ``aux`` (not part of the model).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn

from ..schema import Schema
from .tokenizers import build_tokenizer

# Eval-mode fused TransformerEncoder kernels reject bf16 autocast inputs on some backends (seen on Intel XPU).
torch.backends.mha.set_fastpath_enabled(False)


@dataclass
class FMConfig:
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    modality_weights: dict = field(default_factory=dict)


@dataclass
class MaskingConfig:
    """Per-example training mask. With prob `preset_prob` pick a preset (weights in `presets`) and hide everything
    it does not show; otherwise drop each modality with `modality_dropout` and hide U(token_mask) of the rest."""
    presets: dict = field(default_factory=dict)       # {preset_name: weight}
    preset_prob: float = 0.35
    modality_dropout: float = 0.3
    token_mask: tuple = (0.15, 0.6)


class FoundationModel(nn.Module):
    def __init__(self, schema: Schema, cfg: FMConfig | None = None):
        super().__init__()
        self.schema, self.cfg = schema, cfg or FMConfig()
        self.mods = [k for k in schema.visible()]
        self.tok = nn.ModuleDict({k: build_tokenizer(schema.modalities[k], self.cfg.d_model) for k in self.mods})
        self.slices, s = {}, 0
        for k in self.mods:
            n = self.tok[k].n_tokens
            self.slices[k] = (s, s + n); s += n
        self.n_tokens = s
        d = self.cfg.d_model
        layer = nn.TransformerEncoderLayer(d, self.cfg.n_heads, int(d * self.cfg.mlp_ratio), self.cfg.dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, self.cfg.n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    # ------------------------------------------------------------------ core
    def forward(self, batch: dict, hide: dict | None = None):
        """batch: normalised modality tensors (absent modality = fully hidden). hide: {mod: (B, n_tokens) bool}.
        Returns hidden (B, N, D), preds {mod: head output}, patches {mod: (vals, valid)}, hidden_masks {mod: (B, T)}."""
        B = next(v.shape[0] for v in batch.values())
        dev = next(v.device for v in batch.values())
        dt = self.norm.weight.dtype
        toks, patches, masks = [], {}, {}
        for k in self.mods:
            t = self.tok[k]
            x = batch.get(k)
            if x is None:
                x = t.empty(B, dev)
            if x.is_floating_point():
                x = x.to(dt)
            vals, valid = t.patchify(x)
            role = self.schema.modalities[k].role
            h = ~valid.reshape(B, t.n_tokens, -1).any(-1)                 # nothing observed in this token
            if hide is not None and k in hide:
                h = h | hide[k]
            if role == "target":
                h = torch.ones_like(h)
            e = torch.where(h[..., None], t.hidden_embed(vals, valid).to(dt), t.embed(vals, valid).to(dt))
            toks.append(t.finish(e))
            patches[k], masks[k] = (vals, valid), h
        x = self.norm(self.encoder(torch.cat(toks, 1)))
        preds = {k: self.tok[k].head(x[:, a:b]) for k, (a, b) in self.slices.items()
                 if self.schema.modalities[k].role != "input"}          # input-only modalities have no target
        return x, preds, patches, masks

    def loss(self, preds, patches, masks):
        """Mean reconstruction loss over hidden & observed entries (masks = effective hidden masks from forward)."""
        parts, total = {}, 0.0
        for k in self.mods:
            if self.schema.modalities[k].role == "input":
                continue
            l = self.tok[k].loss(preds[k], *patches[k], masks[k])
            parts[k] = l.detach()
            total = total + self.cfg.modality_weights.get(k, 1.0) * l
        return total, parts

    # ------------------------------------------------------------------ masking
    def sample_hide(self, B: int, device, mcfg: MaskingConfig, gen=None) -> dict:
        names = self.mods
        M = len(names)
        rnd = lambda *s: torch.rand(*s, device=device, generator=gen)
        use_preset = rnd(B) < (mcfg.preset_prob if mcfg.presets else 0.0)
        drop = rnd(B, M) < mcfg.modality_dropout
        allg = drop.all(1)
        if allg.any():
            drop[allg, torch.randint(0, M, (int(allg.sum()),), device=device, generator=gen)] = False
        lo, hi = mcfg.token_mask
        ratio = lo + (hi - lo) * rnd(B, 1)
        hide = {k: (rnd(B, self.tok[k].n_tokens) < ratio) | drop[:, j:j + 1] for j, k in enumerate(names)}
        if mcfg.presets and use_preset.any():
            pnames = list(mcfg.presets)
            w = torch.tensor([float(mcfg.presets[p]) for p in pnames], device=device)
            pick = torch.multinomial(w / w.sum(), B, replacement=True, generator=gen)
            for pi, pn in enumerate(pnames):
                sel = use_preset & (pick == pi)
                if not sel.any():
                    continue
                show = self.schema.preset(pn)
                for k in names:
                    if k not in show:
                        hide[k][sel] = True
                    elif show[k] == "all":
                        hide[k][sel] = False
                    elif self.schema.modalities[k].names:          # scalars / categorical: one token per feature
                        hide[k][sel] = self._feature_hide_mask(k, show[k], device)[None].expand(int(sel.sum()), -1)
                    else:                                          # set features: blank them in the batch (see blank_features)
                        hide[k][sel] = False
                        feats = self.schema.modalities[k].features
                        fm = torch.tensor([f not in show[k] for f in feats], device=device)
                        cur = hide.setdefault("_features", {}).setdefault(k, torch.zeros(B, len(feats), dtype=torch.bool, device=device))
                        cur[sel] = fm
        return hide

    @staticmethod
    def blank_features(batch: dict, hide: dict) -> dict:
        """Apply per-sample feature blanking from sample_hide (set modalities shown with a feature subset)."""
        feats = hide.pop("_features", None) if isinstance(hide, dict) else None
        if not feats:
            return batch
        out = dict(batch)
        for k, fm in feats.items():
            x = out[k]
            out[k] = torch.where(fm[:, None, :], torch.full_like(x, float("nan")), x)
        return out

    def _feature_hide_mask(self, k, feats, device):
        """Token mask hiding every feature except `feats` (scalars / categorical: one token per feature)."""
        m = self.schema.modalities[k]
        names = m.names or []
        return torch.tensor([n not in feats for n in names], device=device) if names else \
            torch.zeros(self.tok[k].n_tokens, dtype=torch.bool, device=device)

    def preset_hide(self, B: int, device, preset) -> dict:
        show = self.schema.preset(preset)
        out = {}
        for k in self.mods:
            if k not in show:
                out[k] = torch.ones(B, self.tok[k].n_tokens, dtype=torch.bool, device=device)
            elif show[k] == "all":
                out[k] = torch.zeros(B, self.tok[k].n_tokens, dtype=torch.bool, device=device)
            else:
                out[k] = self._feature_hide_mask(k, show[k], device)[None].expand(B, -1)
        return out

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def predict(self, batch: dict, preset=None, hide: dict | None = None) -> dict:
        """Reconstruct every modality (normalised units; categorical -> class index) given what `preset` shows.

        `hide` ({modality: (B, n_tokens) bool}, True = hidden) overrides the preset's token masks, e.g. to blank a
        time window of a sequence and inpaint it; start from `preset_hide(B, device, preset)` and edit it."""
        B = next(v.shape[0] for v in batch.values())
        dev = next(v.device for v in batch.values())
        _, preds, patches, masks = self.forward(batch, hide if hide is not None else self.preset_hide(B, dev, preset))
        out = {}
        for k, p in preds.items():
            t = self.tok[k]
            vals, valid = patches[k]
            shown = (~masks[k])[..., None] & valid                  # observed, visible entries pass through
            if self.schema.modalities[k].type == "categorical":
                cls = torch.stack([q.argmax(-1) for q in p], 1)[..., None]
                out[k] = t.unpatchify_values(torch.where(shown, vals, cls))
            else:
                out[k] = t.unpatchify(torch.where(shown, vals.float(), p.float()))
        return out

    @torch.no_grad()
    def embed(self, batch: dict, preset=None, pool: str | None = None):
        B = next(v.shape[0] for v in batch.values())
        dev = next(v.device for v in batch.values())
        h, _, _, _ = self.forward(batch, self.preset_hide(B, dev, preset))
        return h.mean(1) if pool == "mean" else h

    # ------------------------------------------------------------------ io
    def save(self, path, extra: dict | None = None):
        torch.save({"schema": self.schema.to_dict(), "config": asdict(self.cfg), "state_dict": self.state_dict(),
                    **(extra or {})}, path)

    @classmethod
    def load(cls, path, map_location="cpu"):
        ck = torch.load(path, map_location=map_location, weights_only=False)
        m = cls(Schema.from_dict(ck["schema"]), FMConfig(**ck["config"]))
        m.load_state_dict(ck["state_dict"])
        return m, ck
