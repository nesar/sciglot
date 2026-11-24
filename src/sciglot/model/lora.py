"""Minimal LoRA (no peft dependency): y = W x + (alpha / r) * B(A(dropout(x))), W frozen."""

from __future__ import annotations

import contextlib
import math
import re

import torch.nn as nn


def _io(base) -> tuple[int, int]:
    """(in, out) features of nn.Linear or a transformers Conv1D (GPT-2 style, weight stored as (in, out))."""
    if isinstance(base, nn.Linear):
        return base.in_features, base.out_features
    w = base.weight
    return int(w.shape[0]), int(w.shape[1])


def _is_linear_like(m) -> bool:
    return isinstance(m, nn.Linear) or type(m).__name__ == "Conv1D"


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Module, r: int = 16, alpha: float = 32.0, dropout: float = 0.0, dtype: str = "base"):
        super().__init__()
        self.base = base
        d_in, d_out = _io(base)
        for p in self.base.parameters():
            p.requires_grad = False
        self.r, self.scale = r, alpha / r
        self.lora_a = nn.Linear(d_in, r, bias=False)
        self.lora_b = nn.Linear(r, d_out, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)
        self.drop = nn.Dropout(dropout) if dropout else nn.Identity()
        self.enabled = True
        # dtype "base" (default): adapters in the base layer's dtype (e.g. bf16) — avoids mixed fp32/bf16 matmuls, which
        # triggered GPU page faults on Intel XPU; "float32": fp32 adapters (more precise optimizer updates)
        tgt = base.weight.dtype if dtype == "base" else getattr(__import__("torch"), dtype)
        self.lora_a.to(base.weight.device, tgt); self.lora_b.to(base.weight.device, tgt)

    def forward(self, x):
        y = self.base(x)
        if self.enabled:
            y = y + self.lora_b(self.lora_a(self.drop(x.to(self.lora_a.weight.dtype)))).to(y.dtype) * self.scale
        return y


def apply_lora(model: nn.Module, r: int = 16, alpha: float = 32.0, dropout: float = 0.05, dtype: str = "base",
               targets: str = r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|c_attn|c_proj|c_fc|query|key|value|dense)$",
               exclude: str = r"lm_head") -> int:
    """Wrap matching linear layers (nn.Linear or transformers Conv1D); returns how many were wrapped.
    `targets`: a regex, a list of module-name suffixes, or a preset: "attention", "mlp", "all" (default regex)."""
    presets = {"attention": r"(q_proj|k_proj|v_proj|o_proj|c_attn|query|key|value)$",
               "mlp": r"(gate_proj|up_proj|down_proj|c_fc|fc1|fc2)$"}
    if isinstance(targets, (list, tuple)):
        targets = "(" + "|".join(re.escape(t) for t in targets) + ")$"
    elif targets in presets:
        targets = presets[targets]
    elif targets == "all":
        targets = r".*"
    pat, ex = re.compile(targets), re.compile(exclude)
    todo = [(n, m) for n, m in model.named_modules() if _is_linear_like(m) and pat.search(n) and not ex.search(n)]
    for name, lin in todo:
        parent = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
        setattr(parent, name.rsplit(".", 1)[-1], LoRALinear(lin, r, alpha, dropout, dtype))
    return len(todo)


def lora_state(model: nn.Module) -> dict:
    return {k: v.detach().clone() for k, v in model.state_dict().items() if ".lora_a." in k or ".lora_b." in k}


@contextlib.contextmanager
def lora_disabled(model: nn.Module):
    mods = [m for m in model.modules() if isinstance(m, LoRALinear)]
    for m in mods:
        m.enabled = False
    try:
        yield
    finally:
        for m in mods:
            m.enabled = True


@contextlib.contextmanager
def swapped_state(model: nn.Module, state: dict):
    """Temporarily load `state` (e.g. reference LoRA/projector weights) into `model`."""
    cur = {k: v.detach().clone() for k, v in model.state_dict().items() if k in state}
    model.load_state_dict(state, strict=False)
    try:
        yield
    finally:
        model.load_state_dict(cur, strict=False)

