"""Mid-fusion vision-/science-language model: encoder lanes -> projectors -> any Hugging Face causal LM.

    lanes:
      - {name: obs,  kind: fm,     fm_ckpt: /path/ckpt_best.pt, projector: mlp}            # sciglot FoundationModel
      - {name: img,  kind: vision, modality: stamp, model_id: google/siglip2-base-patch16-224,
         transform: asinh_rgb, projector: mlp}                                              # pretrained vision tower
    llm: {model_id: allenai/OLMo-1B-0724-hf, dtype: bfloat16}     # or google/gemma-4-E2B (needs transformers 5)
    lora: {r: 16, alpha: 32, dropout: 0.05}           # optional (stage 2 / GRPO)

Each sample's input sequence is  [<bos>] [<lane start> lane tokens <lane end>]* + prompt (+ answer while training);
a lane is omitted for samples that do not show it, and a BOS token the tokenizer adds stays first. A `{lanes}`
placeholder in the prompt puts the lanes there instead, e.g. inside an instruction-tuned model's user turn:
    prompt: "<|turn>user\n{lanes}{question}<turn|>\n<|turn>model\n"        # Gemma 4 -it chat format Encoders are frozen by default; projectors, the lane marker
embeddings and (optionally) LoRA adapters train. Only trainable tensors are checkpointed (safetensors + json).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..model.fm import FoundationModel
from ..model.lora import apply_lora
from ..registry import IMAGE_TRANSFORMS


# ---------------------------------------------------------------- projectors
class OutNorm(nn.Module):
    """LayerNorm then a learned scalar gain initialised to the LM's token-embedding RMS, so projected tokens start at
    the scale the LM expects (unnormalised projectors can drift out of bf16 range under large learning rates)."""

    def __init__(self, d, scale: float = 1.0):
        super().__init__()
        self.ln = nn.LayerNorm(d, elementwise_affine=False)
        self.gain = nn.Parameter(torch.tensor(float(scale)))

    def forward(self, x):
        return self.ln(x) * self.gain


class MLPProjector(nn.Module):
    def __init__(self, d_in, d_out, hidden_mult: float = 2.0, out_scale: float = 1.0):
        super().__init__()
        h = int(d_out * hidden_mult)
        self.net = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, h), nn.GELU(), nn.Linear(h, d_out))
        self.out_norm = OutNorm(d_out, out_scale)

    def forward(self, x):
        return self.out_norm(self.net(x))


class ResamplerProjector(nn.Module):
    """K learned queries cross-attend to the encoder tokens (fixed, short prefix for long token sets)."""

    def __init__(self, d_in, d_out, n_queries: int = 32, n_layers: int = 2, n_heads: int = 8, out_scale: float = 1.0):
        super().__init__()
        self.q = nn.Parameter(torch.randn(n_queries, d_in) * 0.02)
        self.layers = nn.ModuleList([nn.MultiheadAttention(d_in, n_heads, batch_first=True) for _ in range(n_layers)])
        self.ffn = nn.ModuleList([nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, 4 * d_in), nn.GELU(), nn.Linear(4 * d_in, d_in))
                                  for _ in range(n_layers)])
        self.norm_kv = nn.LayerNorm(d_in)
        self.out = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d_out), OutNorm(d_out, out_scale))

    def forward(self, x):
        kv = self.norm_kv(x)
        q = self.q[None].expand(x.shape[0], -1, -1)
        for att, ffn in zip(self.layers, self.ffn):
            q = q + att(q, kv, kv, need_weights=False)[0]
            q = q + ffn(q)
        return self.out(q)


def build_projector(cfg: dict, d_in: int, d_out: int, out_scale: float = 1.0) -> nn.Module:
    kind = cfg.get("projector", "mlp")
    if kind == "mlp":
        return MLPProjector(d_in, d_out, cfg.get("hidden_mult", 2.0), out_scale)
    if kind == "resampler":
        return ResamplerProjector(d_in, d_out, cfg.get("n_queries", 32), cfg.get("n_layers", 2), cfg.get("n_heads", 8), out_scale)
    raise ValueError(f"unknown projector {kind}")


# ---------------------------------------------------------------- lanes
class FMLane(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.fm, _ = FoundationModel.load(cfg["fm_ckpt"])
        self.d_in = self.fm.cfg.d_model
        self.frozen = cfg.get("freeze_encoder", True)
        if self.frozen:
            self.fm.requires_grad_(False).eval()

    @property
    def modalities(self):
        return self.fm.mods

    def forward(self, batch: dict):
        if self.frozen:
            with torch.no_grad():
                return self.fm(batch)[0]
        return self.fm(batch)[0]


@IMAGE_TRANSFORMS.register("asinh_rgb")
def asinh_rgb(img: torch.Tensor, spec=None, scale: float = 1.0):
    """Generic: per-image robust asinh stretch of the first 3 channels (repeats/pads channels as needed) -> [0, 1]."""
    x = torch.nan_to_num(img.float(), nan=0.0)
    if x.shape[1] == 1:
        x = x.repeat(1, 3, 1, 1)
    elif x.shape[1] == 2:
        x = torch.cat([x, x[:, :1]], 1)
    x = x[:, :3]
    s = x.flatten(1).abs().quantile(0.99, dim=1).clamp_min(1e-12)[:, None, None, None] * scale
    y = torch.asinh(x / s * 10) / torch.asinh(torch.tensor(10.0))
    return y.clamp(0, 1)


@IMAGE_TRANSFORMS.register("identity_rgb")
def identity_rgb(img, spec=None):
    return img.float().clamp(0, 1)


class VisionLane(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        from transformers import AutoConfig, AutoModel
        self.cfg = cfg
        m = AutoModel.from_pretrained(cfg["model_id"], local_files_only=cfg.get("local_files_only", False))
        self.vision = getattr(m, "vision_model", m)
        vc = getattr(AutoConfig.from_pretrained(cfg["model_id"], local_files_only=cfg.get("local_files_only", False)),
                     "vision_config", None) or self.vision.config
        self.d_in = int(vc.hidden_size)
        self.size = int(cfg.get("image_size", getattr(vc, "image_size", 224)))
        self.register_buffer("mean", torch.tensor(cfg.get("mean", [0.5, 0.5, 0.5])).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(cfg.get("std", [0.5, 0.5, 0.5])).view(1, 3, 1, 1), persistent=False)
        self.transform = IMAGE_TRANSFORMS.get(cfg.get("transform", "asinh_rgb"))
        self.frozen = cfg.get("freeze_encoder", True)
        if self.frozen:
            self.vision.requires_grad_(False).eval()

    def forward(self, images: torch.Tensor):
        x = torch.nan_to_num(images.float(), nan=0.0, posinf=0.0, neginf=0.0)      # never feed non-finite pixels
        rgb = torch.nan_to_num(self.transform(x, None), nan=0.0).clamp(0, 1)
        rgb = F.interpolate(rgb, size=(self.size, self.size), mode="bilinear", align_corners=False)
        px = ((rgb - self.mean) / self.std).to(next(self.vision.parameters()).dtype)
        ctx = torch.no_grad() if self.frozen else torch.enable_grad()
        with ctx:
            return self.vision(pixel_values=px).last_hidden_state


class EmbeddingLane(nn.Module):
    """Tokens precomputed by an external encoder (e.g. a foundation model from another package, run once at ingest)
    and stored in the ArrayStore as one modality of shape [n_tokens, dim]; they go to the projector unchanged.

        - {name: calo, kind: embedding, modality: tokens, dim: 260, projector: mlp}

    Non-finite values become 0."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.d_in = int(cfg["dim"])
        self.frozen = True

    def forward(self, tokens: torch.Tensor):
        return torch.nan_to_num(tokens.float(), nan=0.0, posinf=0.0, neginf=0.0)


LANES = {"fm": FMLane, "vision": VisionLane, "embedding": EmbeddingLane}


def text_decoder(llm: nn.Module) -> nn.Module:
    """The causal LM's text decoder: `language_model` of multimodal checkpoints (Gemma 4 loads with its image and audio
    towers), else `model` (OLMo, Llama, ...), else the LM itself (e.g. GPT-2)."""
    base = getattr(llm, "model", None)
    for cand in (getattr(base, "language_model", None), base):
        if isinstance(cand, nn.Module) and hasattr(cand, "layers"):
            return cand
    return llm


def allow_generate_from_embeds(llm: nn.Module) -> None:
    """Let `llm.generate(inputs_embeds=...)` through on classes whose `prepare_inputs_for_generation` forwards
    `inputs_embeds` via **kwargs without naming it (Gemma 4 multimodal classes from transformers ~5.20 on).
    `generate` checks the parameter names literally and raises otherwise; the wrapper only adds the name."""
    import inspect

    orig = llm.prepare_inputs_for_generation
    sig = inspect.signature(orig)
    ps = list(sig.parameters.values())
    if "inputs_embeds" in sig.parameters or not any(p.kind is p.VAR_KEYWORD for p in ps):
        return

    def prepare_inputs_for_generation(*args, **kwargs):
        return orig(*args, **kwargs)

    emb = inspect.Parameter("inputs_embeds", inspect.Parameter.KEYWORD_ONLY, default=None)
    prepare_inputs_for_generation.__signature__ = sig.replace(parameters=ps[:-1] + [emb, ps[-1]])
    llm.prepare_inputs_for_generation = prepare_inputs_for_generation


# ---------------------------------------------------------------- the model
class VLM(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.cfg = cfg
        lc = cfg["llm"]
        dtype = getattr(torch, lc.get("dtype", "bfloat16"))
        lfo = lc.get("local_files_only", False)
        self.tok = AutoTokenizer.from_pretrained(lc.get("tokenizer_id", lc["model_id"]), local_files_only=lfo)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = {"attn_implementation": lc["attn_implementation"]} if lc.get("attn_implementation") else {}
        self.llm = AutoModelForCausalLM.from_pretrained(lc["model_id"], dtype=dtype, local_files_only=lfo, **kw)
        self.llm.requires_grad_(False)
        allow_generate_from_embeds(self.llm)
        # plain attributes, not submodules: these alias parts of self.llm (no duplicate state_dict entries)
        self.__dict__["decoder"] = text_decoder(self.llm)
        emb = self.llm.get_input_embeddings()
        ew = emb.weight
        d = ew.shape[1]
        # typical per-element scale of the LM's input tokens; Gemma multiplies embeddings by sqrt(d) in the lookup
        scale = float(torch.as_tensor(getattr(emb, "embed_scale", 1.0)).to(ew.dtype))
        rms = float(ew.detach().float().pow(2).mean().sqrt()) * scale
        # per-layer token embeddings (Gemma 4 E2B/E4B): looked up from token ids, so lane positions get the pad token's,
        # as Gemma does for its own image tokens (without them the LM would try to invert inputs_embeds over the vocab)
        self.__dict__["ple"] = self.decoder if getattr(self.decoder, "hidden_size_per_layer_input", 0) else None
        pad = getattr(getattr(self.decoder, "config", None), "pad_token_id", None)
        self.pad_id = int(pad if pad is not None else self.tok.pad_token_id if self.tok.pad_token_id is not None else 0)
        self.lanes = nn.ModuleDict({l["name"]: LANES[l["kind"]](l) for l in cfg["lanes"]})
        self.proj = nn.ModuleDict({l["name"]: build_projector(l, self.lanes[l["name"]].d_in, d, rms) for l in cfg["lanes"]})
        self.markers = nn.ParameterDict({l["name"]: nn.Parameter(torch.randn(2, d) * rms) for l in cfg["lanes"]})
        # LoRA wraps the text decoder only (never the image/audio towers a multimodal checkpoint brings along)
        self.n_lora = apply_lora(self.decoder, **cfg["lora"]) if cfg.get("lora") else 0
        tpl = cfg.get("prompt", "Question: {question}\nAnswer:")
        if "{lanes}" in tpl:                        # fixed text before the lanes (with BOS), then lanes, then the rest
            pre, self.prompt_tpl = tpl.split("{lanes}", 1)
            self.head_ids = self.tok(pre, add_special_tokens=True).input_ids
        else:
            self.prompt_tpl, self.head_ids = tpl, None
        # stop on the tokenizer's EOS and on the model's own end tokens (instruction-tuned models end a turn with
        # e.g. Gemma's <turn|>)
        gen_eos = getattr(getattr(self.llm, "generation_config", None), "eos_token_id", None)
        gen_eos = gen_eos if isinstance(gen_eos, list) else [gen_eos] if gen_eos is not None else []
        self.stop_ids = list(dict.fromkeys([i for i in [self.tok.eos_token_id, *gen_eos] if i is not None]))

    # ------------------------------------------------------------ helpers
    @property
    def device(self):
        return self.markers[next(iter(self.markers))].device

    def trainable_names(self) -> list[str]:
        return [n for n, p in self.named_parameters() if p.requires_grad]

    def set_trainable(self, projectors: bool = True, lora: bool = True, encoders: bool = False):
        for n, p in self.named_parameters():
            if n.startswith(("proj.", "markers.")):
                p.requires_grad = projectors
            elif ".lora_a." in n or ".lora_b." in n:
                p.requires_grad = lora
            elif n.startswith("lanes."):
                p.requires_grad = encoders and not getattr(self.lanes[n.split(".")[1]], "frozen", True)
            else:
                p.requires_grad = False

    def lane_tokens(self, batch: dict) -> dict:
        out = {}
        for name, lane in self.lanes.items():
            if name not in batch["lanes"]:
                continue
            out[name] = self.proj[name](lane(batch["lanes"][name]).float())      # projectors run in fp32
        return out

    def _sequences(self, batch: dict, with_answer: bool):
        """Per-sample input embeddings (L_i, d), labels (L_i,) (only when with_answer) and token ids (L_i,) with the pad
        id at lane positions (for per-layer token embeddings). A leading BOS stays first, ahead of the lanes."""
        emb = self.llm.get_input_embeddings()
        dt = emb.weight.dtype
        lanes = self.lane_tokens(batch)
        bos = self.tok.bos_token_id
        seqs, labs, tids = [], [], []
        B = len(batch["prompt_ids"])
        for i in range(B):
            ids = list(batch["prompt_ids"][i]) + (list(batch["answer_ids"][i]) if with_answer else [])
            if self.head_ids is not None:
                head = list(self.head_ids)
            else:
                head = ids[:1] if bos is not None and ids[:1] == [bos] else []
                ids = ids[len(head):]
            parts, tid = [], list(head)
            if head:
                parts.append(emb(torch.tensor(head, device=self.device, dtype=torch.long)))
            for name, toks in lanes.items():
                if batch["shown"][name][i]:
                    m = self.markers[name].to(dt)
                    parts += [m[:1], toks[i].to(dt), m[1:]]
                    tid += [self.pad_id] * (toks[i].shape[0] + 2)
            ids_t = torch.tensor(ids, device=self.device, dtype=torch.long)
            parts.append(emb(ids_t))
            tid += ids
            seqs.append(torch.cat(parts, 0))
            tids.append(tid)
            if with_answer:
                lab = torch.full((len(tid),), -100, dtype=torch.long, device=self.device)
                na = len(batch["answer_ids"][i])
                if na:
                    lab[-na:] = ids_t[-na:]                       # the answer is the last na tokens
                labs.append(lab)
        return seqs, labs, tids

    def _lm_extra(self, ids: torch.Tensor) -> dict:
        """Extra LM inputs for ids (B, L): per-layer token embeddings, for LMs that have them."""
        if self.ple is None:
            return {}
        with torch.no_grad():
            return {"per_layer_inputs": self.ple.get_per_layer_inputs(ids, None)}

    def _assemble(self, batch: dict, with_answer: bool):
        """-> inputs_embeds (B, L, d), attention_mask (B, L), labels (B, L), token ids (B, L); right-padded."""
        seqs, labs, tids = self._sequences(batch, with_answer)
        dt, B = seqs[0].dtype, len(seqs)
        L = max(s.shape[0] for s in seqs)
        m = int(self.cfg.get("pad_to_multiple", 64))     # regular GEMM shapes (an odd B*L hit an Intel-GPU page fault in LoRA training)
        if m > 1:
            L = -(-L // m) * m
        d = seqs[0].shape[1]
        x = torch.zeros(B, L, d, device=self.device, dtype=dt)
        att = torch.zeros(B, L, dtype=torch.long, device=self.device)
        lab = torch.full((B, L), -100, dtype=torch.long, device=self.device)
        ids = torch.full((B, L), self.pad_id, dtype=torch.long, device=self.device)
        for i, s in enumerate(seqs):
            n = s.shape[0]
            x[i, :n], att[i, :n] = s, 1
            ids[i, :n] = torch.tensor(tids[i], dtype=torch.long, device=self.device)
            if with_answer:
                lab[i, :n] = labs[i]
        return x, att, lab, ids

    def forward(self, batch: dict, mode: str = "loss"):
        """mode='loss': mean next-token loss on answer tokens; mode='logprobs': per-token log p(answer) and mask."""
        if mode == "logprobs":
            return self.token_logprobs(batch)
        x, att, lab, ids = self._assemble(batch, with_answer=True)
        out = self.llm(inputs_embeds=x, attention_mask=att, labels=lab, **self._lm_extra(ids))
        return out.loss

    def token_logprobs(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token log p(answer token) and mask (B, L) — used by GRPO."""
        x, att, lab, ids = self._assemble(batch, with_answer=True)
        logits = self.llm(inputs_embeds=x, attention_mask=att, **self._lm_extra(ids)).logits[:, :-1].float()
        tgt = lab[:, 1:]
        mask = tgt != -100
        lp = torch.log_softmax(logits, -1).gather(-1, tgt.clamp_min(0)[..., None])[..., 0]
        return lp * mask, mask

    @torch.no_grad()
    def generate(self, batch: dict, max_new_tokens: int = 64, **kw) -> list[str]:
        """Generation without any padding: samples are grouped by input length and each group runs unpadded.
        (Left padding + fully-masked rows can turn attention NaN on some backends; this sidesteps it entirely.)"""
        seqs, _, tids = self._sequences(batch, with_answer=False)
        groups: dict[int, list[int]] = {}
        for i, s in enumerate(seqs):
            groups.setdefault(s.shape[0], []).append(i)
        out: list[str] = [""] * len(seqs)
        for idx in groups.values():
            x = torch.stack([seqs[i] for i in idx])
            att = torch.ones(x.shape[:2], dtype=torch.long, device=x.device)
            extra = self._lm_extra(torch.tensor([tids[i] for i in idx], dtype=torch.long, device=x.device))
            ids = self.llm.generate(inputs_embeds=x, attention_mask=att, max_new_tokens=max_new_tokens,
                                    pad_token_id=self.tok.pad_token_id, eos_token_id=self.stop_ids, **extra, **kw)
            for i, o in zip(idx, ids):
                out[i] = self.tok.decode(o, skip_special_tokens=True).strip()
        return out

    def encode_text(self, questions: list[str], answers: list[str] | None = None):
        p = [self.tok(self.prompt_tpl.format(question=q), add_special_tokens=self.head_ids is None).input_ids
             for q in questions]
        if answers is None:
            return p, None
        eos = [self.tok.eos_token_id] if self.tok.eos_token_id is not None else []
        a = [self.tok(" " + s, add_special_tokens=False).input_ids + eos for s in answers]
        return p, a

    # ------------------------------------------------------------ io
    def save(self, out: str | Path, extra: dict | None = None):
        from safetensors.torch import save_file
        out = Path(out); out.mkdir(parents=True, exist_ok=True)
        keep = {n for n, _ in self.named_parameters() if n.startswith(("proj.", "markers.")) or ".lora_" in n}
        sd = {k: v.detach().contiguous().cpu() for k, v in self.state_dict().items() if k in keep}
        save_file(sd, str(out / "trainable.safetensors"))
        (out / "vlm_config.json").write_text(json.dumps({**self.cfg, **(extra or {})}, indent=1))

    @classmethod
    def load(cls, path: str | Path, overrides: dict | None = None, device=None):
        from safetensors.torch import load_file
        path = Path(path)
        cfg = json.loads((path / "vlm_config.json").read_text())
        cfg.update(overrides or {})
        m = cls(cfg)
        missing, unexpected = m.load_state_dict(load_file(str(path / "trainable.safetensors")), strict=False)
        if unexpected:
            raise RuntimeError(f"checkpoint tensors not in model: {unexpected[:5]}")
        # frozen LM / encoder weights are never saved, and LoRA may be new (align -> sft); projector and marker
        # tensors must all be present, or the model would silently run with freshly initialised pieces
        lost = [k for k in missing if k.startswith(("proj.", "markers."))]
        if lost:
            raise RuntimeError(f"{path}: checkpoint lacks {lost[:5]} (saved by an older sciglot? retrain this stage)")
        return m.to(device) if device else m
