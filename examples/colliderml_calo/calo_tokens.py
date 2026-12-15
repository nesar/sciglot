"""ColliderML calorimeter events -> fixed-size token sets for a sciglot `embedding` lane, using a pretrained
backbone of the ssl_hep_np package (its Aurora port, ssl_henp_aurora, installs under the same name). Used by
embed.py (whole dataset, offline) and by deploy.py / the deployment notebook (one new event, online).

One event (N hits, [E GeV, x, y, z mm], 10k-80k hits) becomes N_TOKENS = 1 + N_REGIONS tokens of TOKEN_DIM values:

    token 0      [h, log10 E_total, 0, 0, 0, 0]                    h: the backbone's pooled event vector (256)
    token 1..63  [mean hit feature of region, log10 E_region, r, eta, cos phi, sin phi]

Regions: N_REGIONS centres by farthest-point sampling over the hit positions, every hit joins its nearest centre
(a Voronoi partition of the event, so every hit contributes); the per-hit backbone features are averaged per region,
and (r [m], eta, phi) is the energy-weighted centroid. Regions are ordered by energy, highest first.
"""

from __future__ import annotations

import numpy as np
import torch

from ssl_hep_np.data.dataset import DETECTOR_GROUPS, normalize_hits
from ssl_hep_np.methods import build_method
from ssl_hep_np.utils.configs import run_cfg_from_dict
from ssl_hep_np.utils.graph_ops import fps_plain, knn_plain

N_REGIONS = 63
N_TOKENS = 1 + N_REGIONS
GEOM = 5                                    # log10 E, r, eta, cos phi, sin phi
FACTS = ["n_hits", "e_total", "ecal_frac", "barrel_frac"]
BARREL = {"colliderml": (10, 13)}           # detector codes of the ECAL and HCAL barrels


def load_backbone(ckpt: str, device):
    """The pretrained ssl_hep_np method (backbone + heads) of a train.py checkpoint, in eval mode, and its run cfg."""
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = run_cfg_from_dict(ck["hyper_parameters"]["run_cfg"])
    method = build_method(cfg)
    method.load_state_dict(ck["state_dict"])
    return method.to(device).eval(), cfg


def token_dim(method) -> int:
    return method.backbone.out_dim + GEOM


def event_facts(e: np.ndarray, det: np.ndarray, source: str = "colliderml") -> dict:
    """Facts the questions ask about, from the raw hits of one event: energies e (GeV), detector codes det."""
    tot = float(e.sum())
    ecal = np.isin(det, DETECTOR_GROUPS[source]["ecal"])
    barrel = np.isin(det, BARREL.get(source, ()))
    return {"n_hits": float(len(e)), "e_total": tot,
            "ecal_frac": float(e[ecal].sum() / tot) if tot > 0 else np.nan,
            "barrel_frac": float(e[barrel].sum() / tot) if tot > 0 else np.nan}


@torch.no_grad()
def encode(method, events: list[np.ndarray], source: str = "colliderml") -> np.ndarray:
    """events: list of (N_i, 4) float arrays [E GeV, x, y, z mm]. Returns (len(events), N_TOKENS, token_dim) float32."""
    dev = method.device
    raw = [torch.as_tensor(np.asarray(ev, np.float32)) for ev in events]
    x = torch.cat([normalize_hits(r, source) if method.cfg.normalize else r for r in raw]).to(dev)
    batch = torch.repeat_interleave(torch.arange(len(raw)), torch.tensor([len(r) for r in raw])).to(dev)
    with method.autocast():
        hits, h = method.backbone(x, batch)
    hits, h = hits.float(), h.float()
    out = np.full((len(raw), N_TOKENS, token_dim(method)), np.nan, np.float32)
    start = 0
    for i, r in enumerate(raw):
        n = len(r)
        f, pos, ev = hits[start:start + n], r[:, 1:].to(dev) / 1000.0, r[:, 0].to(dev)
        start += n
        k = min(N_REGIONS, n)
        centre = fps_plain(pos, None, ratio=(k - 0.5) / n, random_start=False)[:k]
        region = knn_plain(pos[centre], pos, 1)[1]                      # nearest centre of every hit
        cnt = torch.bincount(region, minlength=k).clamp_min(1).float()
        feat = torch.zeros(k, f.shape[1], device=dev).index_add_(0, region, f) / cnt[:, None]
        e_reg = torch.zeros(k, device=dev).index_add_(0, region, ev)
        w = ev.clamp_min(0)[:, None]
        cen = torch.zeros(k, 3, device=dev).index_add_(0, region, pos * w) / e_reg.clamp_min(1e-9)[:, None]
        rr = torch.hypot(cen[:, 0], cen[:, 1])
        eta = torch.asinh(cen[:, 2] / rr.clamp_min(1e-6))
        phi = torch.atan2(cen[:, 1], cen[:, 0])
        geo = torch.stack([torch.log10(e_reg.clamp_min(1e-6)), rr, eta, phi.cos(), phi.sin()], 1)
        order = torch.argsort(e_reg, descending=True)
        out[i, 1:1 + k] = torch.cat([feat, geo], 1)[order].cpu().numpy()
        out[i, 0, :f.shape[1]] = h[i].cpu().numpy()
        out[i, 0, f.shape[1]:] = [np.log10(max(float(ev.sum()), 1e-6)), 0, 0, 0, 0]
    return out
