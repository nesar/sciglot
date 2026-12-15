"""Figures for docs/index.html made from run logs (metrics.jsonl, eval.json) and the scoring code. CPU, no model load.

    SCIGLOT_WORK=<work dir with supermock/{fm,vlm_align,vlm_sft,vlm_grpo}> python docs/make_page_figures.py

ColliderML logs are read from examples/colliderml_calo/runs (CALO_RUNS overrides). Figures that come from the example
notebooks (FM scatter, redshift bins, calorimeter event, tokens, probes) are copied from their executed outputs.
"""

import json
import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "img"
OUT.mkdir(parents=True, exist_ok=True)
SM = Path(os.environ.get("SCIGLOT_WORK", ROOT / "runs")) / "supermock"
CALO = Path(os.environ.get("CALO_RUNS", ROOT / "examples" / "colliderml_calo" / "runs"))

# page palette ("fog and brass")
PAPER, INK, DIM, FAINT, LINE = "#fdfcf9", "#26292e", "#5d6570", "#8b919b", "#d2cfc6"
BRASS, SLATE, GREEN, RUST = "#a96b0e", "#3f5f7f", "#1e8a5c", "#b4441c"
plt.rcParams.update({
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER, "font.size": 11,
    "axes.edgecolor": FAINT, "axes.labelcolor": INK, "xtick.color": DIM, "ytick.color": DIM, "text.color": INK,
    "axes.titlesize": 11.5, "axes.titleweight": "medium", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": LINE, "grid.linewidth": 0.6, "legend.frameon": False, "legend.fontsize": 10,
    "savefig.bbox": "tight", "savefig.dpi": 160, "lines.linewidth": 1.8})


def jsonl(p):
    return [json.loads(line) for line in open(p)] if Path(p).exists() else []


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


def label_end(ax, x, y, text, color, dy=0):
    ax.annotate(text, (x[-1], y[-1]), xytext=(4, dy), textcoords="offset points", color=color, fontsize=10, va="center")


def plain_log(ax):
    from matplotlib.ticker import FuncFormatter, LogLocator
    ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))


# ---------------------------------------------------------------- SuperMock FM pre-training
def fm_loss():
    m = jsonl(SM / "fm" / "metrics.jsonl")
    tr = [r for r in m if "l_sed" in r]
    va = [r for r in m if "val_loss" in r]
    if not tr:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.3), gridspec_kw={"width_ratios": [1.35, 1]})
    cols = {"sed": "#2f7d4f", "phot": "#6aa77f", "sfh": SLATE, "mah": "#6f8fb0", "mah_host": "#a7b9cc", "scalars": BRASS}
    s = np.array([r["step"] for r in tr])
    nudge = {"mah": 5, "sfh": -5}
    for k, c in cols.items():
        y = np.array([r[f"l_{k}"] for r in tr])
        ax[0].plot(s, y, color=c, lw=1.4)
        label_end(ax[0], s, y, k, c, nudge.get(k, 0))
    ax[0].set_yscale("log"); plain_log(ax[0]); ax[0].set_xlabel("step"); ax[0].set_ylabel("masked MSE (normalised units)")
    ax[0].set_title("training loss per modality (hidden entries only)")
    ax[0].set_xlim(0, s[-1] * 1.13)
    vs = np.array([r["step"] for r in va])
    for key, lab, c in (("val/observation/redshift/nmad_1pz", "SED + phot", BRASS), ("val/image_only/redshift/nmad_1pz", "cutout only", SLATE)):
        y = np.array([r[key] for r in va])
        ax[1].plot(vs, y, "o-", color=c, ms=4)
        label_end(ax[1], vs, y, lab, c)
    ax[1].set_yscale("log"); plain_log(ax[1]); ax[1].set_xlabel("step"); ax[1].set_ylabel("photo-z NMAD (val)")
    ax[1].set_title("validation: redshift from each preset"); ax[1].set_xlim(0, vs[-1] * 1.3)
    fig.tight_layout()
    save(fig, "fm_loss.png")


# ---------------------------------------------------------------- align + SFT curves
def sup_curves(runs, name, title):
    fig, ax = plt.subplots(figsize=(10.5, 3.0))
    off = 0
    for stage, c in zip(("vlm_align", "vlm_sft"), (BRASS, SLATE)):
        m = [r for r in jsonl(runs / stage / "metrics.jsonl") if "loss" in r and "reward" not in r]
        if not m:
            continue
        s = np.array([r["step"] for r in m]) + off
        y = np.array([r["loss"] for r in m])
        ax.plot(s, y, color=c, label=stage.replace("vlm_", ""))
        ax.axvspan(off, s[-1], color=c, alpha=0.06, lw=0)
        ax.text((off + s[-1]) / 2, 0.97, stage.replace("vlm_", "") + f" ({len(m) and m[-1]['step']} steps)", color=c,
                transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=10.5)
        off = s[-1]
    ax.set_yscale("log"); plain_log(ax); ax.set_xlabel("step (SFT continues from the last align checkpoint)")
    ax.set_ylabel("answer-token cross-entropy"); ax.set_title(title)
    fig.tight_layout()
    save(fig, name)


# ---------------------------------------------------------------- reward shape
def reward_shape():
    """reward = 0.2 * format + 0.8 * exp(-max(0, |p - t| - delta) / s) [/ (1 + t) for rel_1pz]: sciglot.text.scoring."""
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 2.9), sharey=True)
    cases = [("redshift, z = 0.50", "rel_1pz", 0.02, 0.0005, 0.5, np.linspace(-0.12, 0.12, 801), "z answered − z true"),
             ("log M*", "abs", 0.1, 0.005, 10.5, np.linspace(-0.5, 0.5, 801), "answered − true [dex]"),
             ("log sSFR", "abs", 0.2, 0.005, -10.0, np.linspace(-1.0, 1.0, 801), "answered − true [dex]")]
    for a, (title, kind, s, d, t, x, xl) in zip(ax, cases):
        err = np.maximum(0, np.abs(x) - d)
        err = err / (1 + abs(t)) if kind == "rel_1pz" else err
        r = 0.2 + 0.8 * np.exp(-err / s)
        a.plot(x, r, color=BRASS)
        a.axhline(0.2, color=FAINT, lw=1, ls="--")
        a.set_title(f"{title}   ({kind}, scale {s})"); a.set_xlabel(xl); a.set_ylim(0, 1.05)
    ax[0].set_ylabel("reward")
    ax[0].text(0.5, 0.1, "parsed but far off: 0.2;  not parsed: 0", transform=ax[0].transAxes, fontsize=9, color=DIM, ha="center")
    fig.tight_layout()
    save(fig, "reward_shape.png")


# ---------------------------------------------------------------- GRPO: one group, worked example
def grpo_example():
    from sciglot.text.scoring import reward
    from sciglot.text.tasks import TaskSet
    import yaml
    ts = TaskSet(yaml.safe_load(open(ROOT / "examples/supermock/tasks.yaml")), "galaxy")
    zt = 0.1557                                   # val galaxy 152547 (the first record of eval_obs.jsonl)
    z = [zt - 0.004, zt + 0.001, zt + 0.012, zt - 0.020, zt + 0.003, None, zt - 0.001, zt + 0.007]
    texts = [f"The redshift is z = {v:.3f}." if v is not None else "The redshift is roughly 0.2" for v in z]
    facts = {"redshift": zt}
    R = np.array([reward(ts.parse("redshift", t), facts, ts.tasks["redshift"], ts)[0] for t in texts])
    A = (R - R.mean()) / (R.std(ddof=1) + 1e-4)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.1))
    lab = [f"{v:.3f}" if v is not None else "unparsed" for v in z]
    x = np.arange(len(R))
    ax[0].bar(x, R, color=[BRASS if v is not None else RUST for v in z], width=0.65)
    ax[0].axhline(R.mean(), color=INK, lw=1, ls="--"); ax[0].text(5, R.mean() + 0.03, f"group mean {R.mean():.2f}", ha="center", fontsize=9.5)
    ax[0].set_xticks(x, lab, rotation=30, fontsize=9.5); ax[0].set_ylabel("reward r_j"); ax[0].set_ylim(0, 1.1)
    ax[0].set_title(f"8 sampled answers to one prompt (true z = {zt:.4f})")
    ax[1].bar(x, A, color=[GREEN if a > 0 else RUST for a in A], width=0.65)
    ax[1].axhline(0, color=INK, lw=0.8)
    ax[1].set_xticks(x, lab, rotation=30, fontsize=9.5); ax[1].set_ylabel("advantage A_j")
    ax[1].set_title("A_j = (r_j − mean r) / (std r + 1e-4)")
    for a in ax:
        a.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "grpo_example.png")


# ---------------------------------------------------------------- GRPO training log
def grpo_log(runs, name, title):
    m = jsonl(runs / "vlm_grpo" / "metrics.jsonl")
    if not m:
        return
    s = np.array([r["step"] for r in m])
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 2.9))
    ax[0].plot(s, [r["reward"] for r in m], "o-", ms=3, color=BRASS, label="reward")
    ax[0].plot(s, [r["accuracy"] for r in m], "o-", ms=3, color=SLATE, label="accuracy term")
    ax[0].plot(s, [r["format"] for r in m], color=GREEN, lw=1.2, label="format (parsed)")
    ax[0].set_ylim(0, 1.05); ax[0].legend(loc="lower left", fontsize=8.5, frameon=True, facecolor=PAPER, edgecolor="none", framealpha=0.9); ax[0].set_title("mean over 32 samples (rank 0)")
    ax[1].plot(s, [r["reward_std_group"] for r in m], "o-", ms=3, color=BRASS)
    ax[1].set_ylim(0, None); ax[1].set_title("reward std inside a group")
    ax[2].plot(s, [r["kl"] for r in m], "o-", ms=3, color=RUST)
    ax[2].set_yscale("log"); ax[2].set_title("KL(π ‖ π_ref), per token")
    for a in ax:
        a.set_xlabel("GRPO step")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11.5, color=DIM)
    fig.tight_layout()
    save(fig, name)


# ---------------------------------------------------------------- stage comparison (SuperMock)
def stage_compare():
    ev = {s: json.loads((SM / f"vlm_{s}" / "eval.json").read_text()) for s in ("align", "sft", "grpo")
          if (SM / f"vlm_{s}" / "eval.json").exists()}
    if len(ev) < 3:
        return
    rows = [("obs", "redshift/redshift/nmad_1pz", "z NMAD"), ("obs", "mstar/log_mstar_zobs/mae", "log M*"),
            ("obs", "sfr/log_ssfr/mae", "log sSFR"), ("obs", "halo/log_mhalo_now/mae", "log\nM_halo"),
            ("obs", "formation/lookback_t50/mae", "t50\nlookback"), ("obs", "central/log_mhost/mae", "log\nM_host"),
            ("image", "redshift/redshift/nmad_1pz", "z NMAD"), ("image", "mstar/log_mstar_zobs/mae", "log M*"),
            ("image", "morphology/bt/mae", "B/T"), ("image", "size/re_arcsec/mae", "r_e"),
            ("image", "colour/g_r/mae", "g − r"), ("image", "colour/mag_i/mae", "i mag")]
    fig, ax = plt.subplots(figsize=(10.5, 3.4))
    x = np.arange(len(rows))
    for s, c, mk in (("align", FAINT, "o"), ("sft", SLATE, "s"), ("grpo", BRASS, "D")):
        y = [ev[s][reg][k] / ev["align"][reg][k] for reg, k, _ in rows]
        ax.plot(x, y, mk, color=c, ms=7 if s != "align" else 5, label=s, ls="none")
    ax.axhline(1, color=FAINT, lw=1)
    ax.set_xticks(x, [lab for _, _, lab in rows], rotation=0, fontsize=9.5)
    ax.axvline(5.5, color=LINE, lw=1)
    ax.text(2.5, 1.12, "shown: SED + photometry", ha="center", color=DIM, fontsize=10)
    ax.text(8.5, 1.12, "shown: g/r/i cutout only", ha="center", color=DIM, fontsize=10)
    ax.set_ylim(0.2, 1.2); ax.set_ylabel("error / error after align")
    ax.legend(loc="lower left", ncol=3); ax.grid(axis="x", visible=False)
    ax.set_title("errors of parsed answers, 200 val galaxies per regime (lower is better)")
    fig.tight_layout()
    save(fig, "stage_compare.png")


if __name__ == "__main__":
    fm_loss()
    sup_curves(SM, "sm_vlm_curves.png", "SuperMock: align (projectors) then SFT (+ LoRA), 12 ranks × 16 prompts per step")
    reward_shape()
    grpo_example()
    grpo_log(SM, "sm_grpo_log.png", "SuperMock GRPO: 100 steps × 4 prompts × 8 samples per rank, 12 ranks")
    stage_compare()
    sup_curves(CALO, "calo_vlm_curves.png", "ColliderML: align then SFT, 1 rank × 16 prompts per step")
    grpo_log(CALO, "calo_grpo_log.png", "ColliderML GRPO: 100 steps × 4 prompts × 8 samples, 1 rank")
