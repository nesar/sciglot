"""Render the figures used by docs/index.html at slide size (large fonts). CPU is enough.

    SCIGLOT_WORK=<work dir with supermock/{store,fm}> python docs/make_figures.py

Needs the SuperMock store + FM (examples/supermock) and the hep_jets / lightcurves runs (examples/*/runs).
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("SCIGLOT_DEVICE", "cpu")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "img"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "examples" / "supermock"))

from sciglot import ArrayStore, FoundationModel, MaskingConfig  # noqa: E402
from sciglot.config import load_yaml  # noqa: E402
from sciglot.data.dataset import apply_preset, batch_from_store  # noqa: E402
from sciglot.data.normalize import Normalizer  # noqa: E402
from sciglot.registry import import_modules  # noqa: E402
from sciglot.train.evaluate import predict_rows  # noqa: E402

plt.rcParams.update({"font.size": 17, "axes.titlesize": 18, "axes.labelsize": 17, "xtick.labelsize": 15,
                     "ytick.labelsize": 15, "legend.fontsize": 15, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 110, "savefig.bbox": "tight"})
INK, COB, HOT = "#0b0f1a", "#1240e0", "#f2541b"
MODCOL = {"sed": "#2f7d4f", "phot": "#3f9a63", "sfh": "#0f8fa6", "mah": "#2aa6bd", "mah_host": "#66bfd0",
          "scalars": "#c48a00", "stamp": "#8a4fd8"}


def save(fig, name):
    fig.savefig(OUT / name, dpi=110)
    plt.close(fig)
    print("wrote", OUT / name)


# ------------------------------------------------------------------ SuperMock
os.chdir(ROOT)
PRE = load_yaml(ROOT / "examples/supermock/pretrain.yaml")
store = ArrayStore(PRE["store"])
import_modules(store.schema.plugins)
from supermock_plugin import supermock_lupton  # noqa: E402

norm = Normalizer(store.schema, store.stats)
names = store.schema.modalities["scalars"].names
fm, _ = FoundationModel.load(Path(PRE["out"]) / "ckpt_best.pt")
fm.eval()
rgb = lambda rows: supermock_lupton(torch.as_tensor(store.take("stamp", rows).astype(np.float32))).permute(0, 2, 3, 1).numpy()
lam = np.geomspace(0.09, 35, 500)
t_sfh = np.array(store.schema.meta["sfh_age_gyr"])
t_mah = np.array(store.schema.meta["mah_age_gyr"])
wl = np.array(store.schema.meta["phot_wl_um"])

# one record, every modality
r = int(store.ids_of("test")[123])
fig, ax = plt.subplots(1, 5, figsize=(24, 4), gridspec_kw={"width_ratios": [1.4, 1.2, 1, 1.1, 0.8]})
ax[0].plot(lam, store.take("sed", [r])[0], color=MODCOL["sed"], lw=1.6); ax[0].set_xscale("log")
ax[0].set_title("SED, 500 points"); ax[0].set_xlabel("wavelength [µm]"); ax[0].set_ylabel("log f$_\\nu$")
ax[1].plot(wl, store.take("phot", [r])[0], "o", ms=4, color=MODCOL["phot"]); ax[1].invert_yaxis()
ax[1].set_title("photometry, 118 bands"); ax[1].set_xlabel("wavelength [µm]"); ax[1].set_ylabel("AB mag")
ax[2].plot(t_sfh, store.take("sfh", [r])[0], color=MODCOL["sfh"], lw=1.6); ax[2].set_title("SFH"); ax[2].set_xlabel("age [Gyr]")
ax[3].plot(t_mah, store.take("mah", [r])[0], color=MODCOL["mah"], lw=1.6); ax[3].set_title("halo mass history (MAH)"); ax[3].set_xlabel("age [Gyr]")
ax[4].imshow(rgb([r])[0], origin="lower"); ax[4].axis("off"); ax[4].set_title("g/r/i cutout")
save(fig, "record.png")

# masking: hidden tokens for sampled training examples
mcfg = MaskingConfig(**{k: (tuple(v) if k == "token_mask" else v) for k, v in PRE["masking"].items()})
hide = fm.sample_hide(10, "cpu", mcfg, torch.Generator().manual_seed(3))
hide.pop("_features", None)
cols = []
for k in fm.mods:
    h = hide[k].numpy()
    c = np.array(matplotlib.colors.to_rgb(MODCOL.get(k, "#888888")))
    cols.append(np.where(h[..., None], np.array([0.9, 0.91, 0.94]), c))
img = np.concatenate(cols, 1)
fig, ax = plt.subplots(figsize=(22, 4.2))
ax.imshow(img, aspect="auto", interpolation="nearest")
x = 0
for k in fm.mods:
    n = fm.tok[k].n_tokens
    ax.text(x + n / 2, -0.9, f"{k}\n{n} tokens", ha="center", va="bottom", fontsize=15, linespacing=1.1)
    ax.axvline(x - 0.5, color="white", lw=3)
    x += n
ax.set_yticks(range(10), [f"example {i + 1}" for i in range(10)], fontsize=14); ax.set_xticks([])
ax.set_ylim(9.5, -2.6)
for s in ax.spines.values():
    s.set_visible(False)
save(fig, "masking.png")

# reconstructions: SED from the cutout alone, SFH and MAH from SED + photometry
test = store.ids_of("test")
rows = np.sort(np.random.default_rng(0).choice(test, 6000, replace=False))
mstar = store.take("scalars", rows)[:, names.index("log_mstar_zobs")]
pick = rows[np.argsort(mstar)[[2500, 4500, 5900]]]
Pi = predict_rows(fm, store, pick, "image_only")
Po = predict_rows(fm, store, pick, "observation")
fig, ax = plt.subplots(3, 3, figsize=(20, 12.5))
for c, rr in enumerate(pick):
    sc = store.take("scalars", [rr])[0]
    ins = ax[0, c].inset_axes([0.64, 0.04, 0.34, 0.42]); ins.imshow(rgb([rr])[0], origin="lower"); ins.axis("off")
    ax[0, c].plot(lam, store.take("sed", [rr])[0], color=INK, lw=1.3, label="truth")
    ax[0, c].plot(lam, Pi["sed"][c], color=HOT, lw=1.6, label="FM, shown the cutout only")
    ax[0, c].set_xscale("log"); ax[0, c].set_title(f"z = {sc[names.index('redshift')]:.2f}, log M* = {sc[names.index('log_mstar_zobs')]:.2f}")
    for row, k, t, lab in ((1, "sfh", t_sfh, "SFH"), (2, "mah", t_mah, "halo MAH")):
        tr = store.take(k, [rr])[0]
        ax[row, c].plot(t, tr, color=INK, lw=1.3, label="truth")
        ax[row, c].plot(t, np.where(np.isfinite(tr), Po[k][c], np.nan), color=COB, lw=2, label="FM, shown SED + photometry")
ax[0, 0].set_ylabel("SED  log f$_\\nu$"); ax[1, 0].set_ylabel("SFH"); ax[2, 0].set_ylabel("log M$_{halo}$")
for a in ax[0]:
    a.set_xlabel("wavelength [µm]")
for a in ax[2]:
    a.set_xlabel("age of the universe [Gyr]")
ax[0, 0].legend(loc="upper left"); ax[1, 0].legend(loc="upper left")
fig.tight_layout()
save(fig, "recon.png")

# cutouts of the galaxies in the Q&A slide
for rr in (3223, 199):
    fig, ax = plt.subplots(figsize=(3, 3)); ax.imshow(rgb([rr])[0], origin="lower"); ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1); fig.savefig(OUT / f"gal_{rr}.png", dpi=80); plt.close(fig)

# ------------------------------------------------------------------ jets
os.chdir(ROOT / "examples/hep_jets")
js = ArrayStore("runs/store")
for rr in (191,):
    q = js.take("parts", [rr])[0]; q = q[np.isfinite(q[:, 0])]
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.add_patch(plt.Circle((0, 0), 0.8, fill=False, ls="--", color="0.6"))
    ax.scatter(q[:, 1], q[:, 2], s=14 * 10 ** (q[:, 0] - 0.5), c=q[:, 0], cmap="viridis", edgecolor="k", lw=0.4)
    ax.set_xlim(-0.85, 0.85); ax.set_ylim(-0.85, 0.85); ax.set_aspect("equal")
    ax.set_xlabel("Δη"); ax.set_ylabel("Δφ")
    save(fig, f"jet_{rr}.png")

# ------------------------------------------------------------------ light curves
os.chdir(ROOT / "examples/lightcurves")
ls_ = ArrayStore("runs/store")
t = np.arange(200) * 0.5
for rr, c in ((195, "#2ca02c"),):
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(t, ls_.take("lc", [rr])[0], ".", ms=4, color=c); ax.invert_yaxis()
    ax.set_xlabel("time [d]"); ax.set_ylabel("Δmag (r)")
    save(fig, f"lc_{rr}.png")
