"""Metrics, registered by name so configs can pick them (``metric: nmad_1pz``)."""

from __future__ import annotations

import numpy as np

from ..registry import METRICS


def _ok(p, t):
    p, t = np.asarray(p, float), np.asarray(t, float)
    k = np.isfinite(p) & np.isfinite(t)
    return p[k], t[k]


@METRICS.register("mae")
def mae(p, t):
    p, t = _ok(p, t); return float(np.mean(np.abs(p - t))) if len(p) else float("nan")


@METRICS.register("rmse")
def rmse(p, t):
    p, t = _ok(p, t); return float(np.sqrt(np.mean((p - t) ** 2))) if len(p) else float("nan")


@METRICS.register("bias")
def bias(p, t):
    p, t = _ok(p, t); return float(np.median(p - t)) if len(p) else float("nan")


@METRICS.register("nmad_1pz")
def nmad_1pz(p, t):
    """Photo-z style: 1.4826 * MAD of (p - t) / (1 + t)."""
    p, t = _ok(p, t)
    if not len(p):
        return float("nan")
    d = (p - t) / (1 + t)
    return float(1.4826 * np.median(np.abs(d - np.median(d))))


@METRICS.register("outlier_1pz")
def outlier_1pz(p, t, thr=0.15):
    p, t = _ok(p, t); return float(np.mean(np.abs(p - t) / (1 + t) > thr)) if len(p) else float("nan")


@METRICS.register("rel")
def rel(p, t):
    p, t = _ok(p, t); return float(np.median(np.abs(p - t) / np.maximum(np.abs(t), 1e-12))) if len(p) else float("nan")


@METRICS.register("acc")
def acc(p, t):
    p, t = np.asarray(p), np.asarray(t)
    k = (t >= 0) if np.issubdtype(t.dtype, np.integer) else np.isfinite(t.astype(float))
    return float(np.mean(p[k] == t[k])) if k.any() else float("nan")


@METRICS.register("acc_threshold")
def acc_threshold(p, t, thr=0.5):
    p, t = _ok(p, t); return float(np.mean((p > thr) == (t > thr))) if len(p) else float("nan")
