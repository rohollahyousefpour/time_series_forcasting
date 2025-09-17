
"""
ccf_analysis.py
---------------
Compute prewhitened cross-correlation between upstream/downstream pairs and save plots & CSV.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import Tuple, Dict

from preprocess import zscore_diff, prewhiten_ar1

def xcorr_with_ci(a: pd.Series, b: pd.Series, max_lag: int) -> Tuple[np.ndarray, np.ndarray, float, int]:
    """Return (lags, ccf_vals, approx_CI, N_used).
    CI is ±1.96/sqrt(N) under the white-noise approximation.
    """
    a = a.dropna()
    b = b.dropna()
    idx = a.index.intersection(b.index)
    a = a.loc[idx].values
    b = b.loc[idx].values
    a = (a - a.mean()) / (a.std() + 1e-12)
    b = (b - b.mean()) / (b.std() + 1e-12)
    lags = np.arange(-max_lag, max_lag+1)
    c = np.empty_like(lags, dtype=float)
    for i, k in enumerate(lags):
        if k < 0:
            aa = a[-k:]
            bb = b[:len(b)+k]
        elif k > 0:
            aa = a[:len(a)-k]
            bb = b[k:]
        else:
            aa = a
            bb = b
        c[i] = np.corrcoef(aa, bb)[0,1] if len(aa) >= 5 else np.nan
    N = len(idx)
    ci = 1.96 / np.sqrt(max(N, 1))
    return lags, c, ci, N

def prep_for_ccf(x: pd.Series) -> pd.Series:
    """Diff+zscore then AR(1) prewhiten for pragmatic CCF estimation."""
    zx = zscore_diff(x)
    ew = prewhiten_ar1(zx)
    return ew.dropna()

def compute_ccf_pair(a: pd.Series, b: pd.Series, label: str, freq_min: int, max_lag_steps: int, outdir: str) -> Dict:
    """Compute CCF for one pair and save a plot to PNG. Returns a summary dict."""
    a_pw = prep_for_ccf(a)
    b_pw = prep_for_ccf(b)
    idx = a_pw.index.intersection(b_pw.index)
    a_pw = a_pw.loc[idx]
    b_pw = b_pw.loc[idx]
    lags, ccf_vals, ci, N = xcorr_with_ci(a_pw, b_pw, max_lag_steps)
    best_idx = int(np.nanargmax(ccf_vals))
    best_lag_steps = int(lags[best_idx])
    best_minutes = best_lag_steps * freq_min

    # Plot
    x_hours = lags * (freq_min/60.0)
    plt.figure(figsize=(8,4.5))
    markerline, stemlines, baseline = plt.stem(x_hours, ccf_vals, basefmt=" ")
    plt.axhline(ci, linestyle="--")
    plt.axhline(-ci, linestyle="--")
    plt.axhline(0, linewidth=1)
    plt.xlabel("Lag (hours)  [positive = downstream lags upstream]")
    plt.ylabel("CCF")
    plt.title(f"Prewhitened CCF: {label}")
    plt.tight_layout()
    png_path = f"{outdir}/ccf_{label.replace('→','to').replace(' ','_')}.png"
    plt.savefig(png_path, dpi=160)
    plt.close()

    return {
        "pair": label,
        "best_lag_steps": best_lag_steps,
        "best_lag_minutes": best_minutes,
        "best_lag_hours": best_minutes/60.0,
        "ccf_at_best": float(ccf_vals[best_idx]),
        "ci_approx": float(ci),
        "N_used": int(N),
        "plot": png_path
    }
