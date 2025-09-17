
"""
arx_model.py
------------
Simple ARX (AutoRegressive with eXogenous input) using OLS on lagged design matrix,
and an impulse response defined by lagged exogenous coefficients.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict

def build_lagged_matrix(y: pd.Series, x: pd.Series, Kx: int = 24, Ky: int = 6):
    """Construct design matrix with exogenous lags x_lag{k} and AR lags y_lag{k}."""
    idx = y.index.intersection(x.index)
    y = y.loc[idx]
    x = x.loc[idx]
    data = {}
    for k in range(0, Kx+1):
        data[f"x_lag{k}"] = x.shift(k)
    for k in range(1, Ky+1):
        data[f"y_lag{k}"] = y.shift(k)
    X = pd.DataFrame(data, index=idx).dropna()
    y_aligned = y.loc[X.index]
    return y_aligned, X

def fit_arx_and_get_ir(y: pd.Series, x: pd.Series, Kx: int = 24, Ky: int = 6) -> Dict:
    """Fit ARX via OLS and return impulse response and best lag index for exogenous input."""
    y0, X = build_lagged_matrix(y, x, Kx=Kx, Ky=Ky)
    X_mat = X.values
    y_vec = y0.values
    X_int = np.concatenate([np.ones((X_mat.shape[0],1)), X_mat], axis=1)
    beta = np.linalg.pinv(X_int.T @ X_int) @ (X_int.T @ y_vec)
    intercept = beta[0]
    coefs = beta[1:]
    coef_series = pd.Series(coefs, index=X.columns)
    ir = [coef_series.get(f"x_lag{k}", 0.0) for k in range(0, Kx+1)]
    best_lag = int(np.nanargmax(ir))
    return {"intercept": float(intercept), "coefs": coef_series, "impulse_response": np.array(ir), "best_lag_steps": best_lag}

def plot_ir(label: str, ir: np.ndarray, freq_min: int, outdir: str) -> str:
    """Plot impulse response vs lag (hours) and save PNG; returns path."""
    lags = np.arange(0, len(ir))
    plt.figure(figsize=(8,4.5))
    markerline, stemlines, baseline = plt.stem(lags * (freq_min/60.0), ir, basefmt=" ")
    plt.xlabel("Lag (hours)")
    plt.ylabel("Impulse response (ARX)")
    plt.title(f"ARX impulse response: {label}")
    plt.tight_layout()
    path = f"{outdir}/arx_ir_{label.replace('→','to').replace(' ','_')}.png"
    plt.savefig(path, dpi=160)
    plt.close()
    return path
