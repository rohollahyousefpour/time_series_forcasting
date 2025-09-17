
"""
event_lag.py
------------
Detect rising events in differenced/z-scored series, pair events across stations,
and summarize the distribution of time lags.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import List

from preprocess import zscore_diff

def detect_events(dz: pd.Series, z_thresh: float = 1.0, min_separation: int = 3) -> List[pd.Timestamp]:
    """Return list of timestamps where dz crosses above threshold (rising edges).
    min_separation controls how close events can be (in steps) to avoid duplicates.
    """
    z = (dz - dz.mean()) / (dz.std(ddof=0) + 1e-12)
    above = z > z_thresh
    starts = []
    was = False
    last_idx = -10**9
    for i, (t, flag) in enumerate(above.items()):
        if flag and not was:
            if i - last_idx >= min_separation:
                starts.append(t)
                last_idx = i
            was = True
        elif not flag:
            was = False
    return starts

def event_lag_minutes(up: pd.Series, dn: pd.Series, freq_min: int, search_window_steps: int = 48, z_thresh: float = 1.0) -> pd.Series:
    """Compute event-based lags (in minutes) from upstream to downstream."""
    up_d = zscore_diff(up).dropna()
    dn_d = zscore_diff(dn).dropna()
    idx = up_d.index.intersection(dn_d.index)
    up_d = up_d.loc[idx]
    dn_d = dn_d.loc[idx]

    up_events = detect_events(up_d, z_thresh=z_thresh, min_separation=3)
    dn_events = detect_events(dn_d, z_thresh=z_thresh, min_separation=3)
    if len(up_events) == 0 or len(dn_events) == 0:
        return pd.Series([], dtype=float, name="lag_minutes")

    dn_ns = np.array([pd.Timestamp(t).value for t in dn_events])
    lags = []
    for tu in up_events:
        tu_ns = pd.Timestamp(tu).value
        ahead = dn_ns[dn_ns >= tu_ns]
        if ahead.size == 0:
            continue
        td_ns = ahead.min()
        dt_ns = td_ns - tu_ns
        steps = int(round(dt_ns / (freq_min*60*1e9)))
        if 0 <= steps <= search_window_steps:
            lags.append(steps * freq_min)
    return pd.Series(lags, name="lag_minutes")

def summarize_and_plot(label: str, lags_min: pd.Series, outdir: str) -> dict:
    """Save histogram and return summary stats for the event-based lags."""
    if lags_min is None or len(lags_min) == 0:
        png = f"{outdir}/event_dist_{label.replace('→','to').replace(' ','_')}.png"
        # save empty plot stating no events
        plt.figure(figsize=(8,4.5))
        plt.text(0.5, 0.5, "No events (adjust z_thresh)", ha="center", va="center")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(png, dpi=160)
        plt.close()
        return {
            "pair": label, "n_events": 0, "median_min": None,
            "IQR_min_low": None, "IQR_min_high": None,
            "min_min": None, "max_min": None, "plot": png
        }

    png = f"{outdir}/event_dist_{label.replace('→','to').replace(' ','_')}.png"
    plt.figure(figsize=(8,4.5))
    plt.hist(lags_min.values, bins=15)
    plt.xlabel("Lag (minutes)")
    plt.ylabel("Count")
    plt.title(f"Event-based lag distribution: {label}")
    plt.tight_layout()
    plt.savefig(png, dpi=160)
    plt.close()

    return {
        "pair": label,
        "n_events": int(len(lags_min)),
        "median_min": float(lags_min.median()),
        "IQR_min_low": float(lags_min.quantile(0.25)),
        "IQR_min_high": float(lags_min.quantile(0.75)),
        "min_min": float(lags_min.min()),
        "max_min": float(lags_min.max()),
        "plot": png
    }
