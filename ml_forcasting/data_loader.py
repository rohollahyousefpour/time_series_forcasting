"""
data_loader.py
--------------
- CSV loading with auto-detection of time/value columns
- Intersection alignment (no resampling)
- Feature engineering: flow lags, rain lags, rolling rainfall sums
- Time-based train/val/test split
"""

from __future__ import annotations
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd


# ---------- Auto-detect helpers ----------

def auto_detect_time_col(df: pd.DataFrame) -> str:
    """Pick a likely datetime column based on name or parse success."""
    for c in df.columns:
        lc = str(c).lower()
        if "time" in lc or "date" in lc or "datetime" in lc:
            return c
    for c in df.columns:
        try:
            parsed = pd.to_datetime(df[c], errors="coerce", dayfirst=True)
            if parsed.notna().mean() > 0.6:
                return c
        except Exception:
            pass
    return df.columns[0]


def auto_detect_value_col(df: pd.DataFrame, exclude: List[str]) -> str:
    """Choose a numeric-like column (most complete + highest variance)."""
    candidates = []
    for c in df.columns:
        if c in exclude:
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().mean() > 0.5:
            candidates.append((c, s.notna().mean(), s.std(skipna=True)))
    if not candidates:
        # Fallback to the first non-excluded column
        for c in df.columns:
            if c not in exclude:
                return c
    candidates.sort(key=lambda x: (x[1], x[2] if np.isfinite(x[2]) else -1), reverse=True)
    return candidates[0][0]


# ---------- Load a single series ----------

def load_series(path: str, time_col: Optional[str], value_col: Optional[str]) -> pd.Series:
    """Load a timeseries from CSV, return as Series with DateTimeIndex."""
    df = pd.read_csv(path)
    if time_col is None or time_col == "auto":
        time_col = auto_detect_time_col(df)
    if value_col is None or value_col == "auto":
        value_col = auto_detect_value_col(df, exclude=[time_col])
    dt = pd.to_datetime(df[time_col], errors="coerce", dayfirst=True)
    vals = pd.to_numeric(df[value_col], errors="coerce")
    s = pd.Series(vals.values, index=dt).sort_index()
    s = s[~s.index.duplicated(keep="first")].dropna()
    return s.rename(path)


# ---------- Intersection alignment ----------

def align_by_intersection(
    series_map: Dict[str, pd.Series],
    interpolate: bool = True,
    limit: int = 4,
    method: str = "time",
) -> pd.DataFrame:
    """
    Align multiple series on their exact common timestamps (NO resampling).
    Optionally interpolate small gaps; DO NOT drop remaining NaNs.
    """
    idx = None
    for s in series_map.values():
        idx = s.index if idx is None else idx.intersection(s.index)
    if idx is None or len(idx) == 0:
        raise ValueError("No overlapping timestamps between input series.")
    idx = idx.sort_values()

    cols = [s.reindex(idx).rename(name) for name, s in series_map.items()]
    df = pd.concat(cols, axis=1)

    if interpolate and len(df) > 0:
        try:
            df = df.interpolate(method=method, limit=limit)
        except Exception:
            df = df.interpolate(limit=limit)
    return df


# ---------- Feature engineering ----------

def add_features(
    df: pd.DataFrame,
    flow_col: str,
    rain_col: str,
    flow_lags: List[int],
    rain_lags: List[int],
    rain_rolls: List[int],
) -> pd.DataFrame:
    """Create lag features and rolling-sum rainfall features."""
    out = df.copy()

    # Past flow lags (autoregression)
    for k in flow_lags:
        out[f"{flow_col}_lag{k}"] = out[flow_col].shift(k)

    # Rain lags
    for k in rain_lags:
        out[f"{rain_col}_lag{k}"] = out[rain_col].shift(k)

    # Rolling rainfall sums (accumulated rainfall windows)
    for w in rain_rolls:
        out[f"{rain_col}_rollsum{w}"] = out[rain_col].rolling(
            w, min_periods=max(1, w // 2)
        ).sum()

    return out


# ---------- Time-based split ----------

def train_val_test_split(
    df: pd.DataFrame, val_ratio: float, test_ratio: float
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by time order: [train | val | test]."""
    n = len(df)
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)
    n_train = n - n_val - n_test
    if n_train <= 0 or n_val <= 0 or n_test <= 0:
        raise ValueError("Not enough data given the requested splits.")
    return df.iloc[:n_train], df.iloc[n_train : n_train + n_val], df.iloc[n_train + n_val :]
