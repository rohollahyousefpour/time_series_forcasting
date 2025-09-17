"""
data_darts.py
--------------
- Load CSVs with auto-detected time/value columns
- Align by exact timestamp intersection (NO resampling)
- Optional small-gap interpolation
- Build Darts TimeSeries for target (flow) and past covariates (rain + rolling sums)
- Time-based train/val/test split
"""

from __future__ import annotations
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd
from darts import TimeSeries


# ---------- helpers to auto-detect columns ----------

def _auto_time_col(df: pd.DataFrame) -> str:
    for c in df.columns:
        lc = str(c).lower()
        if "time" in lc or "date" in lc or "datetime" in lc:
            return c
    # try parse
    for c in df.columns:
        try:
            p = pd.to_datetime(df[c], errors="coerce", dayfirst=True)
            if p.notna().mean() > 0.6:
                return c
        except Exception:
            pass
    return df.columns[0]


def _auto_value_col(df: pd.DataFrame, exclude: List[str]) -> str:
    candidates = []
    for c in df.columns:
        if c in exclude:
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().mean() > 0.5:
            candidates.append((c, s.notna().mean(), s.std(skipna=True)))
    if not candidates:
        # fallback to any non-excluded
        for c in df.columns:
            if c not in exclude:
                return c
    candidates.sort(key=lambda x: (x[1], x[2] if np.isfinite(x[2]) else -1), reverse=True)
    return candidates[0][0]


# ---------- load a single series ----------

def load_series(path: str, time_col: Optional[str], value_col: Optional[str]) -> pd.Series:
    df = pd.read_csv(path)
    if not time_col or time_col == "auto":
        time_col = _auto_time_col(df)
    if not value_col or value_col == "auto":
        value_col = _auto_value_col(df, exclude=[time_col])
    idx = pd.to_datetime(df[time_col], errors="coerce", dayfirst=True)
    vals = pd.to_numeric(df[value_col], errors="coerce")
    s = pd.Series(vals.values, index=idx).sort_index()
    s = s[~s.index.duplicated(keep="first")].dropna()
    return s.rename(path)


# ---------- align by intersection (no resample) ----------

def align_by_intersection(series_map: Dict[str, pd.Series], interpolate=True, limit=4, method="time") -> pd.DataFrame:
    idx = None
    for s in series_map.values():
        idx = s.index if idx is None else idx.intersection(s.index)
    if idx is None or len(idx) == 0:
        raise ValueError("No overlapping timestamps between input series.")
    idx = idx.sort_values()
    cols = []
    for name, s in series_map.items():
        cols.append(s.reindex(idx).rename(name))
    df = pd.concat(cols, axis=1)
    if interpolate and len(df) > 0:
        try:
            df = df.interpolate(method=method, limit=limit)
        except Exception:
            df = df.interpolate(limit=limit)
    return df


# ---------- feature engineering ----------

def add_covariates(df: pd.DataFrame, rain_col: str, roll_windows: List[int]) -> pd.DataFrame:
    """
    Build extra covariate columns (e.g., rolling rainfall sums).
    NOTE: We do NOT add flow lags as separate series here; Darts models naturally use target history.
    """
    out = df.copy()
    for w in roll_windows:
        out[f"{rain_col}_rollsum{w}"] = out[rain_col].rolling(w, min_periods=max(1, w//2)).sum()
    return out


# ---------- build Darts TimeSeries ----------

def to_darts_series(df: pd.DataFrame, target_col: str, covar_cols: List[str]) -> Tuple[TimeSeries, TimeSeries]:
    """
    Convert to Darts TimeSeries:
      - target series (flow)
      - multivariate past_covariates (rain + roll sums)
    """
    # target
    ts_y = TimeSeries.from_dataframe(
        df.reset_index().rename(columns={"index": "time"}) if isinstance(df.index, pd.DatetimeIndex) else df,
        time_col=df.index.name or "time",
        value_cols=target_col,
        fill_missing_dates=False
    )

    # covariates (may be multivariate)
    ts_x = TimeSeries.from_dataframe(
        df.reset_index().rename(columns={"index": "time"}) if isinstance(df.index, pd.DatetimeIndex) else df,
        time_col=df.index.name or "time",
        value_cols=covar_cols,
        fill_missing_dates=False
    )
    return ts_y, ts_x


# ---------- time-based split ----------

def split_train_val_test(df: pd.DataFrame, val_ratio: float, test_ratio: float) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n = len(df)
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)
    n_train = n - n_val - n_test
    if n_train <= 0 or n_val <= 0 or n_test <= 0:
        raise ValueError("Not enough data for requested splits.")
    return df.iloc[:n_train], df.iloc[n_train:n_train+n_val], df.iloc[n_train+n_val:]
