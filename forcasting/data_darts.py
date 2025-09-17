"""
data_darts.py
--------------
- Load CSVs with auto-detected time/value columns
- Align by exact timestamp intersection (NO resampling)
- Optional small-gap interpolation
- Regularize timestamps to a strict grid before Darts (snap + full reindex)
- Build Darts TimeSeries (target + past covariates) from the regularized data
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

def align_by_intersection(series_map: Dict[str, pd.Series],
                          interpolate: bool = True,
                          limit: int = 4,
                          method: str = "time") -> pd.DataFrame:
    """
    Align multiple series on their exact common timestamps (no resampling).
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

    df = df.sort_index()
    df.index.name = "time"
    return df


# ---------- regularize to a strict grid ----------

# ---------- regularize to a strict grid ----------
def regularize_to_freq(
    df: pd.DataFrame,
    freq: str = "15min",
    snap_tolerance: str | None = "8min",
) -> pd.DataFrame:
    """
    Snap timestamps to the nearest grid (freq), drop rows that are farther than
    snap_tolerance from their rounded tick, deduplicate, and reindex to a full
    regular range. Returns a DataFrame whose DateTimeIndex is strictly regular.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("regularize_to_freq expects a DataTimeIndex.")

    # --- parse freq / tolerance robustly ---
    try:
        freq_td = pd.to_timedelta(freq)
    except Exception as e:
        raise ValueError(f"Could not parse freq='{freq}' as timedelta") from e

    if snap_tolerance is None:
        tol_td = freq_td / 2
    else:
        try:
            tol_td = pd.to_timedelta(snap_tolerance)
        except Exception as e:
            raise ValueError(f"Could not parse snap_tolerance='{snap_tolerance}'") from e

    if tol_td > freq_td:
        raise ValueError(f"snap_tolerance ({tol_td}) must be <= freq ({freq_td}).")

    out = df.copy()

    # --- remove tz & sort ---
    idx = out.index
    if getattr(idx, "tz", None) is not None:
        try:
            idx = idx.tz_convert(None)
        except Exception:
            idx = idx.tz_localize(None)
    out.index = idx
    out = out.sort_index()

    if out.empty:
        raise ValueError("No rows to regularize (empty DataFrame).")

    # --- round to nearest tick ---
    rounded = out.index.round(freq)

    # --- compute absolute deviation from rounded tick; make sure index matches out.index ---
    # IMPORTANT: build Series with explicit index to avoid unalignable mask
    delta = pd.Series((rounded - out.index), index=out.index).abs()

    # --- build mask on the SAME index as out ---
    keep = delta <= tol_td
    kept = int(keep.sum())
    dropped = int((~keep).sum())

    if kept == 0:
        raise ValueError(
            "After snapping, no timestamps were within tolerance. "
            f"Try increasing --snap_tolerance (currently {tol_td}) or verify --ts_freq."
        )

    # --- filter using the aligned boolean mask ---
    out = out.loc[keep].copy()
    rounded_kept = rounded[keep]

    # --- apply rounded stamps & drop duplicates caused by collisions after rounding ---
    out.index = rounded_kept
    before_dups = len(out)
    out = out[~out.index.duplicated(keep="first")]
    deduped = before_dups - len(out)

    # --- build full regular grid and reindex (introduces NaNs for true gaps) ---
    full_idx = pd.date_range(start=out.index.min(), end=out.index.max(), freq=freq)
    out = out.reindex(full_idx)
    out.index.name = "time"

    # (Optional) small debug print — comment out if you prefer silence
    # print(f"[regularize_to_freq] kept={kept}, dropped_offgrid={dropped}, deduped_after_round={deduped}, "
    #       f"final_len={len(out)}, freq={freq}, tol={tol_td}")

    return out



# ---------- feature engineering: covariates ----------

def add_covariates(df: pd.DataFrame, rain_col: str, roll_windows: List[int]) -> pd.DataFrame:
    """
    Add covariate columns derived from rainfall:
      - rolling rainfall sums over windows given in `roll_windows` (in steps)
    NOTE: We do NOT add flow lags here; Darts models consume target history internally.
    """
    out = df.copy()
    for w in roll_windows:
        out[f"{rain_col}_rollsum{w}"] = out[rain_col].rolling(
            w, min_periods=max(1, w // 2)
        ).sum()
    return out


# ---------- build Darts TimeSeries (no filling here) ----------

def to_darts_series(
    df: pd.DataFrame,
    target_col: str,
    covar_cols: List[str],
    freq: str = "15min",
) -> Tuple[TimeSeries, TimeSeries]:
    """
    Build Darts TimeSeries from a DataFrame that has already been regularized to `freq`.
    We do NOT ask Darts to fill; the index is already perfectly regular.
    """
    df2 = df.sort_index()
    df2.index.name = "time"
    frame = df2.reset_index()

    ts_y = TimeSeries.from_dataframe(
        frame,
        time_col="time",
        value_cols=target_col,
        fill_missing_dates=False,  # already regularized
        freq=freq,
    )
    ts_x = TimeSeries.from_dataframe(
        frame,
        time_col="time",
        value_cols=covar_cols,
        fill_missing_dates=False,  # already regularized
        freq=freq,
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
