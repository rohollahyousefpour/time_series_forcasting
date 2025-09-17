
"""
preprocess.py
-------------
Resampling/alignment and basic time-series transforms used by the analyses.

New in this version:
- `align_by_intersection(...)`: align multiple Series on the *exact* common timestamps
  without resampling. It does **not** drop rows after alignment; instead, it optionally
  interpolates small gaps (configurable) and returns the DataFrame as-is so downstream
  methods can decide how to handle any remaining NaNs.
- `load_and_align_by_intersection(...)`: small convenience wrapper that loads three
  station files and returns an aligned DataFrame by intersection.
"""

from __future__ import annotations
import pandas as pd
from typing import Dict, Callable, Optional

# -------------------------------
# Resample-based alignment (old)
# -------------------------------
def align_to_grid(series_map: Dict[str, pd.Series], freq: str = "15T", interp_limit_steps: int = 4) -> pd.DataFrame:
    """Resample all series to a common grid (e.g., 15 minutes) and merge.
    Interpolates small gaps and DROPs any rows that still have NaNs at the end.

    Parameters
    ----------
    series_map : dict
        Mapping from column name -> pandas Series (DateTimeIndex).
    freq : str
        Pandas offset alias for resampling (default: '15T').
    interp_limit_steps : int
        Max number of consecutive steps to interpolate across.

    Returns
    -------
    DataFrame
        Columns follow the insertion order of `series_map`.
    """
    resampled = []
    for name, s in series_map.items():
        sr = s.resample(freq).mean()
        resampled.append(sr.rename(name))
    df = pd.concat(resampled, axis=1)
    # small-gap interpolation (linear by index order)
    df = df.interpolate(limit=interp_limit_steps)
    # in grid mode, we drop rows that still have NaNs to keep analyses simple
    df = df.dropna(how="any")
    return df

# --------------------------------------------
# Intersection-based alignment (no resampling)
# --------------------------------------------
def align_by_intersection(
    series_map: Dict[str, pd.Series],
    interp_limit_steps: int = 4,
    interpolate: bool = True,
    method: str = "time",
) -> pd.DataFrame:
    """Align series by the exact *intersection* of their timestamps (no resampling).

    - Does NOT drop rows after alignment;
    - Optionally interpolates small gaps up to `interp_limit_steps` using the chosen method;
    - Leaves any remaining NaNs for downstream analyses to handle as they see fit.

    Parameters
    ----------
    series_map : dict
        Mapping from column name -> pandas Series (DateTimeIndex).
    interp_limit_steps : int
        Max number of consecutive steps to interpolate across per column.
    interpolate : bool
        Whether to run interpolation after reindexing (default: True).
    method : str
        Interpolation method passed to `DataFrame.interpolate`. Using 'time' is recommended
        for DateTimeIndex, otherwise 'linear' also works.

    Returns
    -------
    DataFrame
        Columns follow the insertion order of `series_map`, indexed on the exact common timestamps.
    """
    # Compute intersection of all indices
    idx = None
    for _, s in series_map.items():
        idx = s.index if idx is None else idx.intersection(s.index)
    # If no overlap, return empty DataFrame with expected columns
    if idx is None or len(idx) == 0:
        return pd.DataFrame({name: s.astype(float) for name, s in series_map.items()})[:0]

    idx = idx.sort_values()

    # Reindex all series to the common timestamps and concat
    cols = []
    for name, s in series_map.items():
        cols.append(s.reindex(idx).rename(name))
    df = pd.concat(cols, axis=1)

    # Optionally interpolate only small gaps; do not drop rows
    if interpolate and len(df) > 0:
        try:
            df = df.interpolate(method=method, limit=interp_limit_steps)
        except Exception:
            # Fallback to default method if chosen method not supported
            df = df.interpolate(limit=interp_limit_steps)

    return df

# ------------------------------------------------------
# Convenience: load files and align by intersection
# ------------------------------------------------------
def load_and_align_by_intersection(
    up_path: str,
    mid_path: str,
    down_path: str,
    loader: Optional[Callable[[str], pd.Series]] = None,
    interp_limit_steps: int = 4,
    interpolate: bool = True,
    method: str = "time",
) -> pd.DataFrame:
    """Load three station files and return an intersection-aligned DataFrame.

    Parameters
    ----------
    up_path, mid_path, down_path : str
        File paths for upstream/midstream/downstream.
    loader : callable
        Function that loads a file path into a pandas Series with DateTimeIndex.
        Defaults to importing `load_series` from `data_loader`.
    interp_limit_steps : int
        Max consecutive steps to interpolate per column.
    interpolate : bool
        Whether to run interpolation after alignment.
    method : str
        Interpolation method (e.g., 'time', 'linear').

    Returns
    -------
    DataFrame
        Columns: ['Upstream', 'Midstream', 'Downstream'] on the exact common timestamps.
    """
    if loader is None:
        from data_loader import load_series  # local import to avoid circular imports
        loader = load_series

    U = loader(up_path)
    M = loader(mid_path)
    D = loader(down_path)

    return align_by_intersection(
        {"Upstream": U, "Midstream": M, "Downstream": D},
        interp_limit_steps=interp_limit_steps,
        interpolate=interpolate,
        method=method,
    )

# -------------------------------
# Transforms used by analyses
# -------------------------------
def zscore_diff(x: pd.Series) -> pd.Series:
    """First difference then z-score the result. Highlights changes (rising limbs)."""
    dx = x.diff()
    dx = dx - dx.mean()
    std = dx.std(ddof=0)
    return dx / (std + 1e-12)

def prewhiten_ar1(x: pd.Series) -> pd.Series:
    """AR(1) prewhitening using Yule–Walker lag-1 autocorrelation as phi.
    Returns residual-like series to reduce autocorrelation bias in CCF.
    """
    x = x.dropna()
    x_centered = x - x.mean()
    r1 = x_centered.autocorr(lag=1)
    phi = 0.0 if pd.isna(r1) else float(r1)
    e = x_centered.copy()
    e.iloc[1:] = x_centered.iloc[1:] - phi * x_centered.shift(1).iloc[1:]
    e.iloc[0] = 0.0
    return e
