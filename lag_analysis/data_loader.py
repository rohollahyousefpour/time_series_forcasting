
"""
data_loader.py
--------------
Utilities to read time series from CSV/Parquet and auto-detect time/value columns.

The heuristics try:
- Column name contains "time" or "date"
- Or the column parses to datetime for most rows
- Numeric column chosen by completeness & variance
"""

from __future__ import annotations
import re
import pandas as pd
from typing import Tuple

def pick_time_and_value_columns(df: pd.DataFrame) -> Tuple[str, str]:
    """Pick likely datetime column and numeric value column from a DataFrame."""
    time_candidates = []
    for c in df.columns:
        name_match = bool(re.search(r"(time|date)", str(c), re.I))
        if name_match:
            time_candidates.append(c)
            continue
        # try parsing a sample column as datetime
        try:
            parsed = pd.to_datetime(df[c], errors="coerce", dayfirst=True)
            valid_ratio = parsed.notna().mean()
            if valid_ratio > 0.6:
                time_candidates.append(c)
        except Exception:
            pass

    time_col = time_candidates[0] if time_candidates else df.columns[0]

    # find numeric-like column for value
    num_cols = []
    for c in df.columns:
        if c == time_col:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            num_cols.append(c)
        else:
            try:
                coerced = pd.to_numeric(df[c], errors="coerce")
                if coerced.notna().mean() > 0.7:
                    df[c] = coerced
                    num_cols.append(c)
            except Exception:
                pass

    if not num_cols:
        value_col = df.columns[1]
    else:
        stats = []
        for c in num_cols:
            s = pd.to_numeric(df[c], errors="coerce")
            stats.append((c, s.notna().mean(), s.std(skipna=True)))
        stats.sort(key=lambda x: (x[1], x[2] if pd.notna(x[2]) else -1), reverse=True)
        value_col = stats[0][0]

    return time_col, value_col

def load_series(path: str) -> pd.Series:
    """Load a time series from CSV/Parquet using the heuristics above.
    Returns a pandas Series with a DateTimeIndex.
    """
    if path.lower().endswith((".parquet", ".pq")):
        df = pd.read_parquet(path)
    else:
        try:
            df = pd.read_csv(path)
        except Exception:
            try:
                df = pd.read_csv(path, encoding="latin1")
            except Exception:
                df = pd.read_csv(path, sep=";")

    tcol, vcol = pick_time_and_value_columns(df)
    dt = pd.to_datetime(df[tcol], errors="coerce", dayfirst=True)
    s = pd.to_numeric(df[vcol], errors="coerce")

    ts = pd.Series(s.values, index=dt).dropna()
    ts = ts[~ts.index.duplicated(keep="first")]
    return ts.sort_index()
