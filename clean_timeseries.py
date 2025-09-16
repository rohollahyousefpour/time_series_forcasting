"""
ADTK anomaly detection + breach-only refinement for EA 15-min flow/rainfall.

- Input CSV: columns: dateTime, value [, quality]
- kind=auto/flow/rainfall
- ADTK detectors:
    * flow: InterQuartileRangeAD (two-sided) + LevelShiftAD (both sides)
    * rainfall: InterQuartileRangeAD (two-sided -> filtered to high-only via upper fence)
               + PersistAD (stuck sensor)
- Refinement: change ONLY when value breaches rolling fences (IQR/percentile/STD),
  using a centered window; optional (and smoother) event-wise interpolation.
- Outputs:
    * Full audit CSV: value_raw, value_refined, is_anomaly, breach_high/low,
                      bounds, and change audit columns.
    * Anomaly timestamps CSV.
    * Optional preview CSV and plots.

Requires: pandas, numpy, matplotlib, adtk
Optional: scipy (for PCHIP smoothing)
Install:  pip install pandas numpy matplotlib adtk scipy
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

# ---- ADTK ----
from adtk.data import validate_series
from adtk.detector import InterQuartileRangeAD, LevelShiftAD, PersistAD


# ====================== NaN Filling ======================
def fill_nans(
    s: pd.Series,
    kind: str = "flow",          # or "rainfall"
    method: str = "time",        # "time", "linear", "ffill", "bfill", "hybrid", "zero"
    limit: int | None = 8,       # max consecutive NaNs to fill (steps). None = unlimited
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Fill only NaN values; leave non-NaNs untouched.

    method:
      - "time"   : time-based interpolation (best for evenly-spaced timestamps)
      - "linear" : numeric linear interpolation
      - "ffill"  : forward fill only
      - "bfill"  : backward fill only
      - "hybrid" : ffill+bfill up to 'limit', then time interpolation
      - "zero"   : set remaining NaNs to 0 (useful for rainfall)
    Returns: (filled_series, nan_before_mask, nan_after_mask)
    """
    s = s.copy()
    nan_before = s.isna()

    if method == "time":
        s = s.interpolate(method="time", limit=limit)
    elif method == "linear":
        s = s.interpolate(method="linear", limit=limit)
    elif method == "ffill":
        s = s.ffill(limit=limit)
    elif method == "bfill":
        s = s.bfill(limit=limit)
    elif method == "hybrid":
        s1 = s.ffill(limit=limit).bfill(limit=limit)
        s = s1.interpolate(method="time", limit=limit)
    elif method == "zero":
        s = s.fillna(0.0)
    else:
        raise ValueError(f"Unknown fill method: {method}")

    if kind == "rainfall":
        s = s.clip(lower=0)  # rainfall safety

    nan_after = s.isna()
    return s, nan_before, nan_after


# ====================== Utilities ======================
def detect_kind_from_name_or_measure(path: Path, df_head: pd.DataFrame) -> str:
    name = path.name.lower()
    if "rain" in name:
        return "rainfall"
    if "flow" in name:
        return "flow"
    if "measure" in df_head.columns:
        m0 = str(df_head["measure"].iloc[0]).lower()
        if "rain" in m0:
            return "rainfall"
        if "flow" in m0 or "discharge" in m0:
            return "flow"
    return "flow"


def parse_preview(preview: Optional[str], preview_last: Optional[str], idx: pd.DatetimeIndex) -> slice:
    if idx.empty:
        return slice(None)
    if preview:
        if ":" in preview:
            a, b = preview.split(":", 1)
        else:
            a, b = preview, preview
        start = pd.to_datetime(a.strip(), errors="coerce")
        end = pd.to_datetime(b.strip(), errors="coerce")
        if pd.isna(start):
            start = idx.min()
        if pd.isna(end):
            end = idx.max()
        return slice(start, end)
    dur = pd.to_timedelta(preview_last) if preview_last else pd.Timedelta("1D")
    end = idx.max()
    start = end - dur
    return slice(start, end)


def plot_preview(df_prev: pd.DataFrame, title_prefix: str,
                 save_plots: bool = False, outdir: Optional[Path] = None,
                 show: bool = True):
    import matplotlib.pyplot as plt

    # 1) Raw vs Refined
    f1 = plt.figure()
    plt.plot(df_prev.index, df_prev["value_raw"], label="raw")
    plt.plot(df_prev.index, df_prev["value_refined"], label="refined")
    plt.title(f"{title_prefix} — Raw vs Refined")
    plt.xlabel("Time"); plt.ylabel("Value"); plt.legend(); plt.tight_layout()

    # 2) NaN masks if present
    f2 = plt.figure()
    cols = [c for c in ["_nan_before", "_nan_after"] if c in df_prev.columns]
    if cols:
        for c in cols:
            plt.plot(df_prev.index, df_prev[c].astype(int), label=c)
        plt.title(f"{title_prefix} — NaN masks (1=True)")
        plt.xlabel("Time"); plt.ylabel("Mask"); plt.legend(); plt.tight_layout()
    else:
        plt.title(f"{title_prefix} — (no NaN masks provided)"); plt.tight_layout()

    # 3) Refined + anomalies + bounds
    f3 = plt.figure()
    plt.plot(df_prev.index, df_prev["value_refined"], label="refined")
    if "is_anomaly" in df_prev:
        an = df_prev[df_prev["is_anomaly"]]
        if not an.empty:
            plt.scatter(an.index, an["value_refined"], s=12, label="anomaly")
    if "_lower_bound" in df_prev.columns:
        plt.plot(df_prev.index, df_prev["_lower_bound"], label="lower bound")
    if "_upper_bound" in df_prev.columns:
        plt.plot(df_prev.index, df_prev["_upper_bound"], label="upper bound")
    plt.title(f"{title_prefix} — Refined + Anomalies + Bounds")
    plt.xlabel("Time"); plt.ylabel("Value"); plt.legend(); plt.tight_layout()

    if save_plots and outdir:
        f1.savefig(outdir / f"{title_prefix}_raw_vs_refined.png", dpi=150)
        f2.savefig(outdir / f"{title_prefix}_nan_masks.png", dpi=150)
        f3.savefig(outdir / f"{title_prefix}_refined_anomalies.png", dpi=150)

    if show:
        plt.show()
    else:
        plt.close(f1); plt.close(f2); plt.close(f3)


# ====================== ADTK detectors ======================
def adtk_flow_labels(s: pd.Series, W: int = 96) -> pd.Series:
    """
    Flow: robust two-sided spikes (IQR) + level shifts.
    Run detectors separately on numeric series and OR their outputs.
    """
    s_val = validate_series(s)

    lab_iqr = InterQuartileRangeAD(c=3.0).fit_detect(s_val).reindex(s.index).fillna(False)
    lab_ls = LevelShiftAD(c=6.0, side='both', window=W).fit_detect(s_val).reindex(s.index).fillna(False)

    labels = (lab_iqr | lab_ls)
    return labels


def adtk_rain_labels(r: pd.Series, W: int = 96) -> pd.Series:
    """
    Rainfall: high spikes (one-sided) + stuck sensor.
    InterQuartileRangeAD may be two-sided; enforce high-only via rolling upper fence.
    """
    r_val = validate_series(r)

    lab_iqr = InterQuartileRangeAD(c=3.0).fit_detect(r_val).reindex(r.index).fillna(False)
    lab_stuck = PersistAD(c=3.0, side='both', window=32).fit_detect(r_val).reindex(r.index).fillna(False)

    # Build rolling upper fence for 'high-only'
    q1 = r.rolling(W, min_periods=max(10, W//2)).quantile(0.25)
    q3 = r.rolling(W, min_periods=max(10, W//2)).quantile(0.75)
    iqr = q3 - q1
    upper = q3 + 3.0 * iqr
    high_only = r > upper

    labels = (lab_iqr & high_only) | lab_stuck
    return labels


# ====================== Fences & Refinement ======================
def compute_fences_centered(
    s: pd.Series,
    W: int = 96,
    method: str = "iqr",          # "iqr", "pquant", "std"
    k: float = 4.0,               # for IQR or STD
    uq: float = 0.99,             # upper quantile when method="pquant"
    lq: float | None = None       # lower quantile (default = 1-uq)
) -> tuple[pd.Series, pd.Series]:
    roll = s.rolling(W, min_periods=max(10, W//2), center=True)
    if method == "iqr":
        q1 = roll.quantile(0.25); q3 = roll.quantile(0.75)
        iqr = (q3 - q1)
        lower = q1 - k * iqr
        upper = q3 + k * iqr
    elif method == "pquant":
        if lq is None:
            lq = max(0.0, 1.0 - uq)
        lower = roll.quantile(lq)
        upper = roll.quantile(uq)
    elif method == "std":
        m = roll.mean(); sd = roll.std()
        lower = m - k * sd
        upper = m + k * sd
    else:
        raise ValueError("method must be 'iqr', 'pquant', or 'std'")
    return lower, upper


def refine_with_breach_only(
    s: pd.Series,
    labels: pd.Series,
    W: int = 96,
    interp_limit: int = 8,
    do_interp: bool = True,
    # NEW knobs:
    fence_method: str = "iqr",
    iqr_k: float = 4.0,
    upper_q: float = 0.99,
    lower_q: float | None = None,
    breach_margin: float = 0.0,    # require value to exceed fence by this margin
    breach_minrun: int = 1,        # require at least this many consecutive breaches
    interp_mode: str = "event_pchip"  # "none","limited","unlimited","event_pchip"
) -> pd.DataFrame:
    """
    Change values only where they truly breach the rolling fence; optionally
    smooth whole breach events with PCHIP.
    """
    s = pd.to_numeric(s, errors="coerce").sort_index()

    # Fences
    lower, upper = compute_fences_centered(
        s, W=W, method=fence_method, k=iqr_k, uq=upper_q, lq=lower_q
    )

    # Breaches with margin
    breach_high = (s - upper) > breach_margin
    breach_low  = (lower - s) > breach_margin
    breach_mask = (breach_high | breach_low).fillna(False)

    # Enforce minimum run length (reduce flicker)
    if breach_minrun > 1:
        rid = (breach_mask != breach_mask.shift(fill_value=False)).cumsum()
        runlen = breach_mask.groupby(rid).transform("sum")
        breach_mask = breach_mask & (runlen >= breach_minrun)
        breach_high = breach_high & breach_mask
        breach_low  = breach_low  & breach_mask

    # Winsorized fallback
    s_w = s.clip(lower=lower, upper=upper)
    s_refined = s.copy()

    if not do_interp or interp_mode == "none":
        s_refined[breach_mask] = s_w[breach_mask]
    else:
        if interp_mode in ("limited", "unlimited"):
            lim = None if interp_mode == "unlimited" else interp_limit
            tmp = s.copy()
            tmp[breach_mask] = np.nan
            s_interp = tmp.interpolate("time", limit=lim)
            s_interp = s_interp.fillna(s_w)
            s_refined[breach_mask] = s_interp[breach_mask]
        elif interp_mode == "event_pchip":
            try:
                from scipy.interpolate import PchipInterpolator
                use_pchip = True
            except Exception:
                use_pchip = False

            mask = breach_mask.to_numpy()
            x = np.arange(len(s))
            y = s.to_numpy(dtype=float)
            good = (~mask) & ~np.isnan(y)

            if good.sum() >= 2:
                if use_pchip:
                    f = PchipInterpolator(x[good], y[good], extrapolate=False)
                    yhat = f(x)
                else:
                    yhat = np.interp(x, x[good], y[good], left=np.nan, right=np.nan)
                s_refined = s.copy()
                s_refined[breach_mask] = pd.Series(yhat, index=s.index)[breach_mask]
                s_refined = s_refined.fillna(s_w)  # ends fallback
            else:
                s_refined[breach_mask] = s_w[breach_mask]
        else:
            raise ValueError("interp_mode must be one of: none, limited, unlimited, event_pchip")

    changed = (s_refined != s)
    changed_not_breach = changed & ~breach_mask
    unexpected_up   = (s_refined > s) & ~breach_high
    unexpected_down = (s_refined < s) & ~breach_low

    audit = pd.DataFrame({
        "value_raw": s,
        "value_refined": s_refined,
        "is_anomaly": labels.reindex(s.index).fillna(False),
        "breach_high": breach_high,
        "breach_low": breach_low,
        "_lower_bound": lower,
        "_upper_bound": upper,
        "_changed": changed,
        "_changed_not_breach": changed_not_breach,
        "_unexpected_up": unexpected_up,
        "_unexpected_down": unexpected_down,
    }, index=s.index)

    return audit


# ====================== Processing ======================
def process_with_adtk(
    path: Path,
    kind: str,
    outdir: Optional[Path],
    preview: Optional[str],
    preview_last: Optional[str],
    plot: bool,
    save_plots: bool,
    save_preview: bool,
    do_interp: bool,
    interp_limit: int,
    window_steps: int,
    nan_method: str,
    max_gap_steps: int,
    debug: bool,
    # fence & smoothing knobs:
    fence_method: str,
    iqr_k: float,
    upper_quantile: float,
    lower_quantile: float | None,
    breach_margin: float,
    breach_minrun: int,
    interp_mode: str,
):
    # Read
    df = pd.read_csv(path)
    if "dateTime" not in df.columns or "value" not in df.columns:
        raise ValueError(f"{path.name}: expected 'dateTime' and 'value' columns")
    df["dateTime"] = pd.to_datetime(df["dateTime"], errors="coerce")
    df = df.sort_values("dateTime").set_index("dateTime")
    # Ensure unique, sorted index
    df = df[~df.index.duplicated(keep="first")].sort_index()

    s_raw = pd.to_numeric(df["value"], errors="coerce")

    # Working series + fill NaNs (before detection)
    if kind == "rainfall":
        s_work = s_raw.clip(lower=0)
        s_filled, nan_before, nan_after_fill = fill_nans(
            s_work, kind=kind, method=nan_method, limit=max_gap_steps
        )
        s_work = s_filled
        labels = adtk_rain_labels(s_work, W=window_steps)
    else:
        s_work = s_raw.copy()
        s_filled, nan_before, nan_after_fill = fill_nans(
            s_work, kind=kind, method=nan_method, limit=max_gap_steps
        )
        s_work = s_filled
        labels = adtk_flow_labels(s_work, W=window_steps)

    # Quality column soft union (optional)
    if "quality" in df.columns:
        labels = labels | (df["quality"].reindex(s_work.index).fillna("Good") != "Good")

    # Refinement (breach-only) with your knobs
    audit = refine_with_breach_only(
        s=s_work,
        labels=labels,
        W=window_steps,
        interp_limit=interp_limit,
        do_interp=do_interp,
        fence_method=fence_method,
        iqr_k=iqr_k,
        upper_q=upper_quantile,
        lower_q=lower_quantile,
        breach_margin=breach_margin,
        breach_minrun=breach_minrun,
        interp_mode=interp_mode,
    )

    # Attach NaN masks for preview (optional)
    audit["_nan_before"] = nan_before.reindex(audit.index).fillna(False)
    audit["_nan_after"] = audit["value_refined"].isna()
    audit["_nan_after_fill"] = nan_after_fill.reindex(audit.index).fillna(False)

    # Output paths
    outdir = outdir or path.parent
    outdir.mkdir(parents=True, exist_ok=True)
    base = path.stem

    cleaned_path = outdir / f"adtk_refined_{base}.csv"
    anom_path = outdir / f"adtk_anomalies_{base}.csv"

    # Save full audit + anomalies
    audit.reset_index(names="dateTime").to_csv(cleaned_path, index=False)
    audit[audit["is_anomaly"]].reset_index(names="dateTime")[["dateTime", "value_refined"]].to_csv(anom_path, index=False)

    # Preview slice
    sl = parse_preview(preview, preview_last, audit.index)
    prev = audit.loc[sl].copy()
    if prev.empty and len(audit) > 0:
        sl = parse_preview(None, "3D", audit.index)
        prev = audit.loc[sl].copy()

    if save_preview and not prev.empty:
        prev_path = outdir / f"preview_adtk_{base}.csv"
        prev.reset_index(names="dateTime").to_csv(prev_path, index=False)

    # Plots
    if (plot or save_plots) and not prev.empty:
        if save_plots and not plot:
            import matplotlib
            matplotlib.use("Agg")
        plot_preview(prev, title_prefix=base, save_plots=save_plots, outdir=outdir, show=plot)

    # Summary
    diffs = audit.index.to_series().diff().dropna()
    step_min = int((diffs.median() if not diffs.empty else pd.Timedelta("15min")).total_seconds() // 60)
    summary = {
        "file": path.name,
        "kind": kind,
        "rows": int(len(audit)),
        "step_min": step_min,
        "n_anomalies": int(audit["is_anomaly"].sum()),
        "n_changed": int(audit["_changed"].sum()),
        "n_changed_not_breach": int(audit["_changed_not_breach"].sum()),
        "preview_rows": int(len(prev)),
        "cleaned_csv": str(cleaned_path),
        "anomalies_csv": str(anom_path)
    }
    if debug:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Saved: {cleaned_path}\nSaved: {anom_path}\n"
            f"Anomalies: {summary['n_anomalies']}  Changed: {summary['n_changed']}  "
            f"Changed_not_breach (should be 0): {summary['n_changed_not_breach']}  "
            f"Preview rows: {summary['preview_rows']}"
        )

    return audit, prev


# ====================== CLI ======================
def main():
    ap = argparse.ArgumentParser(description="ADTK anomaly detection + breach-only refinement for EA flow/rainfall (15-min).")

    ap.add_argument("-i", "--input", type=Path, default=Path("data/Earls-Colne-flow-15min-Qualified.csv"),
                    help="Path to CSV with columns: dateTime, value[, quality].")
    ap.add_argument("--kind", choices=["flow", "rainfall", "auto"], default="auto",
                    help="Series type; auto infers from filename/measure.")
    ap.add_argument("--outdir", type=Path, default=None, help="Output directory (default: alongside input).")

    # Windows / behavior
    ap.add_argument("--window-steps", type=int, default=192,
                    help="Rolling window steps (≈2 days at 15-min).")
    ap.add_argument("--do-interp", action="store_true", help="Interpolate across breached runs.")
    ap.add_argument("--interp-limit", type=int, default=8, help="Max consecutive breached steps to interpolate.")

    # NaN filling
    ap.add_argument("--nan-method", type=str, default="time",
                    choices=["time","linear","ffill","bfill","hybrid","zero"],
                    help="How to fill NaNs before detection.")
    ap.add_argument("--max-gap-steps", type=int, default=8,
                    help="Max consecutive NaN steps to fill for interpolation/ffill/bfill.")

    # Preview / plotting (plot defaults to True; disable with --no-plot)
    ap.add_argument("--preview", type=str, default=None, help='Exact time window "YYYY-MM-DD[:YYYY-MM-DD]".')
    ap.add_argument("--preview-last", type=str, default="1D", help='Duration from end, e.g. "1D", "48H", "2W".')
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--plot", dest="plot", action="store_true", help="Show matplotlib plots (default).")
    group.add_argument("--no-plot", dest="plot", action="store_false", help="Disable plotting.")
    ap.set_defaults(plot=True)
    ap.add_argument("--save-plots", action="store_true", help="Save preview plots as PNGs in --outdir.")
    ap.add_argument("--save-preview", action="store_true", help="Save preview CSV slice.")

    ap.add_argument("--debug", action="store_true", help="Print summary JSON.")

    # Fence & smoothing knobs
    ap.add_argument("--fence-method", choices=["iqr", "pquant", "std"], default="iqr")
    ap.add_argument("--iqr-k", type=float, default=4.0, help="Multiplier for IQR/STD fence.")
    ap.add_argument("--upper-quantile", type=float, default=0.99, help="Upper quantile (pquant).")
    ap.add_argument("--lower-quantile", type=float, default=None, help="Lower quantile (pquant).")
    ap.add_argument("--breach-margin", type=float, default=0.0, help="Require this margin above/below the fence.")
    ap.add_argument("--breach-minrun", type=int, default=1, help="Consecutive points required to treat as breach.")
    ap.add_argument("--interp-mode", choices=["none", "limited", "unlimited", "event_pchip"], default="event_pchip",
                    help="How to fill breached runs (event_pchip is smoothest).")

    args = ap.parse_args()

    # Detect kind (auto)
    df_head = pd.read_csv(args.input, nrows=1)
    kind = detect_kind_from_name_or_measure(args.input, df_head) if args.kind == "auto" else args.kind

    process_with_adtk(
        path=args.input,
        kind=kind,
        outdir=args.outdir,
        preview=args.preview,
        preview_last=args.preview_last,
        plot=args.plot,
        save_plots=args.save_plots,
        save_preview=args.save_preview,
        do_interp=args.do_interp,
        interp_limit=args.interp_limit,
        window_steps=args.window_steps,
        nan_method=args.nan_method,
        max_gap_steps=args.max_gap_steps,
        debug=args.debug,
        fence_method=args.fence_method,
        iqr_k=args.iqr_k,
        upper_quantile=args.upper_quantile,
        lower_quantile=args.lower_quantile,
        breach_margin=args.breach_margin,
        breach_minrun=args.breach_minrun,
        interp_mode=args.interp_mode,
    )


if __name__ == "__main__":
    main()
