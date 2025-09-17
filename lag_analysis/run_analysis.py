"""
run_analysis.py
---------------
Entry point to run all three analyses on three station files.
Intersection-based alignment (no resampling).
"""

from __future__ import annotations
import os
import argparse
import pandas as pd

from data_loader import load_series
from preprocess import load_and_align_by_intersection  # <-- intersection aligner
from ccf_analysis import compute_ccf_pair
from event_lag import event_lag_minutes, summarize_and_plot
from arx_model import fit_arx_and_get_ir, plot_ir


def main():
    p = argparse.ArgumentParser(description="River lag analysis (CCF + events + ARX) — intersection alignment (no resample)")
    # --- data paths (your defaults kept; override on CLI if needed)
    p.add_argument(
        "--up",
        default=r"D:\programs\python\soft_math1\time_series_forcasting\data\input_csvs/6_flow (Poole-Street_all-measures_2023_2025).csv",
        help="CSV/Parquet path for Upstream",
    )
    p.add_argument(
        "--mid",
        default=r"D:\programs\python\soft_math1\time_series_forcasting\data\input_csvs\4_flow (Earls-Colne).csv",
        help="CSV/Parquet path for Midstream",
    )
    p.add_argument(
        "--down",
        default=r"D:\programs\python\soft_math1\time_series_forcasting\data\input_csvs/4_flow (Earls-Colne).csv",
        help="CSV/Parquet path for Downstream",
    )

    # --- analysis params
    p.add_argument("--freq", type=int, default=15, help="Sampling interval in minutes (used for lag→time conversion)")
    p.add_argument("--max_lag_steps", type=int, default=48, help="Max lag steps for CCF and events (±max for CCF; window for events)")
    p.add_argument("--event_z", type=float, default=1.0, help="Z-threshold for event detection (default=1.0)")

    # --- intersection alignment behavior (no resampling)
    p.add_argument("--no-interpolate", action="store_true", help="Disable interpolation after intersection alignment")
    p.add_argument("--interp-limit-steps", type=int, default=4, help="Max consecutive steps to interpolate per column (default=4)")
    p.add_argument("--interp-method", default="time", choices=["time", "linear", "index", "nearest", "pad", "slinear", "quadratic", "cubic"],
                   help="Interpolation method used after alignment (default=time)")

    # --- output
    p.add_argument("--outdir", default="out", help="Output directory (default=out)")
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # 1) Load and align on EXACT common timestamps (no resampling)
    df = load_and_align_by_intersection(
        up_path=args.up,
        mid_path=args.mid,
        down_path=args.down,
        interp_limit_steps=args.interp_limit_steps,
        interpolate=not args.no_interpolate,
        method=args.interp_method,
    )
    # NOTE:
    # - This does NOT drop remaining NaNs; downstream steps either handle or
    #   internally drop them where necessary (e.g., correlations need finite pairs).

    # 2) Prewhitened CCF for U→M, M→D, U→D
    ccf_rows = []
    for label, a, b in [
        ("U→M", df["Upstream"], df["Midstream"]),
        ("M→D", df["Midstream"], df["Downstream"]),
        ("U→D", df["Upstream"], df["Downstream"]),
    ]:
        row = compute_ccf_pair(a, b, label, args.freq, args.max_lag_steps, args.outdir)
        ccf_rows.append(row)
    pd.DataFrame(ccf_rows).to_csv(f"{args.outdir}/ccf_summary.csv", index=False)

    # 3) Event-based lag distribution
    event_rows = []
    for label, a, b in [
        ("U→M", df["Upstream"], df["Midstream"]),
        ("M→D", df["Midstream"], df["Downstream"]),
        ("U→D", df["Upstream"], df["Downstream"]),
    ]:
        lags_min = event_lag_minutes(
            a,
            b,
            freq_min=args.freq,
            search_window_steps=args.max_lag_steps,
            z_thresh=args.event_z,
        )
        row = summarize_and_plot(label, lags_min, args.outdir)
        event_rows.append(row)
    pd.DataFrame(event_rows).to_csv(f"{args.outdir}/event_summary.csv", index=False)

    # 4) ARX impulse response
    arx_rows = []
    for label, y, x in [
        ("U→M", df["Midstream"], df["Upstream"]),
        ("M→D", df["Downstream"], df["Midstream"]),
        ("U→D", df["Downstream"], df["Upstream"]),
    ]:
        res = fit_arx_and_get_ir(y, x, Kx=24, Ky=6)  # up to 6 hours of exogenous lags @ 15-min
        png = plot_ir(label, res["impulse_response"], freq_min=args.freq, outdir=args.outdir)
        arx_rows.append(
            {
                "pair": label,
                "best_lag_steps": int(res["best_lag_steps"]),
                "best_lag_minutes": int(res["best_lag_steps"]) * args.freq,
                "best_lag_hours": int(res["best_lag_steps"]) * args.freq / 60.0,
                "plot": png,
            }
        )
    pd.DataFrame(arx_rows).to_csv(f"{args.outdir}/arx_summary.csv", index=False)

    # 5) Small README of this run
    with open(f"{args.outdir}/RUN_SUMMARY.txt", "w", encoding="utf-8") as f:
        f.write("Alignment: intersection (no resampling)\n")
        f.write(f"Interpolation: {'OFF' if args.no_interpolate else 'ON'}; "
                f"limit_steps={args.interp_limit_steps}; method={args.interp_method}\n")
        f.write("Outputs:\n- ccf_summary.csv\n- event_summary.csv\n- arx_summary.csv\n")
        f.write("Plots saved alongside these CSVs.\n")


if __name__ == "__main__":
    main()
