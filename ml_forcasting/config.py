"""
config.py
----------
Command-line interface and defaults for the forecasting suite.
"""

from __future__ import annotations
import argparse


def build_arg_parser():
    p = argparse.ArgumentParser(
        description="Flow forecasting from rainfall (classical + optional DL) with intersection alignment."
    )
    # Required inputs
    p.add_argument("--rain", required=True, help="CSV path for rainfall")
    p.add_argument("--flow", required=True, help="CSV path for flow (target)")

    # Column names (auto-detect by default)
    p.add_argument("--time_col", default="auto", help="Time column name (or 'auto')")
    p.add_argument("--rain_col", default="auto", help="Rain value column (or 'auto')")
    p.add_argument("--flow_col", default="auto", help="Flow value column (or 'auto')")

    # Frequency & horizons
    p.add_argument("--freq_min", type=int, default=15, help="Minutes per step (for interpreting horizons)")
    p.add_argument("--horizons", nargs="+", type=int, default=[4, 8, 12],
                   help="Forecast steps ahead (e.g., 4@15min=1h, 8=2h)")

    # Feature engineering (lags & rolling sums)
    p.add_argument("--flow_lags", nargs="+", type=int, default=[1, 2, 4, 8, 12],
                   help="Past flow lags to include (in steps)")
    p.add_argument("--rain_lags", nargs="+", type=int, default=[0, 1, 2, 4, 8, 12, 16],
                   help="Past rain lags to include (in steps; 0 means current step)")
    p.add_argument("--rain_rolls", nargs="+", type=int, default=[4, 8, 12, 24],
                   help="Rolling-sum rainfall windows (in steps)")

    # Splits (time-based)
    p.add_argument("--val_ratio", type=float, default=0.15, help="Validation fraction")
    p.add_argument("--test_ratio", type=float, default=0.15, help="Test fraction")

    # Intersection alignment behavior
    p.add_argument("--no_interpolate", action="store_true", help="Disable interpolation after aligning by intersection")
    p.add_argument("--interp_limit_steps", type=int, default=4, help="Max consecutive steps to interpolate")
    p.add_argument("--interp_method", default="time",
                   choices=["time", "linear", "index", "nearest", "pad", "slinear", "quadratic", "cubic"],
                   help="Interpolation method used after alignment")


    # Output
    p.add_argument("--outdir", default="./out", help="Output directory")

    return p
