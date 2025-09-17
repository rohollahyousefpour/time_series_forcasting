"""
config_darts.py
----------------
CLI for the Darts deep-learning forecasting suite.
"""

from __future__ import annotations
import argparse

def build_arg_parser():
    p = argparse.ArgumentParser(
        description="Darts DL forecast: predict FLOW from RAIN (multivariate) with timestamp intersection."
    )

    # Input files (defaults can be overridden)
    p.add_argument(
        "--rain",
        default=r"D:\programs\python\soft_math1\time_series_forcasting\data\input_csvs\1_rain(West).csv",
        help="CSV for rainfall (default: /mnt/data/1_rain(West).csv)"
    )
    p.add_argument(
        "--flow",
        default=r"D:\programs\python\soft_math1\time_series_forcasting\data\input_csvs\2_Flow (Lexden).csv",
        help="CSV for flow (target) (default: /mnt/data/2_Flow (Lexden).csv)"
    )

    # Column names
    p.add_argument("--time_col", default="auto", help="Name of datetime column in both CSVs (or 'auto')")
    p.add_argument("--rain_col", default="auto", help="Name of rainfall value column (or 'auto')")
    p.add_argument("--flow_col", default="auto", help="Name of flow value column (or 'auto')")

    # Preprocess / alignment
    p.add_argument("--no_interpolate", action="store_true",
                   help="Disable interpolation after intersection alignment")
    p.add_argument("--interp_limit_steps", type=int, default=4,
                   help="Max consecutive steps to interpolate")
    p.add_argument("--interp_method", default="time",
                   choices=["time", "linear", "index", "nearest", "pad",
                            "slinear", "quadratic", "cubic"],
                   help="Interpolation method")

    # Frequency handling
    p.add_argument("--freq_min", type=int, default=15,
                   help="Minutes per step (for reporting)")
    p.add_argument("--ts_freq", default=None,
                   help="Pandas offset alias of the true cadence (e.g., '15min'). "
                        "If omitted, derived from --freq_min (e.g., '15min').")
    p.add_argument("--snap_tolerance", default=None,
                   help="Tolerance for snapping timestamps to grid (e.g., '8min'). "
                        "Default = half of --freq_min (rounded down).")

    # Windowing / horizons
    p.add_argument("--input_len", type=int, default=48,
                   help="Input lookback window (steps)")
    p.add_argument("--horizons", nargs="+", type=int, default=[4, 8, 12],
                   help="Forecast horizons in steps (e.g., 4=1h, 8=2h for 15-min data)")

    # Covariates (rolling rainfall aggregations)
    p.add_argument("--rain_rolls", nargs="+", type=int, default=[4, 8, 12, 24],
                   help="Rolling-sum rainfall windows (steps)")

    # Splits
    p.add_argument("--val_ratio", type=float, default=0.15, help="Validation fraction")
    p.add_argument("--test_ratio", type=float, default=0.15, help="Test fraction")

    # Training
    p.add_argument("--epochs", type=int, default=40, help="Training epochs")
    p.add_argument("--batch_size", type=int, default=64, help="Batch size")
    p.add_argument("--num_workers", type=int, default=0, help="PyTorch DataLoader workers")

    # Models to include (toggle as needed)
    p.add_argument("--use_lstm", action="store_true", default=True, help="Include LSTM/GRU (RNNModel)")
    p.add_argument("--use_tcn", action="store_true", default=True, help="Include TCN")
    p.add_argument("--use_nbeats", action="store_true", default=True, help="Include N-BEATS")
    p.add_argument("--use_tft", action="store_true", default=True, help="Include Temporal Fusion Transformer")
    p.add_argument("--use_transformer", action="store_true", default=True, help="Include vanilla Transformer")
    p.add_argument("--use_nhits", action="store_true", default=True, help="Include N-HiTS")

    # Output
    p.add_argument("--outdir", default="./out_darts", help="Output directory")

    return p
