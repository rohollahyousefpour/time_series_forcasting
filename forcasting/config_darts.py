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

    # Input files
    p.add_argument("--rain", required=True, help="CSV for rainfall")
    p.add_argument("--flow", required=True, help="CSV for flow (target)")

    # Column names
    p.add_argument("--time_col", default="auto", help="Name of datetime column in both CSVs (or 'auto')")
    p.add_argument("--rain_col", default="auto", help="Name of rainfall value column (or 'auto')")
    p.add_argument("--flow_col", default="auto", help="Name of flow value column (or 'auto')")

    # Preprocess
    p.add_argument("--no_interpolate", action="store_true", help="Disable interpolation after intersection alignment")
    p.add_argument("--interp_limit_steps", type=int, default=4, help="Max consecutive steps to interpolate")
    p.add_argument("--interp_method", default="time",
                   choices=["time", "linear", "index", "nearest", "pad", "slinear", "quadratic", "cubic"],
                   help="Interpolation method")

    # Windowing / horizons
    p.add_argument("--freq_min", type=int, default=15, help="Minutes per step (for reporting)")
    p.add_argument("--input_len", type=int, default=48, help="Input lookback window (steps)")
    p.add_argument("--horizons", nargs="+", type=int, default=[4, 8, 12],
                   help="Forecast horizons in steps (e.g., 4=1h, 8=2h for 15-min data)")

    # Covariates (rolling rainfall aggregations)
    p.add_argument("--rain_rolls", nargs="+", type=int, default=[4, 8, 12, 24],
                   help="Rolling-sum windows for rainfall (steps)")

    # Splits
    p.add_argument("--val_ratio", type=float, default=0.15, help="Validation fraction")
    p.add_argument("--test_ratio", type=float, default=0.15, help="Test fraction")

    # Training
    p.add_argument("--epochs", type=int, default=40, help="Training epochs")
    p.add_argument("--batch_size", type=int, default=64, help="Batch size")
    p.add_argument("--num_workers", type=int, default=0, help="PyTorch DataLoader workers")

    # Models to include (toggle any off if desired)
    p.add_argument("--use_lstm", action="store_true", help="Include LSTM/GRU (RNNModel)")
    p.add_argument("--use_tcn", action="store_true", help="Include TCN")
    p.add_argument("--use_nbeats", action="store_true", help="Include N-BEATS")
    p.add_argument("--use_tft", action="store_true", help="Include Temporal Fusion Transformer")
    p.add_argument("--use_transformer", action="store_true", help="Include vanilla Transformer")
    p.add_argument("--use_nhits", action="store_true", help="Include N-HiTS")

    # Output
    p.add_argument("--outdir", default="./out_darts", help="Output directory")

    return p
