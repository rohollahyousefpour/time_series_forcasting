"""
train.py
--------
Main runner:
- Loads rainfall & flow
- Aligns by intersection (no resampling), optional light interpolation
- Builds lag/rolling features
- Creates supervised targets for requested horizons
- Trains classical models (and optional deep learning)
- Saves metrics and best-model predictions/plots per horizon
"""

from __future__ import annotations
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import build_arg_parser
from data_loader import (
    load_series,
    align_by_intersection,
    add_features,
    train_val_test_split,
)
from models_sklearn import build_models, fit_and_eval_models


# try importing DL module (optional)
try:
    from models_dl import (
        build_keras_models, fit_eval_keras,
        build_torch_models, fit_eval_torch
    )
    _HAS_DL_MODULE = True
except Exception:
    _HAS_DL_MODULE = False


def main():
    # ---- args ----
    args = build_arg_parser().parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # ---- load series ----
    rain = load_series(args.rain, args.time_col, args.rain_col)
    flow = load_series(args.flow, args.time_col, args.flow_col)

    # ---- align by intersection (no resampling) ----
    df = align_by_intersection(
        {"rain": rain, "flow": flow},
        interpolate=not args.no_interpolate,
        limit=args.interp_limit_steps,
        method=args.interp_method,
    )

    # ---- experiment across horizons ----
    all_metrics = []

    for H in args.horizons:
        # Build feature table
        dfH = add_features(
            df,
            flow_col="flow",
            rain_col="rain",
            flow_lags=args.flow_lags,
            rain_lags=args.rain_lags,
            rain_rolls=args.rain_rolls,
        )

        # Supervised target: predict H steps ahead
        dfH["target"] = dfH["flow"].shift(-H)
        dfH = dfH.dropna()

        # Time-based split
        train, val, test = train_val_test_split(dfH, args.val_ratio, args.test_ratio)

        # Feature matrix (avoid leakage via current "flow")
        feature_cols = [c for c in dfH.columns if c not in ["target", "flow"]]
        Xtr, ytr = train[feature_cols].values, train["target"].values
        Xva, yva = val[feature_cols].values, val["target"].values
        Xte, yte = test[feature_cols].values, test["target"].values

        # ---- classical models ----
        models = build_models(H)
        metrics_df, preds = fit_and_eval_models(models, Xtr, ytr, Xva, yva, Xte, yte)
        metrics_df["horizon_steps"] = H
        metrics_df["horizon_minutes"] = H * args.freq_min

        # ---- optional DL models ----
        if args.use_dl and _HAS_DL_MODULE:
            # Keras (if TF available)
            try:
                from models_dl import build_keras_models, fit_eval_keras
                k_models = build_keras_models(input_dim=Xtr.shape[1], h=H, epochs=args.epochs, batch_size=args.batch_size)
                if k_models:
                    k_df, k_preds = fit_eval_keras(k_models, Xtr, ytr, Xva, yva, Xte, yte)
                    if k_df is not None:
                        k_df["horizon_steps"] = H
                        k_df["horizon_minutes"] = H * args.freq_min
                        metrics_df = pd.concat([metrics_df, k_df], ignore_index=True)
                        preds.update(k_preds)
            except Exception as e:
                print("[WARN] Skipping Keras models:", e)

            # PyTorch (if torch available)
            try:
                from models_dl import build_torch_models, fit_eval_torch
                t_models = build_torch_models(input_dim=Xtr.shape[1], h=H, epochs=args.epochs, batch_size=args.batch_size)
                if t_models:
                    t_df, t_preds = fit_eval_torch(t_models, Xtr, ytr, Xva, yva, Xte, yte)
                    if t_df is not None:
                        t_df["horizon_steps"] = H
                        t_df["horizon_minutes"] = H * args.freq_min
                        metrics_df = pd.concat([metrics_df, t_df], ignore_index=True)
                        preds.update(t_preds)
            except Exception as e:
                print("[WARN] Skipping Torch models:", e)

        # Save metrics per horizon
        metrics_path = os.path.join(args.outdir, f"metrics_H{H}.csv")
        metrics_df.to_csv(metrics_path, index=False)

        # Save predictions for the best model (lowest test_RMSE)
        metrics_sorted = metrics_df.sort_values("test_RMSE", na_position="last")
        best_name = metrics_sorted.iloc[0]["model"]
        yhat = preds.get(best_name, None)
        if yhat is not None:
            pred_df = pd.DataFrame({
                "timestamp": test.index,
                "y_true": yte,
                "y_pred": yhat
            }).set_index("timestamp")
            pred_path = os.path.join(args.outdir, f"pred_best_H{H}.csv")
            pred_df.to_csv(pred_path)

            # Plot actual vs predicted for best model
            plt.figure(figsize=(11, 4))
            plt.plot(pred_df.index, pred_df["y_true"], label="True")
            plt.plot(pred_df.index, pred_df["y_pred"], label=f"Pred ({best_name})", alpha=0.85)
            plt.title(f"Best model @ horizon {H} steps ({H * args.freq_min} min)")
            plt.xlabel("Time")
            plt.ylabel("Flow")
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(args.outdir, f"plot_best_H{H}.png"), dpi=150)
            plt.close()

        # Print quick summary (top-3)
        print(f"\n=== Horizon H={H} steps ({H * args.freq_min} min) ===")
        print(metrics_sorted[["model", "val_RMSE", "test_RMSE", "test_MAE", "test_MAPE", "test_R2"]].head(3).to_string(index=False))

        all_metrics.append(metrics_df)

    # Save combined metrics
    all_df = pd.concat(all_metrics, ignore_index=True)
    all_df.to_csv(os.path.join(args.outdir, "metrics_summary.csv"), index=False)
    print(f"\nAll metrics saved to: {os.path.join(args.outdir, 'metrics_summary.csv')}")


if __name__ == "__main__":
    main()
