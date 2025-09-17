"""
train_darts.py
--------------
Main script:
- Load rain/flow, align by intersection (no resampling)
- Build covariates (rain + rolling sums)
- Convert to Darts TimeSeries (target + past_covariates)
- Train/evaluate multiple Darts deep-learning models per horizon
- Save metrics + best predictions/plots per horizon
"""

from __future__ import annotations
import os
from typing import Dict

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from darts import TimeSeries
from darts.dataprocessing.transformers import Scaler
from darts.metrics import mae, rmse, mape, r2_score

from config_darts import build_arg_parser
from data_darts import load_series, align_by_intersection, add_covariates, to_darts_series, split_train_val_test
from models_darts import build_models_for_horizon


def evaluate_historical(
    model, series: TimeSeries, covs: TimeSeries, start_time, horizon: int
) -> TimeSeries:
    """
    Use historical_forecasts to generate rolling predictions starting at start_time.
    We use past_covariates=covs, stride=1, forecast_horizon=horizon.
    """
    preds = model.historical_forecasts(
        series=series,
        past_covariates=covs,
        start=start_time,
        forecast_horizon=horizon,
        stride=1,
        retrain=False,
        verbose=False,
    )
    # historical_forecasts returns a list of TimeSeries -> stack
    return TimeSeries.from_times_and_values(
        times=pd.concat([p.time_index for p in preds]),
        values=np.concatenate([p.values(copy=False) for p in preds], axis=0),
        columns=series.components
    ).slice_intersect(series)  # ensure alignment


def main():
    args = build_arg_parser().parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # ---------- Load raw series ----------
    rain = load_series(args.rain, args.time_col, args.rain_col).rename("rain")
    flow = load_series(args.flow, args.time_col, args.flow_col).rename("flow")

    # ---------- Align by intersection (no resampling) ----------
    df = align_by_intersection(
        {"flow": flow, "rain": rain},
        interpolate=not args.no_interpolate,
        limit=args.interp_limit_steps,
        method=args.interp_method,
    )
    df.index.name = "time"

    # ---------- Build covariates (rain + rolling sums) ----------
    df_cov = add_covariates(df, rain_col="rain", roll_windows=args.rain_rolls)

    # ---------- Split (time-based) ----------
    df_tr, df_va, df_te = split_train_val_test(df_cov, args.val_ratio, args.test_ratio)

    # ---------- Convert to Darts TimeSeries ----------
    # target series
    y_tr, x_tr = to_darts_series(df_tr, target_col="flow", covar_cols=[c for c in df_tr.columns if c != "flow"])
    y_va, x_va = to_darts_series(df_va, target_col="flow", covar_cols=[c for c in df_va.columns if c != "flow"])
    y_te, x_te = to_darts_series(df_te, target_col="flow", covar_cols=[c for c in df_te.columns if c != "flow"])

    # Also combined (train+val) for retraining before test
    df_trva = pd.concat([df_tr, df_va], axis=0)
    y_trva, x_trva = to_darts_series(df_trva, target_col="flow", covar_cols=[c for c in df_trva.columns if c != "flow"])

    # ---------- Scaling (fit on train only) ----------
    y_scaler = Scaler()
    x_scaler = Scaler()

    y_tr_sc = y_scaler.fit_transform(y_tr)
    x_tr_sc = x_scaler.fit_transform(x_tr)

    y_va_sc = y_scaler.transform(y_va)
    x_va_sc = x_scaler.transform(x_va)

    y_te_sc = y_scaler.transform(y_te)
    x_te_sc = x_scaler.transform(x_te)

    y_trva_sc = y_scaler.transform(y_trva)
    x_trva_sc = x_scaler.transform(x_trva)

    # ---------- Loop over horizons ----------
    all_metrics = []

    for H in args.horizons:
        # Build model zoo for this horizon
        models = build_models_for_horizon(
            h=H,
            input_len=args.input_len,
            epochs=args.epochs,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            use_lstm=args.use_lstm,
            use_tcn=args.use_tcn,
            use_nbeats=args.use_nbeats,
            use_tft=args.use_tft,
            use_transformer=args.use_transformer,
            use_nhits=args.use_nhits,
        )

        metrics_rows = []
        pred_store = {}

        for name, model in models.items():
            # ------ Train on TRAIN ------
            model.fit(series=y_tr_sc, past_covariates=x_tr_sc, verbose=False)

            # ------ Validate via historical_forecasts on VAL ------
            # Use series = TRAIN+VAL, start at beginning of VAL
            y_trainval_sc = y_tr_sc.append(y_va_sc)
            x_trainval_sc = x_tr_sc.append(x_va_sc)

            preds_val_sc = model.historical_forecasts(
                series=y_trainval_sc,
                past_covariates=x_trainval_sc,
                start=y_va_sc.start_time(),
                forecast_horizon=H,
                stride=1,
                retrain=False,
                verbose=False,
            )

            if len(preds_val_sc) == 0:
                # Fallback: single-step prediction at end of train
                preds_val_sc = [model.predict(n=H, past_covariates=x_va_sc)]

            # Stack predictions into a single series
            pred_val_sc = TimeSeries.from_times_and_values(
                times=pd.concat([p.time_index for p in preds_val_sc]),
                values=np.concatenate([p.values(copy=False) for p in preds_val_sc], axis=0),
                columns=y_tr_sc.components
            ).slice_intersect(y_va_sc)

            # Unscale for metrics
            pred_val = y_scaler.inverse_transform(pred_val_sc)
            y_val_true = y_va

            # Metrics (VAL)
            m_val = {
                "model": name,
                "horizon_steps": H,
                "horizon_minutes": H * args.freq_min,
                "val_MAE": float(mae(y_val_true, pred_val)),
                "val_RMSE": float(rmse(y_val_true, pred_val)),
                "val_MAPE": float(mape(y_val_true, pred_val)),
                "val_R2": float(r2_score(y_val_true, pred_val)),
            }

            # ------ Retrain on TRAIN+VAL, then evaluate on TEST ------
            model.fit(series=y_trva_sc, past_covariates=x_trva_sc, verbose=False)
            preds_test_sc = model.historical_forecasts(
                series=y_trva_sc.append(y_te_sc),
                past_covariates=x_trva_sc.append(x_te_sc),
                start=y_te_sc.start_time(),
                forecast_horizon=H,
                stride=1,
                retrain=False,
                verbose=False,
            )
            pred_test_sc = TimeSeries.from_times_and_values(
                times=pd.concat([p.time_index for p in preds_test_sc]),
                values=np.concatenate([p.values(copy=False) for p in preds_test_sc], axis=0),
                columns=y_tr_sc.components
            ).slice_intersect(y_te_sc)

            pred_test = y_scaler.inverse_transform(pred_test_sc)
            y_test_true = y_te

            # Metrics (TEST)
            m_val.update({
                "test_MAE": float(mae(y_test_true, pred_test)),
                "test_RMSE": float(rmse(y_test_true, pred_test)),
                "test_MAPE": float(mape(y_test_true, pred_test)),
                "test_R2": float(r2_score(y_test_true, pred_test)),
            })

            # Store predictions (for best model plotting/saving)
            pred_store[name] = pred_test

            metrics_rows.append(m_val)

        # Save metrics for this horizon
        df_metrics = pd.DataFrame(metrics_rows).sort_values("test_RMSE")
        df_metrics.to_csv(os.path.join(args.outdir, f"metrics_H{H}.csv"), index=False)
        print(f"\n=== H={H} steps ({H*args.freq_min} min) ===")
        print(df_metrics[["model", "val_RMSE", "test_RMSE", "test_MAE", "test_MAPE", "test_R2"]].head(5).to_string(index=False))

        # Save predictions of best model and a plot
        best_name = df_metrics.iloc[0]["model"]
        best_pred = pred_store[best_name]
        best_df = pd.DataFrame({
            "timestamp": best_pred.time_index,
            "y_pred": best_pred.values().reshape(-1),
            "y_true": y_te.slice_intersect(best_pred).values().reshape(-1)
        }).set_index("timestamp")
        best_df.to_csv(os.path.join(args.outdir, f"pred_best_H{H}.csv"))

        plt.figure(figsize=(11,4))
        plt.plot(best_df.index, best_df["y_true"], label="True")
        plt.plot(best_df.index, best_df["y_pred"], label=f"Pred ({best_name})", alpha=0.85)
        plt.title(f"Best Darts model @ H={H} ({H*args.freq_min} min)")
        plt.xlabel("Time"); plt.ylabel("Flow"); plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(args.outdir, f"plot_best_H{H}.png"), dpi=150)
        plt.close()

        all_metrics.append(df_metrics)

    # Combined metrics
    pd.concat(all_metrics, ignore_index=True).to_csv(os.path.join(args.outdir, "metrics_summary.csv"), index=False)
    print(f"\nAll metrics saved to: {os.path.join(args.outdir, 'metrics_summary.csv')}")

if __name__ == "__main__":
    main()
