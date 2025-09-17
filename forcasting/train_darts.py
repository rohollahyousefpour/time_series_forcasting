"""
train_darts.py
--------------
Main script:
- Load rain/flow, align by intersection (no resampling)
- Build covariates (rain + rolling sums)
- Regularize to a strict grid (snap-to-grid + full reindex)
- Convert to Darts TimeSeries (NO filling in Darts; pass explicit freq)
- Train/evaluate multiple Darts deep-learning models per horizon
- Save metrics + best predictions/plots per horizon
"""

from __future__ import annotations
import os
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from darts import TimeSeries
from darts.dataprocessing.transformers import Scaler
from darts.metrics import mae, rmse, mape, r2_score

from config_darts import build_arg_parser
from data_darts import (
    load_series,
    align_by_intersection,
    add_covariates,
    regularize_to_freq,
    to_darts_series,
    split_train_val_test,
)
from models_darts import build_models_for_horizon


EXPECTED_COLS: List[str] = [
    "model",
    "horizon_steps", "horizon_minutes",
    "val_MAE", "val_RMSE", "val_MAPE", "val_R2",
    "test_MAE", "test_RMSE", "test_MAPE", "test_R2",
    "error"
]


def ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Make sure all expected metric columns exist (fill with NaN if missing)."""
    for c in EXPECTED_COLS:
        if c not in df.columns:
            df[c] = np.nan
    # keep a clean column order
    return df[EXPECTED_COLS]


def main():
    args = build_arg_parser().parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # derive pandas freq string & snap tolerance
    ts_freq = args.ts_freq or f"{args.freq_min}min"
    snap_tol = args.snap_tolerance or f"{max(1, args.freq_min // 2)}min"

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

    # ---------- Regularize to a strict grid BEFORE Darts ----------
    df_cov = regularize_to_freq(df_cov, freq=ts_freq, snap_tolerance=snap_tol)

    # ---------- Split (time-based) ----------
    df_tr, df_va, df_te = split_train_val_test(df_cov, args.val_ratio, args.test_ratio)

    # ---------- Convert to Darts TimeSeries (no fill; explicit freq) ----------
    cov_tr_cols = [c for c in df_tr.columns if c != "flow"]
    cov_va_cols = [c for c in df_va.columns if c != "flow"]
    cov_te_cols = [c for c in df_te.columns if c != "flow"]

    y_tr, x_tr = to_darts_series(df_tr, target_col="flow", covar_cols=cov_tr_cols, freq=ts_freq)
    y_va, x_va = to_darts_series(df_va, target_col="flow", covar_cols=cov_va_cols, freq=ts_freq)
    y_te, x_te = to_darts_series(df_te, target_col="flow", covar_cols=cov_te_cols, freq=ts_freq)

    df_trva = pd.concat([df_tr, df_va], axis=0)
    cov_trva_cols = [c for c in df_trva.columns if c != "flow"]
    y_trva, x_trva = to_darts_series(df_trva, target_col="flow", covar_cols=cov_trva_cols, freq=ts_freq)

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
    all_metrics: List[pd.DataFrame] = []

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

        if not models:
            print(f"[WARN] No models enabled for H={H}. "
                  f"Turn on at least one of --use_lstm --use_tcn --use_nbeats --use_tft --use_transformer --use_nhits.")
            # write empty metrics file for this horizon and continue
            empty_df = ensure_columns(pd.DataFrame())
            empty_df.to_csv(os.path.join(args.outdir, f"metrics_H{H}.csv"), index=False)
            all_metrics.append(empty_df)
            continue

        metrics_rows: List[dict] = []
        pred_store: Dict[str, TimeSeries] = {}

        for name, model in models.items():
            try:
                # ------ Train on TRAIN ------
                model.fit(series=y_tr_sc, past_covariates=x_tr_sc, verbose=False)

                # ------ Validate via historical_forecasts on TRAIN+VAL, starting at VAL ------
                y_trainval_sc = y_tr_sc.append(y_va_sc)
                x_trainval_sc = x_tr_sc.append(x_va_sc)

                preds_val_sc = model.historical_forecasts(
                    series=y_trainval_sc,
                    past_covariates=x_trainval_sc,
                    start=y_va_sc.start_time(),   # start at beginning of VAL
                    forecast_horizon=H,
                    stride=1,
                    retrain=False,
                    verbose=False,
                )
                if len(preds_val_sc) == 0:
                    # Fallback: single forecast at start of val window
                    preds_val_sc = [model.predict(n=H, past_covariates=x_va_sc)]

                pred_val_sc = TimeSeries.from_times_and_values(
                    times=pd.concat([p.time_index for p in preds_val_sc]),
                    values=np.concatenate([p.values(copy=False) for p in preds_val_sc], axis=0),
                    columns=y_tr_sc.components
                ).slice_intersect(y_va_sc)

                pred_val = y_scaler.inverse_transform(pred_val_sc)
                y_val_true = y_va

                row = {
                    "model": name,
                    "horizon_steps": H,
                    "horizon_minutes": H * args.freq_min,
                    "val_MAE": float(mae(y_val_true, pred_val)),
                    "val_RMSE": float(rmse(y_val_true, pred_val)),
                    "val_MAPE": float(mape(y_val_true, pred_val)),
                    "val_R2": float(r2_score(y_val_true, pred_val)),
                    # reserve test metrics (filled later)
                    "test_MAE": np.nan,
                    "test_RMSE": np.nan,
                    "test_MAPE": np.nan,
                    "test_R2": np.nan,
                    "error": np.nan,
                }

                # ------ Retrain on TRAIN+VAL and evaluate on TEST ------
                model.fit(series=y_trva_sc, past_covariates=x_trva_sc, verbose=False)

                preds_test_sc = model.historical_forecasts(
                    series=y_trva_sc.append(y_te_sc),
                    past_covariates=x_trva_sc.append(x_te_sc),
                    start=y_te_sc.start_time(),   # start at beginning of TEST
                    forecast_horizon=H,
                    stride=1,
                    retrain=False,
                    verbose=False,
                )

                if len(preds_test_sc) > 0:
                    pred_test_sc = TimeSeries.from_times_and_values(
                        times=pd.concat([p.time_index for p in preds_test_sc]),
                        values=np.concatenate([p.values(copy=False) for p in preds_test_sc], axis=0),
                        columns=y_tr_sc.components
                    ).slice_intersect(y_te_sc)

                    pred_test = y_scaler.inverse_transform(pred_test_sc)
                    y_test_true = y_te

                    row.update({
                        "test_MAE": float(mae(y_test_true, pred_test)),
                        "test_RMSE": float(rmse(y_test_true, pred_test)),
                        "test_MAPE": float(mape(y_test_true, pred_test)),
                        "test_R2": float(r2_score(y_test_true, pred_test)),
                    })

                    pred_store[name] = pred_test
                else:
                    row["error"] = "No test predictions from historical_forecasts"

                metrics_rows.append(row)

            except Exception as e:
                # Always append a full row so downstream code doesn't break
                metrics_rows.append({
                    "model": name,
                    "horizon_steps": H,
                    "horizon_minutes": H * args.freq_min,
                    "val_MAE": np.nan, "val_RMSE": np.nan, "val_MAPE": np.nan, "val_R2": np.nan,
                    "test_MAE": np.nan, "test_RMSE": np.nan, "test_MAPE": np.nan, "test_R2": np.nan,
                    "error": str(e),
                })

        # ---- Metrics table (robust) ----
        df_metrics = pd.DataFrame(metrics_rows)
        df_metrics = ensure_columns(df_metrics)

        # Decide sort keys based on availability
        sort_cols: List[str] = []
        if df_metrics["test_RMSE"].notna().any():
            sort_cols.append("test_RMSE")
        if df_metrics["val_RMSE"].notna().any():
            sort_cols.append("val_RMSE")
        # If still nothing to sort by, fall back to 'model' ONLY if present & not all-NaN
        if not sort_cols and "model" in df_metrics.columns:
            sort_cols = ["model"]

        # Sort if we have a valid key; otherwise leave as-is
        if sort_cols and all(col in df_metrics.columns for col in sort_cols):
            df_metrics = df_metrics.sort_values(sort_cols, na_position="last")

        df_metrics.to_csv(os.path.join(args.outdir, f"metrics_H{H}.csv"), index=False)

        # Console summary (safe)
        print(f"\n=== H={H} steps ({H * args.freq_min} min) ===")
        display_cols = ["model", "val_RMSE", "test_RMSE", "test_MAE", "test_MAPE", "test_R2", "error"]
        present = [c for c in display_cols if c in df_metrics.columns]
        if len(df_metrics) > 0 and present:
            print(df_metrics[present].head(5).to_string(index=False))
        else:
            print("[INFO] No metrics to display for this horizon.")

        # ---- Choose best model (test RMSE if present, else val RMSE) ----
        best_row = None
        if df_metrics["test_RMSE"].notna().any():
            best_row = df_metrics.loc[df_metrics["test_RMSE"].idxmin()]
        elif df_metrics["val_RMSE"].notna().any():
            best_row = df_metrics.loc[df_metrics["val_RMSE"].idxmin()]

        if best_row is not None and isinstance(best_row, pd.Series):
            best_name = best_row["model"]
            best_pred = pred_store.get(best_name, None)

            if best_pred is not None:
                best_df = pd.DataFrame({
                    "timestamp": best_pred.time_index,
                    "y_pred": best_pred.values().reshape(-1),
                    "y_true": y_te.slice_intersect(best_pred).values().reshape(-1)
                }).set_index("timestamp")
                best_df.to_csv(os.path.join(args.outdir, f"pred_best_H{H}.csv"))

                plt.figure(figsize=(11, 4))
                plt.plot(best_df.index, best_df["y_true"], label="True")
                plt.plot(best_df.index, best_df["y_pred"], label=f"Pred ({best_name})", alpha=0.85)
                plt.title(f"Best Darts model @ H={H} ({H * args.freq_min} min)")
                plt.xlabel("Time"); plt.ylabel("Flow"); plt.legend(); plt.tight_layout()
                plt.savefig(os.path.join(args.outdir, f"plot_best_H{H}.png"), dpi=150)
                plt.close()
            else:
                print(f"[WARN] Best model '{best_name}' produced no test predictions; skipping plot/export.")
        else:
            print("[WARN] No valid metrics available to pick a best model.")

        all_metrics.append(df_metrics)

    # Combined metrics (if anything ran)
    if all_metrics:
        pd.concat(all_metrics, ignore_index=True).to_csv(
            os.path.join(args.outdir, "metrics_summary.csv"), index=False
        )
        print(f"\nAll metrics saved to: {os.path.join(args.outdir, 'metrics_summary.csv')}")
    else:
        print("\n[INFO] No horizons produced metrics. Check model toggles and data alignment.")


if __name__ == "__main__":
    main()
