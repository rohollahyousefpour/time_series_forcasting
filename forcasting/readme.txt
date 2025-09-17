
 1) Data loading & preparation (`data_darts.py`)

 1.1 Reading CSVs → `load_series(path, time_col, value_col)`

 What it does

   Reads a CSV into a `pandas.Series` whose index is the parsed datetime and whose values are the numeric measurement.
   If you set `time_col='auto'` (default), it auto-detects a likely time column by name (`time`, `date`, etc.) or by trying to parse all columns and picking one that parses as dates for most rows.
   If you set `value_col='auto'` (default), it chooses the most “numeric” column (fewest NaNs, more variance) that isn’t the time column.
   Removes duplicates and NaNs in the series values; sorts by time.
 Input expectation

   A CSV with at least one time-like column and one numeric column.
   Mixed formats are OK; the function uses `pd.to_datetime(..., dayfirst=True)` and `pd.to_numeric(..., errors="coerce")`.
 Output

   A `pd.Series` with `DatetimeIndex` and float values.
   Example: `rain = load_series("rain.csv", "Timestamp", "Rain_mm")`.

 1.2 Aligning two series by exact overlap → `align_by_intersection(series_map, ...)`

 What it does

   Given a dictionary like `{"flow": flow_series, "rain": rain_series}`, it finds the intersection of timestamps (no resampling).
   Reindexes both series on that common set of timestamps.
   Optionally performs small-gap interpolation (you can disable with `--no_interpolate`).
 Why

   Ensures flow and rain samples refer to the exact same instants.
 Output

   A `pd.DataFrame` with named columns (e.g., `flow`, `rain`) and a `DatetimeIndex`.

 1.3 Snap to an exact time grid → `regularize_to_freq(df, freq="15min", snap_tolerance="7min")`

 Why this is needed

   Darts TimeSeries require a regular frequency (e.g., exactly every 15 minutes).
   Real logger data may be a few seconds/minutes off the grid or miss some samples.
 What it does

  1. Rounds each timestamp to the nearest grid tick (e.g., to the nearest 15-minute mark).
  2. Drops any rows whose timestamp is too far from the nearest tick (beyond `snap_tolerance`).
  3. Removes duplicates caused by rounding collisions.
  4. Reindexes to a full regular range from min to max time, so missing samples show up as NaN.
 Parameters to tune

   `freq`: your cadence (e.g., `"15min"`, `"5min"`, `"30s"`, `"1H"`). Usually set via `--ts_freq` or `--freq_min`.
   `snap_tolerance`: how far off-grid a stamp can be and still be rounded into place. Default \~half the frequency.
 Output

   A perfectly regular `DataFrame` (strict grid); NaNs indicate true gaps.

 1.4 Feature engineering → `add_covariates(df, rain_col, roll_windows)`

 What it does

   Adds rolling rainfall sums as covariates, e.g., `rain_rollsum4`, `rain_rollsum8`, …
   Window sizes are in steps (e.g., for 15-min data, `4` ≈ 1 hour).
 Why

   Hydrologic response depends on accumulated rainfall over multiple hours, not just the instantaneous rate.

 1.5 Convert to Darts series → `to_darts_series(df, target_col, covar_cols, freq)`

 What it does

   Converts the (regularized) `DataFrame` to:

     Target `TimeSeries` (`flow`)
     Past covariates `TimeSeries` (multivariate: `rain`, `rain_rollsum`, …)
   Uses `fill_missing_dates=False` because you already regularized the data; also passes the explicit `freq`.
 Why

   Darts models accept target and past\_covariates; the latter can be multiple columns.

 1.6 Time-based split → `split_train_val_test(df, val_ratio, test_ratio)`

 What it does

   Splits the regularized `DataFrame` sequentially (no shuffling) into train, validation, test by ratios (e.g., 70/15/15).
 Why

   Time series require chronological integrity—no leakage from future to past.

---

 2) Model definitions (`models_darts.py`)

 2.1 `build_models_for_horizon(h, input_len, ...)`

 Purpose

   Creates a dictionary of Darts models configured for a specific forecast horizon `h` (in steps).
   You can toggle which models to include using CLI flags (LSTM/GRU, TCN, N-BEATS, TFT, Transformer, N-HiTS).
 Common constructor args

   `input_chunk_length=input_len`: how much lookback history the model sees per training sample.
   `output_chunk_length=h`: multi-step output length for models that support it (RNN ignores it—always 1 internally).
   `batch_size`, `n_epochs`, `random_state`, `pl_trainer_kwargs` (CPU/GPU choice).
 RNN specifics

   We set `training_length=input_len` to satisfy Darts’ constraint (must be ≥ `input_chunk_length`).
   Darts prints “ignoring output\_chunk\_length” for RNN—it’s normal. Multi-step forecasting is achieved by rolling predictions.

> Note: We removed `num_loader_workers` from constructors (Darts expects it in `.fit()` calls).

---

 3) Training pipeline (`train_darts.py`)

 3.1 Parse CLI, derive frequency & tolerance

 `--freq_min` or `--ts_freq` determine the sampling frequency.
 `--snap_tolerance` defaults to \~half the frequency.

 3.2 Load → align → engineer → regularize

1. `load_series()` for rain and flow
2. `align_by_intersection()` ensures both are sampled at the same timestamps
3. `add_covariates()` adds rolling rainfall sums
4. `regularize_to_freq()` snaps to exact grid and fills the full range (NaNs for gaps)

 3.3 Split & TimeSeries conversion

 `split_train_val_test()` into train/val/test DataFrames.
 `to_darts_series()` creates:

   Target series `y_tr`, `y_va`, `y_te`
   Past covariates `x_tr`, `x_va`, `x_te`
 Also prepares a train+val set for final retraining before testing.

 3.4 Scaling

 Uses Darts’ `Scaler`:

   Fit on train only
   Transform train/val/test target and covariates separately
 Why: stabilize training and make models less sensitive to scale.

 3.5 Train/validate/test loop (per horizon)

For each forecast horizon `H`:

1. Build models: `build_models_for_horizon(H, input_len=..., ...)`
2. For each model:

    Fit on TRAIN:
     `model.fit(y_tr_sc, past_covariates=x_tr_sc, num_loader_workers=args.num_workers)`
    Validate on VAL using rolling origin:

      Build a TRAIN+VAL timeline (`y_trainval_sc`, `x_trainval_sc`)
      Use `historical_forecasts(...)` starting at beginning of VAL with `forecast_horizon=H`, `stride=1`
      Stack predictions, inverse-scale, compute VAL metrics
    Retrain on TRAIN+VAL, then evaluate on TEST similarly; compute TEST metrics
    Store predictions for the best model
3. Metrics table

    Robust handling: if a model errors, the code logs an `"error"` text and fills metrics with `NaN`, so the run never crashes.
    Results saved to `outdir/metrics_H{H}.csv` and summarized in `metrics_summary.csv`.
4. Best model selection & plotting

    Picks lowest test RMSE (fallback to val RMSE if no test metrics).
    Saves a CSV of the best model’s predictions on TEST and a PNG plot overlaying `True vs Pred`.

> Note on RNN multi-step: RNN predicts one step at a time; `historical_forecasts(forecast_horizon=H)` handles rolling multi-step prediction internally.

---

 4) How to run

 Enable models explicitly (recommended)

```bat
python train_darts.py ^
  --rain "D:\...\1_rain(West).csv" ^
  --flow "D:\...\2_Flow (Lexden).csv" ^
  --outdir ".\out_darts" ^
  --input_len 48 --horizons 4 8 12 ^
  --use_lstm --use_tcn --use_nbeats --use_tft --use_transformer --use_nhits ^
  --epochs 40 --batch_size 64 ^
  --ts_freq "15min"
```

 Or auto-enable all if none selected

Add this snippet right after `args = build_arg_parser().parse_args()` in `train_darts.py`:

```python
if not any([args.use_lstm, args.use_tcn, args.use_nbeats, args.use_tft, args.use_transformer, args.use_nhits]):
    args.use_lstm = args.use_tcn = args.use_nbeats = args.use_tft = args.use_transformer = args.use_nhits = True
    print("[INFO] No model flags provided; enabling all models by default.")
```

---

 5) Customization tips

 Different cadence: Use `--ts_freq "5min"` (and adjust `--snap_tolerance`, e.g., `"2min"`).
 Stricter snapping: Lower tolerance (e.g., `"1min"`) to drop off-grid records rather than rounding far timestamps.
 Extra covariates: Add more in `add_covariates()` (e.g., moving averages/standard deviations, antecedent rainfall indices).
 GPU: Change `pl_trainer_kwargs={"accelerator": "cuda", "devices": 1}` in `models_darts.py`.
 RNN training length: You can set `training_length=input_len + H` to give the RNN a bit more context per sample.

---

 6) Minimal “from scratch” example (just to cement the idea)

```python
from data_darts import load_series, align_by_intersection, add_covariates, regularize_to_freq, to_darts_series, split_train_val_test
from models_darts import build_models_for_horizon
from darts.dataprocessing.transformers import Scaler
from darts.metrics import rmse

 load
rain = load_series("rain.csv", time_col="auto", value_col="auto").rename("rain")
flow = load_series("flow.csv", time_col="auto", value_col="auto").rename("flow")

 align + features + regularize
df = align_by_intersection({"flow": flow, "rain": rain})
df = add_covariates(df, rain_col="rain", roll_windows=[4,8,12,24])
df = regularize_to_freq(df, freq="15min", snap_tolerance="7min")

 split + to darts
df_tr, df_va, df_te = split_train_val_test(df, 0.15, 0.15)
y_tr, x_tr = to_darts_series(df_tr, "flow", [c for c in df_tr.columns if c!="flow"], freq="15min")
y_va, x_va = to_darts_series(df_va, "flow", [c for c in df_va.columns if c!="flow"], freq="15min")
y_te, x_te = to_darts_series(df_te, "flow", [c for c in df_te.columns if c!="flow"], freq="15min")

 scale
ys, xs = Scaler(), Scaler()
y_tr_sc, x_tr_sc = ys.fit_transform(y_tr), xs.fit_transform(x_tr)
y_va_sc, x_va_sc = ys.transform(y_va), xs.transform(x_va)
y_te_sc, x_te_sc = ys.transform(y_te), xs.transform(x_te)

 model
models = build_models_for_horizon(h=8, input_len=48, epochs=20, batch_size=64,
                                  use_lstm=True, use_tcn=False, use_nbeats=False,
                                  use_tft=False, use_transformer=False, use_nhits=False)

m = list(models.values())[0]
m.fit(series=y_tr_sc, past_covariates=x_tr_sc, num_loader_workers=0)
preds = m.historical_forecasts(series=y_tr_sc.append(y_va_sc),
                               past_covariates=x_tr_sc.append(x_va_sc),
                               start=y_va_sc.start_time(), forecast_horizon=8, stride=1, retrain=False)
 stack + inverse scale + metric
import pandas as pd, numpy as np
from darts import TimeSeries
pred_va_sc = TimeSeries.from_times_and_values(
    times=pd.concat([p.time_index for p in preds]),
    values=np.concatenate([p.values(copy=False) for p in preds], axis=0),
    columns=y_tr_sc.components
).slice_intersect(y_va_sc)
print("VAL RMSE:", rmse(y_va, ys.inverse_transform(pred_va_sc)))
```
