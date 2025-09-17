"""
models_sklearn.py
-----------------
Classical ML baselines using scikit-learn (and optional XGBoost if installed).
"""

from __future__ import annotations
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, r2_score


# ----- metrics -----

def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true, y_pred) -> float:
    eps = 1e-9
    return float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps))) * 100.0)


# ----- model zoo -----

def build_models(h: int) -> Dict[str, object]:
    """
    Return a dict of model_name -> estimator for a given horizon (h) for labeling.
    Scaling is applied where needed via Pipeline.
    """
    models = {
        f"LinearRegression@H{h}": Pipeline([("scaler", StandardScaler()), ("lr", LinearRegression())]),
        f"RidgeCV@H{h}": Pipeline([("scaler", StandardScaler()), ("ridge", RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0]))]),
        f"LassoCV@H{h}": Pipeline([("scaler", StandardScaler()), ("lasso", LassoCV(alphas=[0.001, 0.01, 0.1, 1.0], max_iter=10000))]),
        f"RandomForest@H{h}": RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
        f"HistGBDT@H{h}": HistGradientBoostingRegressor(random_state=42),
        f"KNN@H{h}": Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsRegressor(n_neighbors=10))]),
        f"SVR@H{h}": Pipeline([("scaler", StandardScaler()), ("svr", SVR(C=10.0, epsilon=0.1))]),
    }

    # Optional: XGBoost if available
    try:
        import xgboost as xgb
        models[f"XGBRegressor@H{h}"] = xgb.XGBRegressor(
            n_estimators=500, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
        )
    except Exception:
        pass

    return models


# ----- fit & evaluate -----

def fit_and_eval_models(models: Dict[str, object], Xtr, ytr, Xva, yva, Xte, yte) -> Tuple[pd.DataFrame, dict]:
    """
    Fit models, evaluate on val/test, and return:
      - metrics DataFrame (sorted by test_RMSE)
      - dict of predictions on test set {name: y_pred_test}
    """
    rows = []
    preds = {}
    for name, model in models.items():
        try:
            model.fit(Xtr, ytr)
            pv = model.predict(Xva)
            pt = model.predict(Xte)
            rows.append({
                "model": name,
                "val_MAE": mean_absolute_error(yva, pv),
                "val_RMSE": rmse(yva, pv),
                "val_MAPE": mape(yva, pv),
                "val_R2": r2_score(yva, pv),
                "test_MAE": mean_absolute_error(yte, pt),
                "test_RMSE": rmse(yte, pt),
                "test_MAPE": mape(yte, pt),
                "test_R2": r2_score(yte, pt),
            })
            preds[name] = pt
        except Exception as e:
            rows.append({
                "model": name,
                "val_MAE": np.nan, "val_RMSE": np.nan, "val_MAPE": np.nan, "val_R2": np.nan,
                "test_MAE": np.nan, "test_RMSE": np.nan, "test_MAPE": np.nan, "test_R2": np.nan,
                "error": str(e)
            })
    df = pd.DataFrame(rows).sort_values("test_RMSE", na_position="last")
    return df, preds
