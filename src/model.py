
"""model.py - lag-feature forecaster for printer failure prediction with standardized features."""
from __future__ import annotations
import numpy as np
from src.core import RidgeRegression, Standardizer, rmse, smape, mae, temporal_split

PREDICT_KIND = "timeseries"
LAGS = [1, 2, 3, 7, 14, 28]


def _cyclic_features(i, period=365, week_period=7):
    """Encode cyclic time features as sin/cos pairs."""
    theta_d = 2.0 * np.pi * i / period
    theta_w = 2.0 * np.pi * (i % week_period) / week_period
    return [np.sin(theta_d), np.cos(theta_d), np.sin(theta_w), np.cos(theta_w)]


def _feat(s):
    """Build feature matrix from lag values and cyclic time features.
    Raises ValueError if the series contains NaN/inf or is too short."""
    s = np.asarray(s, float)
    if not np.isfinite(s).all():
        raise ValueError("Series contains NaN or inf values.")
    if len(s) <= max(LAGS):
        raise ValueError(f"Need more than {max(LAGS)} observations, got {len(s)}.")
    rows, tgt = [], []
    st = max(LAGS)
    for i in range(st, len(s)):
        rows.append([s[i - l] for l in LAGS] + _cyclic_features(i))
        tgt.append(s[i])
    return np.array(rows), np.array(tgt)


def _holdout_split(X, y, test_size=0.2, gap=0):
    """Chronological split with an optional gap between train and test."""
    sp = int(len(X) * (1 - test_size))
    train_end = max(sp - gap, 0)
    return X[:train_end], X[sp:], y[:train_end], y[sp:]


def fit_and_evaluate(data):
    """Train ridge regression with standardized lag features.

    Features have wildly different scales (lag values ~10-40, calendar
    features 0-1).  Without standardization, the L2 penalty is scale-
    dependent: smaller-scale calendar features receive proportionally
    heavier shrinkage than larger-scale lag features, biasing the model.
    Reference: Hastie, Tibshirani, Friedman 'Elements of Statistical
    Learning' (2nd ed.), Sec 3.4.1."""
    s = np.asarray(data["series"], float)
    if not np.isfinite(s).all():
        raise ValueError("Series contains NaN or inf values.")

    X, y = _feat(s)

    gap = max(LAGS)
    X_train, X_test, y_train, y_test = _holdout_split(X, y, test_size=0.2, gap=gap)

    scaler = Standardizer().fit(X_train)
    Xs_tr = scaler.transform(X_train)
    Xs_te = scaler.transform(X_test)

    m = RidgeRegression(alpha=1.0).fit(Xs_tr, y_train)
    pred = m.predict(Xs_te)

    metrics = {
        "n_train": int(len(Xs_tr)),
        "n_test": int(len(Xs_te)),
        "rmse": rmse(y_test, pred),
        "smape_pct": smape(y_test, pred),
        "mae": mae(y_test, pred),
    }
    model_dict = {
        "model": m,
        "scaler": scaler,
        "lags": LAGS,
        "tail": s[-max(LAGS):].tolist(),
    }
    return model_dict, metrics


def forecast_next(model_dict, series=None, step_index=None):
    """Generate a one-step-ahead forecast."""
    s = np.asarray(series if series is not None else model_dict.get("tail", []), float)
    if len(s) < max(model_dict["lags"]):
        raise ValueError(
            f"Need at least {max(model_dict['lags'])} observations for forecast, "
            f"got {len(s)}."
        )
    if step_index is None:
        step_index = len(s)
    f = [s[-l] for l in model_dict["lags"]] + _cyclic_features(step_index)
    f_scaled = model_dict["scaler"].transform(np.array([f]))
    return float(model_dict["model"].predict(f_scaled)[0])


def walk_forward_residuals(s, min_train=110):
    """One-step-ahead residuals from an expanding-window walk-forward fit.

    Each residual at time t is produced by a model fitted ONLY on data
    strictly before t, so the residual distribution used to build
    bootstrap prediction intervals is genuinely out-of-sample. Fitting a
    single model on the full series and then evaluating it on past points
    would return in-sample errors and make the intervals optimistically
    narrow (Hastie, Tibshirani, Friedman, ESL 3rd ed., Sec 8.2).
    """
    s = np.asarray(s, float)
    out = []
    start = max(min_train, max(LAGS) + 1)
    for t in range(start, len(s)):
        try:
            m, _ = fit_and_evaluate({"series": s[:t]})
            res = float(s[t]) - forecast_next(m, list(s[:t]), step_index=t)
            if np.isfinite(res):
                out.append(res)
        except Exception:
            continue
    return np.asarray(out)
