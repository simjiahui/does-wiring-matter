"""Chronological next-sample forecasting, with validation-only ridge selection."""

from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import StandardScaler

from .esn import ESN, ridge


def metrics(truth, predicted, scale=None):
    truth, predicted = np.asarray(truth), np.asarray(predicted)
    if truth.shape != predicted.shape or truth.ndim != 2 or not len(truth):
        raise ValueError("Metrics require nonempty aligned row-sample arrays")
    if not np.isfinite(truth).all() or not np.isfinite(predicted).all():
        raise ValueError("Nonfinite predictions")
    err = predicted - truth
    rmse = float(np.sqrt(np.mean(err**2)))
    denom = np.std(truth, axis=0) if scale is None else np.asarray(scale)
    # NRMSE is RMS of per-channel errors divided by fixed training std.
    normalized = np.divide(
        err,
        denom,
        out=np.full_like(err, np.nan, dtype=float),
        where=np.asarray(denom) > np.finfo(float).eps,
    )
    return {
        "RMSE": rmse,
        "MAE": float(np.mean(abs(err))),
        "NRMSE": float(np.sqrt(np.mean(normalized**2))),
    }


@dataclass
class Forecast:
    truth: np.ndarray
    teacher: np.ndarray
    autonomous: np.ndarray
    states: np.ndarray
    beta: float
    validation: list
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    train_end: int
    validation_end: int
    target_indices: np.ndarray
    teacher_metrics: dict
    autonomous_metrics: dict


def forecast(data, config, washout=50, betas=None, train_fraction=0.6, validation_fraction=0.2):
    """Pairs (y[t], y[t+1]); split by TARGET index, state passed only forward.

    Training targets 1..a−1, validation targets a..b−1, test targets b..T−1.
    Scaler sees y[:a] only; β is selected using teacher-forced validation NRMSE.
    Readout is not refit on validation, preserving an unambiguous training-only fit.
    Autonomous test gets y[b−1] once; no test target enters its recurrence.
    """
    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or not np.isfinite(data).all():
        raise ValueError("Finite two-dimensional time series required")
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1 - train_fraction:
        raise ValueError("Positive chronological split fractions must leave a test set")
    a = int(len(data) * train_fraction)
    b = int(len(data) * (train_fraction + validation_fraction))
    if not 0 <= washout < a - 1 or b >= len(data) or b <= a:
        raise ValueError("Not enough data for washout and splits")
    if betas is None:
        if config.mode == "paper":
            betas = (
                (0.0,) + tuple(10.0**-k for k in range(1, 11))
                if config.topology == "Random"
                else tuple(10.0**-k for k in range(1, 18))
            )
        else:
            betas = (1e-8, 1e-6, 1e-4)
    if not betas:
        raise ValueError("At least one ridge candidate required")
    scaler = StandardScaler().fit(data[:a])
    z = scaler.transform(data)
    model = ESN(config, data.shape[1])
    states = model.collect(z[: a - 1])
    val_states = model.collect(z[a - 1 : b - 1])
    test_state = model.state.copy()
    validation, coefficients = [], []
    for beta in betas:
        coef = ridge(states[washout:], z[1:a][washout:], beta)
        score = float(np.sqrt(np.mean((val_states @ coef - z[a:b]) ** 2)))
        validation.append({"beta": float(beta), "validation_NRMSE": score})
        coefficients.append(coef)
    choice = int(np.argmin([v["validation_NRMSE"] for v in validation]))
    model.readout = coefficients[choice]
    model.reset(test_state)
    teacher = scaler.inverse_transform(model.teacher_forced(z[b - 1 : -1]))
    model.reset(test_state)
    autonomous = scaler.inverse_transform(model.autonomous(z[b - 1], len(data) - b))
    return Forecast(
        data[b:].copy(),
        teacher,
        autonomous,
        states,
        float(betas[choice]),
        validation,
        scaler.mean_.copy(),
        scaler.scale_.copy(),
        a,
        b,
        np.arange(b, len(data)),
        metrics(data[b:], teacher, scaler.scale_),
        metrics(data[b:], autonomous, scaler.scale_),
    )
