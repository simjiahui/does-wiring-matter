"""State geometry and empirical dynamics, distinct from graph topology."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance

from .esn import ESN, ridge


def state_geometry(states):
    states = np.asarray(states, dtype=float)
    if states.ndim != 2 or len(states) < 2 or not np.isfinite(states).all():
        raise ValueError("At least two finite state samples required")
    centered = states - states.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    eigenvalues = singular**2 / (len(states) - 1)
    denominator = np.sum(eigenvalues**2)
    dimension = float(eigenvalues.sum() ** 2 / denominator) if denominator > 0 else 0.0
    return {
        "covariance": centered.T @ centered / (len(states) - 1),
        "singular_values": singular,
        "effective_dimension": dimension,
    }


def forgetting(config, inputs):
    """Distance under identical drive, starting from +0.5 and −0.5 states."""
    a, b = ESN(config, inputs.shape[1]), ESN(config, inputs.shape[1])
    a.reset(np.full(config.n, 0.5))
    b.reset(np.full(config.n, -0.5))
    distances = [float(np.linalg.norm(a.state - b.state))]
    for value in inputs:
        distances.append(float(np.linalg.norm(a.step(value) - b.step(value))))
    return np.asarray(distances)


def memory_capacity(config, delays=20, length=2400, washout=100, beta=1e-6):
    """Held-out squared Pearson correlations for past iid input reconstruction.

    A single iid U(−1,1) sequence is driven through the reservoir; first 60%
    fits readouts, remaining 40% evaluates them. Target at t for delay k is u[t−k].
    Current input is excluded (k starts at 1). No clipping or training R² surrogate.
    """
    if not 1 <= delays < length // 4 or washout < 0 or washout + delays >= int(0.6 * length):
        raise ValueError("Memory delays / washout too long for sequence")
    rng = np.random.default_rng(config.seed + 202)
    u = rng.uniform(-1, 1, (length, 1))
    states = ESN(config, 1).collect(u)
    split = int(0.6 * length)
    indices = np.arange(washout + delays, split)
    test = np.arange(split, length)
    targets = np.column_stack([u[:, 0][indices - k] for k in range(1, delays + 1)])
    expected = np.column_stack([u[:, 0][test - k] for k in range(1, delays + 1)])
    predicted = states[test] @ ridge(states[indices], targets, beta)
    scores = []
    for k in range(delays):
        a, b = expected[:, k], predicted[:, k]
        ac, bc = a - a.mean(), b - b.mean()
        denom = np.dot(ac, ac) * np.dot(bc, bc)
        scores.append(float(np.dot(ac, bc) ** 2 / denom) if denom > 1e-24 else 0.0)
    return {
        "delays": np.arange(1, delays + 1),
        "scores": np.array(scores),
        "total": float(sum(scores)),
        "train_samples": len(indices),
        "test_samples": len(test),
        "input_seed": config.seed + 202,
        # Row i of both arrays is test time i; column k - 1 is the input k steps earlier.
        "expected": expected,
        "recalled": predicted,
    }


def attractor_diagnostics(truth, predicted, training_scale, seed=17, max_points=600):
    """Finite-sample distribution/geometry diagnostics, never a dimension estimate.

    Mean/std errors and marginal Wasserstein are normalized by TRAINING std.
    Symmetric nearest-neighbor distance compares clouds in the same scaled frame.
    Lag-one correlation compares dynamics. No temporal alignment is assumed for
    cloud diagnostics. Results depend on horizon and sampling interval.
    """
    truth, predicted = np.asarray(truth), np.asarray(predicted)
    if truth.shape != predicted.shape or truth.ndim != 2 or len(truth) < 3:
        raise ValueError("Aligned finite sample clouds with at least three rows required")
    if not np.isfinite(truth).all() or not np.isfinite(predicted).all():
        raise ValueError("Finite clouds required")
    scale = np.asarray(training_scale)
    if np.any(scale <= 0) or not np.isfinite(scale).all():
        raise ValueError("Positive finite training scales required")
    true, pred = truth / scale, predicted / scale
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(true), size=min(max_points, len(true)), replace=False)
    distances = cdist(true[idx], pred[idx])

    def lag_one(x):
        a, b = x[:-1] - x[:-1].mean(0), x[1:] - x[1:].mean(0)
        denominator = np.sqrt((a * a).sum(0) * (b * b).sum(0))
        return np.divide(
            (a * b).sum(0), denominator, out=np.full(x.shape[1], np.nan), where=denominator > 1e-24
        )

    lag_diff = abs(lag_one(true) - lag_one(pred))
    return {
        "normalized_mean_error": float(np.mean(abs(true.mean(0) - pred.mean(0)))),
        "normalized_std_error": float(np.mean(abs(true.std(0) - pred.std(0)))),
        "marginal_wasserstein": float(
            np.mean([wasserstein_distance(true[:, k], pred[:, k]) for k in range(true.shape[1])])
        ),
        "symmetric_cloud_distance": float((distances.min(0).mean() + distances.min(1).mean()) / 2),
        "lag_one_correlation_error": float(np.mean(lag_diff)),
        "cloud_sample_count": len(idx),
    }
