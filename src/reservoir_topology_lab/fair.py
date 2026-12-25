"""Like-for-like comparisons between wirings: matched feedback, equal tuning, a linear baseline.

A shared connection strength is not a fair setting: at weight 0.8 the overall feedback
(spectral radius) of the wirings in this package ranges from 0 to about 1.7. These
helpers fix the feedback instead and let the individual connections differ.
"""

from dataclasses import replace

import numpy as np

from .data import generate
from .esn import ESN
from .topologies import Config, recurrent, spectral_radius

BETAS = tuple(10.0**-k for k in range(1, 10))


def matched(config: Config, feedback: float) -> Config:
    """Return config with spectral radius `feedback`.

    Wirings without any loop (DL, FC) have radius zero at every weight, so there is
    nothing to match. They get weight=feedback, the per-link strength a simple cycle
    has at that feedback.
    """
    if config.mode != "exploratory":
        raise ValueError("Paper mode fixes connection weights; matching needs exploratory mode")
    if config.topology == "Random":
        return replace(config, radius=feedback)
    # Structure, not eigenvalues: solvers can report spurious radii for nilpotent matrices.
    if config.topology in ("DL", "FC"):
        return replace(config, weight=feedback)
    unit = spectral_radius(recurrent(replace(config, weight=1.0)))
    return replace(config, weight=feedback / unit) if unit > 1e-9 else config


def segments(name, length, count, seed=17):
    """`count` separate stretches of data: new draws if stochastic, else later windows."""
    if name in ("Noisy sine", "NARMA10"):
        return [generate(name, length, seed + i) for i in range(count)]
    series = generate(name, length * count, seed)
    return [series[i * length : (i + 1) * length] for i in range(count)]


def lagged(z, lags):
    """Rows [z[t], z[t-1], ..., 1]. Rows before `lags - 1` are zero-padded; discard them."""
    columns = [np.vstack([np.zeros((j, z.shape[1])), z[: len(z) - j]]) for j in range(lags)]
    return np.hstack([*columns, np.ones((len(z), 1))])


def select(designs, targets, train, validation, test, betas=BETAS):
    """Fit every design on train, choose on validation, predict test. Test is never scored."""
    best = (np.inf, None)
    for x in designs:
        # The same solution as esn.ridge, with one decomposition shared by every beta.
        u, s, vt = np.linalg.svd(x[train], full_matrices=False)
        projected = u.T @ targets[train]
        for beta in betas:
            coef = (vt.T * (s / (s * s + beta))) @ projected
            score = np.mean((x[validation] @ coef - targets[validation]) ** 2)
            if score < best[0]:
                best = (score, x[test] @ coef)
    return best[1]


def nrmse(predicted, truth):
    """RMSE in units of the training standard deviation; inputs must be standardized."""
    return float(np.sqrt(np.mean((predicted - truth) ** 2)))


def horizon_experiment(data, kinds, horizons, n=60, seed=17, washout=100):
    """Predict `h` steps ahead directly, for every wiring and a linear baseline.

    Chronological 60/20/20 split by target. Every wiring gets the same tuning budget
    (3 feedback levels x 3 input sizes x 2 biases x 9 ridge values); the linear baseline
    chooses among 5, 20 and 60 past values. All choices use validation only.
    """
    data = np.asarray(data, dtype=float)
    a, b = int(0.6 * len(data)), int(0.8 * len(data))
    z = (data - data[:a].mean(0)) / data[:a].std(0)
    ones = np.ones((len(z), 1))
    designs = {"Linear": [lagged(z, lags) for lags in (5, 20, 60)]}
    for kind in kinds:
        designs[kind] = [
            np.hstack([ESN(cfg, z.shape[1]).collect(z), ones])
            for feedback in (0.5, 0.7, 0.9)
            for scale in (0.1, 0.3, 1.0)
            for bias in (0.0, 0.5)
            for cfg in [
                matched(
                    Config(topology=kind, n=n, input_scale=scale, bias=bias, leak=1.0, seed=seed),
                    feedback,
                )
            ]
        ]
    out = {}
    for h in horizons:
        # Row t predicts z[t + h]; the split boundaries refer to t + h.
        rows = (slice(washout, a - h), slice(a - h, b - h), slice(b - h, len(z) - h))
        y = z[h:]
        predictions = {
            name: select([x[: len(y)] for x in xs], y, *rows) for name, xs in designs.items()
        }
        truth = z[b:]
        predictions["Repeat last value"] = z[b - h : len(z) - h]
        out[h] = {
            "truth": truth,
            "predictions": predictions,
            "errors": {name: nrmse(p, truth) for name, p in predictions.items()},
        }
    return out
