"""Explicit state transitions and stable SVD ridge readouts, float64 throughout."""

import numpy as np
from scipy import sparse

from .topologies import Config, input_weights, recurrent


def ridge(x, y, beta):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or len(x) == 0:
        raise ValueError("Nonempty aligned two-dimensional design and targets required")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(beta) or beta < 0:
        raise ValueError("Finite data and nonnegative finite beta required")
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    if beta == 0:
        cutoff = np.finfo(float).eps * max(x.shape) * (s[0] if len(s) else 0)
        factors = np.divide(1.0, s, out=np.zeros_like(s), where=s > cutoff)
    else:
        factors = s / (s * s + beta)
    return (vt.T * factors) @ (u.T @ y)


class ESN:
    def __init__(self, config: Config, d: int):
        self.config = config
        self.w = recurrent(config)
        self.win = input_weights(config, d)
        self._w = sparse.csr_matrix(self.w)
        self.p = config.resolved()
        self.state = np.zeros(config.n)
        self.readout = None

    def reset(self, state=None):
        value = np.zeros(self.config.n) if state is None else np.asarray(state, dtype=float)
        if value.shape != (self.config.n,) or not np.isfinite(value).all():
            raise ValueError("Invalid initial state")
        self.state = value.copy()

    def step(self, u):
        u = np.asarray(u, dtype=float)
        if u.shape != (self.win.shape[1],) or not np.isfinite(u).all():
            raise ValueError("Invalid or nonfinite input")
        candidate = np.tanh(self._w @ self.state + self.win @ u + self.p["bias"])
        self.state = (1 - self.p["leak"]) * self.state + self.p["leak"] * candidate
        return self.state.copy()

    def collect(self, inputs):
        return np.asarray([self.step(u) for u in inputs])

    def fit(self, inputs, targets, washout=50, beta=1e-6):
        if len(inputs) != len(targets) or not 0 <= washout < len(inputs):
            raise ValueError(
                "Aligned inputs and targets with washout shorter than training required"
            )
        self.reset()
        states = self.collect(inputs)
        # State-only readout follows Eq. 2; no implicit input shortcut or intercept.
        self.readout = ridge(states[washout:], np.asarray(targets)[washout:], beta)
        return states

    def teacher_forced(self, inputs):
        if self.readout is None:
            raise ValueError("Fit a readout first")
        return self.collect(inputs) @ self.readout

    def autonomous(self, initial_input, steps):
        if self.readout is None or self.readout.shape[1] != self.win.shape[1]:
            raise ValueError("Autonomous mode requires fitted output and input dimensions to match")
        if not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be positive")
        u, outputs = np.asarray(initial_input, dtype=float), []
        for _ in range(steps):
            u = self.step(u) @ self.readout
            if not np.isfinite(u).all() or np.max(np.abs(u)) > 1e10:
                raise ValueError("Autonomous rollout diverged beyond numerical safety threshold")
            outputs.append(u.copy())
        return np.asarray(outputs)
