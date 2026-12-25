"""Seeded scalar benchmarks and uniformly sampled continuous chaotic systems."""

import numpy as np
from scipy.integrate import solve_ivp

DATASETS = ["Noisy sine", "NARMA10", "Mackey–Glass", "Lorenz", "Rössler"]
SETTINGS = {
    "Noisy sine": "sin(0.06 t) + 0.3 sin(0.017 t); Gaussian noise σ=0.03; sample interval 1",
    "NARMA10": "u~U(0,0.5); y[t+1]=0.3y[t]+0.05y[t]Σ(y[t−9:t])+1.5u[t−9]u[t]+0.1; burn 300",
    "Mackey–Glass": (
        "dx/dt=0.2x(t−17)/(1+x(t−17)^10)−0.1x; history 1.2; RK4 h=0.1; sample 1; burn 300"
    ),
    "Lorenz": "σ=10, ρ=28, β=8/3; initial (1,1,1); DOP853 rtol=1e−9 atol=1e−11; Δt=0.02; burn 30",
    "Rössler": "a=b=0.2, c=5.7; initial (1,1,1); DOP853 rtol=1e−9 atol=1e−11; Δt=0.1; burn 100",
}


def generate(name="Noisy sine", length=1600, seed=17):
    if name not in DATASETS or not isinstance(length, int) or length < 50:
        raise ValueError("Known dataset and length >= 50 required")
    rng = np.random.default_rng(seed)
    if name == "Noisy sine":
        t = np.arange(length)
        values = np.sin(0.06 * t) + 0.3 * np.sin(0.017 * t) + rng.normal(0, 0.03, length)
        return values[:, None]
    if name == "NARMA10":
        total = length + 300
        u, y = rng.uniform(0, 0.5, total), np.zeros(total)
        for t in range(9, total - 1):
            y[t + 1] = (
                0.3 * y[t] + 0.05 * y[t] * y[t - 9 : t + 1].sum() + 1.5 * u[t - 9] * u[t] + 0.1
            )
        return y[300:, None]
    if name == "Mackey–Glass":
        # Method of steps with h << delay. Stage-delayed values linearly interpolated
        # from the already computed history; all stage delays lie strictly in the past.
        h, delay, burn = 0.1, 17.0, 300
        total = (length + burn) * 10
        x = np.empty(total + 1)
        x[0] = 1.2

        def past(time, last):
            if time <= 0:
                return 1.2
            index = time / h
            lo = int(np.floor(index))
            hi = min(lo + 1, last)
            return x[lo] + (index - lo) * (x[hi] - x[lo])

        def f(value, time, last):
            delayed = past(time - delay, last)
            return 0.2 * delayed / (1 + delayed**10) - 0.1 * value

        for k in range(total):
            t = k * h
            a = f(x[k], t, k)
            b = f(x[k] + h * a / 2, t + h / 2, k)
            c = f(x[k] + h * b / 2, t + h / 2, k)
            d = f(x[k] + h * c, t + h, k)
            x[k + 1] = x[k] + h * (a + 2 * b + 2 * c + d) / 6
        return x[burn * 10 : total : 10, None]
    if name == "Lorenz":
        dt, burn = 0.02, 30.0

        def rhs(t, u):
            x, y, z = u
            return [10 * (y - x), x * (28 - z) - y, x * y - 8 * z / 3]
    else:
        dt, burn = 0.1, 100.0

        def rhs(t, u):
            x, y, z = u
            return [-y - z, x + 0.2 * y, 0.2 + z * (x - 5.7)]

    times = burn + np.arange(length) * dt
    sol = solve_ivp(
        rhs, (0, times[-1]), [1.0, 1.0, 1.0], method="DOP853", t_eval=times, rtol=1e-9, atol=1e-11
    )
    if not sol.success or sol.y.shape[1] != length:
        raise RuntimeError(f"Integration failed: {sol.message}")
    return sol.y.T
