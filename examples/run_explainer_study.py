"""Compute the numbers shown on the explainer page. Run: python examples/run_explainer_study.py

Writes data/explainer.json. Takes about two minutes on four cores.
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# One BLAS thread per worker; must be set before NumPy loads.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")

from reservoir_topology_lab.diagnostics import memory_capacity  # noqa: E402
from reservoir_topology_lab.fair import horizon_experiment, matched, segments  # noqa: E402
from reservoir_topology_lab.topologies import Config  # noqa: E402

KINDS = ("DL", "SC", "CJ", "Random")
FEEDBACK = (0.5, 0.6, 0.7, 0.8, 0.9)
HORIZONS = (1, 5, 10, 20)
SIGNALS = ("Mackey–Glass", "Lorenz", "Rössler", "Noisy sine", "NARMA10")
DELAYS, REPEATS = 40, 20
RECALL_AFTER, RECALL_COUNT = (1, 5, 15, 30), 24


def memory(job):
    kind, n, feedback, scale, seed = job
    config = matched(Config(topology=kind, n=n, input_scale=scale, leak=1.0, seed=seed), feedback)
    return [round(float(v), 4) for v in memory_capacity(config, delays=DELAYS)["scores"]]


def recall(kind, feedback):
    """The same inputs, as recovered 1, 5, 15 and 30 steps after each one arrived."""
    config = matched(Config(topology=kind, n=60, input_scale=0.1, leak=1.0, seed=0), feedback)
    result = memory_capacity(config, delays=DELAYS)
    # An input that arrived at test time i is recalled k steps later, in row i + k.
    rows = {k: slice(k, k + RECALL_COUNT) for k in RECALL_AFTER}
    return {
        "inputs": [round(float(v), 3) for v in result["expected"][rows[1], 0]],
        "recalled": {
            str(k): [round(float(v), 3) for v in result["recalled"][rows[k], k - 1]]
            for k in RECALL_AFTER
        },
    }


def horizon(job):
    data, seed = job
    result = horizon_experiment(data, KINDS, HORIZONS, seed=seed)
    return {
        h: {
            "errors": r["errors"],
            "truth": [round(float(v), 3) for v in r["truth"][:200, 0]],
            "predictions": {
                k: [round(float(v), 3) for v in p[:200, 0]] for k, p in r["predictions"].items()
            },
        }
        for h, r in result.items()
    }


def main():
    main_jobs = [(k, 60, f, 0.1, s) for k in KINDS for f in FEEDBACK for s in range(REPEATS)]
    grid = [
        (n, f, u) for n in (30, 60, 120) for f in (0.5, 0.7, 0.9, 0.95) for u in (0.03, 0.1, 0.3)
    ]
    grid_jobs = [(k, *g, s) for g in grid for k in KINDS for s in range(100, 105)]
    # Observe one channel. Seeds are kept apart from those that build the random networks.
    windows = [
        (name, i, window[:, :1])
        for name in SIGNALS
        for i, window in enumerate(segments(name, 2000, REPEATS, seed=1000))
    ]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        found = list(pool.map(horizon, [(d, 17 + i) for _, i, d in windows]))
        curves = dict(zip(main_jobs, pool.map(memory, main_jobs, chunksize=4)))
        checks = dict(zip(grid_jobs, pool.map(memory, grid_jobs, chunksize=4)))
    predicted = {name: [r for (n, _, _), r in zip(windows, found) if n == name] for name in SIGNALS}
    report = {
        "settings": {
            "units": 60,
            "memory_input_scale": 0.1,
            "delays": DELAYS,
            "repeats": REPEATS,
            "prediction_data": "20 separate stretches of 2,000 samples per signal, first channel",
        },
        "memory": {
            k: {str(f): [curves[k, 60, f, 0.1, s] for s in range(REPEATS)] for f in FEEDBACK}
            for k in KINDS
        },
        "recall": {k: {str(f): recall(k, f) for f in FEEDBACK} for k in KINDS},
        "memory_checks": [
            {
                "units": n,
                "feedback": f,
                "input_scale": u,
                **{
                    k: round(sum(sum(checks[k, n, f, u, s]) for s in range(100, 105)) / 5, 2)
                    for k in KINDS
                },
            }
            for n, f, u in grid
        ],
        "prediction": {
            name: {
                str(h): {
                    "errors": {
                        k: [round(r[h]["errors"][k], 6) for r in repeats]
                        for k in repeats[0][h]["errors"]
                    },
                    "example": {
                        "truth": repeats[0][h]["truth"],
                        "predictions": repeats[0][h]["predictions"],
                    },
                }
                for h in HORIZONS
            }
            for name, repeats in predicted.items()
        },
    }
    path = Path(__file__).resolve().parents[1] / "data" / "explainer.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, separators=(",", ":"), ensure_ascii=False) + "\n")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
