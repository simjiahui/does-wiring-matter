"""Generate actual, seeded research artifacts; no claims about paper rankings.

Run from repository root: python examples/run_benchmarks.py
"""

import json
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reservoir_topology_lab.data import DATASETS, SETTINGS, generate
from reservoir_topology_lab.diagnostics import attractor_diagnostics, state_geometry
from reservoir_topology_lab.experiments import forecast
from reservoir_topology_lab.plots import network_figure, prediction_figure
from reservoir_topology_lab.topologies import NAMES, Config, recurrent

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
plt.rcParams.update(
    {
        "figure.facecolor": "#0b1220",
        "axes.facecolor": "#101c2e",
        "text.color": "#dce5f0",
        "axes.labelcolor": "#dce5f0",
        "xtick.color": "#a4b4c9",
        "ytick.color": "#a4b4c9",
        "axes.edgecolor": "#30425e",
        "font.size": 10,
    }
)
records = []
started = perf_counter()
for dataset in DATASETS:
    data = generate(dataset, 1600, 17)
    for kind in NAMES:
        config = Config(topology=kind, n=60, seed=17)
        result = forecast(data, config)
        records.append(
            {
                "dataset": dataset,
                "config": asdict(config),
                "teacher": result.teacher_metrics,
                "autonomous": result.autonomous_metrics,
                "selected_beta": result.beta,
                "validation": result.validation,
                "state_dimension": state_geometry(result.states[50:])["effective_dimension"],
                "attractor": attractor_diagnostics(
                    result.truth, result.autonomous, result.scaler_scale
                ),
            }
        )
        if kind == "SC" and dataset in ("Noisy sine", "Lorenz"):
            slug = "sine" if dataset == "Noisy sine" else "lorenz"
            prediction_figure(result).write_html(
                OUT / f"{slug}_forecast.html", include_plotlyjs=True
            )
            np.savez_compressed(
                OUT / f"{slug}_forecast.npz",
                truth=result.truth,
                teacher=result.teacher,
                autonomous=result.autonomous,
                target_indices=result.target_indices,
                config=json.dumps(asdict(config)),
                beta=result.beta,
            )
            fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
            for values, label, color in [
                (result.truth, "Observed", "#c5d0dd"),
                (result.teacher, "Teacher-forced", "#16c7ae"),
                (result.autonomous, "Autonomous", "#ffb86b"),
            ]:
                ax.plot(result.target_indices, values[:, 0], label=label, color=color, lw=1.3)
            ax.set(
                title=f"{dataset} · SC · N=60 · seed=17",
                xlabel="Target sample index",
                ylabel="Observed channel 1",
            )
            ax.legend(facecolor="#101c2e", labelcolor="#dce5f0")
            fig.savefig(OUT / f"{slug}_forecast.png", dpi=180)
            fig.savefig(OUT / f"{slug}_forecast.svg")
            plt.close(fig)
            if dataset == "Lorenz":
                fig = plt.figure(figsize=(10, 5), layout="constrained")
                for i, (values, label, color) in enumerate(
                    [
                        (result.truth, "Observed", "#c5d0dd"),
                        (result.autonomous, "Autonomous", "#16c7ae"),
                    ]
                ):
                    ax = fig.add_subplot(1, 2, i + 1, projection="3d")
                    ax.plot(*values.T, color=color, lw=0.8)
                    ax.set(title=label, xlabel="x", ylabel="y", zlabel="z")
                fig.suptitle("Lorenz · held-out 320-step phase trajectories · SC, N=60")
                fig.savefig(OUT / "lorenz_phase.png", dpi=180)
                plt.close(fig)
    print(f"Completed {dataset}", flush=True)

report = {
    "description": (
        "Exploratory one-seed demonstration; no hyperparameter optimization or paper reproduction"
    ),
    "length": 1600,
    "train_fraction": 0.6,
    "validation_fraction": 0.2,
    "washout": 50,
    "ridge_grid": [1e-8, 1e-6, 1e-4],
    "integration": SETTINGS,
    "python": platform.python_version(),
    "versions": {k: version(k) for k in ["numpy", "scipy", "networkx", "scikit-learn"]},
    "elapsed_seconds": perf_counter() - started,
    "records": records,
}
(OUT / "benchmark.json").write_text(json.dumps(report, indent=2))
network_figure(recurrent(Config(n=30, topology="CJ", mode="paper"))).write_html(
    OUT / "cj_network.html", include_plotlyjs=True
)
fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
subset = [r for r in records if r["dataset"] == "Noisy sine"]
ax.bar(
    [r["config"]["topology"] for r in subset],
    [r["teacher"]["NRMSE"] for r in subset],
    color="#16c7ae",
)
ax.set(
    title="Controlled noisy-sine forecast · N=60 · one seed, no tuning beyond ridge",
    ylabel="Teacher-forced NRMSE (training standard deviation)",
    xlabel="Architecture",
)
fig.savefig(OUT / "comparison.png", dpi=180)
fig.savefig(OUT / "comparison.svg")
print(f"Saved {len(records)} runs to {OUT}; {report['elapsed_seconds']:.2f}s", flush=True)
