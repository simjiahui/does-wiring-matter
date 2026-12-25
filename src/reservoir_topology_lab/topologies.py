"""Paper-first recurrent matrices. W[target, source] is a directed edge.

See docs/IMPLEMENTATION_AUDIT.md for explicit paper/library disagreements.
"""

from dataclasses import asdict, dataclass
from functools import lru_cache

import mpmath
import networkx as nx
import numpy as np

NAMES = {
    "DL": "Delay Line",
    "DLB": "Delay Line with Feedback",
    "SC": "Simple Cycle",
    "CJ": "Cycle with Jumps",
    "SLC": "Self-Loop Cycle",
    "SLFB": "Self-Loop Feedback Cycle",
    "SLDB": "Self-Loop Delay Line with Backward Connections",
    "SLFC": "Self-Loop with Forward Skip Connections",
    "FC": "Forward Skip Connections",
    "DC": "Double Cycle",
    "Random": "Random ESN",
}


@dataclass(frozen=True)
class Config:
    topology: str = "SC"
    n: int = 60
    mode: str = "exploratory"
    weight: float = 0.8
    input_scale: float = 0.3
    leak: float = 0.8
    bias: float = 0.0
    jump: int = 3
    density: float = 0.1
    radius: float = 0.9
    seed: int = 17

    def __post_init__(self):
        if self.topology not in NAMES or self.mode not in ("paper", "exploratory"):
            raise ValueError("Unknown topology or mode")
        if not isinstance(self.n, int) or not 1 <= self.n <= 1000:
            raise ValueError("n must be an integer in [1, 1000]")
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not isinstance(self.jump, int) or self.jump < 1:
            raise ValueError("jump must be a positive integer")
        values = [self.weight, self.input_scale, self.leak, self.bias, self.density, self.radius]
        if not np.isfinite(values).all() or not 0 < self.leak <= 1:
            raise ValueError("Finite parameters and 0 < leak <= 1 required")
        if self.weight < 0 or self.input_scale < 0 or self.radius < 0:
            raise ValueError("Weight, input scale, and radius must be nonnegative")
        if not 0 <= self.density <= 1:
            raise ValueError("density must be in [0, 1]")

    def resolved(self):
        """Paper architecture parameters; n is retained for scalable demonstrations."""
        params = asdict(self)
        if self.mode == "paper":
            params.update(
                leak=1.0,
                input_scale=0.1 if self.topology == "Random" else 0.01,
                bias=0.0 if self.topology == "Random" else 1.0,
                weight=0.1,
                jump=3,
            )
        return params


def spectral_radius(w):
    return float(np.max(np.abs(np.linalg.eigvals(w))))


def normalize_radius(w, radius):
    """Reject undefined normalization; never add edges to rescue a degenerate draw."""
    if radius == 0:
        return np.zeros_like(w)
    rho = spectral_radius(w)
    if rho <= np.finfo(float).eps:
        raise ValueError(
            "Cannot normalize zero-radius / nilpotent matrix; increase density or size"
        )
    return w * (radius / rho)


def recurrent(config: Config):
    p = config.resolved()
    n, r, kind = p["n"], p["weight"], p["topology"]
    if kind == "Random":
        rng = np.random.default_rng(p["seed"])
        w = rng.uniform(-1, 1, (n, n)) * (rng.random((n, n)) < p["density"])
        return normalize_radius(w, p["radius"])
    w = np.zeros((n, n))
    if kind in {"DL", "DLB", "SC", "CJ", "SLC", "SLFB", "SLDB", "DC"}:
        for i in range(n - 1):
            w[i + 1, i] = r
    if kind in {"SC", "CJ", "SLC", "SLFB", "DC"}:
        w[0, n - 1] = r
    if kind in {"DLB", "DC"}:
        for i in range(n - 1):
            w[i, i + 1] = r
    if kind == "DC":
        w[n - 1, 0] = r
    if kind == "CJ":
        for i in range(0, n - p["jump"], p["jump"]):
            w[i, i + p["jump"]] = r
            w[i + p["jump"], i] = r
    if kind in {"SLDB", "SLFC", "FC"}:
        for i in range(n - 2):
            w[i + 2, i] = r
    if kind in {"SLC", "SLDB", "SLFC"}:
        np.fill_diagonal(w, r)
    if kind == "SLFB":
        for i in range(n):
            if i % 2 == 0:  # odd one-based i: self-loop
                w[i, i] = r
            elif i + 1 < n:  # even one-based target i: W[i,i+1]
                w[i, i + 1] = r
    return w


@lru_cache(maxsize=32)
def pi_digits(count):
    """Decimal digits after the decimal point; local arbitrary precision context."""
    ctx = mpmath.mp.clone()
    ctx.dps = count + 20
    return str(ctx.pi).split(".")[1][:count]


def input_weights(config, d):
    if not isinstance(d, int) or d < 1:
        raise ValueError("Input dimension must be a positive integer")
    p = config.resolved()
    if config.topology == "Random":
        rng = np.random.default_rng(config.seed + 1)
        if config.mode == "paper":
            w = np.zeros((config.n, d))
            # Contiguous, balanced blocks: each node receives exactly one channel.
            for channel, rows in enumerate(np.array_split(np.arange(config.n), d)):
                w[rows, channel] = rng.uniform(-p["input_scale"], p["input_scale"], len(rows))
            return w
        return rng.uniform(-p["input_scale"], p["input_scale"], (config.n, d))
    signs = np.array([1 if int(c) % 2 == 0 else -1 for c in pi_digits(config.n * d)])
    return p["input_scale"] * signs.reshape((config.n, d), order="F")


def graph(w):
    return nx.from_numpy_array(w.T, create_using=nx.DiGraph)


def graph_statistics(w):
    g = graph(w)
    return {
        "nodes": len(g),
        "edges": g.number_of_edges(),
        "self_loops": nx.number_of_selfloops(g),
        "weak_components": nx.number_weakly_connected_components(g),
        "strong_components": nx.number_strongly_connected_components(g),
        "mean_in_degree": float(np.mean([v for _, v in g.in_degree()])),
        "mean_out_degree": float(np.mean([v for _, v in g.out_degree()])),
        "spectral_radius": spectral_radius(w),
    }
