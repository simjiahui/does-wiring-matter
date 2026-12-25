import numpy as np
import pytest

from reservoir_topology_lab.topologies import Config, input_weights, normalize_radius, recurrent

# Independent literal oracle, n=6; pairs are (target, source), one-based paper notation.
PATH = {(2, 1), (3, 2), (4, 3), (5, 4), (6, 5)}
CYCLE = PATH | {(1, 6)}
LOOPS = {(i, i) for i in range(1, 7)}
SKIP = {(3, 1), (4, 2), (5, 3), (6, 4)}
EXPECTED = {
    "DL": PATH,
    "DLB": PATH | {(1, 2), (2, 3), (3, 4), (4, 5), (5, 6)},
    "SC": CYCLE,
    "CJ": CYCLE | {(1, 4), (4, 1)},
    "SLC": CYCLE | LOOPS,
    "SLFB": CYCLE | {(1, 1), (3, 3), (5, 5), (2, 3), (4, 5)},
    "SLDB": PATH | SKIP | LOOPS,
    "SLFC": SKIP | LOOPS,
    "FC": SKIP,
    "DC": CYCLE | {(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 1)},
}


@pytest.mark.parametrize("kind", EXPECTED)
def test_exact_paper_edges(kind):
    w = recurrent(Config(topology=kind, n=6, mode="paper"))
    assert {(i + 1, j + 1) for i, j in zip(*np.nonzero(w))} == EXPECTED[kind]
    assert np.all(w[w != 0] == 0.1)


@pytest.mark.parametrize("n", [1, 2, 3, 5, 10])
@pytest.mark.parametrize("kind", EXPECTED)
def test_shapes_boundaries_counts(kind, n):
    w = recurrent(Config(topology=kind, n=n, mode="paper"))
    assert w.shape == (n, n)
    assert np.isfinite(w).all()
    if kind == "DL":
        assert np.count_nonzero(w) == n - 1
    if kind == "FC":
        assert np.count_nonzero(w) == max(0, n - 2)
    if kind == "SLFC":
        assert np.count_nonzero(w) == n + max(0, n - 2)
    if kind == "SLDB":
        assert np.count_nonzero(w) == n + n - 1 + max(0, n - 2)


def test_pi_columnwise_and_determinism():
    # 141592 | 653589: odd negative, even positive.
    expected = np.array([[-1, 1], [1, -1], [-1, -1], [-1, -1], [-1, 1], [1, -1]]) * 0.01
    np.testing.assert_array_equal(input_weights(Config(n=6, mode="paper"), 2), expected)
    np.testing.assert_array_equal(
        recurrent(Config(topology="Random")), recurrent(Config(topology="Random"))
    )


def test_no_nilpotent_normalization():
    w = recurrent(Config(topology="DL", n=10))
    assert np.all(np.linalg.eigvals(w) == 0)
    with pytest.raises(ValueError, match="zero-radius"):
        normalize_radius(w, 0.9)
    assert np.isfinite(normalize_radius(w, 0)).all()


def test_random_radius_and_disconnected_zero():
    w = recurrent(Config(topology="Random", n=20, density=0.4))
    assert max(abs(np.linalg.eigvals(w))) == pytest.approx(0.9)
    assert not recurrent(Config(topology="Random", n=2, density=0, radius=0)).any()
    with pytest.raises(ValueError):
        recurrent(Config(topology="Random", n=2, density=0))


@pytest.mark.parametrize("n", [3, 4, 6, 11, 30])
def test_all_edge_count_formulae(n):
    counts = {
        "DL": n - 1,
        "DLB": 2 * (n - 1),
        "SC": n,
        "CJ": n + 2 * ((n - 1) // 3) - (1 if n == 4 else 0),
        "SLC": 2 * n,
        "SLFB": n + (n + 1) // 2 + (n - 1) // 2,
        "SLDB": 3 * n - 3,
        "SLFC": 2 * n - 2,
        "FC": n - 2,
        "DC": 2 * n,
    }
    for kind, expected in counts.items():
        assert np.count_nonzero(recurrent(Config(topology=kind, n=n, mode="paper"))) == expected


def test_paper_overrides_and_random_input_blocks():
    from reservoir_topology_lab.topologies import graph

    a = Config(n=8, topology="CJ", mode="paper", weight=1.2, bias=0, leak=0.2, jump=1)
    b = Config(n=8, topology="CJ", mode="paper", seed=222)
    np.testing.assert_array_equal(recurrent(a), recurrent(b))
    np.testing.assert_array_equal(input_weights(a, 3), input_weights(b, 3))
    inputs = input_weights(Config(n=8, topology="Random", mode="paper"), 3)
    assert np.all(np.count_nonzero(inputs, axis=1) == 1)
    assert np.max(abs(inputs)) <= 0.1
    g = graph(recurrent(Config(n=3, topology="DL")))
    assert set(g.edges()) == {(0, 1), (1, 2)}
