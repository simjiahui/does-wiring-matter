import numpy as np
import pytest

from reservoir_topology_lab.fair import horizon_experiment, lagged, matched, segments
from reservoir_topology_lab.topologies import NAMES, Config, recurrent, spectral_radius


@pytest.mark.parametrize("kind", [k for k in NAMES if k not in ("DL", "FC")])
def test_matched_feedback(kind):
    w = recurrent(matched(Config(topology=kind, n=60), 0.7))
    assert spectral_radius(w) == pytest.approx(0.7, abs=1e-6)


@pytest.mark.parametrize("kind", ["DL", "FC"])
def test_loopless_wirings_use_link_strength(kind):
    w = recurrent(matched(Config(topology=kind, n=60), 0.7))
    assert set(np.unique(w)) == {0.0, 0.7}


def test_paper_mode_cannot_be_matched():
    with pytest.raises(ValueError):
        matched(Config(mode="paper"), 0.7)


def test_lagged_rows():
    x = lagged(np.arange(5.0)[:, None], 3)
    np.testing.assert_array_equal(x[4], [4, 3, 2, 1])


@pytest.mark.parametrize("name", ["Noisy sine", "Lorenz"])
def test_segments_differ(name):
    a, b = segments(name, 100, 2)
    assert a.shape == b.shape and not np.allclose(a, b)


def test_horizon_alignment_and_isolation():
    # A linear recurrence is exactly predictable h steps ahead, so any misalignment shows.
    t = np.arange(800)
    data = np.sin(0.21 * t)[:, None]
    result = horizon_experiment(data, (), (1, 7), washout=60)
    for h in (1, 7):
        assert result[h]["errors"]["Linear"] < 1e-3
        assert result[h]["truth"].shape == (160, 1)
    # Changing the last observation cannot alter any earlier or current prediction.
    changed = data.copy()
    changed[-1] += 100
    other = horizon_experiment(changed, ("SC",), (7,), n=10, washout=60)[7]
    same = horizon_experiment(data, ("SC",), (7,), n=10, washout=60)[7]
    for name in ("Linear", "SC"):
        np.testing.assert_array_equal(other["predictions"][name], same["predictions"][name])
