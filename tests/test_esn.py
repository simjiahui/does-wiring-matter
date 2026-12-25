import numpy as np
import pytest
from sklearn.linear_model import Ridge

from reservoir_topology_lab.esn import ESN, ridge
from reservoir_topology_lab.topologies import Config


def test_analytic_recurrence():
    model = ESN(Config(n=1, topology="SC", weight=0.2, input_scale=0.4, leak=0.25, bias=0.1), 1)
    model.reset([0.3])
    expected = 0.75 * 0.3 + 0.25 * np.tanh(0.2 * 0.3 - 0.4 * 0.5 + 0.1)
    assert model.step([0.5])[0] == pytest.approx(expected)
    full = ESN(Config(n=1, mode="paper"), 1)
    assert full.step([2])[0] == pytest.approx(np.tanh(1 - 0.02))


def test_ridge_independent_reference():
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(90, 12)), rng.normal(size=(90, 3))
    reference = Ridge(alpha=0.03, fit_intercept=False, solver="cholesky").fit(x, y)
    np.testing.assert_allclose(ridge(x, y, 0.03), reference.coef_.T, atol=1e-12)
    np.testing.assert_allclose(ridge(x, y, 0), np.linalg.lstsq(x, y, rcond=None)[0], atol=1e-12)
    assert np.isfinite(ridge(np.zeros((5, 4)), np.ones((5, 1)), 0)).all()


def test_explicit_modes_and_state():
    model = ESN(Config(n=5), 1)
    data = np.sin(np.arange(101) * 0.1)[:, None]
    model.fit(data[:-1], data[1:], washout=10)
    state = model.state.copy()
    a = model.autonomous(data[-1], 10)
    model.reset(state)
    b = model.teacher_forced(np.repeat(data[-1:], 10, axis=0))
    assert a.shape == b.shape == (10, 1)
    assert not np.allclose(a[1:], b[1:])
    with pytest.raises(ValueError):
        model.step([np.nan])
