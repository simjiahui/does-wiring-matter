import numpy as np
import pytest

from reservoir_topology_lab.data import DATASETS, generate
from reservoir_topology_lab.diagnostics import (
    attractor_diagnostics,
    forgetting,
    memory_capacity,
    state_geometry,
)
from reservoir_topology_lab.experiments import forecast, metrics
from reservoir_topology_lab.topologies import Config


@pytest.mark.parametrize("dataset", DATASETS)
def test_generators_and_forecasts(dataset):
    data = generate(dataset, 400)
    assert data.shape == (400, 3 if dataset in ["Lorenz", "Rössler"] else 1)
    assert np.isfinite(data).all()
    np.testing.assert_array_equal(data, generate(dataset, 400))
    result = forecast(data, Config(n=18), washout=20)
    assert len(result.teacher) == len(result.autonomous) == 80
    assert np.isfinite(result.teacher_metrics["NRMSE"])
    assert np.isfinite(result.autonomous_metrics["RMSE"])


def test_alignment_and_no_leakage():
    data = generate("Noisy sine", 500)
    result = forecast(data, Config(n=12), washout=20)
    np.testing.assert_array_equal(result.truth, data[400:])
    np.testing.assert_array_equal(result.target_indices, np.arange(400, 500))
    np.testing.assert_allclose(result.scaler_mean, data[:300].mean(0))
    changed = data.copy()
    changed[400:] += 1000
    other = forecast(changed, Config(n=12), washout=20)
    np.testing.assert_array_equal(result.scaler_mean, other.scaler_mean)
    np.testing.assert_array_equal(result.states, other.states)
    np.testing.assert_array_equal(result.autonomous, other.autonomous)
    assert result.validation == other.validation
    assert result.beta == other.beta
    # Validation perturbation cannot change scaling, training states, or ridge
    # when a single predetermined beta is used.
    changed = data.copy()
    changed[300:400] += 10
    other = forecast(changed, Config(n=12), washout=20, betas=(1e-6,))
    np.testing.assert_array_equal(result.states, other.states)
    np.testing.assert_array_equal(result.scaler_mean, other.scaler_mean)


def test_constant_and_bad_splits():
    result = forecast(np.ones((200, 1)), Config(n=6), washout=10)
    assert np.isfinite(result.teacher).all()
    with pytest.raises(ValueError):
        forecast(np.ones((20, 1)), Config(), washout=20)
    assert np.isnan(metrics(np.ones((3, 1)), np.ones((3, 1)))["NRMSE"])


def test_geometry_known_examples_and_centering():
    x = np.array([[1.0, 0], [-1, 0], [0, 1], [0, -1]])
    assert state_geometry(x)["effective_dimension"] == pytest.approx(2.0)
    assert state_geometry(x + 100)["effective_dimension"] == pytest.approx(2.0)
    assert state_geometry(np.column_stack([x[:, 0], x[:, 0]]))[
        "effective_dimension"
    ] == pytest.approx(1.0)
    assert state_geometry(np.ones((10, 3)))["effective_dimension"] == 0
    np.testing.assert_allclose(state_geometry(x)["covariance"], np.cov(x, rowvar=False))


def test_memory_held_out_and_forgetting():
    # A weak, nearly linear delay line retains the first few past iid samples.
    cfg = Config(n=12, topology="DL", weight=0.9, input_scale=0.01, leak=1.0)
    mc = memory_capacity(cfg, delays=5, length=1500, beta=1e-12)
    assert mc["test_samples"] == 600
    assert mc["total"] > 3
    assert np.all((mc["scores"] >= 0) & (mc["scores"] <= 1 + 1e-12))
    distance = forgetting(cfg, np.zeros((30, 1)))
    assert distance[0] == pytest.approx(np.sqrt(12))
    assert distance[12] == 0


def test_attractor_identity_and_shift():
    truth = generate("Lorenz", 100)
    diag = attractor_diagnostics(truth, truth, np.ones(3))
    for key in [
        "normalized_mean_error",
        "normalized_std_error",
        "marginal_wasserstein",
        "symmetric_cloud_distance",
        "lag_one_correlation_error",
    ]:
        assert diag[key] == pytest.approx(0)
    shifted = attractor_diagnostics(truth, truth + 2, np.ones(3))
    assert shifted["normalized_mean_error"] == pytest.approx(2.0)


def test_forecast_alignment_against_explicit_sequence():
    from reservoir_topology_lab.esn import ESN

    data, cfg = generate("Noisy sine", 250), Config(n=10)
    result = forecast(data, cfg, washout=10, betas=(1e-6,))
    z = (data - result.scaler_mean) / result.scaler_scale
    model = ESN(cfg, 1)
    model.fit(z[:149], z[1:150], washout=10, beta=1e-6)
    model.teacher_forced(z[149:199])
    state = model.state.copy()
    first = (model.step(z[199]) @ model.readout) * result.scaler_scale + result.scaler_mean
    np.testing.assert_allclose(result.teacher[0], first, atol=1e-12)
    np.testing.assert_allclose(result.autonomous[0], first, atol=1e-12)
    model.reset(state)
    np.testing.assert_allclose(
        result.teacher, model.teacher_forced(z[199:249]) * result.scaler_scale + result.scaler_mean
    )


def test_paper_regularization_grids():
    data = generate("Noisy sine", 200)
    result = forecast(data, Config(n=6, mode="paper"), washout=10)
    assert [v["beta"] for v in result.validation] == [10.0**-k for k in range(1, 18)]
    result = forecast(data, Config(n=12, topology="Random", density=0.5, mode="paper"), washout=10)
    assert [v["beta"] for v in result.validation] == [0.0] + [10.0**-k for k in range(1, 11)]
