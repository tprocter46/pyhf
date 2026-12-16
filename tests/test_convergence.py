"""Tests for the convergence check, the scipy_least_squares optimizer, and the residuals they use."""

import itertools
import json
import logging

import numpy as np
import pytest
from click.testing import CliRunner

import pyhf
from pyhf.cli import cli
from pyhf.optimize._residuals import Residuals


@pytest.fixture
def stiff_model():
    """Model with very different parameter uncertainties (see issue #2232), for which unscaled SLSQP stops early."""
    bkg = [11153054.0, 1612950.8, 288350.78, 68429.08, 7732.061]
    model = pyhf.simplemodels.uncorrelated_background(
        signal=[1868621.6, 147379.1, 17630.66, 2552.428, 94.53437],
        bkg=bkg,
        bkg_uncertainty=[0.2 * b for b in bkg],
    )
    return model, bkg + model.config.auxdata


@pytest.fixture
def mixed_model():
    """Model with Poisson and Gaussian constraints."""
    spec = {
        "channels": [
            {
                "name": "SR",
                "samples": [
                    {
                        "name": "signal",
                        "data": [5.0, 10.0],
                        "modifiers": [
                            {"name": "mu", "type": "normfactor", "data": None}
                        ],
                    },
                    {
                        "name": "background",
                        "data": [50.0, 60.0],
                        "modifiers": [
                            {
                                "name": "n",
                                "type": "normsys",
                                "data": {"hi": 1.1, "lo": 0.8},
                            },
                            {
                                "name": "h",
                                "type": "histosys",
                                "data": {
                                    "hi_data": [52.0, 64.0],
                                    "lo_data": [47.0, 57.0],
                                },
                            },
                            {"name": "s", "type": "shapesys", "data": [5.0, 3.0]},
                            {"name": "e", "type": "staterror", "data": [2.0, 4.0]},
                        ],
                    },
                ],
            }
        ]
    }
    model = pyhf.Model(spec, poi_name="mu")
    return model, [58.0, 71.0] + model.config.auxdata


def _random_pars(model, seed):
    bounds = np.asarray(model.config.suggested_bounds())
    init = np.asarray(model.config.suggested_init())
    pars = init + 0.2 * np.random.default_rng(seed).normal(size=len(init))
    return np.clip(pars, bounds[:, 0], bounds[:, 1])


def test_residuals_are_the_likelihood(backend, mixed_model):  # noqa: ARG001
    model, data = mixed_model
    bounds = model.config.suggested_bounds()

    def difference(pars):
        residuals = Residuals(data, model, pars, bounds)
        nll = pyhf.infer.mle.twice_nll(
            pyhf.tensorlib.astensor(pars), pyhf.tensorlib.astensor(data), model
        )
        return float(nll[0]) - np.sum(residuals(residuals.x0) ** 2)

    constant = difference(_random_pars(model, 0))
    for seed in range(1, 5):
        assert difference(_random_pars(model, seed)) == pytest.approx(constant)


def test_residuals_jacobian(backend, mixed_model):  # noqa: ARG001
    model, data = mixed_model
    residuals = Residuals(
        data, model, _random_pars(model, 0), model.config.suggested_bounds()
    )
    jacobian = residuals.jacobian(residuals.x0)
    for i in range(len(residuals.x0)):
        step = np.zeros(len(residuals.x0))
        step[i] = 1e-5
        numeric = (
            residuals(residuals.x0 + step) - residuals(residuals.x0 - step)
        ) / 2e-5
        assert jacobian[:, i] == pytest.approx(numeric, rel=1e-4, abs=1e-6)


def test_residuals_grow_for_negative_yields():
    from pyhf.optimize import _residuals

    residuals = object.__new__(_residuals.Residuals)
    residuals.observed = np.array([10.0])
    residuals.is_gaussian = np.array([False])
    residuals.sigma = np.ones(1)
    residuals.min_expected = np.array([1e-3])
    values = [
        residuals._from_expected(np.array([expected]))[0][0]
        for expected in (5.0, 0.1, 1e-3, 0.0, -1.0)
    ]
    assert all(b < a for a, b in itertools.pairwise(values))


def test_numpy_slsqp_stall_raises(stiff_model, caplog):
    pyhf.set_backend("numpy", "scipy")
    model, data = stiff_model
    with (
        caplog.at_level(logging.ERROR, "pyhf.optimize.mixins"),
        pytest.raises(pyhf.exceptions.FailedMinimization, match="scipy_least_squares"),
    ):
        pyhf.infer.mle.fixed_poi_fit(1.0, data, model)
    assert "did not converge" in caplog.text


@pytest.mark.parametrize("as_option", [True, False])
def test_disable_convergence_check(stiff_model, as_option):
    model, data = stiff_model
    if as_option:
        pyhf.set_backend("numpy", "scipy")
        kwargs = {"check_convergence": False}
    else:
        pyhf.set_backend(
            "numpy", pyhf.optimize.scipy_optimizer(check_convergence=False)
        )
        kwargs = {}
    _, value = pyhf.infer.mle.fixed_poi_fit(
        1.0, data, model, return_fitted_val=True, **kwargs
    )
    assert value > 1000


@pytest.mark.parametrize(
    ("tensorlib", "optimizer"),
    [
        ("jax", "scipy"),
        ("numpy", "scipy_least_squares"),
        ("jax", "scipy_least_squares"),
    ],
)
def test_stiff_model_converges(stiff_model, tensorlib, optimizer):
    model, data = stiff_model
    pyhf.set_backend(tensorlib, optimizer)
    _, value = pyhf.infer.mle.fixed_poi_fit(1.0, data, model, return_fitted_val=True)
    pyhf.set_backend("numpy", pyhf.optimize.minuit_optimizer(tolerance=1e-4))
    _, expected = pyhf.infer.mle.fixed_poi_fit(
        1.0,
        data,
        model,
        init_pars=[1.0] + [0.85] * 5,
        return_fitted_val=True,
    )
    assert float(value) == pytest.approx(float(expected), abs=0.01)


@pytest.mark.parametrize("tensorlib", ["numpy", "jax"])
def test_least_squares_agrees_with_minuit(mixed_model, tensorlib):
    model, data = mixed_model
    results = []
    for optimizer in (
        "scipy_least_squares",
        pyhf.optimize.minuit_optimizer(tolerance=1e-2),
    ):
        pyhf.set_backend(tensorlib, optimizer)
        cls = pyhf.infer.hypotest(1.0, data, model, return_expected=True)
        pars, value = pyhf.infer.mle.fit(data, model, return_fitted_val=True)
        results.append([float(v) for v in (*cls, value, *pars)])
    assert results[0] == pytest.approx(results[1], rel=5e-3, abs=5e-3)


def test_least_squares_fixed_parameters(mixed_model):
    model, data = mixed_model
    pyhf.set_backend("numpy", "scipy_least_squares")
    init = model.config.suggested_init()
    result = pyhf.infer.mle.fit(data, model, fixed_params=[True] * len(init))
    assert pyhf.tensorlib.tolist(result) == init


def test_least_squares_unsupported(mixed_model):
    model, data = mixed_model
    pyhf.set_backend("numpy", "scipy_least_squares")
    config = model.config
    args = (data, model, config.suggested_init(), config.suggested_bounds())
    with pytest.raises(pyhf.exceptions.Unsupported, match="twice_nll"):
        pyhf.optimizer.minimize(lambda *_: [0.0], *args)
    with pytest.raises(pyhf.exceptions.Unsupported, match="do_scale"):
        pyhf.infer.mle.fit(data, model, do_scale=True)
    with pytest.raises(pyhf.exceptions.Unsupported, match="Unsupported options"):
        pyhf.infer.mle.fit(data, model, not_an_option=True)


def test_custom_objective_is_not_checked(mixed_model):
    model, data = mixed_model
    pyhf.set_backend("numpy", "scipy")
    config = model.config
    result = pyhf.optimizer.minimize(
        lambda pars, *_: [((pars - 1.0) ** 2).sum()],
        data,
        model,
        config.suggested_init(),
        config.suggested_bounds(),
    )
    assert pyhf.tensorlib.tolist(result) == pytest.approx([1.0] * config.npars)


@pytest.mark.parametrize("optimizer", ["scipy", "minuit", "scipy_least_squares"])
def test_all_optimizers_are_checked(mixed_model, mocker, optimizer):
    model, data = mixed_model
    pyhf.set_backend("numpy", optimizer)
    mocker.patch.object(Residuals, "distance_to_minimum", return_value=5.0)
    with pytest.raises(
        pyhf.exceptions.FailedMinimization, match=f"The {optimizer} optimizer"
    ):
        pyhf.infer.mle.fit(data, model)
    pyhf.infer.mle.fit(data, model, check_convergence=False)


def test_check_with_uncertainties(mixed_model, mocker):
    model, data = mixed_model
    pyhf.set_backend("numpy", "minuit")
    spy = mocker.spy(Residuals, "distance_to_minimum")
    result = pyhf.infer.mle.fit(data, model, return_uncertainties=True)
    assert pyhf.tensorlib.shape(result) == (model.config.npars, 2)
    assert spy.spy_return < 0.01


def test_least_squares_stops_for_asimov_data(mixed_model):
    model, _ = mixed_model
    pyhf.set_backend("numpy", "scipy_least_squares")
    pars = model.config.suggested_init()
    data = model.expected_data(pars)
    init = [par + 0.1 for par in pars]
    result, fit = pyhf.infer.mle.fit(
        data, model, init_pars=init, return_result_obj=True
    )
    assert fit.nfev < 20
    assert pyhf.tensorlib.tolist(result) == pytest.approx(pars, abs=0.01)


def test_convergence_tolerance(mixed_model, mocker):
    model, data = mixed_model
    mocker.patch.object(Residuals, "distance_to_minimum", return_value=0.5)
    pyhf.set_backend("numpy", "scipy")
    with pytest.raises(pyhf.exceptions.FailedMinimization, match=r"estimated 0\.5"):
        pyhf.infer.mle.fit(data, model)
    pyhf.set_backend("numpy", pyhf.optimize.scipy_optimizer(convergence_tolerance=1.0))
    pyhf.infer.mle.fit(data, model)


@pytest.mark.parametrize("command", ["fit", "cls"])
def test_cli_scipy_least_squares(mixed_model, tmp_path, command):
    model, data = mixed_model
    workspace = pyhf.Workspace.build(model, data)
    path = tmp_path / "workspace.json"
    path.write_text(json.dumps(workspace), encoding="utf-8")
    arguments = [command, str(path), "--optimizer", "scipy_least_squares"]
    result = CliRunner().invoke(
        cli, [*arguments, "--optconf", "convergence_tolerance=0.5"]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)
