import pickle

import jax
import numpy as np
import pytest

import pyhf
from pyhf.modifiers import _sparse


def wide_spec(n_channels=4, n_samples=3):
    """
    A model with all modifier types in which each modifier only affects some samples.
    """
    rng = np.random.default_rng(0)
    channels = []
    for i in range(n_channels):
        n_bins = 1 + i % 3
        shape_up, shape_down = rng.uniform(0.8, 1.2, size=(2, n_bins))
        samples = []
        for j in range(n_samples):
            nominal = rng.uniform(20, 50, size=n_bins)
            modifiers = [
                {"name": "lumi", "type": "lumi", "data": None},
                {
                    "name": f"staterror_{i}",
                    "type": "staterror",
                    "data": (0.1 * nominal).tolist(),
                },
                {
                    "name": f"normsys_{i}_{j}",
                    "type": "normsys",
                    "data": {"hi": 1.1 + 0.1 * j, "lo": 0.9},
                },
                {
                    "name": "normsys_shared",
                    "type": "normsys",
                    "data": {"hi": 1.2, "lo": 0.7},
                },
                {
                    "name": f"histosys_{j}",
                    "type": "histosys",
                    "data": {
                        "hi_data": (shape_up * nominal).tolist(),
                        "lo_data": (shape_down * nominal).tolist(),
                    },
                },
            ]
            if j == 0:
                modifiers += [
                    {"name": "mu", "type": "normfactor", "data": None},
                    {
                        "name": f"shapesys_{i}",
                        "type": "shapesys",
                        "data": (0.2 * nominal).tolist(),
                    },
                ]
            if j == 1:
                modifiers.append(
                    {"name": f"shapefactor_{i}", "type": "shapefactor", "data": None}
                )
            samples.append(
                {
                    "name": f"sample_{i % 2}_{j}",
                    "data": nominal.tolist(),
                    "modifiers": modifiers,
                }
            )
        # a sample without any modifiers
        samples.append({"name": "plain", "data": [5.0] * n_bins, "modifiers": []})
        channels.append({"name": f"channel_{i}", "samples": samples})
    return {
        "channels": channels,
        "parameters": [
            {
                "name": "lumi",
                "auxdata": [1.0],
                "sigmas": [0.02],
                "bounds": [[0.9, 1.1]],
                "inits": [1.0],
            }
        ],
    }


@pytest.fixture
def make_models():
    """Make the same model with the dense and with the sparse evaluation."""

    def _make_models(spec, **kwargs):
        dense, sparse = (
            pyhf.Model(spec, poi_name="mu", sparse=sparse, **kwargs)
            for sparse in [False, True]
        )
        assert not dense.main_model._sparse_modifiers
        assert sparse.main_model._sparse_modifiers
        return dense, sparse

    return _make_models


def random_pars(model, n_points):
    """Parameter points that cover all branches of the interpolations."""
    rng = np.random.default_rng(1)
    init = np.asarray(model.config.suggested_init())
    pars = np.where(
        init == 0,
        rng.uniform(-2.5, 2.5, size=(n_points, len(init))),
        init * rng.uniform(0.7, 1.3, size=(n_points, len(init))),
    )
    for point, alpha in enumerate([-1.0, 0.0, 1.0]):
        pars[point] = np.where(init == 0, alpha, init)
    # a factor of zero
    pars[3, model.config.poi_index] = 0.0
    return pars


@pytest.mark.parametrize(
    "modifier_settings",
    [
        {"normsys": {"interpcode": "code1"}, "histosys": {"interpcode": "code0"}},
        {"normsys": {"interpcode": "code4"}, "histosys": {"interpcode": "code2"}},
        {"normsys": {"interpcode": "code4"}, "histosys": {"interpcode": "code4p"}},
    ],
    ids=["code1-code0", "code4-code2", "code4-code4p"],
)
def test_sparse_matches_dense(backend, make_models, modifier_settings):
    tb, _ = backend
    dense, sparse = make_models(wide_spec(), modifier_settings=modifier_settings)
    assert set(sparse.main_model._sparse_modifiers) == set(
        pyhf.modifiers.histfactory_set
    )
    data = tb.astensor(dense.expected_data(dense.config.suggested_init()))

    for point in random_pars(dense, 10):
        pars = tb.astensor(point)
        for by_sample in [False, True]:
            np.testing.assert_allclose(
                tb.tolist(sparse.main_model.expected_data(pars, by_sample)),
                tb.tolist(dense.main_model.expected_data(pars, by_sample)),
                rtol=1e-12,
                atol=1e-12,
            )
        np.testing.assert_allclose(
            tb.tolist(sparse.logpdf(pars, data)),
            tb.tolist(dense.logpdf(pars, data)),
            rtol=1e-12,
        )


def test_sparse_matches_dense_batched(backend, make_models):
    tb, _ = backend
    batch_size = 6
    dense, sparse = make_models(wide_spec(), batch_size=batch_size)
    pars = tb.astensor(random_pars(dense, batch_size))

    for by_sample in [False, True]:
        np.testing.assert_allclose(
            tb.tolist(sparse.main_model.expected_data(pars, by_sample)),
            tb.tolist(dense.main_model.expected_data(pars, by_sample)),
            rtol=1e-12,
            atol=1e-12,
        )


@pytest.mark.only_jax
@pytest.mark.usefixtures("backend")
def test_sparse_gradient_matches_dense(make_models):
    dense, sparse = make_models(wide_spec())
    data = pyhf.tensorlib.astensor(
        dense.expected_data(dense.config.suggested_init()).tolist()
    )
    dense_grad, sparse_grad = (
        jax.jit(jax.grad(lambda pars, model=model: model.logpdf(pars, data)[0]))
        for model in (dense, sparse)
    )

    for point in random_pars(dense, 10):
        expected = np.asarray(dense_grad(point))
        assert np.all(np.isfinite(expected))
        np.testing.assert_allclose(
            np.asarray(sparse_grad(point)), expected, rtol=1e-9, atol=1e-9
        )


def test_sparse_follows_backend_change(make_models):
    dense, sparse = make_models(wide_spec())
    pars = random_pars(dense, 4)[0]
    expected = dense.expected_data(pars)

    pyhf.set_backend("jax")
    np.testing.assert_allclose(
        np.asarray(sparse.expected_data(pyhf.tensorlib.astensor(pars))), expected
    )


@pytest.mark.usefixtures("backend")
def test_sparse_model_can_be_pickled(make_models):
    _, sparse = make_models(wide_spec())
    pars = pyhf.tensorlib.astensor(random_pars(sparse, 4)[0])

    unpickled = pickle.loads(pickle.dumps(sparse))

    assert unpickled.main_model._sparse_modifiers
    assert pyhf.tensorlib.tolist(unpickled.expected_data(pars)) == pytest.approx(
        pyhf.tensorlib.tolist(sparse.expected_data(pars)), rel=1e-12
    )


def test_modifications_stay_dense(make_models):
    """The public modifications keep one element per modifier."""
    dense, sparse = make_models(wide_spec())
    pars = random_pars(dense, 4)[0]

    for expected, result in zip(dense.modifications(pars), sparse.modifications(pars)):
        assert [item.shape for item in expected] == [item.shape for item in result]


def test_sparse_default():
    """By default only models with large dense modifier tensors are evaluated sparsely."""
    small = pyhf.Model(wide_spec(), poi_name="mu")
    large = pyhf.Model(wide_spec(n_channels=24, n_samples=8), poi_name="mu")

    assert not small.main_model._sparse_modifiers
    assert large.main_model._sparse_modifiers


def test_sparse_from_workspace():
    spec = wide_spec()
    parameters = spec.pop("parameters")
    workspace = pyhf.Workspace(
        {
            **spec,
            "observations": [
                {
                    "name": channel["name"],
                    "data": [100.0] * len(channel["samples"][0]["data"]),
                }
                for channel in spec["channels"]
            ],
            "measurements": [
                {"name": "meas", "config": {"poi": "mu", "parameters": parameters}}
            ],
            "version": "1.0.0",
        }
    )

    assert not workspace.model().main_model._sparse_modifiers
    assert workspace.model(sparse=True).main_model._sparse_modifiers


@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize(
    ("op_code", "expected"),
    [
        ("addition", [[3.0], [0.0], [-2.0], [10.0]]),
        ("multiplication", [[0.0], [1.0], [-2.0], [30.0]]),
    ],
)
def test_segment_reducer(op_code, expected):
    # unsorted segments with 3, 0, 1, and 3 rows, and zero and negative rows
    segments = np.array([3, 0, 3, 2, 0, 3, 0])
    rows = pyhf.tensorlib.astensor([[2.0], [4.0], [3.0], [-2.0], [0.0], [5.0], [-1.0]])

    reducer = _sparse._SegmentReducer(segments, 4, op_code)

    assert pyhf.tensorlib.tolist(reducer(rows)) == expected
