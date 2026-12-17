import numpy as np
import pytest

import pyhf
from pyhf.simplemodels import uncorrelated_background


def generate_source_static(n_bins):
    """
    Create the source structure for the given number of bins.

    Args:
        n_bins: `list` of number of bins

    Returns:
        source
    """
    binning = [n_bins, -0.5, n_bins + 0.5]
    data = [120.0] * n_bins
    bkg = [100.0] * n_bins
    bkgerr = [10.0] * n_bins
    sig = [30.0] * n_bins

    return {
        "binning": binning,
        "bindata": {"data": data, "bkg": bkg, "bkgerr": bkgerr, "sig": sig},
    }


def generate_source_poisson(n_bins):
    """
    Create the source structure for the given number of bins.
    Sample from a Poisson distribution

    Args:
        n_bins: `list` of number of bins

    Returns:
        source
    """
    np.random.seed(0)  # Fix seed for reproducibility
    binning = [n_bins, -0.5, n_bins + 0.5]
    data = np.random.poisson(120.0, n_bins).tolist()
    bkg = np.random.poisson(100.0, n_bins).tolist()
    bkgerr = np.random.poisson(10.0, n_bins).tolist()
    sig = np.random.poisson(30.0, n_bins).tolist()

    return {
        "binning": binning,
        "bindata": {"data": data, "bkg": bkg, "bkgerr": bkgerr, "sig": sig},
    }


def hypotest(pdf, data):
    return pyhf.infer.hypotest(
        1.0,
        data,
        pdf,
        pdf.config.suggested_init(),
        pdf.config.suggested_bounds(),
        return_tail_probs=True,
        return_expected=True,
        return_expected_set=True,
    )


bins = [1, 10, 50, 100, 200]
bin_ids = [f"{n_bins}_bins" for n_bins in bins]


@pytest.mark.parametrize("n_bins", bins, ids=bin_ids)
@pytest.mark.usefixtures("backend")
def test_hypotest(benchmark, n_bins):
    """
    Benchmark the performance of pyhf.utils.hypotest()
    for various numbers of bins and different backends

    Args:
        benchmark: pytest benchmark
        backend: `pyhf` tensorlib given by pytest parameterization
        n_bins: `list` of number of bins given by pytest parameterization

    Returns:
        None
    """
    source = generate_source_static(n_bins)
    pdf = uncorrelated_background(
        source["bindata"]["sig"], source["bindata"]["bkg"], source["bindata"]["bkgerr"]
    )
    data = source["bindata"]["data"] + pdf.config.auxdata
    assert benchmark(hypotest, pdf, data)


def wide_model(n_channels, n_normsys=40, samples_per_channel=4):
    """
    Create a model with many samples and systematic uncertainties, in which most
    samples are only present in a few channels, as common for searches with many
    signal and control regions.
    """
    return pyhf.Model(
        {
            "channels": [
                {
                    "name": f"channel_{channel}",
                    "samples": [
                        {
                            "name": f"sample_{(channel // 2) * samples_per_channel + i}",
                            "data": [100.0],
                            "modifiers": [
                                {"name": "mu", "type": "normfactor", "data": None},
                                {
                                    "name": f"staterror_{channel}",
                                    "type": "staterror",
                                    "data": [5.0],
                                },
                                *(
                                    {
                                        "name": f"normsys_{j}",
                                        "type": "normsys",
                                        "data": {"hi": 1.02, "lo": 0.99},
                                    }
                                    for j in range(n_normsys)
                                ),
                            ],
                        }
                        for i in range(samples_per_channel)
                    ],
                }
                for channel in range(n_channels)
            ]
        },
        poi_name="mu",
    )


@pytest.mark.parametrize("n_channels", [5, 20, 40], ids=lambda n: f"{n}_channels")
@pytest.mark.usefixtures("backend")
def test_wide_model_logpdf(benchmark, n_channels):
    """
    Benchmark the evaluation of the likelihood of a model with many channels, samples,
    and systematic uncertainties.
    """
    model = wide_model(n_channels)
    pars = pyhf.tensorlib.astensor(model.config.suggested_init())
    data = model.expected_data(pars)
    assert benchmark(model.logpdf, pars, data) is not None
