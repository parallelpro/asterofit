import matplotlib.pyplot as plt
import numpy as np
import pytest

from asterofit import plotting
from asterofit.summary import chi2_weights, quantile


def test_quantile_counts_every_sample():
    x = np.array([1.0, 2.0, 3.0])
    assert quantile(x, 0.5, [0.01, 0.01, 0.98]).tolist() == [3]


@pytest.mark.parametrize("dominant", [0, 1, 2])
@pytest.mark.parametrize("other", [0, 1e-12])
def test_quantile_ignores_improbable_neighbours(dominant, other):
    weights = np.full(3, other)
    weights[dominant] = 1
    x = np.array([1.0, 2.0, 3.0])
    assert quantile(x, [0.16, 0.5, 0.84], weights).tolist() == [x[dominant]] * 3


def test_quantile_of_a_large_sample():
    x = np.random.default_rng(0).normal(size=(20000, 2)) * [1, 3]
    # weighting by exp(x) shifts a unit normal by 1
    result = quantile(x[:, 0], [0.16, 0.5, 0.84], np.exp(x[:, 0]))
    assert result == pytest.approx([0.0056, 1, 1.9944], abs=0.1)
    assert quantile(x, [0.16, 0.84]) == pytest.approx(np.percentile(x, [16, 84], axis=0, method="inverted_cdf"))


def test_weights_do_not_underflow():
    weights = chi2_weights(np.array([5000.0, 5002.0]))
    assert weights == pytest.approx([1, np.exp(-1)])


def test_corner_with_constant_and_missing_columns():
    rng = np.random.default_rng(0)
    samples = np.column_stack([rng.normal(size=200), np.full(200, np.nan), np.ones(200)])
    figure = plotting.plot_parameter_distributions(samples, ["a", "b", "c"], np.ones(200))
    assert len(figure.axes) == 4
    assert plt.get_fignums() == []  # nothing is registered with, or leaked by, pyplot


@pytest.mark.parametrize("corrected", [False, True])
def test_echelle_panels(corrected):
    freq = np.array([100.0, 110.0, 105.0, 115.0])
    models = freq + np.arange(3)[:, None]
    figure = plotting.plot_seis_echelles(freq, None, np.array([0, 0, 1, 1]), models, np.array([3.0, 1, 2]), 10.0,
                                         mod_freq_sc=models if corrected else None)
    assert len(figure.axes) == (3 if corrected else 2)  # panels and a colour bar


def test_hr_diagrams():
    samples = np.random.default_rng(0).normal(size=(50, 3))
    figure = plotting.plot_HR_diagrams(samples, ["Teff", "luminosity", "log_g"], zvals=np.arange(50))
    assert [ax.get_ylabel() for ax in figure.axes[:2]] == ["luminosity", "log_g"]
    assert plotting.plot_HR_diagrams(samples, ["a", "b", "c"]) is None


@pytest.mark.parametrize("kind, periods", [("single", 1), ("replicated", 2)])
def test_echelle_map_folds_a_comb_into_a_ridge(kind, periods):
    freq = np.arange(0, 200, 0.1)
    power = np.exp(-(((freq % 10) - 4) ** 2))
    x, y, z = plotting.echelle(freq, power, 10.0, echelletype=kind)
    assert z.shape == (len(y), len(x)) and x[-1] == pytest.approx(10 * periods)
    assert np.all(np.abs(x[np.argmax(z[:, : len(x) // periods], axis=1)] - 4) < 0.1)
