import matplotlib.pyplot as plt
import numpy as np
import pytest
from helpers import make_params, make_track, write_stars

from asterofit import Config, Grid, plotting
from asterofit.sheet import interval, number
from asterofit.summary import model_weights, quantile, summary_row, summary_tables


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
    columns = {"chi2": np.array([5000.0, 5002.0])}
    assert model_weights(columns) == pytest.approx([1, np.exp(-1)])
    # the best model that the prior allows is the reference
    columns = {"chi2": np.array([0.0, 5000.0, 5002.0]), "prior": np.array([0.0, 1.0, 2.0])}
    assert model_weights(columns) == pytest.approx([0, 1, 2 * np.exp(-1)])


CORNER = ["star_age", "star_mass", "constant", "missing", "chi2"]


def read_models(track):
    table = make_track(track)
    table["constant"], table["missing"] = 1.0, np.nan
    return table


def fitted(folder, **changes):
    """A star with its kept models and results."""
    write_stars(folder)
    config = Config.from_params(make_params(
        folder, **{"parameters": [*CORNER[:4], "Teff"], "corner": CORNER, "surface_method": "none"} | changes))
    grid = Grid(read_models, [100, 1, 2, 3], config)
    grid.run()
    star, columns = grid.stars[0], grid.star_results[0]
    return star, columns, summary_row(star, columns, config, summary_tables(columns, config)[0]["chi2"]), config


@pytest.mark.parametrize("changes", [
    {}, {"surface_method": "cubic"}, {"surface_method": "marginalized"}, {"use_classical": False},
    {"use_seismic": False}, {"corner": ["missing"]}])
def test_figures(tmp_path, changes):
    star, columns, row, config = fitted(tmp_path, **changes)
    draw = [plotting.plot_posterior, plotting.plot_constraints]
    draw += [plotting.plot_echelle] if config.use_seismic else []
    for function in draw:
        path = tmp_path / f"{function.__name__}.png"
        figure = function(star, columns, row, config, path)
        assert path.stat().st_size > 10000
        # no label may leave the page
        width, height = figure.get_size_inches() * figure.dpi
        for text in [*figure.texts, *(t for ax in figure.axes if ax.get_legend() for t in ax.get_legend().get_texts())]:
            box = text.get_window_extent()
            assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= width and box.y1 <= height, text.get_text()
    assert plt.get_fignums() == []  # nothing is registered with, or leaked by, pyplot
    assert plt.rcParams["font.family"] == plt.rcParamsDefault["font.family"]


def test_flags(tmp_path):
    star, columns, row, config = fitted(tmp_path, surface_method="cubic")
    quantiles = summary_tables(columns, config)[0]["chi2"]
    assert row["flag"].split(";")[0] == "few_effective_models"  # it is a tiny grid

    def flags(changed, **positive):
        table = quantiles.assign(surf_corr_at_numax=1.0 if positive else -1.0)
        return summary_row(star, columns | changed, config, table)["flag"]

    n = len(columns["chi2"])
    good = {name: np.zeros(n) for name in columns if name.startswith("chi2")}
    assert flags(good) == "few_effective_models"
    assert flags(good, positive=True).endswith("surface_wrong_sign")
    assert "poor_classical_fit" in flags(good | {"chi2_classical": np.full(n, 15.0)})
    assert "poor_seismic_fit" in flags(good | {"chi2_seismic_l1": np.full(n, 4.0)})
    many = {name: np.zeros(100) for name in columns}
    assert summary_row(star, many, config, quantiles.assign(surf_corr_at_numax=-1.0))["flag"] == ""


@pytest.mark.parametrize("args, text", [
    ((1.2346, 0.0123), "1.235 ± 0.012"), ((4781.0, 100.0), "4781 ± 100"), ((-0.21, 0.06), "−0.210 ± 0.060"),
    ((np.nan,), "–"), ((3.0,), "3")])
def test_numbers_are_printed_to_the_precision_of_their_error(args, text):
    assert number(*args) == text


def test_intervals():
    assert interval(1.0, 1.23, 1.4) == "$1.23^{+0.17}_{-0.23}$"
    assert interval(2.0, 2.0, 2.0) == "2" and interval(np.nan, 1, 2) == "–"


def test_hr_diagrams():
    samples = np.random.default_rng(0).normal(size=(50, 3))
    figure = plotting.plot_HR_diagrams(samples, ["Teff", "luminosity", "log_g"], zvals=np.arange(50))
    assert [ax.get_ylabel() for ax in figure.axes[:2]] == [plotting.LABELS[name][0] for name in ("luminosity", "log_g")]
    assert plotting.plot_HR_diagrams(samples, ["a", "b", "c"]) is None


@pytest.mark.parametrize("kind, periods", [("single", 1), ("replicated", 2)])
def test_echelle_map_folds_a_comb_into_a_ridge(kind, periods):
    freq = np.arange(0, 200, 0.1)
    power = np.exp(-(((freq % 10) - 4) ** 2))
    x, y, z = plotting.echelle(freq, power, 10.0, echelletype=kind)
    assert z.shape == (len(y), len(x)) and x[-1] == pytest.approx(10 * periods)
    assert np.all(np.abs(x[np.argmax(z[:, : len(x) // periods], axis=1)] - 4) < 0.1)
