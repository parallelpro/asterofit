import matplotlib.pyplot as plt
import numpy as np
import pytest
from helpers import make_params, make_track, write_stars

from asterofit import Config, Grid, plotting
from asterofit.config import DEFAULTS, read_toml
from asterofit.output import _result_text, _rounded_row
from asterofit.sheet import interval, number
from asterofit.summary import (
    median_and_errors,
    model_weights,
    quantile,
    summary_row,
    summary_table,
)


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
    return star, columns, summary_row(star, columns, config, summary_table(columns, config)), config


@pytest.mark.parametrize("changes", [
    {}, {"surface_method": "cubic"}, {"surface_method": "marginalized"}, {"surface_method": "ratios"},
    {"surface_method": "epsilon", "model_error_method": "scale"}, {"use_classical": False},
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
    table = summary_table(columns, config)
    assert row["flag"].split(";")[0] == "few_effective_models"  # it is a tiny grid

    def flags(changed, **positive):
        table.loc["surf_corr_at_numax", "median"] = 1.0 if positive else -1.0
        return summary_row(star, columns | changed, config, table)["flag"]

    n = len(columns["chi2"])
    good = {name: np.zeros(n) for name in columns if name.startswith("chi2")}
    assert flags(good) == "few_effective_models"
    assert flags(good, positive=True).endswith("surface_wrong_sign")
    assert "poor_classical_fit" in flags(good | {"chi2_classical": np.full(n, 15.0)})
    assert "poor_seismic_fit" in flags(good | {"chi2_seismic_l1": np.full(n, 4.0)})
    many = {name: np.zeros(100) for name in columns}
    table.loc["surf_corr_at_numax", "median"] = -1.0
    assert summary_row(star, many, config, table)["flag"] == ""


@pytest.mark.parametrize("args, text", [
    ((1.2346, 0.0123), "1.235 ± 0.012"), ((4781.0, 100.0), "4781 ± 100"), ((-0.21, 0.06), "−0.210 ± 0.060"),
    ((np.nan,), "–"), ((3.0,), "3")])
def test_numbers_are_printed_to_the_precision_of_their_error(args, text):
    assert number(*args) == text


def test_intervals():
    assert interval(1.23, 0.23, 0.17) == "$1.23^{+0.17}_{-0.23}$"
    assert interval(2.0, 0.0, 0.0) == "2" and interval(np.nan, 1, 2) == "–"


def test_median_and_errors():
    x = np.arange(1, 101)
    assert np.ravel(median_and_errors(x)).tolist() == [50, 34, 34]
    assert np.shape(median_and_errors(np.column_stack([x, 2 * x]))) == (3, 2)


NAN = np.nan


@pytest.mark.parametrize("fit, text", [
    ((1.11167, 0.25, 0.17861, 0.30967, 1.61587), "1.112 0.250 0.179 0.310 1.616"),
    ((4875.18, 92.4, 85.4, 99.4, 4850.94), "4875.2 92.4 85.4 99.4 4850.9"),
    ((123456.0, 2500.0, 2000.0, 3000.0, 120004.0), "123460 2500 2000 3000 120000"),
    ((4.909748e9, 4.16e9, 2.8336e9, 5.4958e9, 1.5429e9), "4.91e+09 4.16e+09 2.83e+09 5.50e+09 1.54e+09"),
    ((-2.5e-8, 3e-9, 2e-9, 4e-9, 0.0), "-2.500e-08 3.00e-09 2.00e-09 4.00e-09 0.00000000000"),
    ((-0.00001, 0.05, 0.04, 0.06, 0.02), "0.0000 0.0500 0.0400 0.0600 0.0200"),
    ((1.23456789, 0.0, 0.0, 0.0, 1.23456789), "1.23457 0.00000 0.00000 0.00000 1.23457"),  # one model
    ((1.1, 1e-16, 0.0, 2e-16, 1.1), "1.100000000 0.000000000 0.000000000 0.000000000 1.100000000"),  # round-off
    ((0.0, 0.0, 0.0, 0.0, 0.0), "0 0 0 0 0"), ((NAN,) * 5, "nan nan nan nan nan")])
def test_digits_in_the_summary(tmp_path, fit, text):
    assert " ".join(_result_text(np.array(fit))) == text
    names = ("Teff", "Teff_err", "Teff_minus", "Teff_plus", "Teff_best")
    config = Config.from_params(make_params(tmp_path, parameters=["Teff"], corner=[], use_seismic=False))
    rounded = _rounded_row(dict(zip(names, fit)), config)
    np.testing.assert_array_equal([rounded[name] for name in names], [float(t) for t in text.split()])


def test_hr_diagrams():
    samples = np.random.default_rng(0).normal(size=(50, 3))
    figure = plotting.plot_HR_diagrams(samples, ["Teff", "luminosity", "log_g"], zvals=np.arange(50))
    assert [ax.get_ylabel() for ax in figure.axes[:2]] == [DEFAULTS["labels"][name] for name in ("luminosity", "log_g")]
    assert plotting.plot_HR_diagrams(samples, ["a", "b", "c"]) is None


@pytest.mark.parametrize("kind, periods", [("single", 1), ("replicated", 2)])
def test_echelle_map_folds_a_comb_into_a_ridge(kind, periods):
    freq = np.arange(0, 200, 0.1)
    power = np.exp(-(((freq % 10) - 4) ** 2))
    x, y, z = plotting.echelle(freq, power, 10.0, echelletype=kind)
    assert z.shape == (len(y), len(x)) and x[-1] == pytest.approx(10 * periods)
    assert np.all(np.abs(x[np.argmax(z[:, : len(x) // periods], axis=1)] - 4) < 0.1)


def texts(figure):
    return [t.get_text() for t in figure.texts] + [ax.get_xlabel() for ax in figure.axes]


def test_labels_and_units_can_be_changed(tmp_path):
    labels = {"star_age": "age (Myr)", "Teff": {"label": "Teff (kK)", "factor": 1e-3}}
    star, columns, row, config = fitted(tmp_path, labels=labels, corner=["star_age", "star_mass", "Teff"])
    assert config.labels["star_mass"]["label"] == DEFAULTS["labels"]["star_mass"]  # the others stay
    figure = plotting.plot_constraints(star, columns, row, config)
    axes = {ax.get_xlabel(): ax for ax in figure.axes}
    assert "age (Gyr)" not in texts(figure)
    # a label without a factor leaves the values as they are in the tracks
    shown = axes["age (Myr)"].lines[0].get_xdata()
    assert np.array_equal(shown, columns["star_age"])
    observed = axes["Teff (kK)"].get_xlim()
    assert observed[0] < star.params[config.observables.index("Teff")] * 1e-3 < observed[1]
    assert "Teff (kK)" in texts(plotting.plot_posterior(star, columns, row, config))
    # only the figures are affected
    assert row["Teff"] == quantile(columns["Teff"], 0.5, model_weights(columns))


def test_labels_in_a_toml_file(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text("""workers = 1\n[labels]\n"[M/H]" = '$\\nu$'\nrho = { label = 'density', factor = 2 }""")
    labels = {"[M/H]": r"$\nu$", "rho": {"label": "density", "factor": 2}}
    assert read_toml(path) == {"workers": 1, "labels": labels}
    config = Config.from_params(make_params(tmp_path, labels=labels))
    assert config.labels["[M/H]"] == {"label": r"$\nu$", "factor": 1}
    assert config.labels["rho"] == labels["rho"]


@pytest.mark.parametrize("labels, message", [
    ({"star_mass": "$\nu$"}, "single quotes"),  # what "$\nu$" in double quotes is in TOML
    ({"star_mass": r"$\nonsense$"}, "not valid math"),
    ({"star_mass": 3}, "must be text"),
    ({"star_mass": {"factor": 2}}, "must be text"),
    ({"star_mass": {"label": "M", "unit": "g"}}, "must be text"),
    ({"star_mass": {"label": "M", "factor": "2"}}, "positive number"),
    ({"star_mass": {"label": "M", "factor": 0}}, "positive number"),
    ({"star_mass": "x", "star_age": "x"}, "same label"),
    ({"output_dir": "results/"}, "option.*output_dir"),
    ("M", "must be a table"),
])
def test_wrong_labels_are_found_before_the_scan(tmp_path, labels, message):
    with pytest.raises(ValueError, match=message):
        Config.from_params(make_params(tmp_path, labels=labels))
