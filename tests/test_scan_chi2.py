from dataclasses import replace

import numpy as np
import pytest
from helpers import TARGET, make_params, make_track, object_column, write_stars

from asterofit import Config
from asterofit.chi2 import seismic_chi2, total_chi2
from asterofit.observations import StarObs, load_stars
from asterofit.scan import empty_columns, score_track


@pytest.fixture
def config(tmp_path):
    write_stars(tmp_path)
    return Config.from_params(make_params(tmp_path))


@pytest.fixture
def stars(config):
    return load_stars(config)


def test_the_true_model_matches_exactly(config, stars):
    for star, columns in zip(stars[:3], score_track(make_track(100), stars, config)):
        best = np.argmin(columns["chi2_classical"])
        assert columns["chi2_classical"][best] == pytest.approx(0, abs=1e-9)
        assert columns["mod_freq"][best] == pytest.approx(star.freq)
        assert columns["Dnu_freq"][best] == pytest.approx(star.Dnu, abs=0.1)
        assert columns["star_mass"][best] == make_track(100)["star_mass"][TARGET]


def test_classical_mismatch_is_rejected(config, stars):
    far = replace(stars[0], params=np.array([9000.0, 5.0, 100.0]))
    columns = next(score_track(make_track(100), [far], config))
    empty = empty_columns(far, config)
    assert {k: v.shape for k, v in columns.items()} == {k: v.shape for k, v in empty.items()}


def test_diagonal_covariance_equals_independent_errors(tmp_path, config, stars):
    covariant = Config.from_params(make_params(tmp_path, if_classical_independent=False))
    a = next(score_track(make_track(1), stars, config))["chi2_classical"]
    b = next(score_track(make_track(1), load_stars(covariant), covariant))["chi2_classical"]
    assert len(a) > 0 and a == pytest.approx(b)


def test_missing_radial_orders_with_modes_listed_by_frequency(tmp_path, config, stars):
    # numbering modes by their position in the list would triple the l=0 spacing
    track = make_track(100)
    for i, freq in enumerate(track["mode_freq"]):
        order = np.argsort(freq)
        for name in ("mode_freq", "mode_l", "mode_n"):
            track[name][i] = track[name][i][order]
    without_n = replace(config, col_mode_n=None)
    a, b = (next(score_track(track, stars, c)) for c in (config, without_n))
    assert len(a["Dnu_freq"]) > 0 and a["Dnu_freq"] == pytest.approx(b["Dnu_freq"])


@pytest.mark.parametrize("formula", ["cubic", "combined", "kjeldsen", "prescribed"])
def test_surface_correction_conditions(tmp_path, stars, formula):
    config = Config.from_params(make_params(
        tmp_path, if_correct_surface=True, surface_correction_formula=formula,
        surface_prescription=[-2, 0.1, 0, 0, -3, 0.1, 0, 0], col_model_numax="numax",
        col_model_teff="Teff", col_model_feh="FeH"))
    strict = replace(config, require_negative_surface_correction=True)
    track = make_track(100)
    everything, negative = (next(score_track(track, stars, c)) for c in (config, strict))
    assert set(everything) == set(empty_columns(stars[0], config))
    assert set(config.surface_columns) <= set(everything)
    assert len(negative["Dnu_freq"]) <= len(everything["Dnu_freq"])
    assert np.all(np.isfinite(everything["mod_freq_sc"]))
    if formula == "prescribed":
        assert len(negative["Dnu_freq"]) > 0


def test_sign_condition_compares_a_mode_with_itself(tmp_path):
    # The correction (-40) exceeds half the mode spacing, so observed modes pair with
    # different model modes before and after it. It is still negative for every mode.
    n = np.arange(12, 26)
    config = Config.from_params(make_params(
        tmp_path, if_classical=False, if_correct_surface=True, surface_correction_formula="prescribed",
        surface_prescription=[-40, 0, 0, 0, -40 * 1.1**-1, 0, 0, 0], col_model_numax="numax",
        col_model_teff="Teff", col_model_feh="FeH", require_negative_surface_correction=True,
        observables=[], estimators=["star_mass"], estimators_to_plot=["star_mass"]))
    freq = n * 60.0
    track = np.zeros(1, dtype=[(c, float) for c in ("star_mass", "acoustic_cutoff", "numax", "Teff", "FeH")]
                     + [(c, object) for c in ("mode_freq", "mode_l", "mode_n", "mode_inertia")])
    track["numax"], track["Teff"] = 1140.0, 5772.0
    for name, values in (("mode_freq", freq), ("mode_l", 0 * n), ("mode_n", n), ("mode_inertia", 1 + 0 * n)):
        track[name] = object_column([values])
    observed = (freq - 40 * 1140 / freq)[4:9]
    star = StarObs("1", Dnu=60.0, numax=1140.0, freq=observed, freq_err=np.ones(5), l=np.zeros(5))
    columns = next(score_track(track, [star], config))
    assert columns["mod_freq_sc"] == pytest.approx(observed[None])
    assert np.any(columns["mod_freq_sc"] > columns["mod_freq"])  # the two pairings do differ


def chi2_star(counts, **values):
    l = np.repeat(np.arange(len(counts)), counts)
    return StarObs("1", freq_err=np.random.default_rng(0).uniform(0.05, 0.15, len(l)), l=l, **values)


@pytest.mark.parametrize("counts", [(3, 5, 8), (5, 5, 3), (10, 2, 4)])
@pytest.mark.parametrize("reduce", [True, False])
def test_each_degree_is_normalised_by_its_own_mode_count(config, counts, reduce):
    star = chi2_star(counts)
    diff = np.random.default_rng(1).uniform(0.1, 10, (4, sum(counts)))
    result = seismic_chi2(diff, star, replace(config, if_reduce_seis_chi2=reduce))
    expected = [np.sum(diff[:, star.l == l] / star.freq_err[star.l == l] ** 2, axis=1) / (n if reduce else 1)
                for l, n in enumerate(counts)]
    for l, chi2 in enumerate(expected):
        assert result[f"chi2_seismic_l{l}"] == pytest.approx(chi2)
    assert result["chi2_seismic"] == pytest.approx(sum(expected))


def test_model_error_methods(config):
    star = chi2_star((4,), model_freq_err=0.3)
    diff = np.array([[0.25] * 4, [1.0] * 4])  # rms differences of 0.5 and 1

    def chi2(method, percentile=0):
        return seismic_chi2(diff, star, replace(config, if_add_model_error=True,
                                                add_model_error_method=method,
                                                rescale_percentile=percentile))["chi2_seismic"]

    variance = star.freq_err**2
    assert chi2(1) == pytest.approx(np.mean(diff / (variance + 0.5**2), axis=1))
    assert chi2(1, 100) == pytest.approx(np.mean(diff / (variance + 1.0**2), axis=1))
    assert chi2(2) == pytest.approx(np.mean(diff / (variance + 0.3**2), axis=1))
    scaled = star.freq_err * 0.3 / star.freq_err.min()
    assert chi2(3) == pytest.approx(np.mean(diff / scaled**2, axis=1))


def test_total_chi2_weights(config):
    columns = {"chi2_classical": np.array([2.0, 4.0]), "chi2_seismic": np.array([3.0, 6.0])}
    both = replace(config, weight_classical=2, weight_seismic=0.5)
    assert total_chi2(columns, both).tolist() == [5.5, 11]
    assert total_chi2(columns, replace(both, if_seismic=False)).tolist() == [4, 8]
    assert total_chi2(columns, replace(both, if_classical=False)).tolist() == [1.5, 3]
