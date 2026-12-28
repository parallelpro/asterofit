from dataclasses import replace

import numpy as np
import pytest
from astropy.table import vstack
from helpers import TARGET, make_params, make_track, object_column, write_stars

from asterofit import Config
from asterofit.chi2 import seismic_chi2, total_chi2
from asterofit.observations import StarObs, load_stars
from asterofit.scan import empty_columns, score_track
from asterofit.summary import model_weights, quantile
from asterofit.tables import time_steps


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
    covariant = Config.from_params(make_params(tmp_path, use_covariances=True))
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
    without_n = replace(config, track_n_column=None)
    a, b = (next(score_track(track, stars, c)) for c in (config, without_n))
    assert len(a["Dnu_freq"]) > 0 and a["Dnu_freq"] == pytest.approx(b["Dnu_freq"])


@pytest.mark.parametrize("formula", ["cubic", "combined", "kjeldsen", "prescribed"])
def test_surface_correction_conditions(tmp_path, stars, formula):
    config = Config.from_params(make_params(
        tmp_path, surface_method=formula,
        surface_prescription=[-2, 0.1, 0, 0, -3, 0.1, 0, 0], track_numax_column="numax",
        track_teff_column="Teff", track_feh_column="FeH"))
    strict = replace(config, surface_negative_only=True)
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
        tmp_path, use_classical=False, surface_method="prescribed",
        surface_prescription=[-40, 0, 0, 0, -40 * 1.1**-1, 0, 0, 0], track_numax_column="numax",
        track_teff_column="Teff", track_feh_column="FeH", surface_negative_only=True,
        observables=[], parameters=["star_mass"], corner=["star_mass"]))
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
    return StarObs("1", freq=np.zeros(len(l)), freq_err=np.random.default_rng(0).uniform(0.05, 0.15, len(l)),
                   l=l, **values)


@pytest.mark.parametrize("counts", [(3, 5, 8), (5, 5, 3), (10, 2, 4)])
@pytest.mark.parametrize("reduce", [True, False])
def test_each_degree_is_normalised_by_its_own_mode_count(config, counts, reduce):
    star = chi2_star(counts)
    diff = np.random.default_rng(1).uniform(0.1, 10, (4, sum(counts)))
    result = seismic_chi2({"mod_freq": np.sqrt(diff)}, star, replace(config, seismic_chi2_per_mode=reduce))
    expected = [np.sum(diff[:, star.l == l] / star.freq_err[star.l == l] ** 2, axis=1) / (n if reduce else 1)
                for l, n in enumerate(counts)]
    for l, chi2 in enumerate(expected):
        assert result[f"chi2_seismic_l{l}"] == pytest.approx(chi2)
    assert result["chi2_seismic"] == pytest.approx(sum(expected))


def test_model_error_methods(config):
    star = chi2_star((4,), model_freq_err=0.3)
    diff = np.array([[0.25] * 4, [1.0] * 4])  # rms differences of 0.5 and 1

    def chi2(method, percentile=0):
        changed = replace(config, model_error_method=method, model_error_percentile=percentile)
        return seismic_chi2({"mod_freq": np.sqrt(diff)}, star, changed)["chi2_seismic"]

    variance = star.freq_err**2
    assert chi2("percentile") == pytest.approx(np.mean(diff / (variance + 0.5**2), axis=1))
    assert chi2("percentile", 100) == pytest.approx(np.mean(diff / (variance + 1.0**2), axis=1))
    assert chi2("add") == pytest.approx(np.mean(diff / (variance + 0.3**2), axis=1))
    scaled = star.freq_err * 0.3 / star.freq_err.min()
    assert chi2("scale") == pytest.approx(np.mean(diff / scaled**2, axis=1))


def test_total_chi2_weights(config):
    columns = {"chi2_classical": np.array([2.0, 4.0]), "chi2_seismic": np.array([3.0, 6.0])}
    both = replace(config, classical_weight=2, seismic_weight=0.5)
    assert total_chi2(columns, both).tolist() == [5.5, 11]
    assert total_chi2(columns, replace(both, use_seismic=False)).tolist() == [4, 8]
    assert total_chi2(columns, replace(both, use_classical=False)).tolist() == [1.5, 3]


def test_time_steps_add_up_to_the_age_range_of_each_track():
    rng = np.random.default_rng(0)
    age = np.concatenate([[1.0, 2.0, 4.0], [3.0, 3.5, 5.0, 9.0], [7.0]])
    track = np.repeat([5, 2, 9], [3, 4, 1])
    expected = [0.5, 1.5, 1.0, 0.25, 1.0, 2.75, 2.0, 0.0]
    shuffled = rng.permutation(len(age))
    assert time_steps(age[shuffled], track[shuffled]) == pytest.approx(np.array(expected)[shuffled])
    assert len(time_steps([])) == 0


def test_time_in_a_gap_is_left_out():
    age = np.array([0.0, 1.0, 2.0, 1002.0, 1003.0, 1004.0])
    assert time_steps(age).tolist() == [0.5, 1, 0.5, 0.5, 1, 0.5]
    # a step that is long, but not out of proportion, is not a gap
    assert time_steps([0.0, 1.0, 51.0, 52.0]).tolist() == [0.5, 25.5, 25.5, 0.5]


def test_several_tracks_without_labels_are_refused():
    with pytest.raises(ValueError, match="track_id_column"):
        time_steps([1.0, 2.0, 1.5, 2.5])


def test_age_prior_removes_the_effect_of_uneven_sampling():
    # equally good models over ages 0 to 10, ten times denser below 5
    age = np.concatenate([np.arange(0, 5, 0.01), np.arange(5, 10.05, 0.1)])
    columns = {"chi2": np.zeros(len(age)), "prior": time_steps(age)}
    assert quantile(age, 0.5, model_weights(columns)) == pytest.approx([5], abs=0.1)
    del columns["prior"]
    assert quantile(age, 0.5, model_weights(columns)) < 3


def test_age_prior_with_several_tracks_in_a_table(config, stars):
    config = replace(config, use_age_prior=True)
    single = [make_track(seed) for seed in (100, 1)]
    for track, label in zip(single, (7, 3)):
        track["id"] = label
    joined = vstack(single)
    separate = [next(score_track(t, stars, config)) for t in single]
    together = next(score_track(joined, stars, replace(config, track_id_column="id")))
    assert set(together) == set(empty_columns(stars[0], config))
    for name in together:
        np.testing.assert_array_equal(together[name], np.concatenate([c[name] for c in separate]))
