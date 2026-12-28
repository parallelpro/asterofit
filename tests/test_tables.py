from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest
from astropy.table import vstack
from helpers import make_params, make_track, object_column, read_models, write_stars

from asterofit import Config, grid
from asterofit.observations import load_stars
from asterofit.scan import empty_columns, score_track
from asterofit.summary import summary_row, summary_table
from asterofit.tables import InterpolatedModels


def smooth_track(n_model=6, first=0.0):
    """A track that is linear in age, with modes numbered as in evolved models."""
    x = first + np.arange(n_model)
    track = make_track(0, n_model)
    for i, xi in enumerate(x):
        l, n = np.repeat([0, 1, 2], 8), np.tile(np.arange(14.0, 22.0), 3)
        freq = (n + 1.3 + np.array([0, 0.52, 0.88])[l.astype(int)]) * (60 - xi)
        # the lowest mode differs between models, and so do the numbers of non-radial modes
        use = slice(i % 2, None)
        track["mode_freq"][i], track["mode_l"][i] = freq[use], l[use]
        track["mode_n"][i] = np.where(l == 0, n, -(7 * i % 5) - l * n)[use]
        track["mode_inertia"][i] = (1 + xi) * np.ones(len(l))[use]
    for name, slope in (("star_age", 1e9), ("Teff", -10), ("luminosity", 0.01), ("FeH", 0.0)):
        track[name] = {"star_age": 1e9, "Teff": 5700, "luminosity": 1, "FeH": 0.1}[name] + slope * x
    track["profile"] = x
    return track


@pytest.fixture
def config(tmp_path):
    write_stars(tmp_path)
    return Config.from_params(make_params(tmp_path, interpolated_models=3, identifiers=["profile"],
                                          surface_method="cubic", surface_max_offset=0.1))


def test_quantities_are_linear_between_neighbours(config):
    models = InterpolatedModels(smooth_track(), config)
    profile = models.column("profile")
    assert profile.tolist() == np.arange(0, 5.1, 0.25).tolist()
    assert models.column("star_age") == pytest.approx(1e9 * (1 + profile))
    assert np.all(models.column("FeH") == 0.1)  # exactly

    modes = models.modes(np.arange(len(models)))
    rows = np.array([1, 2, 7, 8, 18])
    for l, m in modes.take([0, 1, 2], rows).items():
        for i, x in enumerate(profile[rows]):
            real = np.isfinite(m.freq[i])
            order = m.freq[i, real] / (60 - x) - 1.3 - [0, 0.52, 0.88][l]
            # the lowest mode is missing in every second model, and thus in all those in between
            assert order == pytest.approx(np.arange(14 + (l == 0 and x % 2 != 0), 22))
            assert m.inertia[i, real] == pytest.approx(1 + x)
            assert not np.any(real[np.sum(real):])  # the padding is at the end
            if l == 0:
                assert m.n[i, real] == pytest.approx(order)
    assert modes.scalars["cutoff"] == pytest.approx(models.column("acoustic_cutoff"))


def test_infinite_values_stay_as_they_are(config):
    track = smooth_track(3)
    track["star_mass"] = [-np.inf, -np.inf, 1.0]
    assert InterpolatedModels(track, config).column("star_mass").tolist() == [-np.inf] * 8 + [1.0]


def test_models_of_the_table_are_not_changed(config):
    track = make_track(100)
    track["profile"] = np.arange(len(track))
    for method in ("none", "cubic", "marginalized", "ratios", "epsilon"):
        with_others = replace(config, surface_method=method)
        stars = load_stars(with_others)
        for star, a, b in zip(stars, score_track(track, stars, replace(with_others, interpolated_models=0)),
                              score_track(track, stars, with_others)):
            assert set(b) == set(a) | {"prior", "track"} == set(empty_columns(star, with_others))
            own = b["profile"] % 1 == 0
            assert len(own) == 0 or np.sum(own) < len(own)
            for name in a:
                np.testing.assert_array_equal(a[name], b[name][own])


@pytest.mark.parametrize("use_age_prior", [True, False])
def test_weight_of_a_track_does_not_depend_on_interpolation(config, use_age_prior):
    track = smooth_track(5)
    track["star_age"] = [1.0, 2.0, 4.0, 5.0, 9.0]
    for number in (1, 3, 10):
        models = InterpolatedModels(track, replace(config, interpolated_models=number, use_age_prior=use_age_prior))
        age, prior = models.column("star_age"), models.weights()["prior"]
        if use_age_prior:  # the integral over age
            assert np.sum(prior) == pytest.approx(8) and np.sum(prior * age) == pytest.approx((81 - 1) / 2)
        else:  # one per model of the table
            assert np.sum(prior) == pytest.approx(5)
            assert prior[1:-1] == pytest.approx(1 / (number + 1))


def test_gaps_and_ends_of_tracks_are_not_filled(config):
    first, second = smooth_track(4), smooth_track(3)
    first["star_age"] = [1.0, 2.0, 1e4, 1e4 + 1]
    second["star_age"] = [1.5, 2.5, 3.5]
    first["id"], second["id"] = 7, 3
    models = InterpolatedModels(vstack([first, second]), replace(config, track_id_column="id"))
    assert models.column("star_age").tolist() == [
        1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 1, 1.25, 1.5, 1.75, 2, 1e4, 1e4 + 0.25, 1e4 + 0.5, 1e4 + 0.75, 1e4 + 1]
    weights = models.weights()
    assert weights["track"].tolist() == [0] * 9 + [1] * 10
    assert np.bincount(weights["track"].astype(int), weights["prior"]) == pytest.approx([3, 4])
    with pytest.raises(ValueError, match="track_id_column"):
        InterpolatedModels(vstack([first, second]), config)


def test_a_star_between_two_models_is_found(config):
    config = replace(config, surface_method="none")
    star = load_stars(config)[0]
    truth = smooth_track(1, first=2.25)
    star = replace(star, freq=np.asarray(truth["mode_freq"][0], float), freq_err=np.full(24, 0.1),
                   l=np.asarray(truth["mode_l"][0], float), params=np.array([truth[c][0] for c in config.observables]),
                   Dnu=57.75, numax=1100.0)
    # the model has the mode of order 14, which its neighbours at 2 and 3 do not both have
    star = replace(star, freq=star.freq[1:], freq_err=star.freq_err[1:], l=star.l[1:])
    columns = next(score_track(smooth_track(), [star], config))
    residual = np.sum(columns["diff_freq"], axis=1)
    assert columns["profile"][np.argmin(residual)] == 2.25 and np.min(residual) < 1e-16


def test_mixed_modes_are_refused(config):
    track = smooth_track()
    dipole = [l == 1 for l in track["mode_l"]]
    for name in ("mode_freq", "mode_l", "mode_n", "mode_inertia"):
        shifts = (0, 5, 10) if name == "mode_freq" else (0, 0, 0)
        track[name] = object_column([np.concatenate([values[~use], *(values[use] + shift for shift in shifts)])
                                     for values, use in zip(track[name], dipole)])
    with pytest.raises(ValueError, match="several l=1 modes"):
        next(score_track(track, load_stars(config)[:1], config))


@pytest.mark.parametrize("changes, match", [
    ({"interpolated_models": -1}, "whole number"), ({"interpolated_models": 1.5}, "whole number"),
    ({"track_n_column": None}, "track_n_column"), ({"identifiers": ["track"]}, "reserved")])
def test_options_are_checked(tmp_path, changes, match):
    with pytest.raises(ValueError, match=match):
        Config.from_params(make_params(tmp_path, **{"interpolated_models": 3} | changes))


def test_effective_number_counts_tracks(tmp_path):
    write_stars(tmp_path)
    changes = {"use_age_prior": True, "model_error_method": "add"}
    few, many = (grid(read_models, [100, 1, 2, 3], make_params(tmp_path, interpolated_models=k, **changes))
                 for k in (4, 40))
    number = []
    for g in (few, many):
        g.run()
        columns = g.star_results[0]
        assert set(columns["track"]) <= {0, 1, 2, 3}
        row = summary_row(g.stars[0], columns, g.config, summary_table(columns, g.config))
        number.append(row["n_effective"])
    assert number[0] == pytest.approx(number[1], rel=0.1) and 1 <= number[1] <= 4


def test_parallel_equals_serial(tmp_path):
    write_stars(tmp_path)
    results = []
    for workers in (1, 3):
        g = grid(read_models, [100, 1, 2, 3, 4], make_params(
            tmp_path, interpolated_models=2, workers=workers, executor_class=ThreadPoolExecutor))
        g.run()
        results.append(g.star_results[0])
    for name in results[0]:
        np.testing.assert_array_equal(results[0][name], results[1][name])
