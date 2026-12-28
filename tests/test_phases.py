from dataclasses import replace

import numpy as np
import pytest
from helpers import make_params, make_track, write_stars

from asterofit import Config, grid
from asterofit.chi2 import seismic_chi2, seismic_parts
from asterofit.observations import StarObs, load_stars
from asterofit.phases import (
    Ratios,
    epsilon_differences,
    interpolate,
    mode_positions,
    observed_orders,
)
from asterofit.scan import empty_columns

NUMAX, DNU, N = 2300.0, 100.0, np.arange(12, 32)


def frequencies(l, n=N, d02=0.08, d01=0.03):
    """p modes with a curvature, a glitch and small separations that vary with frequency."""
    x = n + l / 2
    small = {0: 0, 1: d01, 2: d02}[l] * (1 - 0.01 * (x - 22))
    return DNU * (x + 1.4 + 0.002 * (x - 22) ** 2 + 0.01 * np.sin(x) - small)


def surface(nu, size=8.0):
    return nu - size * (nu / NUMAX) ** 4.9


def make_star(counts=(9, 9, 8), first=17, err=0.1, change=lambda nu: nu, kinds=("r01", "r02"), **small):
    freq = [change(frequencies(l, first + np.arange(count), **small)) for l, count in enumerate(counts)]
    l = np.repeat(np.arange(len(counts)), counts).astype(float)
    star = StarObs("1", Dnu=DNU, numax=NUMAX, freq=np.concatenate(freq), freq_err=np.full(len(l), err), l=l)
    star = replace(star, order=observed_orders(star))
    return replace(star, ratios=Ratios(star, kinds)) if kinds else star


def model(degrees=(0, 1, 2), change=lambda nu: nu, **small):
    """The modes of one model, in the form that phases.py needs."""
    radial = change(frequencies(0, **small))[None]
    freq = {l: change(frequencies(l, **small))[None] for l in degrees}
    return {l: (nu, mode_positions(nu, radial, N[None])) for l, nu in freq.items()}


def compare(star, modes, config):
    """Seismic chi2 of a model."""
    closest = [np.argmin(np.abs(modes[l][0][0] - nu)) for l, nu in zip(star.l, star.freq)]
    columns = {"mod_freq": np.array([[modes[l][0][0, i] for l, i in zip(star.l, closest)]])}
    columns["mod_ratios" if config.surface_method == "ratios" else "diff_eps"] = (
        star.ratios.of_models(modes) if config.surface_method == "ratios" else epsilon_differences(modes, star))
    return seismic_chi2(columns, star, config)


@pytest.fixture(params=["ratios", "epsilon"])
def config(request, tmp_path):
    write_stars(tmp_path)
    return Config.from_params(make_params(tmp_path, surface_method=request.param, seismic_chi2_per_mode=False,
                                          surface_lowest_modes=0))


def test_ratios_follow_their_definitions():
    star = make_star(kinds=("r01", "r02"))
    f0, f1, f2 = (star.freq[star.l == l] for l in (0, 1, 2))
    r01 = (f0[:-2] - 4 * f1[:-2] + 6 * f0[1:-1] - 4 * f1[1:-1] + f0[2:]) / (8 * (f1[1:-1] - f1[:-2]))
    r02 = (f0[1:] - f2) / (f1[1:] - f1[:-1])
    assert star.ratios.value == pytest.approx(np.concatenate([r01, r02]))
    assert star.ratios.freq == pytest.approx(np.concatenate([f0[1:-1], f0[1:]]))
    assert star.ratios.kind.tolist() == ["r01"] * 7 + ["r02"] * 8
    r10 = -(f1[:-2] - 4 * f0[1:-1] + 6 * f1[1:-1] - 4 * f0[2:] + f1[2:]) / (8 * (f0[2:] - f0[1:-1]))
    star = make_star(kinds=("r10",))
    assert star.ratios.value == pytest.approx(r10) and star.ratios.freq == pytest.approx(f1[1:-1])


def test_without_dipole_modes_r02_uses_the_radial_separation():
    star = make_star()
    keep = star.l != 1
    giant = replace(star, freq=star.freq[keep], freq_err=star.freq_err[keep], l=star.l[keep])
    giant = replace(giant, order=observed_orders(giant))
    f0, f2 = giant.freq[giant.l == 0], giant.freq[giant.l == 2]
    expected = (f0[1:] - f2) / (f0[1:] - f0[:-1])
    for ratios in (Ratios(giant, ("r01", "r02")), Ratios(star, ("r02",))):
        assert ratios.kinds == ["r02"] and ratios.value == pytest.approx(expected)


def test_derivatives_of_ratios():
    star = make_star(kinds=("r01", "r02"))
    for i in range(len(star.freq)):
        up, down = (star.freq + s * 1e-3 * (np.arange(len(star.freq)) == i) for s in (1, -1))
        numeric = [Ratios(replace(star, freq=freq), ("r01", "r02")).value for freq in (up, down)]
        assert star.ratios.gradient[:, i] == pytest.approx((numeric[0] - numeric[1]) / 2e-3, abs=1e-8)


def test_missing_modes_and_the_order_of_rows():
    full = make_star()
    keep = np.random.default_rng(0).permutation(np.flatnonzero(~np.isin(np.arange(26), (4, 20))))
    star = replace(full, freq=full.freq[keep], freq_err=full.freq_err[keep], l=full.l[keep])
    star = replace(star, order=observed_orders(star))
    assert star.order - star.order.min() == pytest.approx((full.order - full.order.min())[keep])
    ratios = Ratios(star, ("r01", "r02"))
    # without the l=0 mode number 4, three of r01 and one of r02 are gone; without the l=2 mode, one more
    assert np.sum(ratios.kind == "r01") == 4 and np.sum(ratios.kind == "r02") == 6
    assert np.all(np.min(np.abs(ratios.value[:, None] - full.ratios.value), axis=1) < 1e-12)


def test_interpolation():
    rng = np.random.default_rng(0)
    x = np.sort(rng.uniform(0, 10, (5, 12)), axis=1)
    x[:, 0], x[:, -1] = 0, 10
    y = 1 + x - 0.3 * x**2 + 0.02 * x**3
    at = np.array([0.0, 3.3, 7.7, 10.2])
    expected = 1 + at - 0.3 * at**2 + 0.02 * at**3
    shuffled = rng.permutation(12)
    x[2, 5], y[3, 6] = np.nan, np.nan
    assert interpolate(x[:, shuffled], y[:, shuffled], at) == pytest.approx(np.tile(expected, (5, 1)))
    assert np.all(np.isnan(interpolate(x, y, np.array([-3.0, 13.0]))))
    line = interpolate(np.array([[1.0, np.nan, 2.0], [1.0, np.nan, np.nan]]), np.array([[3.0, 0, 5.0]] * 2),
                       np.array([1.5]))
    assert line[0, 0] == pytest.approx(4) and np.isnan(line[1, 0])


def test_a_surface_effect_cancels_but_the_interior_does_not(config):
    star = make_star(change=surface)
    same, other = model(), model(d02=0.095, d01=0.02)
    plain = np.sum((surface(star.freq) - star.freq) ** 2 / star.freq_err**2)
    assert plain > 5000
    assert compare(star, same, config)["chi2_seismic"][0] < 3
    assert compare(star, other, config)["chi2_seismic"][0] > 100
    # nor does it matter how the model numbers its modes
    shifted = {l: (nu, position + 7) for l, (nu, position) in same.items()}
    assert compare(star, shifted, config)["chi2_seismic"] == pytest.approx(compare(star, same, config)["chi2_seismic"])


def test_the_lowest_modes_are_compared_directly(config):
    star = make_star(change=surface)
    chi2 = compare(star, model(), replace(config, surface_lowest_modes=2))
    lowest = np.sort(star.freq[star.l == 0])[:2]
    expected = np.sum((frequencies(0, np.array([17, 18])) - lowest) ** 2) / 0.1**2
    assert chi2["chi2_seismic_lowest"][0] == pytest.approx(expected)
    assert chi2["chi2_seismic"] == pytest.approx(sum(chi2[f"chi2_seismic_{part}"] for part in
                                                     (config.surface_method, "lowest")))


def test_chi2_is_calibrated(config):
    """For the true model, chi2 has the mean and the variance of a chi2 distribution."""
    truth, rng, values = make_star(), np.random.default_rng(0), []
    for _ in range(400):
        star = replace(truth, freq=truth.freq + rng.normal(0, 0.1, len(truth.freq)))
        star = replace(star, ratios=Ratios(star, ("r01", "r02")))
        values.append(compare(star, model(), config)["chi2_seismic"][0])
    number = seismic_parts(truth, config)[config.surface_method][0]
    assert number == (15 if config.surface_method == "ratios" else 26 - 4)
    assert np.mean(values) == pytest.approx(number, rel=0.08)
    assert np.var(values) == pytest.approx(2 * number, rel=0.3)


def test_normalisation_counts_differences_between_degrees(config):
    star, modes = make_star(change=surface), model(d02=0.09)
    total = compare(star, modes, config)["chi2_seismic"]
    number, weight = seismic_parts(star, config)[config.surface_method]
    assert weight == 2
    per_mode = compare(star, modes, replace(config, seismic_chi2_per_mode=True))["chi2_seismic"]
    assert per_mode == pytest.approx(total * 2 / number)


def test_run(config):
    config = replace(config, save_summary=True, save_models=True, model_error_method="add", surface_lowest_modes=1)
    g = grid(make_track, [100, 1, 2], config)
    g.run()
    columns = g.star_results[0]
    assert len(columns["chi2"]) > 0 and np.all(np.isfinite(columns["chi2"]))
    best = np.argmin(columns["chi2_seismic"])
    assert columns["chi2_seismic"][best] == pytest.approx(0, abs=1e-6)
    assert columns["mod_freq"][best] == pytest.approx(g.stars[0].freq)
    raw = {name: values for name, values in columns.items() if not name.startswith("chi2")}
    empty = {name: values for name, values in empty_columns(g.stars[0], config).items() if not name.startswith("chi2")}
    assert {k: v.shape[1:] for k, v in raw.items()} == {k: v.shape[1:] for k, v in empty.items()}


def test_stars_without_the_necessary_modes(config, caplog):
    stars = load_stars(config)
    assert "1004" in caplog.text.split("surface_method")[-1]  # it has no modes at all
    radial = stars[0].l == 0
    star = replace(stars[0], freq=stars[0].freq[radial], freq_err=stars[0].freq_err[radial], l=stars[0].l[radial],
                   order=stars[0].order[radial])
    star = replace(star, ratios=Ratios(star, config.surface_ratios) if config.surface_method == "ratios" else None)
    assert not star.has_phases and seismic_parts(star, config) == {}
    assert len(seismic_chi2(empty_columns(star, config), star, config)["chi2_seismic"]) == 0


@pytest.mark.parametrize("changes, message", [
    ({"surface_ratios": ["r01", "r10"]}, "same information"),
    ({"surface_ratios": ["r13"]}, "some of"),
    ({"surface_ratios": []}, "some of"),
    ({"surface_epsilon_terms": 1}, "at least 2"),
    ({"surface_lowest_modes": -1}, "negative"),
    ({"model_error_method": "percentile"}, "use 'add' or 'scale'"),
])
def test_options_are_checked(config, changes, message):
    with pytest.raises(ValueError, match=message):
        replace(config, **changes)
