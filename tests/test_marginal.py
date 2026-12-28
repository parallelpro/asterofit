from dataclasses import replace

import numpy as np
import pytest
from helpers import make_params, make_track, write_stars
from scipy.integrate import quad

from asterofit import Config, grid
from asterofit.chi2 import seismic_chi2
from asterofit.marginal import curvature_chi2, offset_chi2
from asterofit.observations import StarObs

NUMAX, DNU = 2300.0, 100.0


def make_star(counts=(12,), err=0.1):
    freq = np.concatenate([NUMAX + DNU * (np.arange(n) - n // 2 + l / 2) for l, n in enumerate(counts)])
    return StarObs("1", Dnu=DNU, numax=NUMAX, freq=freq, freq_err=np.full(len(freq), err),
                   l=np.repeat(np.arange(len(counts)), counts))


def integral(excess, err, largest):
    def integrand(x):
        return 2 * (largest - x) / largest**2 * np.exp(-((x - excess) ** 2) / 2 / err**2)

    edges = np.clip([0, *(excess + err * np.array([-9, -4, -1, 1, 4, 9])), largest], 0, largest)
    return sum(quad(integrand, a, b, epsabs=0, epsrel=1e-11)[0] for a, b in zip(edges, edges[1:]) if b > a)


@pytest.mark.parametrize("largest", [0.02, 0.3, 2.0, 30.0])
def test_offset_chi2_is_the_integral_over_the_offset(largest):
    err = 0.2
    excess = np.array([-4, -1, -0.2, 0, 0.1, 0.5 * largest, 0.99 * largest, largest + 0.3, largest + 4])
    chi2 = offset_chi2(excess[:, None], np.array([err]), np.array([largest]))[:, 0]
    expected = np.array([-2 * np.log(integral(x, err, largest)) for x in excess])
    assert chi2 - chi2[3] == pytest.approx(expected - expected[3], rel=1e-7, abs=1e-7)


def test_offset_chi2_starts_at_zero_and_grows_steadily():
    excess = np.linspace(-3000, 3000, 600001)[:, None]
    for largest in (0.01, 1.0, 40.0):
        chi2 = offset_chi2(excess, np.array([0.1]), np.array([largest]))[:, 0]
        best = np.argmin(chi2)
        assert chi2[best] == pytest.approx(0, abs=0.01) and 0 <= excess[best, 0] <= largest
        assert np.all(np.diff(chi2[:best]) < 0) and np.all(np.diff(chi2[best + 1:]) > 0)


def test_without_room_for_an_offset_it_is_an_ordinary_chi2():
    excess = np.array([[-5.0], [-0.3], [0.0], [0.2], [7.0]])
    chi2 = offset_chi2(excess, np.array([0.1]), np.array([1e-9]))
    assert chi2 == pytest.approx((excess / 0.1) ** 2, rel=2e-3, abs=1e-3)


def test_curvature_chi2_ignores_smooth_differences_only():
    star = make_star((8, 7, 6))
    n = np.concatenate([np.arange(8), np.arange(7), np.arange(6)])
    smooth = 3 + 2 * star.l + (0.5 - 0.2 * star.l) * n + 0.1 * n**2
    glitch = np.sin(n * 1.7)
    degrees = (0, 1, 2)
    assert curvature_chi2(smooth[None], star.freq_err, star, degrees) == pytest.approx(0, abs=1e-9)
    a, b = (curvature_chi2(x[None], star.freq_err, star, degrees) for x in (glitch, glitch + smooth))
    assert a.sum() > 100 and a == pytest.approx(b)
    # the rows of the input do not matter, only their radial orders
    order = np.random.default_rng(0).permutation(len(n))
    shuffled = replace(star, freq=star.freq[order], l=star.l[order])
    assert curvature_chi2(glitch[None, order], star.freq_err, shuffled, degrees) == pytest.approx(a[:, order])


def test_curvature_chi2_of_unused_degrees_and_of_few_modes_is_zero():
    star = make_star((8, 7))
    noise = np.random.default_rng(0).normal(0, 1, (4, 15))
    chi2 = curvature_chi2(noise, star.freq_err, star, (0,))
    assert np.all(chi2[:, star.l == 0].sum(axis=1) > 0) and np.all(chi2[:, star.l == 1] == 0)
    assert np.all(curvature_chi2(noise, star.freq_err, star, ()) == 0)
    assert curvature_chi2(noise[:, :3], np.ones(3), make_star((3,)), (0,)) == pytest.approx(0, abs=1e-20)


def test_curvature_chi2_is_calibrated():
    # with the fit error included in the errors, it is somewhat below the 9 degrees of freedom
    noise = np.random.default_rng(0).normal(0, 0.1, (20000, 12))
    star = make_star()
    assert 6 < curvature_chi2(noise, star.freq_err, star, (0,)).sum(axis=1).mean() < 9


@pytest.fixture
def config(tmp_path):
    write_stars(tmp_path)
    return Config.from_params(make_params(tmp_path, surface_method="marginalized"))


def test_a_surface_effect_does_not_matter_but_the_opposite_does(config):
    star = make_star()
    offset = 0.05 * DNU * (star.freq / NUMAX) ** 4.9
    models = star.freq + np.array([offset, -offset])
    marginal, plain = (seismic_chi2({"mod_freq": models}, star, c)["chi2_seismic"]
                       for c in (config, replace(config, surface_method="none")))
    assert marginal[0] < 5 and marginal[1] > 100
    assert np.all(plain > 100)


def test_marginalized_run(config):
    config = replace(config, save_summary=True, save_models=True, model_error_method="add")
    g = grid(make_track, [100, 1, 2], config)
    g.run()
    columns = g.star_results[0]
    assert len(columns["chi2"]) > 0 and np.all(np.isfinite(columns["chi2"]))
    assert "mod_freq_sc" not in columns
    best = np.argmin(columns["chi2"])
    assert columns["mod_freq"][best] == pytest.approx(g.stars[0].freq)


@pytest.mark.parametrize("changes, message", [
    ({"surface_max_offset": 0}, "positive"),
    ({"model_error_method": "percentile"}, "use 'add' or 'scale'"),
])
def test_marginalized_options_are_checked(config, changes, message):
    with pytest.raises(ValueError, match=message):
        replace(config, **changes)
