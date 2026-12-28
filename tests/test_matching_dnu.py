import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from asterofit import get_model_Dnu, get_obs_Dnu, match_modes
from asterofit.matching import match_sorted


def test_match_sorted_is_optimal_and_ordered():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n_obs = rng.integers(1, 7)
        obs = np.sort(rng.uniform(0, 100, n_obs))
        counts = rng.integers(n_obs, 12, size=5)
        mod = np.full((5, 12), np.inf)
        for row, count in zip(mod, counts):
            row[:count] = np.sort(rng.uniform(-50, 150, count))
        index = match_sorted(obs, mod)
        assert np.all(np.diff(index, axis=1) > 0)
        for row, columns, count in zip(mod, index, counts):
            cost = np.abs(obs[:, None] - row[:count])
            assert cost[np.arange(n_obs), columns].sum() == pytest.approx(
                cost[linear_sum_assignment(cost)].sum())


def test_match_modes_stays_within_degree_and_keeps_input_order():
    obs_freq = np.array([30.0, 10.0, 21.0])
    obs_l = np.array([0, 0, 1])
    mod_freq = np.array([11.0, 20.0, 31.0, 22.0, 29.9])
    mod_l = np.array([0, 0, 0, 1, 1])
    freq, err, l, mod, _, n = match_modes(obs_freq, obs_freq / 100, obs_l, mod_freq, mod_l, np.arange(5))
    assert freq.tolist() == [30, 10, 21] and l.tolist() == [0, 0, 1]
    assert err.tolist() == [0.3, 0.1, 0.21]
    assert mod.tolist() == [31, 11, 22] and n.tolist() == [2, 0, 3]


def test_match_modes_drops_observed_modes_without_counterpart():
    freq, _, l, mod, _ = match_modes(np.array([10.0, 20.0, 30.0]), np.ones(3), np.array([0, 0, 1]),
                                     np.array([19.0]), np.array([0]))
    assert (freq.tolist(), l.tolist(), mod.tolist()) == ([20], [0], [19])


def test_model_dnu_equals_weighted_polyfit():
    rng = np.random.default_rng(1)
    n = np.arange(10, 24)
    freq = (n + 1.2) * 60 + rng.normal(0, 1, len(n))
    numax = 1100.0
    width = np.exp(0.9638 * np.log(numax) - 1.7145)
    power = np.exp(-((freq - numax) ** 2) / (2 * width**2))
    slope, intercept = np.polyfit(n, freq, 1, w=np.sqrt(power))  # polyfit squares its weights
    l = np.zeros(len(n))
    assert get_model_Dnu(freq, l, 60, numax, n) == pytest.approx((slope, intercept / slope), rel=1e-9)
    # without radial orders, epsilon is offset by the first order
    dnu, eps = get_model_Dnu(freq, l, 60, numax)
    assert (dnu, eps - 10) == pytest.approx((slope, intercept / slope), rel=1e-9)


def test_model_dnu_needs_three_radial_modes():
    assert np.all(np.isnan(get_model_Dnu(np.array([100.0, 160.0]), np.zeros(2), 60, 130)))


def test_obs_dnu_with_a_missing_order():
    n = np.array([15, 16, 18, 19, 20])
    err = np.array([0.1, 0.2, 0.1, 0.3, 0.1])
    freq = (n + 1.3) * 60 + np.array([0.1, -0.1, 0.05, 0.2, -0.1])
    dnu, e_dnu, eps, e_eps = get_obs_Dnu(freq, err, ifReturnEpsilon=True)
    assert dnu == pytest.approx(60, abs=0.1)
    # epsilon is defined up to the integer implied by floor(freq / Dnu)
    assert eps % 1 == pytest.approx(0.3, abs=0.05)
    assert 0 < e_dnu < 0.1 and 0 < e_eps < 0.1
    assert get_obs_Dnu(freq, err) == pytest.approx((dnu, e_dnu))
