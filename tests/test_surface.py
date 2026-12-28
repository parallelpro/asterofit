import numpy as np
import pytest
from scipy.interpolate import interp1d

from asterofit import get_surface_correction, get_surface_correction_prescribed
from asterofit.surface import interpolate_batch

CUTOFF, NUMAX = 5000.0, 1300.0
RADIAL = np.arange(15, 25) * 60.0 + 70
FREQ = np.concatenate([RADIAL, RADIAL + 28])
L = np.repeat([0, 1], 10)
INERTIA = np.concatenate([np.linspace(3, 1, 10), np.linspace(4, 1.5, 10)])


def correction(formula, *c):
    x = FREQ / CUTOFF
    return {"cubic": lambda: c[0] * x**3 / INERTIA,
            "combined": lambda: (c[0] / x + c[1] * x**3) / INERTIA,
            "kjeldsen": lambda: c[0] * x ** c[1]}[formula]()


@pytest.mark.parametrize("formula, coeffs", [
    ("cubic", [-300.0]), ("combined", [0.4, -250.0]), ("kjeldsen", [-900.0, 4.9])])
def test_known_correction_is_recovered(formula, coeffs):
    delta = correction(formula, *coeffs)
    observed = (FREQ + delta)[L == 0]
    shuffled = np.random.default_rng(0).permutation(len(FREQ))  # the order of model modes is free
    corrected, params = get_surface_correction(
        observed, np.zeros(10), FREQ[shuffled], L[shuffled], INERTIA[shuffled], CUTOFF,
        formula=formula, if_full_output=True, Dnu=60, numax=NUMAX)
    assert corrected == pytest.approx((FREQ + delta)[shuffled], rel=1e-9)
    assert params[: len(coeffs)] == pytest.approx(coeffs, rel=1e-6)
    anchors = [NUMAX, 1.1 * NUMAX][: len(params) - len(coeffs)]
    assert params[len(coeffs):] == pytest.approx(np.interp(anchors, observed, delta[L == 0]))


@pytest.mark.parametrize("formula, observed", [
    ("combined", RADIAL[:1] - 1),  # one mode cannot fix two coefficients
    ("kjeldsen", RADIAL + 1),  # no mode needs a negative correction
    ("cubic", RADIAL[:0])])
def test_unconstrained_fit_leaves_frequencies_alone(formula, observed):
    corrected, params = get_surface_correction(observed, np.zeros(len(observed)), FREQ, L, INERTIA,
                                               CUTOFF, formula=formula, if_full_output=True)
    assert np.array_equal(corrected, FREQ)
    assert params[0] == 0


def test_unknown_formula():
    with pytest.raises(ValueError, match="formula"):
        get_surface_correction(RADIAL, np.zeros(10), FREQ, L, INERTIA, CUTOFF, formula="quartic")


@pytest.mark.parametrize("n_radial", [2, 3, 4, 7, 10])
def test_prescribed_equals_scipy_interpolation(n_radial):
    use = np.concatenate([np.arange(n_radial), np.arange(10, 20)])
    freq, l, inertia = FREQ[use], L[use], INERTIA[use]
    d1, d2 = -3.0, -4.2
    corrected, params = get_surface_correction_prescribed(freq, l, inertia, NUMAX, d1, d2,
                                                          if_full_output=True)
    x, i = freq[l == 0] / NUMAX, inertia[l == 0]
    kind = "cubic" if n_radial >= 4 else "linear"
    f, g = (interp1d(x, y, kind=kind, fill_value="extrapolate")(1.0) for y in (1 / x / i, x**3 / i))
    a1, a3 = np.linalg.solve([[f, g], [f / 1.1, g * 1.1**3]], [d1, d2])
    assert params == pytest.approx([a1, a3, d1, d2])
    assert corrected == pytest.approx(freq + (a1 * NUMAX / freq + a3 * (freq / NUMAX) ** 3) / inertia)


def test_prescribed_needs_two_radial_modes():
    corrected, params = get_surface_correction_prescribed(FREQ[9:], L[9:], INERTIA[9:], NUMAX, -3, -4,
                                                          if_full_output=True)
    assert np.array_equal(corrected, FREQ[9:]) and np.all(np.isnan(params))


def test_interpolate_batch_equals_np_interp():
    x = np.array([[1.0, 2.0, 4.0], [1.0, 3.0, np.inf], [2.0, np.inf, np.inf]])
    y = np.array([[1.0, 5.0, 7.0], [2.0, 4.0, 0.0], [6.0, 0.0, 0.0]])
    for at in (0.5, 1.0, 1.7, 2.0, 3.5, 4.0, 9.0):
        expected = [np.interp(at, xi[np.isfinite(xi)], yi[np.isfinite(xi)]) for xi, yi in zip(x, y)]
        assert interpolate_batch(at, x, y) == pytest.approx(expected)
