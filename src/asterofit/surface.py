"""Surface corrections to model frequencies.

The formulas, with ``x = freq / acoustic_cutoff``:

- cubic (Ball & Gizon 2014):     ``delta = a3 * x**3 / inertia``
- combined (Ball & Gizon 2014):  ``delta = (a1 / x + a3 * x**3) / inertia``
- kjeldsen (Kjeldsen+2008):      ``delta = a * x**b``, with b fitted too, not fixed to
  the solar value
- prescribed:  the combined formula with ``x = freq / numax`` and coefficients set
  by a population-level prescription rather than fitted to the star.

The first three are fitted to the radial modes and applied to every mode. Unlike the
others, 'kjeldsen' has no inertia term: a non-radial mode gets the same correction as
a radial mode of the same frequency, which is too large for g-dominated mixed modes.
Functions named ``*_batch`` work on many models: per-mode arrays have shape
(Nmodel, Nmode) with frequencies ascending and padded with +inf.
"""

import numpy as np

from .config import SURFACE_COLUMNS
from .matching import match_sorted

__all__ = ["get_surface_correction", "get_surface_correction_prescribed"]

# Solar references of the 'prescribed' gravity proxy. They must match the values
# the prescription was calibrated with (sg-rotation/src/get_surface_params.py).
NUMAX_SUN = 3090.0
TEFF_SUN = 5772.0

ANCHOR = 1.1  # corrections are reported at numax and at ANCHOR * numax


def fit_batch(formula, obs_freq, mod_freq, inertia, cutoff):
    """Fit a formula to matched radial modes.

    Parameters
    ----------
    formula : 'cubic', 'combined' or 'kjeldsen'
    obs_freq : (Nobs,) array
    mod_freq, inertia : (Nmodel, Nobs) arrays
    cutoff : (Nmodel,) array

    Returns
    -------
    (Nmodel, 1 or 2) array of coefficients; zero, meaning no correction, where the
    modes do not constrain the formula.
    """
    residual = obs_freq - mod_freq
    x = mod_freq / cutoff[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        if formula == "cubic":
            g = x**3 / inertia
            coeffs = (np.sum(g * residual, axis=1) / np.sum(g * g, axis=1))[:, None]
        elif formula == "combined":
            coeffs = _least_squares_2(1 / x / inertia, x**3 / inertia, residual, np.ones_like(x))
        elif formula == "kjeldsen":
            # a log-log line through the modes that need a negative correction
            use = residual < 0
            log_size = np.log(np.where(use, -residual, 1.0))
            coeffs = _least_squares_2(np.ones_like(x), np.log(x), log_size, use)
            coeffs[:, 0] = -np.exp(coeffs[:, 0])
            coeffs[use.sum(axis=1) < 3] = 0
        else:
            raise ValueError("formula must be 'cubic', 'combined' or 'kjeldsen'")
    coeffs[~np.all(np.isfinite(coeffs), axis=1)] = 0
    return coeffs


def _least_squares_2(f, g, y, use):
    """Row-wise fit of ``y = c0 * f + c1 * g`` over the entries selected by ``use``."""
    f, g, y = f * use, g * use, y * use
    f_norm = np.sqrt(np.sum(f * f, axis=1, keepdims=True))
    f_unit = f / f_norm
    overlap = np.sum(f_unit * g, axis=1, keepdims=True)
    g_rest = g - overlap * f_unit
    rest2 = np.sum(g_rest**2, axis=1, keepdims=True)
    # collinear columns (e.g. a single mode) leave only round-off in g_rest
    rest2[rest2 <= 1e-20 * np.sum(g * g, axis=1, keepdims=True)] = np.nan
    c1 = np.sum(g_rest * y, axis=1, keepdims=True) / rest2
    c0 = (np.sum(f_unit * y, axis=1, keepdims=True) - overlap * c1) / f_norm
    return np.concatenate([c0, c1], axis=1)


def evaluate_batch(formula, coeffs, freq, inertia, scale):
    """The correction of every mode; zero for padding. ``scale`` non-dimensionalises freq."""
    real = np.isfinite(freq)
    freq = np.where(real, freq, 1.0)
    inertia = np.where(real, inertia, 1.0)
    x = freq / scale[:, None]
    if formula == "cubic":
        delta = coeffs[:, :1] * x**3 / inertia
    elif formula in ("combined", "prescribed"):
        delta = (coeffs[:, :1] / x + coeffs[:, 1:2] * x**3) / inertia
    else:
        delta = coeffs[:, :1] * x ** coeffs[:, 1:2]
    return np.where(real, delta, 0.0)


def interpolate_batch(at, x, y):
    """Row-wise ``np.interp(at, x, y)`` for ascending ``x`` padded with +inf."""
    count = np.isfinite(x).sum(axis=1)
    rows = np.arange(len(x))
    right = np.clip(np.sum(x <= at, axis=1), 1, np.maximum(count - 1, 1))
    x0, x1 = x[rows, right - 1], x[rows, right]
    y0, y1 = y[rows, right - 1], y[rows, right]
    with np.errstate(invalid="ignore", divide="ignore"):
        fraction = np.clip((at - x0) / (x1 - x0), 0, 1)
    return y0 + np.where(count > 1, fraction, 0.0) * (y1 - y0)


def prescribed_anchors(prescription, numax, teff, feh):
    """Corrections at numax and 1.1*numax: ``t0 * g**t1 * (Teff/5772)**t2 * (1 + t3*[Fe/H])``."""
    t = np.reshape(prescription, (2, 4))
    teff = teff / TEFF_SUN
    gravity = numax / NUMAX_SUN * np.sqrt(teff)
    return [t0 * gravity**t1 * teff**t2 * (1 + t3 * feh) for t0, t1, t2, t3 in t]


def prescribed_coefficients_batch(freq, inertia, numax, at_numax, at_anchor, scale=ANCHOR):
    """Coefficients (a1, a3) reproducing the prescribed correction at two frequencies.

    ``freq`` and ``inertia`` are the radial modes. Models with fewer than two of
    them get NaN.
    """
    coeffs = np.full((len(freq), 2), np.nan)
    counts = np.isfinite(freq).sum(axis=1)
    for count in np.unique(counts[counts >= 2]):
        rows = np.flatnonzero(counts == count)
        x = freq[rows, :count] / numax[rows, None]
        basis = np.stack([1 / x, x**3], axis=-1) / inertia[rows, :count, None]
        basis_at_numax = _spline_at(1.0, x, basis) if count >= 4 else _line_at(1.0, x, basis)
        d1, d2 = at_numax[rows], at_anchor[rows]
        inverse, cube = scale**-1.0, scale**3.0
        coeffs[rows, 0] = (cube * d1 - d2) / ((cube - inverse) * basis_at_numax[:, 0])
        coeffs[rows, 1] = (inverse * d1 - d2) / ((inverse - cube) * basis_at_numax[:, 1])
    return coeffs


def _interval(at, x):
    """Index of the interval of each row of ``x`` to evaluate in; end ones extrapolate."""
    return np.clip(np.sum(x <= at, axis=1) - 1, 0, x.shape[1] - 2)


def _line_at(at, x, y):
    """Row-wise linear inter/extrapolation; x (N, K), y (N, K, M) -> (N, M)."""
    rows, k = np.arange(len(x)), _interval(at, x)
    fraction = (at - x[rows, k]) / (x[rows, k + 1] - x[rows, k])
    return y[rows, k] + fraction[:, None] * (y[rows, k + 1] - y[rows, k])


def _spline_at(at, x, y):
    """Row-wise not-a-knot cubic spline (as ``scipy.interpolate.interp1d(kind='cubic')``)."""
    n_row, n_knot = x.shape
    h = np.diff(x, axis=1)
    slope = np.diff(y, axis=1) / h[..., None]
    # solve for the second derivatives at the knots
    matrix = np.zeros((n_row, n_knot, n_knot))
    rhs = np.zeros_like(y)
    inner = np.arange(1, n_knot - 1)
    matrix[:, inner, inner - 1] = h[:, :-1]
    matrix[:, inner, inner] = 2 * (h[:, :-1] + h[:, 1:])
    matrix[:, inner, inner + 1] = h[:, 1:]
    rhs[:, 1:-1] = 6 * np.diff(slope, axis=1)
    for row, a, b in ((0, 0, 1), (-1, -2, -1)):  # third derivative continuous at the 2nd/last-but-one knot
        knots = (0, 1, 2) if row == 0 else (-3, -2, -1)
        matrix[:, row, knots[0]] = h[:, b]
        matrix[:, row, knots[1]] = -(h[:, a] + h[:, b])
        matrix[:, row, knots[2]] = h[:, a]
    second = np.linalg.solve(matrix, rhs)

    rows, k = np.arange(n_row), _interval(at, x)
    hk = h[rows, k][:, None]
    right = (at - x[rows, k])[:, None] / hk
    left = 1 - right
    return (left * y[rows, k] + right * y[rows, k + 1]
            + ((left**3 - left) * second[rows, k] + (right**3 - right) * second[rows, k + 1]) * hk**2 / 6)


def get_surface_correction(obs_freq, obs_l, mod_freq, mod_l, mod_inertia, mod_acoustic_cutoff,
                           formula="cubic", if_full_output=False, Dnu=None, numax=None):
    """Fit a surface correction to one model's radial modes and apply it to all modes.

    Parameters
    ----------
    obs_freq, obs_l : (Nobs,) arrays
    mod_freq, mod_l, mod_inertia : (Nmod,) arrays
    mod_acoustic_cutoff : float
    formula : 'cubic', 'combined' or 'kjeldsen'
        See the module docstring. 'kjeldsen' needs at least 3 radial modes whose
        model frequency is above the observed one.
    if_full_output : bool
        Also return the fitted parameters.
    Dnu, numax : float, optional
        ``numax`` is needed for the corrections at numax and 1.1*numax, which are
        NaN otherwise. ``Dnu`` is not used; kept so existing calls keep working.

    Returns
    -------
    corrected frequencies : (Nmod,) array
        Equal to the input if the radial modes do not constrain the formula.
    parameters : array, only if ``if_full_output``
        Ordered as in ``asterofit.config.SURFACE_COLUMNS[formula]``.
    """
    freq = np.array(mod_freq, dtype=float)
    inertia = np.asarray(mod_inertia, dtype=float)
    cutoff = np.array([mod_acoustic_cutoff], dtype=float)
    if formula not in ("cubic", "combined", "kjeldsen"):
        raise ValueError("formula must be 'cubic', 'combined' or 'kjeldsen'")

    obs = np.sort(np.asarray(obs_freq, dtype=float)[np.asarray(obs_l) == 0])
    radial = np.flatnonzero(np.asarray(mod_l) == 0)
    radial = radial[np.argsort(freq[radial])]
    if len(obs) <= len(radial):
        matched = radial[match_sorted(obs, freq[radial][None])[0]]
    else:
        matched = radial
        obs = obs[match_sorted(freq[radial], obs[None])[0]]

    coeffs = fit_batch(formula, obs, freq[matched][None], inertia[matched][None], cutoff)
    delta = evaluate_batch(formula, coeffs, freq[None], inertia[None], cutoff)[0]
    corrected = freq + delta
    if not if_full_output:
        return corrected

    n_anchor = len(SURFACE_COLUMNS[formula]) - coeffs.shape[1]
    at_anchors = np.full(n_anchor, np.nan)
    if numax is not None and len(radial):
        order = radial[np.argsort(corrected[radial])]
        at = numax * np.array([1, ANCHOR])[:n_anchor]
        at_anchors = np.interp(at, corrected[order], delta[order])
    return corrected, np.concatenate([coeffs[0], at_anchors])


def get_surface_correction_prescribed(mod_freq, mod_l, mod_inertia, mod_numax, surf_corr_at_numax,
                                      surf_corr_at_1p1_numax, scale=ANCHOR, if_full_output=False):
    """Apply a prescribed combined correction to one model, without fitting the star.

    The corrections wanted at ``mod_numax`` and ``scale * mod_numax`` are inverted
    to (a1, a3), using the basis functions interpolated over the radial modes at
    ``mod_numax``. Frequencies are scaled by numax, as in the calibration, so these
    coefficients are not comparable with those of the fitted 'combined' formula.

    Returns
    -------
    corrected frequencies : (Nmod,) array
        Equal to the input if the model has fewer than 2 radial modes.
    parameters : [a1, a3, corrections at the two anchors], only if ``if_full_output``
        All NaN if the model has fewer than 2 radial modes.
    """
    freq = np.array(mod_freq, dtype=float)
    inertia = np.asarray(mod_inertia, dtype=float)
    radial = np.flatnonzero(np.asarray(mod_l) == 0)
    if len(radial) < 2:
        return (freq, np.full(4, np.nan)) if if_full_output else freq

    radial = radial[np.argsort(freq[radial])]
    numax = np.array([mod_numax], dtype=float)
    anchors = np.array([surf_corr_at_numax, surf_corr_at_1p1_numax], dtype=float)
    coeffs = prescribed_coefficients_batch(freq[radial][None], inertia[radial][None], numax,
                                           anchors[:1], anchors[1:], scale)
    corrected = freq + evaluate_batch("prescribed", coeffs, freq[None], inertia[None], numax)[0]
    return (corrected, np.concatenate([coeffs[0], anchors])) if if_full_output else corrected
