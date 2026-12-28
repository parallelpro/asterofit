"""Seismic chi2 marginalized over the surface effect, after Kallinger (2026, MNRAS 548, stag736).

The model frequencies are not corrected. Instead, each model frequency may exceed the
observed one by an unknown offset x, over which the likelihood of the mode is integrated:

    L = integral from 0 to D of p(x) * N(obs - (mod - x); err) dx
    p(x) = 2 * (D - x) / D**2,  D = a * Dnu * (obs / numax)**b

This leaves the smooth part of the frequency differences almost free, so a second term
compares the rest: the frequencies minus a parabola in radial order, which keeps the
signature of acoustic glitches.
"""

import numpy as np
from scipy.special import erfcx, ndtr

__all__ = ["offset_chi2", "curvature_chi2"]


def offset_chi2(excess, err, largest):
    """``-2 ln L`` of each mode, relative to the highest L that any model could reach.

    Its minimum is therefore 0, and it becomes ``(excess / err)**2`` if ``largest`` is small.

    Parameters
    ----------
    excess : (Nmodel, Nmode) array
        Model minus observed frequencies.
    err : (Nmode,) array
    largest : (Nmode,) array
        The largest offset allowed, D.
    """
    largest = np.maximum(largest / err, 1e-3)  # smaller offsets make no difference, only round-off
    # L has a single peak between 0 and D: narrow it down
    low, high = np.zeros_like(largest), largest
    for _ in range(60):
        third = (high - low) / 3
        rising = _log_integral(low + third, largest) < _log_integral(high - third, largest)
        low, high = np.where(rising, low + third, low), np.where(rising, high, high - third)
    return 2 * (_log_integral(low, largest) - _log_integral(excess / err, largest))


def _log_integral(u, d):
    """``ln`` of the integral of ``(d - t) * exp(-(u - t)**2 / 2)`` over t from 0 to d.

    Eq. 17 of Kallinger (2026) has the wrong sign in front of its exponential terms; this
    agrees with numerical integration. Outside 0 < u < d, ``exp(-tail**2 / 2)`` is taken
    out of the integral, which would otherwise underflow for poor models.
    """
    tail = np.maximum(np.maximum(-u, u - d), 0)
    end = -tail * d - d**2 / 2
    area = np.sqrt(np.pi / 2) * (erfcx(tail / np.sqrt(2)) - np.exp(end) * erfcx((tail + d) / np.sqrt(2)))
    inside = (np.sqrt(2 * np.pi) * (d - u) * (ndtr(d - u) - ndtr(-u))
              - np.exp(-(u**2) / 2) + np.exp(-((d - u) ** 2) / 2))
    integral = np.where(u < 0, (tail + d) * area + np.expm1(end),
                        np.where(u > d, -np.expm1(end) - tail * area, inside))
    return np.log(np.maximum(integral, 1e-300)) - tail**2 / 2


def curvature_chi2(excess, err, star, degrees):
    """Chi2 of each mode after removing a parabola in radial order from the frequencies.

    Each degree has its own offset and spacing; the curvature is common to all. As the
    fit is linear, fitting the differences equals fitting the observed and the model
    frequencies separately. The error of the fit is added to the errors. The result is
    zero for degrees that are not in ``degrees``, and if there are too few modes.
    """
    chi2 = np.zeros_like(excess)
    used = np.flatnonzero(np.isin(star.l, degrees))
    if len(used) == 0:
        return chi2
    columns, curvature = [], np.zeros(len(used))
    for l in np.unique(star.l[used]):
        member = np.flatnonzero(star.l[used] == l)
        member = member[np.argsort(star.freq[used][member])]
        steps = np.diff(star.freq[used][member]) / star.Dnu
        order = np.concatenate([[0], np.cumsum(np.round(steps))])  # relative radial order
        order -= order.mean()
        for power in (0, 1):
            column = np.zeros(len(used))
            column[member] = order**power
            columns.append(column)
        curvature[member] = order**2

    err = err[used]
    vectors, size, _ = np.linalg.svd(np.column_stack([*columns, curvature]) / err[:, None],
                                     full_matrices=False)
    basis = vectors[:, size > 1e-10 * size[0]]
    scaled = excess[:, used] / err
    residual = scaled - scaled @ basis @ basis.T
    chi2[:, used] = residual**2 / (1 + np.sum(basis**2, axis=1))
    return chi2
