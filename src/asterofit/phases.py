"""Two comparisons of frequencies in which the surface effect cancels.

The frequencies of p modes are ``nu = Dnu * (n + l / 2 + eps_l(nu))``. The layers near the
surface change eps_l(nu) by the same function of frequency for every degree l, so the
differences between degrees only depend on the interior.

"ratios" compares ratios of small to large separations, which approximate these differences
(Roxburgh & Vorontsov 2003, A&A 411, 215). "epsilon" compares eps_l itself, after fitting and
removing one smooth function of frequency (Roxburgh 2016, A&A 585, A63).

Both are functions of frequency, not of radial order: a model is interpolated to the
observed frequencies (Roxburgh & Vorontsov 2013, A&A 560, A2). Neither works for mixed modes.
"""

import numpy as np

__all__ = ["RATIOS", "Ratios", "epsilon_differences", "interpolate", "mode_positions", "observed_orders",
           "smooth_functions"]

REACH = 0.5  # how far beyond the modes of a model it may be extrapolated, in radial orders


def _shift(freq, by):
    """``freq[..., n + by]`` for every order n, NaN where there is no such mode."""
    result = np.full_like(freq, np.nan)
    size = freq.shape[-1]
    result[..., max(0, -by):size - max(0, by)] = freq[..., max(0, by):size + min(0, by)]
    return result


def _r01(nu, large):
    f0, f1 = nu[0], nu[1]
    return ((_shift(f0, -1) - 4 * _shift(f1, -1) + 6 * f0 - 4 * f1 + _shift(f0, 1))
            / (8 * (f1 - _shift(f1, -1))))


def _r10(nu, large):
    f0, f1 = nu[0], nu[1]
    return (-(_shift(f1, -1) - 4 * f0 + 6 * f1 - 4 * _shift(f0, 1) + _shift(f1, 1))
            / (8 * (_shift(f0, 1) - f0)))


def _r02(nu, large):
    return (nu[0] - _shift(nu[2], -1)) / (nu[large] - _shift(nu[large], -1))


# How to compute each ratio from {degree: frequencies by radial order}, and the degree of the
# mode at whose frequency it is evaluated: Eqs. 1a to 1c of Roxburgh (2018, arXiv:1808.07556).
# ``large`` is the degree of the large separation in r02.
RATIOS = {"r01": (_r01, 0), "r10": (_r10, 1), "r02": (_r02, 0)}


class Ratios:
    """The separation ratios of an observed star, and those of models at the same frequencies.

    Attributes
    ----------
    kinds : list of str, those of the requested kinds that the star has
    kind : (Nratio,) array of str, the kind of each ratio
    freq : (Nratio,) array, the observed frequencies at which the ratios are evaluated
    value : (Nratio,) array, the observed ratios
    gradient : (Nratio, Nmode) array, their derivatives with respect to the observed frequencies
    """

    def __init__(self, star, kinds):
        # r02 only involves l=1 modes if they are trusted and there are any
        self.large = 1 if {"r01", "r10"} & set(kinds) and np.any(star.l == 1) else 0
        needed = {0} | {int(name[2]) for name in kinds if np.any(star.l == int(name[2]))}
        needed |= {1} if "r10" in kinds else set()
        self.kinds = [name for name in kinds if {int(name[1]), int(name[2])} <= set(star.l)]
        self._degrees = sorted(needed & set(star.l))
        self.kind, self.freq = np.empty(0, dtype=str), np.empty(0)
        self.value, self.gradient = np.empty(0), np.empty((0, len(star.freq)))
        if not self.kinds or np.sum(star.l == 0) < 2:
            self.kinds = []
            return

        orders = (star.order - star.order.min()).astype(int)
        size = orders.max() + 1
        nu = {l: _by_order(star.freq[None, star.l == l], orders[None, star.l == l], size) for l in self._degrees}
        found = {name: np.flatnonzero(np.isfinite(RATIOS[name][0](nu, self.large)[0])) for name in self.kinds}
        self.kind = np.repeat(list(found), [len(n) for n in found.values()])
        self.freq = np.concatenate([nu[RATIOS[name][1]][0, n] for name, n in found.items()])

        def ratios(nu):
            with np.errstate(invalid="ignore"):
                return np.concatenate([RATIOS[name][0](nu, self.large)[0, n] for name, n in found.items()])

        self.value = ratios(nu)
        # exact derivatives, from the ratios of slightly complex frequencies
        step = 1e-20
        self.kinds = list(dict.fromkeys(self.kind.tolist()))
        self.gradient = np.zeros((len(self.value), len(star.freq)))
        for i, (l, n) in enumerate(zip(star.l, orders)):
            if l in nu and nu[l][0, n] == star.freq[i]:
                moved = {degree: values.astype(complex) for degree, values in nu.items()}
                moved[l][0, n] += 1j * step
                self.gradient[:, i] = ratios(moved).imag / step

    def of_models(self, modes):
        """The ratios of models at ``self.freq``: (Nmodel, Nratio) array, NaN where unknown.

        ``modes`` is {degree: (freq, position)}, with arrays (Nmodel, Nmode) as from
        :func:`mode_positions`.
        """
        orders = {l: _order(position, l) for l, (_, position) in modes.items() if l in self._degrees}
        lowest = min(np.nanmin(n) for n in orders.values())
        size = int(max(np.nanmax(n) for n in orders.values()) - lowest) + 1
        nu = {l: _by_order(modes[l][0], n - lowest, size) for l, n in orders.items()}
        result = np.empty((len(nu[0]), len(self.freq)))
        for name in self.kinds:
            formula, degree = RATIOS[name]
            values, use = formula(nu, self.large), self.kind == name
            result[:, use] = interpolate(np.where(np.isfinite(values), nu[degree], np.nan), values, self.freq[use])
        return result


def epsilon_differences(modes, star):
    """Epsilon of models minus that of the star, at the observed frequencies.

    With ``n_l(nu)`` the radial order of a model, continued between its modes, this is the
    observed order minus ``n_l(nu)``. Dnu does not matter. Each model has an unknown
    integer constant, chosen here to make the differences small.

    Parameters
    ----------
    modes : dict {degree: (freq, position)}, see :meth:`Ratios.of_models`
    star : StarObs, with ``order``

    Returns
    -------
    (Nmodel, Nmode) array, NaN where unknown.
    """
    result = np.empty((len(modes[0][0]), len(star.freq)))
    for l, (freq, position) in modes.items():
        mask = star.l == l
        result[:, mask] = star.order[mask] - interpolate(freq, _order(position, l), star.freq[mask])
    return result - np.round(np.mean(result, axis=1, keepdims=True))


def observed_orders(star):
    """Radial orders of the observed modes, up to a constant that is common to all degrees."""
    radial = np.sort(star.freq[star.l == 0])
    n = np.concatenate([[0], np.cumsum(np.round(np.diff(radial) / star.Dnu))])
    position = mode_positions(star.freq[None], radial[None], n[None])[0]
    return np.array([_order(x, l) for x, l in zip(position, star.l)])


def mode_positions(freq, radial, n):
    """Where modes lie among the radial modes: n at the radial mode of order n, linear in between.

    The orders that models come with are not used for l > 0. In evolved stars they count
    g-mode nodes too, and conventions differ between degrees.

    Parameters
    ----------
    freq : (Nmodel, Nmode) array, padded with +inf
    radial, n : (Nmodel, Nradial) arrays
        Frequencies of the radial modes, ascending and padded with +inf, and their orders.

    Returns
    -------
    (Nmodel, Nmode) array, NaN for the padding.
    """
    last = np.sum(np.isfinite(radial), axis=1, keepdims=True) - 1
    above = np.sum(radial[:, None, :] <= freq[:, :, None], axis=2)
    above = np.clip(above, 1, np.maximum(last, 1))
    x0, x1, n0, n1 = (np.take_along_axis(a, i, axis=1) for a in (radial, n) for i in (above - 1, above))
    with np.errstate(invalid="ignore"):
        position = n0 + (freq - x0) / (x1 - x0) * (n1 - n0)
    return np.where(np.isfinite(freq), position, np.nan)


def _order(position, l):
    """The order n of modes of degree l, which lie a bit below ``n + l / 2``."""
    return np.round(position - l / 2 + l * (l + 1) / 60)


def _by_order(freq, order, size):
    """Frequencies in columns by radial order; NaN for missing modes, and if there are several."""
    model, mode = np.nonzero(np.isfinite(freq) & np.isfinite(order))
    column = order[model, mode].astype(int)
    result = np.full((len(freq), size), np.nan)
    result[model, column] = freq[model, mode]
    count = np.zeros((len(freq), size), dtype=int)
    np.add.at(count, (model, column), 1)
    return np.where(count == 1, result, np.nan)


def interpolate(x, y, at):
    """Cubic interpolation through the four points of each row that are closest to ``at``.

    Parameters
    ----------
    x, y : (Nrow, Npoint) arrays
        Points in any order, NaN if missing. Rows with fewer points get a lower degree.
    at : (Nat,) array

    Returns
    -------
    (Nrow, Nat) array, NaN more than REACH typical steps outside of the points and if there
    are fewer than two.
    """
    x = np.where(np.isfinite(x) & np.isfinite(y), x, np.inf)
    sort = np.argsort(x, axis=1)
    x, y = np.take_along_axis(x, sort, axis=1), np.take_along_axis(y, sort, axis=1)
    count = np.sum(np.isfinite(x), axis=1)
    result = np.full((len(x), len(at)), np.nan)
    rows = np.flatnonzero(count > 1)
    if len(rows) == 0:
        return result
    x, y, count = x[rows], y[rows], count[rows]

    below = np.sum(x[:, None, :] <= at[:, None], axis=2)
    first = np.clip(below - 2, 0, np.maximum(count - 4, 0)[:, None])
    index = first[:, :, None] + np.arange(4)
    real = index < count[:, None, None]
    index = np.where(real, index, 0)
    model = np.arange(len(x))[:, None, None]
    knots, values = x[model, index], np.where(real, y[model, index], 0.0)
    total = 0.0
    for i in range(4):
        weight = np.where(real[..., i], 1.0, 0.0)
        for j in range(4):
            if j != i:
                use = real[..., i] & real[..., j]
                step = np.where(use, knots[..., i] - knots[..., j], 1.0)
                weight = weight * np.where(use, (at - knots[..., j]) / step, 1.0)
        total = total + weight * values[..., i]

    end = x[np.arange(len(x)), count - 1]
    reach = REACH * ((end - x[:, 0]) / (count - 1))[:, None]
    inside = (at >= x[:, :1] - reach) & (at <= end[:, None] + reach)
    result[rows] = np.where(inside, total, np.nan)
    return result


def smooth_functions(freq, terms, at=None):
    """The first ``terms`` Chebyshev polynomials over the range of ``freq``.

    Returns their values at ``at``, or else at ``freq``: (Nfreq, terms) array.
    """
    middle, half = (freq.max() + freq.min()) / 2, (freq.max() - freq.min()) / 2
    return np.polynomial.chebyshev.chebvander(((freq if at is None else at) - middle) / half, terms - 1)
