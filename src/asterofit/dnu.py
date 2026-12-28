"""Large frequency separation (Dnu) and offset (epsilon) from radial modes."""

import numpy as np

__all__ = ["fit_dnu", "get_model_Dnu", "get_obs_Dnu"]


def fit_dnu(freq, n, numax):
    """Fit ``freq = (n + eps) * Dnu`` to the radial modes of many models at once.

    Modes are weighted by the power envelope: a Gaussian centred on the observed numax,
    whose width (standard deviation) follows Yu+2018, Lund+2017 and Li+2020.

    Parameters
    ----------
    freq, n : (Nmodel, Nmode) arrays
    numax : float

    Returns
    -------
    Dnu, eps : (Nmodel,) arrays, NaN where fewer than 3 modes carry any weight.
    """
    width = np.exp(0.9638 * np.log(numax) - 1.7145)
    weight = np.exp(-((freq - numax) ** 2) / (2 * width**2))
    weight = np.where(weight > 1e-100, weight, 0.0)
    enough = np.sum(weight > 0, axis=1) > 2

    # The weight multiplies squared residuals. np.polyfit would need w=sqrt(weight).
    with np.errstate(divide="ignore", invalid="ignore"):
        weight = weight / weight.sum(axis=1, keepdims=True)
        n_mean = np.sum(weight * n, axis=1)
        freq_mean = np.sum(weight * freq, axis=1)
        dn = n - n_mean[:, None]
        dnu = np.sum(weight * dn * (freq - freq_mean[:, None]), axis=1) / np.sum(weight * dn**2, axis=1)
        eps = freq_mean / dnu - n_mean
    return np.where(enough, dnu, np.nan), np.where(enough, eps, np.nan)


def get_model_Dnu(mod_freq, mod_l, Dnu, numax, mod_n=None):
    """Dnu and epsilon of one model, from its l=0 modes near numax.

    Parameters
    ----------
    mod_freq, mod_l : (Nmode,) arrays
    Dnu : float
        Not used; kept so existing calls keep working.
    numax : float
        Centre of the Gaussian weighting, in the unit of ``mod_freq``.
    mod_n : (Nmode,) array, optional
        Radial orders. Without them modes are numbered 0, 1, 2, ... by frequency,
        so epsilon is only known up to an integer.
    """
    radial = np.asarray(mod_l) == 0
    freq = np.asarray(mod_freq, dtype=float)[radial]
    order = np.argsort(freq)
    n = np.arange(len(freq)) if mod_n is None else np.asarray(mod_n, dtype=float)[radial][order]
    dnu, eps = fit_dnu(freq[order][None], n[None], numax)
    return dnu[0], eps[0]


def get_obs_Dnu(obs_freq, obs_efreq=None, Dnu_guess=None, ifReturnEpsilon=False):
    """Dnu (and epsilon) of observed radial modes, by a weighted straight-line fit.

    Radial orders are inferred from the gaps between modes, so missing orders are
    allowed.

    Parameters
    ----------
    obs_freq : (Nmode,) array, at least 3 radial mode frequencies
    obs_efreq : (Nmode,) array, optional
    Dnu_guess : float, optional
        Used only to infer radial orders. Default: the median mode spacing.
    ifReturnEpsilon : bool

    Returns
    -------
    Dnu, e_Dnu : floats, followed by eps, e_eps if ``ifReturnEpsilon``.
    """
    order = np.argsort(obs_freq)
    freq = np.asarray(obs_freq, dtype=float)[order]
    err = np.ones(len(freq)) if obs_efreq is None else np.asarray(obs_efreq, dtype=float)[order]
    spacing = np.diff(freq)
    if Dnu_guess is None:
        Dnu_guess = np.median(spacing)
    n = np.floor(freq[0] / Dnu_guess) + np.concatenate([[0], np.cumsum(np.round(spacing / Dnu_guess))])

    n0 = np.average(n, weights=err**-2)  # centring decorrelates slope and intercept
    (dnu, freq0), cov = np.polyfit(n - n0, freq, 1, w=1 / err, cov=True)
    if not ifReturnEpsilon:
        return dnu, cov[0, 0] ** 0.5
    eps = freq0 / dnu - n0
    gradient = np.array([-freq0 / dnu**2, 1 / dnu])
    return dnu, cov[0, 0] ** 0.5, eps, (gradient @ cov @ gradient) ** 0.5
