"""Seismic and total chi2 of the models kept for a star."""

import numpy as np

from .marginal import curvature_chi2, offset_chi2
from .phases import smooth_functions

__all__ = ["common_function", "mode_variance", "seismic_chi2", "seismic_parts", "total_chi2"]


def seismic_parts(star, config):
    """The parts that the seismic chi2 is the sum of, as {name: (number, weight)}.

    Usually these are the degrees, "l0", "l1", ... If ratios or epsilon are compared, they
    are "ratios" or "epsilon", and "lowest" for the l=0 modes that are compared directly.

    ``number`` is the chi2 expected for a perfect model: the number of independent data. With
    ``seismic_chi2_per_mode``, the part is multiplied by ``weight / number``. The weight is
    1 per degree. Ratios and epsilon only hold differences between degrees, so they count as
    one less than there are degrees.
    """
    if not config.compare_phases:
        return {f"l{l:.0f}": (np.sum(star.l == l), 1) for l in star.degrees}
    if not star.has_phases:
        return {}
    if config.surface_method == "ratios":
        parts = {"ratios": (len(star.ratios.value), len(star.ratios.kinds))}
    else:
        parts = {"epsilon": (len(star.l) - _epsilon_terms(star, config), len(star.degrees) - 1)}
    if config.surface_lowest_modes:
        parts["lowest"] = (len(_lowest_modes(star, config)), 1)
    return parts


def seismic_chi2(columns, star, config):
    """Seismic chi2, in total and for each part.

    Parameters
    ----------
    columns : dict of (Nmodel, ...) arrays, from :func:`asterofit.scan.score_track`

    Returns
    -------
    dict of (Nmodel,) arrays
        'chi2_seismic', the sum of 'chi2_seismic_<part>' over :func:`seismic_parts`.
        'chi2_seismic_obs_<part>' uses observed errors only and, with a
        ``model_error_method``, 'chi2_seismic_obs_mod_<part>' observed and model errors.
    """
    excess = columns["mod_freq_sc" if config.correct_surface else "mod_freq"] - star.freq
    variances = {"obs": star.freq_err**2}
    if config.model_error_method != "none":
        variances["obs_mod"] = mode_variance(excess, star, config)
    if config.compare_phases:
        chi2 = {name: _chi2_of_phases(columns, excess, variance, star, config) for name, variance in variances.items()}
    else:
        chi2 = {name: _chi2_of_degrees(excess, variance, star, config) for name, variance in variances.items()}

    result = {"chi2_seismic": np.zeros(len(excess))}
    for part, (number, weight) in seismic_parts(star, config).items():
        factor = weight / number if config.seismic_chi2_per_mode else 1
        for name, values in chi2.items():
            result[f"chi2_seismic_{name}_{part}"] = last = values[part] * factor
        result[f"chi2_seismic_{part}"] = last
        result["chi2_seismic"] = result["chi2_seismic"] + last
    return result


def _chi2_of_degrees(excess, variance, star, config):
    per_mode = _chi2_per_mode(excess, variance, star, config)
    return {f"l{l:.0f}": np.sum(per_mode[:, star.l == l], axis=1) for l in star.degrees}


def _chi2_of_phases(columns, excess, variance, star, config):
    if not star.has_phases:
        return {}
    if config.surface_method == "ratios":
        # ratios share modes, so their errors are correlated
        gradient = star.ratios.gradient * np.sqrt(variance)
        factor = np.linalg.cholesky(gradient @ gradient.T)
        scaled = np.linalg.solve(factor, (columns["mod_ratios"] - star.ratios.value).T)
        result = {"ratios": np.sum(scaled**2, axis=0)}
    else:
        rest = columns["diff_eps"] - common_function(columns["diff_eps"], variance, star, config)
        result = {"epsilon": np.sum(rest**2 / variance, axis=1) * star.Dnu**2}
    lowest = _lowest_modes(star, config)
    result["lowest"] = np.sum(excess[:, lowest] ** 2 / variance[lowest], axis=1)
    return result


def common_function(diff_eps, variance, star, config, at=None):
    """The smooth function of frequency that fits epsilon differences of all degrees best.

    Parameters
    ----------
    diff_eps : (Nmodel, Nmode) array
    variance : (Nmode,) array, of the frequencies
    at : (Nfreq,) array, optional
        Where to evaluate it. Default: at the observed frequencies.
    """
    terms = _epsilon_terms(star, config)
    basis = smooth_functions(star.freq, terms)
    err = np.sqrt(variance)
    coefficients = np.linalg.lstsq(basis / err[:, None], (diff_eps / err).T, rcond=None)[0]
    return (smooth_functions(star.freq, terms, at) @ coefficients).T


def mode_variance(excess, star, config):
    """Variance of each frequency used in the fit: observed, and of the models if in use."""
    variance = star.freq_err**2
    if config.model_error_method != "none":
        variance = variance + _model_variance(excess**2, star, config)
    return variance


def _epsilon_terms(star, config):
    """How many terms the smooth function has: fewer than there are l=0 modes."""
    return min(config.surface_epsilon_terms, np.sum(star.l == 0) - 1)


def _lowest_modes(star, config):
    radial = np.flatnonzero(star.l == 0)
    return radial[np.argsort(star.freq[radial])][: config.surface_lowest_modes]


def _chi2_per_mode(excess, variance, star, config):
    if not config.marginalize_surface:
        return excess**2 / variance
    err = np.sqrt(variance)
    largest = config.surface_max_offset * star.Dnu * (star.freq / star.numax) ** config.surface_offset_exponent
    return (offset_chi2(excess, err, largest)
            + curvature_chi2(excess, err, star, config.surface_curvature_degrees))


def _model_variance(diff, star, config):
    """Variance added to each mode for the systematic error of the models."""
    if config.model_error_method == "add":
        return np.full(len(star.l), star.model_freq_err**2)
    variance = np.zeros(len(star.l))
    for l in star.degrees:
        mask = star.l == l
        if config.model_error_method == "percentile":
            # the rms difference of the model at the given percentile, squared
            if len(diff):
                variance[mask] = np.percentile(np.mean(diff[:, mask], axis=1), config.model_error_percentile)
        else:
            # scale the observed errors so that the smallest becomes model_freq_err
            err = star.freq_err[mask]
            variance[mask] = (max(star.model_freq_err / err.min(), 1.0) ** 2 - 1) * err**2
    return variance


def total_chi2(columns, config):
    """Weighted sum of the classical and seismic chi2 that are in use."""
    total = 0.0
    if config.use_classical:
        total = total + config.classical_weight * columns["chi2_classical"]
    if config.use_seismic:
        total = total + config.seismic_weight * columns["chi2_seismic"]
    return total
