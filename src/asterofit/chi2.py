"""Seismic and total chi2 of the models kept for a star."""

import numpy as np

from .marginal import curvature_chi2, offset_chi2

__all__ = ["seismic_chi2", "total_chi2"]


def seismic_chi2(mod_freq, star, config):
    """Per-degree and total seismic chi2.

    Each degree contributes its own chi2, divided by its number of modes if
    ``seismic_chi2_per_mode``; the total is the sum over degrees.

    Parameters
    ----------
    mod_freq : (Nmodel, Nmode) array
        Model frequencies, corrected for the surface effect if the run does that.

    Returns
    -------
    dict of (Nmodel,) arrays
        'chi2_seismic'; 'chi2_seismic_l<l>'; 'chi2_seismic_obs_l<l>', using
        observed errors only; and, with a ``model_error_method``,
        'chi2_seismic_obs_mod_l<l>', using observed and model errors.
    """
    excess = mod_freq - star.freq
    variances = {"obs": star.freq_err**2}
    if config.model_error_method != "none":
        variances["obs_mod"] = variances["obs"] + _model_variance(excess**2, star, config)
    per_mode = {name: _chi2_per_mode(excess, variance, star, config)
                for name, variance in variances.items()}

    result = {"chi2_seismic": np.zeros(len(excess))}
    for l in star.degrees:
        mask = star.l == l
        norm = mask.sum() if config.seismic_chi2_per_mode else 1
        for name, values in per_mode.items():
            chi2 = np.sum(values[:, mask], axis=1) / norm
            result[f"chi2_seismic_{name}_l{l:.0f}"] = chi2
        result[f"chi2_seismic_l{l:.0f}"] = chi2
        result["chi2_seismic"] = result["chi2_seismic"] + chi2
    return result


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
