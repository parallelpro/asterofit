"""Seismic and total chi2 of the models kept for a star."""

import numpy as np

__all__ = ["seismic_chi2", "total_chi2"]


def seismic_chi2(diff_freq, star, config):
    """Per-degree and total seismic chi2.

    Each degree contributes its own chi2, divided by its number of modes if
    ``if_reduce_seis_chi2``; the total is the sum over degrees.

    Parameters
    ----------
    diff_freq : (Nmodel, Nmode) array
        Squared differences between observed and model frequencies.

    Returns
    -------
    dict of (Nmodel,) arrays
        'chi2_seismic'; 'chi2_seismic_l<l>'; 'chi2_seismic_obs_l<l>', using
        observed errors only; and, with ``if_add_model_error``,
        'chi2_seismic_obs_mod_l<l>', using observed and model errors.
    """
    result = {"chi2_seismic": np.zeros(len(diff_freq))}
    for l in star.degrees:
        mask = star.l == l
        diff, variance = diff_freq[:, mask], star.freq_err[mask] ** 2
        norm = mask.sum() if config.if_reduce_seis_chi2 else 1
        chi2 = np.sum(diff / variance, axis=1) / norm
        result[f"chi2_seismic_obs_l{l:.0f}"] = chi2
        if config.if_add_model_error:
            variance = variance + _model_variance(diff, star.freq_err[mask], star, config)
            chi2 = np.sum(diff / variance, axis=1) / norm
            result[f"chi2_seismic_obs_mod_l{l:.0f}"] = chi2
        result[f"chi2_seismic_l{l:.0f}"] = chi2
        result["chi2_seismic"] = result["chi2_seismic"] + chi2
    return result


def _model_variance(diff, err, star, config):
    """Variance added to the modes of one degree for the systematic error of the models."""
    if config.add_model_error_method == 1:
        # the rms difference of the model at the given percentile, squared
        return np.percentile(np.mean(diff, axis=1), config.rescale_percentile) if len(diff) else 0.0
    if config.add_model_error_method == 2:
        return star.model_freq_err**2
    # scale the observed errors so that the smallest becomes model_freq_err
    ratio = max(star.model_freq_err / err.min(), 1.0)
    return (ratio**2 - 1) * err**2


def total_chi2(columns, config):
    """Weighted sum of the classical and seismic chi2 that are in use."""
    total = 0.0
    if config.if_classical:
        total = total + config.weight_classical * columns["chi2_classical"]
    if config.if_seismic:
        total = total + config.weight_seismic * columns["chi2_seismic"]
    return total
