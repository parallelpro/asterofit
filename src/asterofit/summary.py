"""Posterior summaries of the models kept for a star."""

import numpy as np
import pandas as pd
from scipy import stats

__all__ = ["quantile", "model_weights", "summary_tables", "summary_row"]

QUANTILES = (0.16, 0.5, 0.84)
MIN_EFFECTIVE = 30  # below this effective number of models, the error bars are not reliable


def quantile(x, q, weights=None):
    """Weighted quantiles of each column of ``x``.

    A quantile is the smallest sample at which the cumulative weight reaches ``q``.
    There is no interpolation between samples: often a few models carry nearly all
    the weight, and their improbable neighbours should then have no influence.

    Parameters
    ----------
    x : (Nsample,) or (Nsample, Nfeature) array
    q : float or (Nq,) array, in [0, 1]
    weights : (Nsample,) array, optional

    Returns
    -------
    (Nq,) or (Nq, Nfeature) array
    """
    x, q = np.asarray(x, dtype=float), np.atleast_1d(q)
    if weights is None:
        weights = np.ones(len(x))
    columns = x.reshape(len(x), -1)
    order = np.argsort(columns, axis=0)
    result = np.empty((len(q), columns.shape[1]))
    for i, column in enumerate(columns.T):
        w = np.asarray(weights, dtype=float)[order[:, i]]
        cdf = np.cumsum(w)
        index = np.searchsorted(cdf, q * cdf[-1])
        result[:, i] = column[order[:, i]][np.minimum(index, len(w) - 1)]
    return result.reshape(len(q), *x.shape[1:])


def model_weights(columns, name="chi2"):
    """``exp(-chi2 / 2)``, times the prior if there is one, for the chi2 in column ``name``.

    It is relative to the best model, so that it cannot underflow for all models.
    """
    chi2 = columns[name]
    prior = columns.get("prior", np.ones(len(chi2)))
    allowed = prior > 0
    weights = np.zeros(len(chi2))
    weights[allowed] = prior[allowed] * np.exp(-(chi2[allowed] - np.min(chi2[allowed])) / 2)
    return weights


def summary_tables(columns, config):
    """Weighted quantiles and best models of one star.

    Returns
    -------
    quantiles : dict of DataFrame
        For each chi2 column ('chi2', 'chi2_classical', 'chi2_seismic') in use: the
        16, 50 and 84% quantiles (rows) of ``config.summary_columns``.
    best : DataFrame
        The model minimising each of those chi2, regardless of the prior.
    """
    samples = pd.DataFrame({name: columns[name] for name in config.summary_columns})
    quantiles, best = {}, []
    for name in ("chi2", "chi2_classical", "chi2_seismic"):
        if name not in columns:
            continue
        values = quantile(samples.to_numpy(), QUANTILES, model_weights(columns, name))
        quantiles[name] = pd.DataFrame(values, columns=samples.columns)
        index = int(np.argmin(columns[name]))
        best.append({"best_model_by": name, "chi2": columns[name][index], **samples.iloc[index]})
    return quantiles, pd.DataFrame(best)


def summary_row(star, columns, config, quantiles):
    """The results of one star for ``summary.csv``, as a dict.

    ``n_effective`` is the number of equally probable models that would give results as
    uncertain as these: ``sum(w)**2 / sum(w**2)`` for weights w. For every column: the
    median, the ends of the 68% interval ('_p16', '_p84') and the value of the model with
    the lowest chi2 ('_best'). For the flags see :func:`_flags`.
    """
    weights = model_weights(columns)
    best = int(np.argmin(columns["chi2"]))
    row = {"flag": "", "n_models": int(np.sum(weights > 0)),
           "n_effective": weights.sum() ** 2 / np.sum(weights**2)}
    row |= {name: columns[name][best] for name in ("chi2", "chi2_classical", "chi2_seismic") if name in columns}
    for name in config.summary_columns:
        low, median, high = quantiles[name]
        row |= {name: median, f"{name}_p16": low, f"{name}_p84": high, f"{name}_best": columns[name][best]}
    row["flag"] = ";".join(_flags(star, columns, config, row, best))
    return row


def _flags(star, columns, config, row, best):
    """What makes the results of a star doubtful.

    few_effective_models    a few models carry the weight: the grid is too coarse for this star
    poor_classical_fit      the best model misses the observables by more than 3 sigma
    poor_seismic_fit        the best model has a chi2 per mode above 3 for some degree
    surface_wrong_sign      the correction raises the frequencies; the surface effect needs the opposite
    """
    if row["n_effective"] < MIN_EFFECTIVE:
        yield "few_effective_models"
    if config.use_classical and stats.chi2.sf(row["chi2_classical"], len(config.observables)) < 0.0027:
        yield "poor_classical_fit"
    if config.use_seismic:
        per_mode = [columns[f"chi2_seismic_l{l:.0f}"][best]
                    / (1 if config.seismic_chi2_per_mode else np.sum(star.l == l)) for l in star.degrees]
        if max(per_mode) > 3:
            yield "poor_seismic_fit"
    if config.correct_surface and row["surf_corr_at_numax"] > 0:
        yield "surface_wrong_sign"
