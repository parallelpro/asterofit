"""Posterior summaries of the models kept for a star."""

import numpy as np
import pandas as pd

__all__ = ["quantile", "chi2_weights", "summary_tables"]

QUANTILES = (0.16, 0.5, 0.84)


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


def chi2_weights(chi2):
    """``exp(-chi2 / 2)`` relative to the best model, so that it cannot underflow."""
    return np.exp(-(chi2 - np.min(chi2)) / 2)


def summary_tables(columns, config):
    """Weighted quantiles and best models of one star.

    Returns
    -------
    quantiles : dict of DataFrame
        For each chi2 column ('chi2', 'chi2_classical', 'chi2_seismic') in use: the
        16, 50 and 84% quantiles (rows) of ``config.summary_columns``.
    best : DataFrame
        The model minimising each of those chi2.
    """
    samples = pd.DataFrame({name: columns[name] for name in config.summary_columns})
    quantiles, best = {}, []
    for name in ("chi2", "chi2_classical", "chi2_seismic"):
        if name not in columns:
            continue
        values = quantile(samples.to_numpy(), QUANTILES, chi2_weights(columns[name]))
        quantiles[name] = pd.DataFrame(values, columns=samples.columns)
        index = int(np.argmin(columns[name]))
        best.append({"best_model_by": name, "chi2": columns[name][index], **samples.iloc[index]})
    return quantiles, pd.DataFrame(best)
