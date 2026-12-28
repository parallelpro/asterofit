"""Posterior summaries of the models kept for a star."""

import numpy as np
import pandas as pd
from scipy import stats

from .chi2 import seismic_parts

__all__ = ["quantile", "median_and_errors", "model_weights", "summary_table", "summary_row"]

QUANTILES = (0.16, 0.5, 0.84)
FITS = {"chi2": "", "chi2_classical": "classical_", "chi2_seismic": "seismic_"}  # prefixes in the table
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


def median_and_errors(x, weights=None):
    """Weighted median of each column of ``x``, and its distances to the ends of the 68% interval.

    Returns
    -------
    median, minus, plus : the 16 and 84% quantiles are ``median - minus`` and ``median + plus``
    """
    low, median, high = quantile(x, QUANTILES, weights)
    return median, median - low, high - median


def summary_table(columns, config):
    """The results of one star, with a row for each parameter.

    Returns
    -------
    DataFrame with the columns

    - ``median``, ``err``, ``minus``, ``plus``: the weighted median, and its distances to the
      ends of the 68% interval below and above; ``err`` is the average of the two
    - ``best``: the value of the model with the lowest chi2, regardless of the prior

    and the same with the prefixes ``classical_`` and ``seismic_``, for each kind of
    constraint alone, if both are in use. Identifiers of the models and the last row, chi2,
    have only ``best``.
    """
    samples = pd.DataFrame({name: columns[name] for name in config.summary_columns})
    fits = [name for name in FITS if name in columns]
    blocks = []
    for name in fits if len(fits) == len(FITS) else ["chi2"]:
        median, minus, plus = median_and_errors(samples.to_numpy(), model_weights(columns, name))
        best = int(np.argmin(columns[name]))
        block = pd.DataFrame({"median": median, "err": (minus + plus) / 2, "minus": minus, "plus": plus,
                              "best": samples.iloc[best].to_numpy()}, index=samples.columns)
        for identifier in config.identifier_columns:
            block.loc[identifier, "best"] = columns[identifier][best]
        block.loc["chi2", "best"] = columns[name][best]
        blocks.append(block.add_prefix(FITS[name]))
    return pd.concat(blocks, axis=1)


def summary_row(star, columns, config, table):
    """The results of one star for ``summary.csv``, as a dict.

    ``n_effective`` is the number of equally probable models that would give results as
    uncertain as these: ``sum(w)**2 / sum(w**2)`` for weights w. With interpolation, it is that
    of tracks, as models between the same two are not independent. For every parameter X: the
    median ``X``, and ``X_err``, ``X_minus``, ``X_plus`` and ``X_best``, from the ``table``
    made by :func:`summary_table`. For the flags see :func:`_flags`.
    """
    weights = model_weights(columns)
    best = int(np.argmin(columns["chi2"]))
    independent = weights
    if "track" in columns:
        independent = np.bincount(np.unique(columns["track"], return_inverse=True)[1], weights)
    row = {"flag": "", "n_models": int(np.sum(weights > 0)),
           "n_effective": independent.sum() ** 2 / np.sum(independent**2)}
    row |= {name: columns[name][best] for name in FITS if name in columns}
    row |= {f"{name}_best": table.loc[name, "best"] for name in config.identifier_columns}
    for name in config.summary_columns:
        row[name] = table.loc[name, "median"]
        row |= {f"{name}_{end}": table.loc[name, end] for end in ("err", "minus", "plus", "best")}
    row["flag"] = ";".join(_flags(star, columns, config, row, best))
    return row


def _flags(star, columns, config, row, best):
    """What makes the results of a star doubtful.

    few_effective_models    a few models carry the weight: the grid is too coarse for this star
    poor_classical_fit      the best model misses the observables by more than 3 sigma
    poor_seismic_fit        the best model has a chi2 per mode above 3 for some degree
                            (or per ratio, etc., see :func:`asterofit.chi2.seismic_parts`)
    surface_wrong_sign      the correction raises the frequencies; the surface effect needs the opposite
    """
    if row["n_effective"] < MIN_EFFECTIVE:
        yield "few_effective_models"
    if config.use_classical and stats.chi2.sf(row["chi2_classical"], len(config.observables)) < 0.0027:
        yield "poor_classical_fit"
    if config.use_seismic:
        per_mode = [columns[f"chi2_seismic_{part}"][best] / (weight if config.seismic_chi2_per_mode else number)
                    for part, (number, weight) in seismic_parts(star, config).items()]
        if max(per_mode) > 3:
            yield "poor_seismic_fit"
    if config.correct_surface and row["surf_corr_at_numax"] > 0:
        yield "surface_wrong_sign"
