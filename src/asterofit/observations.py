"""Observed stars: loading the input tables into one plain object per star."""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["StarObs", "load_stars"]

logger = logging.getLogger(__name__)

# get_model_Dnu needs this many radial modes; below it no model can be accepted
MIN_RADIAL_MODES = 3


@dataclass(frozen=True)
class StarObs:
    """Observations of one star. Fields that do not apply to a run are None.

    ``freq``, ``freq_err`` and ``l`` are ordered by ``l``; every per-mode result
    column ('mod_freq', 'diff_freq', ...) uses that same order.
    """

    star_id: str
    params: np.ndarray | None = None  # (Nobservable,)
    params_err: np.ndarray | None = None  # (Nobservable,), independent errors
    params_cov_inv: np.ndarray | None = None  # (Nobservable, Nobservable)
    Dnu: float | None = None
    numax: float | None = None
    freq: np.ndarray | None = None  # (Nmode,)
    freq_err: np.ndarray | None = None  # (Nmode,)
    l: np.ndarray | None = None  # (Nmode,)
    model_freq_err: float | None = None

    @property
    def degrees(self):
        """The distinct angular degrees observed, ascending."""
        return np.unique(self.l)


def load_stars(config):
    """Read the stellar parameter (and frequency) tables into a list of StarObs."""
    table = pd.read_csv(config.filepath_stellar_params)
    _require_columns(table, [config.col_starIDs], config.filepath_stellar_params)
    star_ids = table[config.col_starIDs].astype(str).to_list()
    if len(set(star_ids)) < len(star_ids):
        raise ValueError(f"duplicate star IDs in {config.filepath_stellar_params}")

    per_star = [{"star_id": star_id} for star_id in star_ids]
    if config.if_classical:
        _add_classical(per_star, table, config)
    if config.if_seismic:
        _add_seismic(per_star, table, config)

    stars = [StarObs(**values) for values in per_star]
    _warn_unusable(stars, config)
    return stars


def _require_columns(table, columns, path):
    missing = [column for column in columns if column not in table.columns]
    if missing:
        raise ValueError(f"column(s) {missing} not found in {path}")


def _add_classical(per_star, table, config):
    names = list(config.observables)
    _require_columns(table, names, config.filepath_stellar_params)
    for star, values in zip(per_star, table[names].to_numpy(float)):
        star["params"] = values

    if config.if_classical_independent:
        error_names = [f"e_{name}" for name in names]
        _require_columns(table, error_names, config.filepath_stellar_params)
        for star, errors in zip(per_star, table[error_names].to_numpy(float)):
            star["params_err"] = errors
        return

    covariance = np.empty((len(table), len(names), len(names)))
    for i, name_i in enumerate(names):
        for j, name_j in enumerate(names[: i + 1]):
            column = f"c_{name_i}_{name_j}"
            if column not in table.columns:
                column = f"c_{name_j}_{name_i}"
            _require_columns(table, [column], config.filepath_stellar_params)
            covariance[:, i, j] = covariance[:, j, i] = table[column]
    for star, inverse in zip(per_star, np.linalg.inv(covariance)):
        star["params_cov_inv"] = inverse


def _add_seismic(per_star, table, config):
    columns = {"Dnu": config.col_obs_Dnu, "numax": config.col_obs_numax}
    if config.needs_model_error_column:
        columns["model_freq_err"] = config.col_model_error
    _require_columns(table, columns.values(), config.filepath_stellar_params)
    for field, column in columns.items():
        for star, value in zip(per_star, table[column].to_numpy(float)):
            star[field] = value

    modes = pd.read_csv(config.filepath_stellar_freqs)
    mode_columns = [config.col_obs_freq, config.col_obs_e_freq, config.col_obs_l]
    _require_columns(modes, [config.col_starIDs, *mode_columns], config.filepath_stellar_freqs)
    modes = modes.sort_values(config.col_obs_l, kind="stable")
    by_star = dict(list(modes.groupby(modes[config.col_starIDs].astype(str))))
    for star in per_star:
        rows = by_star.get(star["star_id"], modes.iloc[:0])
        star["freq"], star["freq_err"], star["l"] = rows[mode_columns].to_numpy(float).T


def _warn_unusable(stars, config):
    """Name the stars whose observations guarantee that no model is accepted."""
    if config.if_classical:
        bad = [s.star_id for s in stars if not np.all(np.isfinite(s.params))]
        if bad:
            logger.warning("no model can match star(s) with a missing observable: %s", ", ".join(bad))
    if config.if_seismic:
        bad = [s.star_id for s in stars if np.sum(s.l == 0) < MIN_RADIAL_MODES]
        if bad:
            logger.warning("no model can match star(s) with fewer than %d l=0 modes: %s",
                           MIN_RADIAL_MODES, ", ".join(bad))
