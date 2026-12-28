"""Observed stars: loading the input tables into one plain object per star."""

import logging
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .phases import Ratios, observed_orders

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
    order: np.ndarray | None = None  # (Nmode,), radial orders up to a common constant
    ratios: Ratios | None = None

    @property
    def degrees(self):
        """The distinct angular degrees observed, ascending."""
        return np.unique(self.l)

    @property
    def has_phases(self):
        """Whether the modes allow comparing degrees with each other: ratios, or epsilon."""
        if self.order is None or len(self.degrees) < 2:
            return False
        return self.ratios is None or len(self.ratios.value) > 0


def load_stars(config):
    """Read the stellar parameter (and frequency) tables into a list of StarObs."""
    table = pd.read_csv(config.stars_file)
    _require_columns(table, [config.star_id_column], config.stars_file)
    star_ids = table[config.star_id_column].astype(str).to_list()
    if len(set(star_ids)) < len(star_ids):
        raise ValueError(f"duplicate star IDs in {config.stars_file}")

    per_star = [{"star_id": star_id} for star_id in star_ids]
    if config.use_classical:
        _add_classical(per_star, table, config)
    if config.use_seismic:
        _add_seismic(per_star, table, config)

    stars = [StarObs(**values) for values in per_star]
    if config.compare_phases:
        stars = [_with_phases(star, config) for star in stars]
    _warn_unusable(stars, config)
    return stars


def _require_columns(table, columns, path):
    missing = [column for column in columns if column not in table.columns]
    if missing:
        raise ValueError(f"column(s) {missing} not found in {path}")


def _add_classical(per_star, table, config):
    names = list(config.observables)
    _require_columns(table, names, config.stars_file)
    for star, values in zip(per_star, table[names].to_numpy(float)):
        star["params"] = values

    if not config.use_covariances:
        error_names = [f"e_{name}" for name in names]
        _require_columns(table, error_names, config.stars_file)
        for star, errors in zip(per_star, table[error_names].to_numpy(float)):
            star["params_err"] = errors
        return

    covariance = np.empty((len(table), len(names), len(names)))
    for i, name_i in enumerate(names):
        for j, name_j in enumerate(names[: i + 1]):
            column = f"c_{name_i}_{name_j}"
            if column not in table.columns:
                column = f"c_{name_j}_{name_i}"
            _require_columns(table, [column], config.stars_file)
            covariance[:, i, j] = covariance[:, j, i] = table[column]
    for star, inverse in zip(per_star, np.linalg.inv(covariance)):
        star["params_cov_inv"] = inverse


def _add_seismic(per_star, table, config):
    columns = {"Dnu": config.star_dnu_column, "numax": config.star_numax_column}
    if config.needs_model_error_column:
        columns["model_freq_err"] = config.star_model_error_column
    _require_columns(table, columns.values(), config.stars_file)
    for field, column in columns.items():
        for star, value in zip(per_star, table[column].to_numpy(float)):
            star[field] = value

    modes = pd.read_csv(config.modes_file)
    mode_columns = [config.mode_freq_column, config.mode_error_column, config.mode_l_column]
    _require_columns(modes, [config.star_id_column, *mode_columns], config.modes_file)
    modes = modes.sort_values(config.mode_l_column, kind="stable")
    by_star = dict(list(modes.groupby(modes[config.star_id_column].astype(str))))
    for star in per_star:
        rows = by_star.get(star["star_id"], modes.iloc[:0])
        star["freq"], star["freq_err"], star["l"] = rows[mode_columns].to_numpy(float).T


def _with_phases(star, config):
    """Add what surface_method "ratios" and "epsilon" need."""
    if np.sum(star.l == 0) == 0:
        return star
    star = replace(star, order=observed_orders(star))
    if config.surface_method == "ratios":
        star = replace(star, ratios=Ratios(star, config.surface_ratios))
    return star


def _warn_unusable(stars, config):
    """Name the stars whose observations guarantee that no model is accepted."""
    if config.use_classical:
        bad = [s.star_id for s in stars if not np.all(np.isfinite(s.params))]
        if bad:
            logger.warning("no model can match star(s) with a missing observable: %s", ", ".join(bad))
    if config.use_seismic:
        bad = [s.star_id for s in stars if np.sum(s.l == 0) < MIN_RADIAL_MODES]
        if bad:
            logger.warning("no model can match star(s) with fewer than %d l=0 modes: %s",
                           MIN_RADIAL_MODES, ", ".join(bad))
    if config.compare_phases:
        bad = [s.star_id for s in stars if not s.has_phases]
        if bad:
            logger.warning("no model can match star(s) without the p modes that surface_method '%s' needs: %s",
                           config.surface_method, ", ".join(bad))
