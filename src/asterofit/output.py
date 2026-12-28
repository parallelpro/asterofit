"""Writing the results to disk."""

import logging
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .plotting import plot_constraints, plot_echelle, plot_posterior
from .summary import QUANTILES, summary_row, summary_tables

__all__ = ["write_star", "write_summary"]

logger = logging.getLogger(__name__)

MIN_MODELS = 6
SUFFIX = {"chi2": "", "chi2_classical": "_classical", "chi2_seismic": "_seismic"}


def write_star(star, columns, config):
    """Write ``<output_dir>/<star_id>/`` and return the star's row of ``summary.csv``.

    - ``data.h5``: every column, for all kept models (``save_models``)
    - ``summary_prob*.txt``, ``summary_best.txt``, ``posterior.png``, ``constraints.png``
      (``save_summary``)
    - ``echelle.png`` (``save_summary`` and ``save_echelle``)
    - ``log.txt``: only if there were too few models for the above
    """
    folder = Path(config.output_dir) / star.star_id
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / "log.txt"
    log.unlink(missing_ok=True)  # left by an earlier run

    usable = np.isfinite(columns["chi2"])
    if "prior" in columns:
        usable &= columns["prior"] > 0
    n_model = int(np.sum(usable))
    failed = {"flag": "too_few_models", "n_models": n_model}
    if n_model < MIN_MODELS:
        _fail(star, log, f"only {n_model} models were selected (at least {MIN_MODELS} are needed)")
        return failed

    if config.save_models:
        with h5py.File(folder / "data.h5", "w") as file:
            for name, values in columns.items():
                file.create_dataset(name.replace("/", "_"), data=values)  # "/" would make a group

    if not config.save_summary:
        return None
    n_column = len(config.summary_columns)
    if n_model <= n_column:
        _fail(star, log, f"only {n_model} models were selected for {n_column} parameters")
        return failed

    quantiles, best = summary_tables(columns, config)
    best.to_csv(folder / "summary_best.txt", index=False)
    for name, table in quantiles.items():
        labelled = table.set_axis(pd.Index(QUANTILES, name="quantile"))
        labelled.to_csv(folder / f"summary_prob{SUFFIX[name]}.txt")

    row = summary_row(star, columns, config, quantiles["chi2"])
    plot_posterior(star, columns, row, config, folder / "posterior.png")
    plot_constraints(star, columns, row, config, folder / "constraints.png")
    if config.use_seismic and config.save_echelle:
        plot_echelle(star, columns, row, config, folder / "echelle.png")
    return row


def write_summary(stars, rows, config):
    """Write ``<output_dir>/summary.csv``, with the results of all stars."""
    table = pd.DataFrame([{config.star_id_column: star.star_id, **row} for star, row in zip(stars, rows)])
    table.to_csv(Path(config.output_dir) / "summary.csv", index=False)


def _fail(star, log, reason):
    logger.warning("star %s: parameter estimation failed: %s", star.star_id, reason)
    log.write_text(f"Parameter estimation failed: {reason}.\n")
