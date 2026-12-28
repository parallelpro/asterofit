"""Writing the results of one star to disk."""

import logging
from pathlib import Path

import h5py
import numpy as np

from .plotting import plot_parameter_distributions, plot_seis_echelles
from .summary import chi2_weights, summary_tables

__all__ = ["write_star"]

logger = logging.getLogger(__name__)

MIN_MODELS = 6
SUFFIX = {"chi2": "", "chi2_classical": "_classical", "chi2_seismic": "_seismic"}


def write_star(star, columns, config):
    """Write ``<filepath_output>/<star_id>/``.

    - ``data.h5``: every column, for all kept models (``if_data``)
    - ``summary_prob*.txt``, ``summary_best.txt``, ``corner_prob*.png`` (``if_plot``)
    - ``echelle_top10_prob_seismic.png`` (``if_plot`` and ``if_plot_echelle``)
    - ``log.txt``: only if there were too few models for the above
    """
    folder = Path(config.filepath_output) / star.star_id
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / "log.txt"
    log.unlink(missing_ok=True)  # left by an earlier run

    n_model = int(np.sum(np.isfinite(columns["chi2"])))
    if n_model < MIN_MODELS:
        _fail(star, log, f"only {n_model} models were selected (at least {MIN_MODELS} are needed)")
        return

    if config.if_data:
        with h5py.File(folder / "data.h5", "w") as file:
            for name, values in columns.items():
                file.create_dataset(name, data=values)

    if not config.if_plot:
        return
    n_column = len(config.summary_columns)
    if n_model <= n_column:
        _fail(star, log, f"only {n_model} models were selected for {n_column} parameters")
        return

    quantiles, best = summary_tables(columns, config)
    best.to_csv(folder / "summary_best.txt", index=False)
    samples = np.column_stack([columns[name] for name in config.estimators_to_plot])
    for name, table in quantiles.items():
        table.to_csv(folder / f"summary_prob{SUFFIX[name]}.txt", index=False)
        figure = plot_parameter_distributions(samples, config.estimators_to_plot,
                                              chi2_weights(columns[name]))
        figure.savefig(folder / f"corner_prob{SUFFIX[name]}.png")

    if config.if_seismic and config.if_plot_echelle:
        top = np.argsort(columns["chi2_seismic"])[:10]
        figure = plot_seis_echelles(
            star.freq, star.freq_err, star.l, columns["mod_freq"][top], columns["chi2_seismic"][top],
            star.Dnu, mod_freq_sc=columns["mod_freq_sc"][top] if config.correct_surface else None)
        figure.savefig(folder / "echelle_top10_prob_seismic.png")


def _fail(star, log, reason):
    logger.warning("star %s: parameter estimation failed: %s", star.star_id, reason)
    log.write_text(f"Parameter estimation failed: {reason}.\n")
