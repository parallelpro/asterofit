"""Writing the results to disk."""

import logging
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .plotting import plot_constraints, plot_echelle, plot_posterior
from .summary import summary_row, summary_table

__all__ = ["write_star", "write_summary"]

logger = logging.getLogger(__name__)

MIN_MODELS = 6


def write_star(star, columns, config):
    """Write ``<output_dir>/<star_id>/`` and return the star's row of ``summary.csv``.

    - ``data.h5``: every column, for all kept models (``save_models``)
    - ``summary.txt``, ``posterior.png``, ``constraints.png`` (``save_summary``)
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

    table = summary_table(columns, config)
    (folder / "summary.txt").write_text(_table_text(table, config))
    row = summary_row(star, columns, config, table)
    plot_posterior(star, columns, row, config, folder / "posterior.png")
    plot_constraints(star, columns, row, config, folder / "constraints.png")
    if config.use_seismic and config.save_echelle:
        plot_echelle(star, columns, row, config, folder / "echelle.png")
    return row


def write_summary(stars, rows, config):
    """Write ``<output_dir>/summary.csv``, with the results of all stars."""
    table = pd.DataFrame([{config.star_id_column: star.star_id, **_rounded_row(row, config)}
                          for star, row in zip(stars, rows)])
    whole = table.select_dtypes("number").apply(lambda x: x.dropna().mod(1).eq(0).all() and x.abs().max() < 2**53)
    whole = whole.astype(bool)
    table = table.astype(dict.fromkeys(whole.index[whole], "Int64"))  # or a gap would turn 5 into 5.0
    table.to_csv(Path(config.output_dir) / "summary.csv", index=False)


def _order(value):
    """The power of ten of the first digit."""
    return int(np.floor(np.log10(abs(value))))


def _decimals(median, minus, plus):
    """How many decimals to write a result with (negative: tens, hundreds, ...).

    They give the smaller error to three digits. Without errors, the median has six.
    """
    errors = [error for error in (minus, plus) if 0 < error < np.inf]
    sizes = [*errors, *([abs(median)] if np.isfinite(median) and median != 0 else [])]
    if not sizes:
        return 0
    most = 9 - _order(max(sizes))  # an error far below the median may be nothing but round-off
    return min(2 - _order(min(errors)), most) if errors else 5 - _order(median)


def _round(value, decimals):
    return round(float(value), decimals) + 0.0  # no "-0.0"


def _six_digits(value):
    return float(f"{value:.6g}")


def _rounded_row(row, config):
    """A row of ``summary.csv`` with the same digits as in ``summary.txt``."""
    row = dict(row)
    for name in config.summary_columns:
        if name in row:
            decimals = _decimals(row[name], row[f"{name}_minus"], row[f"{name}_plus"])
            for key in (name, *(f"{name}_{end}" for end in ("err", "minus", "plus", "best"))):
                row[key] = _round(row[key], decimals)
    return row | {name: _six_digits(row[name])
                  for name in ("n_effective", "chi2", "chi2_classical", "chi2_seismic") if name in row}


def _table_text(table, config):
    """``summary.txt``: the table of :func:`asterofit.summary.summary_table` in aligned columns."""
    lines = [["parameter", *table.columns]]
    for name, values in table.iterrows():
        line = [str(name).replace(" ", "_")]
        for fit in values.to_numpy(dtype=float).reshape(-1, 5):  # median, err, minus, plus, best
            if name in config.summary_columns:
                line += _result_text(fit)
            else:
                best = fit[-1] if name in config.identifier_columns else _six_digits(fit[-1])
                line += ["nan"] * 4 + [str(int(best)) if best.is_integer() else str(float(best))]
        lines.append(line)
    widths = [max(map(len, column)) for column in zip(*lines)]
    return "".join("  ".join([line[0].ljust(widths[0]), *map(str.rjust, line[1:], widths[1:])]) + "\n"
                   for line in lines)


def _result_text(fit):
    median, _, minus, plus, _ = fit
    decimals = _decimals(median, minus, plus)
    size = np.nanmax([abs(median), minus, plus, 0])
    text = []
    for value in fit:
        value = _round(value, decimals)
        if value != 0 and np.isfinite(value) and not 1e-3 <= size < 1e6:
            text.append(f"{value:.{max(0, decimals + _order(value))}e}")
        else:
            text.append(f"{value:.{max(0, decimals)}f}")
    return text


def _fail(star, log, reason):
    logger.warning("star %s: parameter estimation failed: %s", star.star_id, reason)
    log.write_text(f"Parameter estimation failed: {reason}.\n")
