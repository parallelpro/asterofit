"""Scoring the models of one track against the observed stars."""

import numpy as np

from .dnu import fit_dnu
from .matching import match_sorted
from .phases import epsilon_differences, mode_positions
from .surface import (
    ANCHOR,
    evaluate_batch,
    fit_batch,
    interpolate_batch,
    prescribed_anchors,
    prescribed_coefficients_batch,
)
from .tables import InterpolatedModels, Models, Modes

__all__ = ["score_track", "empty_columns"]

CHI2_CLASSICAL_MAX = 16.0  # 4 sigma
DNU_TOLERANCE = 0.15  # accepted relative difference between model and observed Dnu
BATCH_SIZE = 4096  # models scored at once; bounds memory


def score_track(table, stars, config):
    """Score every model of a track against every star, keeping the plausible ones.

    A model is kept for a star if its classical chi2 is below 16 and, for seismic
    runs, if it has a counterpart for every observed mode and a Dnu within 15% of
    the observed one (plus the optional conditions on the surface correction).

    Parameters
    ----------
    table : table-like
        One track: ``table[column]`` gives one value (or, for modes, one array) per
        model.
    stars : list of StarObs
    config : Config

    Yields
    ------
    dict: for each star in turn, column name -> values of the kept models. Stars are
    scored one at a time, so that their results need not be in memory together.
    """
    models = (InterpolatedModels if config.interpolated_models else Models)(table, config)
    # Only the candidates of each star are stored, not a chi2 for every star and model.
    needed = np.zeros(len(models), dtype=bool)  # models that at least one star needs
    if config.use_classical:
        observables = np.column_stack([models.column(name) for name in config.observables])
        candidates = []
        for star in stars:
            chi2 = _chi2_classical(observables, star)
            rows = np.flatnonzero(chi2 < CHI2_CLASSICAL_MAX)
            candidates.append((rows, chi2[rows]))
            needed[rows] = True
    else:
        candidates = [(np.arange(len(models)), None)] * len(stars)
        needed[:] = True

    if config.use_seismic:
        needed = np.flatnonzero(needed)
        modes = models.modes(needed)  # unpack the modes once, for all stars

    weights = models.weights()
    for star, (rows, chi2) in zip(stars, candidates):
        seismic = {}
        if config.use_seismic:
            kept, seismic = _score_seismic(modes, np.searchsorted(needed, rows), star, config)
            kept = needed[kept]
            if chi2 is not None:
                chi2 = chi2[np.searchsorted(rows, kept)]
            rows = kept
        columns = {name: models.column(name, rows) for name in config.stored_columns}
        if config.use_classical:
            columns["chi2_classical"] = chi2
        yield columns | {name: values[rows] for name, values in weights.items()} | seismic


def empty_columns(star, config):
    """What :func:`score_track` returns for a star when no model is kept."""
    names = [*config.stored_columns, *(["chi2_classical"] if config.use_classical else []),
             *config.weight_columns]
    columns = {name: np.empty(0) for name in names}
    return columns | (_empty_seismic(star, config) if config.use_seismic else {})


def _chi2_classical(observables, star):
    diff = observables - star.params
    if star.params_cov_inv is None:
        return np.sum((diff / star.params_err) ** 2, axis=1)
    return np.einsum("ij,jk,ik->i", diff, star.params_cov_inv, diff)


def _score_seismic(modes, rows, star, config):
    """Returns the kept subset of ``rows`` and its seismic columns."""
    if np.sum(star.l == 0) < 3 or (config.compare_phases and not star.has_phases):
        return rows[:0], _empty_seismic(star, config)
    enough = np.ones(len(rows), dtype=bool)
    for l in star.degrees:
        enough &= modes.count(l, rows) >= np.sum(star.l == l)
    rows = rows[enough]
    if len(rows) == 0:
        return rows, _empty_seismic(star, config)

    batches = [_score_batch(modes, rows[i : i + BATCH_SIZE], star, config)
               for i in range(0, len(rows), BATCH_SIZE)]
    kept = np.concatenate([kept for kept, _ in batches])
    return kept, {name: np.concatenate([columns[name] for _, columns in batches])
                  for name in batches[0][1]}


def _score_batch(modes, rows, star, config):
    raw_modes = modes.take(star.degrees, rows)
    enough = np.all([np.sum(np.isfinite(m.freq), axis=1) >= np.sum(star.l == l) for l, m in raw_modes.items()], axis=0)
    if not np.all(enough):  # interpolated models lack the modes that only one neighbour has
        rows, raw_modes = rows[enough], {l: m.of(enough) for l, m in raw_modes.items()}
        if len(rows) == 0:
            return rows, _empty_seismic(star, config)
    raw = _match(raw_modes, star)
    radial = star.l == 0
    dnu, eps = fit_dnu(raw.freq[:, radial], raw.n[:, radial], star.numax)
    columns = {"Dnu_freq": dnu, "eps": eps, "diff_freq": (star.freq - raw.freq) ** 2,
               "mod_freq": raw.freq, "mod_n": raw.n, "mod_inertia": raw.inertia}
    keep = np.abs(dnu / star.Dnu - 1) < DNU_TOLERANCE
    if config.compare_phases:
        name, values = _compare_phases(raw_modes, star, config)
        columns[name] = values
        keep &= np.all(np.isfinite(values), axis=1)
    rows = rows[keep]
    columns = {name: values[keep] for name, values in columns.items()}
    if not config.correct_surface:
        return rows, columns

    raw_modes = {l: m.of(keep) for l, m in raw_modes.items()}
    scalars = {name: values[rows] for name, values in modes.scalars.items()}
    corrected_modes, surface = _correct_surface(raw_modes, columns, scalars, star, config)
    corrected = _match(corrected_modes, star)
    dnu, eps = fit_dnu(corrected.freq[:, radial], corrected.n[:, radial], star.numax)
    columns |= {"Dnu_freq_sc": dnu, "eps_sc": eps, "diff_freq_sc": (star.freq - corrected.freq) ** 2,
                "mod_freq_sc": corrected.freq, **surface}

    keep = np.isfinite(dnu) & np.all(np.isfinite(corrected.freq), axis=1)
    if config.surface_negative_only:
        keep &= np.all(corrected.delta <= 0, axis=1)
    if config.surface_growing_only:
        size, freq = np.abs(corrected.delta[:, radial]), star.freq[radial]
        keep &= size[:, np.argmax(freq)] > size[:, np.argmin(freq)]
    return rows[keep], {name: values[keep] for name, values in columns.items()}


def _match(modes, star):
    """The model mode paired with each observed mode: arrays of shape (Nmodel, Nobs)."""
    shape = (len(next(iter(modes.values())).freq), len(star.freq))
    names = [name for name in ("freq", "n", "inertia", "delta")
             if getattr(next(iter(modes.values())), name) is not None]
    matched = {name: np.empty(shape) for name in names}
    for l, m in modes.items():
        obs = np.flatnonzero(star.l == l)
        obs = obs[np.argsort(star.freq[obs], kind="stable")]
        index = match_sorted(star.freq[obs], m.freq)
        for name in names:
            matched[name][:, obs] = np.take_along_axis(getattr(m, name), index, axis=1)
    return Modes(**matched)


def _compare_phases(modes, star, config):
    """Name and values of the column that the seismic chi2 is computed from instead of mod_freq."""
    radial = modes[0]
    modes = {l: (m.freq, mode_positions(m.freq, radial.freq, radial.n)) for l, m in modes.items()}
    if config.surface_method == "ratios":
        return "mod_ratios", star.ratios.of_models(modes)
    return "diff_eps", epsilon_differences(modes, star)


def _correct_surface(raw_modes, raw_columns, scalars, star, config):
    """Apply the surface correction; returns the corrected modes and its parameters."""
    formula, radial_modes = config.surface_method, raw_modes[0]
    if formula == "prescribed":
        scale = scalars["numax"]
        anchors = prescribed_anchors(config.surface_prescription, **scalars)
        coeffs = prescribed_coefficients_batch(radial_modes.freq, radial_modes.inertia, scale, *anchors)
    else:
        scale, radial = scalars["cutoff"], star.l == 0
        coeffs = fit_batch(formula, star.freq[radial], raw_columns["mod_freq"][:, radial],
                           raw_columns["mod_inertia"][:, radial], scale)

    corrected = {l: m.shifted(evaluate_batch(formula, coeffs, m.freq, m.inertia, scale))
                 for l, m in raw_modes.items()}
    if formula != "prescribed":
        r = corrected[0]
        anchors = [interpolate_batch(k * star.numax, r.freq, r.delta) for k in (1, ANCHOR)]
    values = [*coeffs.T, *anchors][: len(config.surface_columns)]
    return corrected, dict(zip(config.surface_columns, values))


def _empty_seismic(star, config):
    per_mode = ["diff_freq", "mod_freq", "mod_n", "mod_inertia"]
    if config.correct_surface:
        per_mode += ["diff_freq_sc", "mod_freq_sc"]
    columns = {name: np.empty(0) for name in config.derived_columns}
    if config.surface_method == "epsilon":
        per_mode.append("diff_eps")
    if config.surface_method == "ratios":
        columns["mod_ratios"] = np.empty((0, 0 if star.ratios is None else len(star.ratios.value)))
    return columns | {name: np.empty((0, len(star.freq))) for name in per_mode}
