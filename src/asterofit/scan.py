"""Scoring the models of one track against the observed stars."""

from dataclasses import dataclass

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

__all__ = ["score_track", "empty_columns", "time_steps"]

CHI2_CLASSICAL_MAX = 16.0  # 4 sigma
DNU_TOLERANCE = 0.15  # accepted relative difference between model and observed Dnu
GAP_FACTOR = 100.0  # an age step this much longer than the ones next to it is a gap in the track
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
    # Only the candidates of each star are stored, not a chi2 for every star and model.
    needed = np.zeros(len(table), dtype=bool)  # models that at least one star needs
    if config.use_classical:
        observables = np.column_stack([np.asarray(table[c], dtype=float) for c in config.observables])
        candidates = []
        for star in stars:
            chi2 = _chi2_classical(observables, star)
            rows = np.flatnonzero(chi2 < CHI2_CLASSICAL_MAX)
            candidates.append((rows, chi2[rows]))
            needed[rows] = True
    else:
        candidates = [(np.arange(len(table)), None)] * len(stars)
        needed[:] = True

    if config.use_seismic:
        needed = np.flatnonzero(needed)
        modes = _TrackModes(table, needed, config)  # unpack the modes once, for all stars

    stored = {name: np.asarray(table[name]) for name in config.stored_columns}
    if config.use_age_prior:
        track = None if config.track_id_column is None else table[config.track_id_column]
        prior = time_steps(table[config.track_age_column], track)
    for star, (rows, chi2) in zip(stars, candidates):
        seismic = {}
        if config.use_seismic:
            kept, seismic = _score_seismic(modes, np.searchsorted(needed, rows), star, config)
            kept = needed[kept]
            if chi2 is not None:
                chi2 = chi2[np.searchsorted(rows, kept)]
            rows = kept
        columns = {name: values[rows].astype(float) for name, values in stored.items()}
        if config.use_classical:
            columns["chi2_classical"] = chi2
        if config.use_age_prior:
            columns["prior"] = prior[rows]
        yield columns | seismic


def empty_columns(star, config):
    """What :func:`score_track` returns for a star when no model is kept."""
    names = [*config.stored_columns, *(["chi2_classical"] if config.use_classical else []),
             *(["prior"] if config.use_age_prior else [])]
    columns = {name: np.empty(0) for name in names}
    return columns | (_empty_seismic(star, config) if config.use_seismic else {})


def time_steps(age, track=None):
    """The time each model stands for: half the interval between its two neighbours.

    The steps of a track add up to the age range it covers, except for gaps: steps more
    than GAP_FACTOR times longer than both adjacent ones, such as a phase for which there
    are no models. Counting those would give the models next to a gap a huge weight.

    Parameters
    ----------
    age : (Nmodel,) array
    track : (Nmodel,) array, optional
        Labels telling tracks apart, if there are several.
    """
    age = np.asarray(age, dtype=float)
    if not np.all(np.isfinite(age)):
        raise ValueError("the age prior needs a finite age for every model")
    if track is None:
        if np.any(np.diff(age) < 0):
            raise ValueError("ages decrease within a table: if it holds more than one track, the "
                             "age prior needs 'track_id_column'; otherwise, sort it by age")
        track = np.zeros(len(age))
    track = np.unique(np.asarray(track), return_inverse=True)[1]
    order = np.lexsort((age, track))

    # steps[i] lies between the models i-1 and i of the ordered list; zero between tracks
    steps = np.zeros(len(age) + 1)
    inner = np.where(np.diff(track[order]) == 0, np.diff(age[order]), 0.0)
    steps[1:-1] = inner
    adjacent = np.maximum(steps[:-2], steps[2:])
    steps[1:-1] = np.where((adjacent > 0) & (inner > GAP_FACTOR * adjacent), 0.0, inner)

    result = np.empty(len(age))
    result[order] = (steps[:-1] + steps[1:]) / 2
    return result


def _chi2_classical(observables, star):
    diff = observables - star.params
    if star.params_cov_inv is None:
        return np.sum((diff / star.params_err) ** 2, axis=1)
    return np.einsum("ij,jk,ik->i", diff, star.params_cov_inv, diff)


@dataclass
class _Modes:
    """Modes of one degree for a batch of models, ascending in frequency.

    Arrays are (Nmodel, Nmode); ``freq`` is padded with +inf.
    """

    freq: np.ndarray
    n: np.ndarray
    inertia: np.ndarray
    delta: np.ndarray | None = None  # surface correction already included in freq

    def shifted(self, delta):
        """These modes with a surface correction added (which can reorder them)."""
        freq = self.freq + delta
        freq[np.isnan(freq)] = np.inf
        order = np.argsort(freq, axis=1, kind="stable")
        arrays = [np.take_along_axis(a, order, axis=1) for a in (freq, self.n, self.inertia, delta)]
        return _Modes(*arrays)


class _TrackModes:
    """The modes of selected models of a track, stored flat and served per degree."""

    def __init__(self, table, rows, config):
        freq, counts = _flatten(table[config.track_freq_column], rows)
        l, _ = _flatten(table[config.track_l_column], rows)
        n = inertia = None
        if config.track_n_column is not None:
            n, _ = _flatten(table[config.track_n_column], rows)
        if config.correct_surface:
            inertia, _ = _flatten(table[config.track_inertia_column], rows)
        model = np.repeat(np.arange(len(rows)), counts)

        self._n_model = len(rows)
        self._flat = (model, freq, l, n, inertia)
        self._by_degree = {}
        self.scalars = {}
        if config.correct_surface:
            columns = {"cutoff": config.track_cutoff_column}
            if config.surface_method == "prescribed":
                columns = {"numax": config.track_numax_column, "teff": config.track_teff_column,
                           "feh": config.track_feh_column}
            self.scalars = {k: np.asarray(table[c], dtype=float)[rows] for k, c in columns.items()}

    def _degree(self, l):
        if l not in self._by_degree:
            model, freq, degree, n, inertia = self._flat
            index = np.flatnonzero((degree == l) & np.isfinite(freq))
            index = index[np.lexsort((freq[index], model[index]))]
            count = np.bincount(model[index], minlength=self._n_model)
            start = np.cumsum(count) - count
            if n is None:  # number the modes of each degree by frequency
                order = np.arange(len(index)) - np.repeat(start, count)
            else:
                order = n[index]
            nan = np.full(len(index), np.nan)
            self._by_degree[l] = (start, count, freq[index], order.astype(float),
                                  nan if inertia is None else inertia[index])
        return self._by_degree[l]

    def count(self, l, rows):
        return self._degree(l)[1][rows]

    def take(self, l, rows):
        start, count, freq, n, inertia = self._degree(l)
        column = np.arange(count[rows].max(initial=0))
        real = column < count[rows, None]
        index = np.where(real, start[rows, None] + column, 0)
        return _Modes(np.where(real, freq[index], np.inf), n[index], inertia[index])


def _flatten(column, rows):
    """Concatenate the per-model arrays of a column; also return their lengths."""
    arrays = [np.asarray(column[row], dtype=float) for row in rows]
    counts = np.fromiter(map(len, arrays), dtype=np.intp, count=len(arrays))
    return (np.concatenate(arrays) if arrays else np.empty(0)), counts


def _score_seismic(modes, rows, star, config):
    """Returns the kept subset of ``rows`` and its seismic columns."""
    if np.sum(star.l == 0) == 0 or (config.compare_phases and not star.has_phases):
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
    raw_modes = {l: modes.take(l, rows) for l in star.degrees}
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

    raw_modes = {l: _Modes(m.freq[keep], m.n[keep], m.inertia[keep]) for l, m in raw_modes.items()}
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
    return _Modes(**matched)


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
