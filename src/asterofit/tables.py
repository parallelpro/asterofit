"""Access to the models in a table of tracks, and to others interpolated between them."""

from dataclasses import dataclass, fields

import numpy as np

from .phases import mode_positions

__all__ = ["InterpolatedModels", "Models", "Modes", "time_steps"]

GAP_FACTOR = 100.0  # an age step this much longer than the ones next to it is a gap in the track
SAME_MODE = 0.25  # largest change of a mode's position between two models, in radial orders


class Models:
    """The models of a table, as they are."""

    def __init__(self, table, config):
        self._table, self._config = table, config

    def __len__(self):
        return len(self._table)

    def column(self, name, rows=slice(None)):
        """Values of a column with one number per model."""
        return np.asarray(self._table[name])[rows].astype(float)

    def modes(self, rows):
        """The modes of the models ``rows``, which are numbered 0, 1, 2, ... from there on."""
        return _TrackModes(self._table, rows, self._config)

    def weights(self):
        """The columns in ``config.weight_columns``."""
        if not self._config.use_age_prior:
            return {}
        return {"prior": time_steps(*self._age_and_track())}

    def _age_and_track(self):
        track = self._config.track_id_column
        return self._table[self._config.track_age_column], None if track is None else self._table[track]


class InterpolatedModels(Models):
    """The models of a table, with ``config.interpolated_models`` more between every two neighbours.

    Neighbours are models that follow each other in age on the same track, with no gap in
    between. All quantities are linear in age from one to the other.

    The weight of a model is shared by those added next to it. So without the age prior, a
    track counts as much as it would without interpolation.
    """

    def __init__(self, table, config):
        super().__init__(table, config)
        order, track, step, joined = _neighbours(*self._age_and_track())
        parts = np.where(joined, config.interpolated_models + 1, 1)  # each step is divided into these
        position = np.repeat(np.arange(len(order)), parts)
        part = np.arange(len(position)) - (np.cumsum(parts) - parts)[position]
        self._fraction = part / parts[position]
        self._lower, self._upper = order[position], order[position + (part > 0)]

        if not config.use_age_prior:
            step = np.ones(len(order))
        after = (step / parts)[position]
        before = np.append(0.0 if config.use_age_prior else 1.0, after)[:-1]
        self._weights = {"prior": (before + after) / 2, "track": track[position].astype(float)}

    def __len__(self):
        return len(self._fraction)

    def column(self, name, rows=slice(None)):
        values = np.asarray(self._table[name])
        lower, upper = (values[index[rows]].astype(float) for index in (self._lower, self._upper))
        return _between(lower, upper, self._fraction[rows])

    def modes(self, rows):
        parents, index = np.unique([self._lower[rows], self._upper[rows]], return_inverse=True)
        lower, upper = index.reshape(2, -1)
        return _InterpolatedModes(super().modes(parents), lower, upper, self._fraction[rows])

    def weights(self):
        return self._weights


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
    order, _, after, _ = _neighbours(age, track)
    result = np.empty(len(order))
    result[order] = (np.append(0.0, after)[:-1] + after) / 2
    return result


def _neighbours(age, track=None):
    """Sort models by track and age.

    Returns
    -------
    order : (Nmodel,) int array, the sorted models
    track : (Nmodel,) int array, the number of the track of each sorted model
    step : (Nmodel,) array, the time from each sorted model to the next; 0 across a gap and
        at the end of a track
    joined : (Nmodel,) bool array, whether the next one is on the same track without a gap
    """
    age = np.asarray(age, dtype=float)
    if not np.all(np.isfinite(age)):
        raise ValueError("the age prior and the interpolation need a finite age for every model")
    if track is None:
        if np.any(np.diff(age) < 0):
            raise ValueError("ages decrease within a table: if it holds more than one track, the age prior "
                             "and the interpolation need 'track_id_column'; otherwise, sort it by age")
        track = np.zeros(len(age))
    track = np.unique(np.asarray(track), return_inverse=True)[1]
    order = np.lexsort((age, track))
    age, track = age[order], track[order]

    joined = np.append(np.diff(track) == 0, False)[: len(age)]
    step = np.where(joined, np.append(np.diff(age), 0.0)[: len(age)], 0.0)
    adjacent = np.maximum(np.append(0.0, step)[:-1], np.append(step, 0.0)[1:])
    gap = (adjacent > 0) & (step > GAP_FACTOR * adjacent)
    return order, track, np.where(gap, 0.0, step), joined & ~gap


@dataclass
class Modes:
    """Modes of one degree for a batch of models, ascending in frequency.

    Arrays are (Nmodel, Nmode); ``freq`` is padded with +inf.
    """

    freq: np.ndarray
    n: np.ndarray
    inertia: np.ndarray
    delta: np.ndarray | None = None  # surface correction already included in freq

    def of(self, models):
        """The modes of some of the models."""
        arrays = (getattr(self, field.name) for field in fields(self))
        return Modes(*(None if a is None else a[models] for a in arrays))

    def shifted(self, delta):
        """These modes with a surface correction added (which can reorder them)."""
        return Modes(self.freq + delta, self.n, self.inertia, delta).sorted()

    def sorted(self):
        freq = np.where(np.isnan(self.freq), np.inf, self.freq)
        order = np.argsort(freq, axis=1, kind="stable")
        arrays = (freq, self.n, self.inertia, self.delta)
        return Modes(*(None if a is None else np.take_along_axis(a, order, axis=1) for a in arrays))


class _TrackModes:
    """The modes of selected models of a table, stored flat and served per degree."""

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

    def count(self, l, rows=slice(None)):
        """The number of modes of degree ``l`` that models have at most."""
        return self._degree(l)[1][rows]

    def take(self, degrees, rows):
        """The modes of a batch of models, as {degree: Modes}."""
        return {l: self._take(l, rows) for l in degrees}

    def _take(self, l, rows):
        start, count, freq, n, inertia = self._degree(l)
        column = np.arange(count[rows].max(initial=0))
        real = column < count[rows, None]
        index = np.where(real, start[rows, None] + column, 0)
        return Modes(np.where(real, freq[index], np.inf), n[index], inertia[index])


class _InterpolatedModes:
    """The modes of models that lie between two others, ``lower`` and ``upper``.

    Has the interface of :class:`_TrackModes`. Modes are interpolated when they are asked
    for, because those of all models would take too much memory.
    """

    def __init__(self, modes, lower, upper, fraction):
        self._modes, self._lower, self._upper, self._fraction = modes, lower, upper, fraction
        self._checked = set()
        self.scalars = {name: _between(values[lower], values[upper], fraction)
                        for name, values in modes.scalars.items()}

    def count(self, l, rows):
        if l not in self._checked:
            self._refuse_mixed_modes(l)
            self._checked.add(l)
        return np.minimum(self._modes.count(l, self._lower[rows]), self._modes.count(l, self._upper[rows]))

    def _refuse_mixed_modes(self, l):
        # they move relative to the radial modes, so that they cannot be followed by their position
        if np.mean(self._modes.count(l) > 1.5 * self._modes.count(0) + 1) > 0.5:
            raise ValueError(f"the tracks have several l={l:.0f} modes per radial order. Such mixed modes cannot "
                             "be interpolated: set 'interpolated_models' to 0, or keep only the p modes")

    def take(self, degrees, rows):
        fraction = self._fraction[rows]
        lower, upper = (self._modes.take(degrees, index[rows]) for index in (self._lower, self._upper))
        return {l: _interpolate(lower[l], upper[l], fraction, _positions(lower, l), _positions(upper, l))
                for l in degrees}


def _positions(modes, l):
    """Where modes of degree l lie among the radial ones, in radial orders. NaN for the padding."""
    radial = modes[0]
    if l == 0:
        return np.where(np.isfinite(radial.freq), radial.n, np.nan)
    return mode_positions(modes[l].freq, radial.freq, radial.n)


def _interpolate(lower, upper, fraction, lower_position, upper_position):
    """Modes of one degree at ``fraction`` of the way from ``lower`` to ``upper``.

    Modes are the same if each is the closest one to the other in position. Modes that only
    one of the two models has are left out.
    """
    partner = _closest(lower_position, upper_position)
    back = np.take_along_axis(_closest(upper_position, lower_position), partner, axis=1)
    distance = np.abs(np.take_along_axis(upper_position, partner, axis=1) - lower_position)
    same = (back == np.arange(back.shape[1])) & (distance < SAME_MODE)

    fraction = fraction[:, None]
    freq, n, inertia = (np.take_along_axis(a, partner, axis=1) for a in (upper.freq, upper.n, upper.inertia))
    freq = np.where(same, _between(lower.freq, freq, fraction), np.inf)
    return Modes(np.where(fraction == 0, lower.freq, freq),
                 np.where(fraction < 0.5, lower.n, n),
                 _between(lower.inertia, inertia, fraction)).sorted()


def _closest(positions, others):
    """The column of ``others`` closest to each of ``positions``, row by row; any for a NaN."""
    others = np.where(np.isnan(others), np.inf, others)
    positions = np.where(np.isnan(positions), -np.inf, positions)
    return np.stack([np.argmin(np.abs(others - column[:, None]), axis=1) for column in positions.T], axis=1)


def _between(lower, upper, fraction):
    # equal values, which can be infinite, must not change by round-off
    with np.errstate(invalid="ignore"):
        return np.where((lower == upper) | (fraction == 0), lower, (1 - fraction) * lower + fraction * upper)


def _flatten(column, rows):
    """Concatenate the per-model arrays of a column; also return their lengths."""
    arrays = [np.asarray(column[row], dtype=float) for row in rows]
    counts = np.fromiter(map(len, arrays), dtype=np.intp, count=len(arrays))
    return (np.concatenate(arrays) if arrays else np.empty(0)), counts
