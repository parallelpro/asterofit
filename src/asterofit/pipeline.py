"""The entry point: scan a grid of tracks for a set of stars."""

import logging
import os
from pathlib import Path

import numpy as np

from .config import Config
from .observations import load_stars
from .output import write_star, write_summary
from .results import ModelStore, ScratchFolder, StarResults, load_star
from .scan import score_track

__all__ = ["Grid"]

logger = logging.getLogger(__name__)

# Tracks differ in cost, so give each worker several small tasks rather than one big one.
TASKS_PER_WORKER = 4


class Grid:
    """Estimate stellar parameters from a grid of evolutionary tracks.

    >>> g = Grid(read_models, tracks, "run.toml")
    >>> g.run()

    Parameters
    ----------
    read_models : callable
        ``read_models(track)`` returns one track as a table (numpy structured
        array, astropy Table, ...) indexed by column name, or None to skip it. With
        ``workers > 1`` it must be defined at the top level of a module.
    tracks : sequence
        What to pass to ``read_models``, typically file paths. A worker holds one of
        these tables in memory at a time.
    params : path of a TOML file, dict, or Config
        The options; ``asterofit/defaults.toml`` describes them all.

    Attributes
    ----------
    config : Config
    stars : list of StarObs
    starIDs : array of str
    star_results : StarResults
        Set by :meth:`run`. ``star_results[istar][column]`` is an array over the models
        kept for a star: the parameters, chi2 and seismic columns, as in ``data.h5``.
    """

    def __init__(self, read_models, tracks, params):
        self.read_models = read_models
        self.tracks = list(tracks)
        if isinstance(params, (str, os.PathLike)):
            params = Config.from_toml(params)
        self.config = params if isinstance(params, Config) else Config.from_params(params)
        self.stars = load_stars(self.config)
        self.starIDs = np.array([star.star_id for star in self.stars])
        self.star_results = None

    @property
    def Nstar(self):
        return len(self.stars)

    @property
    def Ntrack(self):
        return len(self.tracks)

    def run(self):
        """Scan all tracks, compute chi2, and write each star's output."""
        self.star_results = None  # free the results of an earlier run
        config = self.config
        if config.workers == 1:
            self._run(map)
        else:
            with config.executor_class(max_workers=config.workers) as executor:
                self._run(executor.map)

    def _run(self, map_):
        config, stars = self.config, self.stars
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
        scratch = ScratchFolder(config.output_dir)

        logger.info("scanning %d tracks for %d stars", self.Ntrack, self.Nstar)
        n_task = max(1, min(self.Ntrack, config.workers * TASKS_PER_WORKER))
        bounds = np.linspace(0, self.Ntrack, n_task + 1).astype(int)
        chunks = [range(start, stop) for start, stop in zip(bounds[:-1], bounds[1:])]
        # each task may keep an equal share in memory, so that together they respect the limit
        limit = config.model_memory_gb * 1e9 / n_task
        stores = [ModelStore(len(stars), scratch.path / str(i), limit) for i in range(n_task)]
        stores = list(map_(_scan_tracks, [self.read_models] * n_task, [self.tracks[c.start:c.stop] for c in chunks],
                           chunks, [self.Ntrack] * n_task, [stars] * n_task, [config] * n_task, stores))
        parts = [[part for store in stores for part in store.parts(istar)] for istar in range(len(stars))]
        self.star_results = StarResults(stars, parts, config, scratch)

        logger.info("writing results to %s", config.output_dir)
        # stars are assembled by the workers, one at a time each
        rows = list(map_(_finish_star, stars, parts, [config] * len(stars)))
        if config.save_summary:
            write_summary(stars, rows, config)


def _scan_tracks(read_models, tracks, numbers, n_table, stars, config, store):
    """Score a chunk of the tables, adding the kept models to ``store``."""
    for track, number in zip(tracks, numbers):
        _scan_track(read_models, track, number, n_table, stars, config, store)
    return store


def _scan_track(read_models, track, number, n_table, stars, config, store):
    # a function of its own, so that a table is freed before the next one is read
    table = read_models(track)
    if table is None:
        logger.info("skipping track %s", track)
        return
    for istar, columns in enumerate(score_track(table, stars, config)):
        if "track" in columns:  # so far, they are numbered 0, 1, 2, ... in each table
            columns["track"] = columns["track"] * n_table + number
        store.append(istar, columns)


def _finish_star(star, parts, config):
    return write_star(star, load_star(star, parts, config), config)
