"""The models kept for each star, in memory up to a limit and in scratch files beyond it."""

import shutil
import uuid
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chi2 import seismic_chi2, total_chi2
from .scan import empty_columns

__all__ = ["ModelStore", "ScratchFolder", "StarResults", "load_star"]


class ScratchFolder:
    """A folder for scratch files, created when needed and deleted with this object."""

    def __init__(self, parent):
        self.path = Path(parent) / f".scan-{uuid.uuid4().hex[:12]}"
        weakref.finalize(self, shutil.rmtree, self.path, ignore_errors=True)


@dataclass(frozen=True)
class _Block:
    """Columns stored one after the other in a file of float64."""

    path: Path
    offset: int
    shapes: dict

    def read(self):
        sizes = [int(np.prod(shape)) for shape in self.shapes.values()]
        flat = np.fromfile(self.path, dtype=float, offset=self.offset, count=sum(sizes))
        pieces = np.split(flat, np.cumsum(sizes)[:-1])
        return {name: piece.reshape(shape) for (name, shape), piece in zip(self.shapes.items(), pieces)}


class ModelStore:
    """Collects the columns of kept models, star by star.

    Once they take more than ``limit`` bytes, they are moved to the file ``path``.
    """

    def __init__(self, n_star, path, limit):
        self._path, self._limit, self._size = path, limit, 0
        self._blocks = [[] for _ in range(n_star)]
        self._arrays = [[] for _ in range(n_star)]

    def append(self, istar, columns):
        if len(next(iter(columns.values()))) == 0:
            return
        self._arrays[istar].append(columns)
        self._size += sum(values.nbytes for values in columns.values())
        if self._size > self._limit:
            self._move_to_file()

    def _move_to_file(self):
        self._path.parent.mkdir(exist_ok=True)
        with open(self._path, "ab") as file:
            for blocks, arrays in zip(self._blocks, self._arrays):
                if not arrays:
                    continue
                columns = _concatenate(arrays)
                blocks.append(_Block(self._path, file.tell(), {k: v.shape for k, v in columns.items()}))
                for values in columns.values():
                    file.write(np.ascontiguousarray(values, dtype=float))
                arrays.clear()
        self._size = 0

    def parts(self, istar):
        """Everything appended for a star, in order, to be given to :func:`load_star`."""
        return [*self._blocks[istar], *self._arrays[istar]]


def load_star(star, parts, config):
    """Assemble the columns of a star's kept models, and compute their chi2."""
    parts = [part.read() if isinstance(part, _Block) else part for part in parts]
    columns = _concatenate([empty_columns(star, config), *parts])
    if config.use_seismic:
        mod_freq = columns["mod_freq_sc" if config.correct_surface else "mod_freq"]
        columns |= seismic_chi2(mod_freq, star, config)
    columns["chi2"] = total_chi2(columns, config)
    return columns


def _concatenate(parts):
    return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}


class StarResults(Sequence):
    """The results of a run: ``results[istar][column]`` is an array over the kept models.

    A star is assembled when it is asked for, and only the last one stays in memory.
    So take what you need from one star before going to the next.
    """

    def __init__(self, stars, parts, config, scratch):
        self._stars, self._parts, self._config = stars, parts, config
        self._scratch = scratch  # keeps the scratch files for as long as this object exists
        self._last = (None, None)

    def __len__(self):
        return len(self._stars)

    def __getitem__(self, istar):
        if isinstance(istar, slice):
            return [self[i] for i in range(len(self))[istar]]
        istar = range(len(self))[istar]  # handles negative and invalid indices
        if self._last[0] != istar:
            self._last = (None, None)  # free the previous star first
            self._last = (istar, load_star(self._stars[istar], self._parts[istar], self._config))
        return self._last[1]
