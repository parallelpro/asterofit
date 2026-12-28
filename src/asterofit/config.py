"""Run configuration. The options and their defaults are documented in defaults.toml."""

import tomllib
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

from .params import RENAMED, translate

__all__ = ["Config", "DEFAULTS", "SURFACE_COLUMNS", "read_toml"]

REQUIRED = ("stars_file", "star_id_column", "observables", "parameters", "corner")

# Columns each surface-correction formula adds to the results.
_TWO_TERM = ("surf_corr_at_numax", "surf_corr_at_1p1_numax")
SURFACE_COLUMNS = {
    "cubic": ("surf_a3", "surf_corr_at_numax"),
    "combined": ("surf_a1", "surf_a3", *_TWO_TERM),
    "kjeldsen": ("surf_a", "surf_b", *_TWO_TERM),
    "prescribed": ("surf_a1", "surf_a3", *_TWO_TERM),
}
SURFACE_METHODS = ("none", *SURFACE_COLUMNS, "marginalized")
MODEL_ERROR_METHODS = ("none", "add", "scale", "percentile")


def read_toml(path):
    """Read options from a TOML file into a flat dict; section names are ignored."""
    with open(path, "rb") as file:
        content = tomllib.load(file)
    params = {}
    for name, value in content.items():
        options = value if isinstance(value, dict) else {name: value}
        repeated = params.keys() & options.keys()
        if repeated:
            raise ValueError(f"option(s) set more than once in {path}: {', '.join(sorted(repeated))}")
        params |= options
    return params


DEFAULTS = read_toml(Path(__file__).with_name("defaults.toml"))


@dataclass(frozen=True, kw_only=True)
class Config:
    """Validated settings for one run.

    Create it with :meth:`from_toml` or :meth:`from_params`, which fill in the defaults
    from ``defaults.toml``. That file documents every option.
    """

    stars_file: str
    modes_file: str | None = None
    observables: tuple
    parameters: tuple
    corner: tuple

    star_id_column: str
    star_dnu_column: str
    star_numax_column: str
    star_model_error_column: str
    mode_freq_column: str
    mode_error_column: str
    mode_l_column: str
    track_freq_column: str
    track_l_column: str
    track_inertia_column: str
    track_n_column: str | None = None
    track_age_column: str
    track_id_column: str | None = None
    track_cutoff_column: str
    track_numax_column: str | None = None
    track_teff_column: str | None = None
    track_feh_column: str | None = None

    output_dir: str
    save_summary: bool
    save_echelle: bool
    save_models: bool

    workers: int
    model_memory_gb: float
    executor_class: Any = ProcessPoolExecutor

    use_classical: bool
    classical_weight: float
    use_covariances: bool

    use_seismic: bool
    seismic_weight: float
    seismic_chi2_per_mode: bool

    surface_method: str
    surface_negative_only: bool
    surface_growing_only: bool
    surface_prescription: tuple | None = None
    surface_max_offset: float
    surface_offset_exponent: float
    surface_curvature_degrees: tuple

    model_error_method: str
    model_error_percentile: float

    use_age_prior: bool

    @classmethod
    def from_toml(cls, path, **changes):
        """Read a TOML file; ``changes`` are options that take precedence over it.

        >>> Config.from_toml("run.toml", workers=8)
        """
        # an old name in one of them and the new name in the other are the same option
        changed = {RENAMED.get(name, name): name in RENAMED for name in changes}
        params = {name: value for name, value in read_toml(path).items()
                  if changed.get(RENAMED.get(name, name), name in RENAMED) == (name in RENAMED)}
        return cls.from_params(params | changes)

    @classmethod
    def from_params(cls, params):
        """Build a Config from a dict of options, which is left unmodified.

        Names used up to version 0.2 are accepted too.
        """
        params = translate(params)
        missing = [name for name in REQUIRED if params.get(name) is None]
        if missing:
            raise ValueError(f"missing required parameter(s): {', '.join(missing)}")
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(params) - known)
        if unknown:
            warnings.warn(f"ignoring unknown parameter(s): {', '.join(unknown)}", stacklevel=3)
        return cls(**{name: value for name, value in (DEFAULTS | params).items() if name in known})

    def __post_init__(self):
        for name in ("observables", "parameters", "corner"):
            object.__setattr__(self, name, tuple(str(column) for column in getattr(self, name)))

        for name, default in DEFAULTS.items():
            # a quoted "false" would count as true
            if isinstance(default, bool) and isinstance(getattr(self, name), str):
                raise ValueError(f"'{name}' must be true or false, without quotes")
        if not (self.use_classical or self.use_seismic):
            raise ValueError("at least one of 'use_classical' and 'use_seismic' must be True")
        if self.workers < 1:
            raise ValueError("'workers' must be at least 1")
        if self.use_seismic:
            self._validate_seismic()

        clash = set(self.parameters) & {*self.derived_columns, *(["prior"] if self.use_age_prior else [])}
        if clash:
            raise ValueError(f"parameter name(s) reserved for computed columns: {sorted(clash)}")
        # catch this now, not after the whole grid has been scanned
        available = {*self.parameters, *self.derived_columns}
        unavailable = [c for c in self.corner
                       if c not in available and not c.startswith("chi2")]
        if self.save_summary and unavailable:
            raise ValueError(f"'corner' has column(s) that will not exist: {unavailable}")

    def _validate_seismic(self):
        if self.modes_file is None:
            raise ValueError("'use_seismic' needs 'modes_file'")
        for name, choices in (("surface_method", SURFACE_METHODS), ("model_error_method", MODEL_ERROR_METHODS)):
            if getattr(self, name) not in choices:
                raise ValueError(f"'{name}' must be one of {list(choices)}")
        if self.surface_method == "marginalized":
            if self.surface_max_offset <= 0:
                raise ValueError("'surface_max_offset' must be positive")
            if self.model_error_method == "percentile":
                raise ValueError("model_error_method 'percentile' would count the surface effect as a model error, "
                                 "as surface_method 'marginalized' does not correct the frequencies; use 'add' or 'scale'")
            object.__setattr__(self, "surface_curvature_degrees", tuple(self.surface_curvature_degrees))
        if self.surface_method == "prescribed":
            if self.surface_prescription is None or np.size(self.surface_prescription) != 8:
                raise ValueError("surface_method 'prescribed' needs 'surface_prescription' (the 8 power-law parameters)")
            if None in (self.track_numax_column, self.track_teff_column, self.track_feh_column):
                raise ValueError("surface_method 'prescribed' needs 'track_numax_column', 'track_teff_column' "
                                 "and 'track_feh_column'")
            object.__setattr__(self, "surface_prescription",
                               tuple(float(p) for p in np.ravel(self.surface_prescription)))

    @property
    def correct_surface(self):
        """Whether the model frequencies are corrected in this run."""
        return self.use_seismic and self.surface_method in SURFACE_COLUMNS

    @property
    def marginalize_surface(self):
        """Whether the chi2 is marginalized over the surface effect instead."""
        return self.use_seismic and self.surface_method == "marginalized"

    @property
    def stored_columns(self):
        """Columns of the tracks to keep: the parameters, and the observables in use."""
        computed = {*self.derived_columns, "prior"}
        observables = self.observables if self.use_classical else ()
        return tuple(dict.fromkeys((*self.parameters, *(name for name in observables if name not in computed))))

    @property
    def needs_model_error_column(self):
        """Whether the model error is read from the stellar parameter table."""
        return self.use_seismic and self.model_error_method in ("add", "scale")

    @property
    def surface_columns(self):
        return SURFACE_COLUMNS[self.surface_method] if self.correct_surface else ()

    @property
    def derived_columns(self):
        """Per-model scalars computed by the scan, in summary-table order."""
        columns = ("Dnu_freq", "eps") if self.use_seismic else ()
        if self.correct_surface:
            columns += ("Dnu_freq_sc", "eps_sc", *self.surface_columns)
        return columns

    @property
    def summary_columns(self):
        """Columns of the ``summary_*.txt`` tables."""
        return (*self.parameters, *self.derived_columns)
