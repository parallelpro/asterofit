"""Run configuration. The options and their defaults are documented in defaults.toml."""

import tomllib
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.cbook import is_math_text
from matplotlib.mathtext import MathTextParser

from .params import RENAMED, translate
from .phases import RATIOS

__all__ = ["Config", "DEFAULTS", "SURFACE_COLUMNS", "read_labels", "read_toml"]

REQUIRED = ("stars_file", "star_id_column", "observables", "parameters", "corner")

# Columns each surface-correction formula adds to the results.
_TWO_TERM = ("surf_corr_at_numax", "surf_corr_at_1p1_numax")
SURFACE_COLUMNS = {
    "cubic": ("surf_a3", "surf_corr_at_numax"),
    "combined": ("surf_a1", "surf_a3", *_TWO_TERM),
    "kjeldsen": ("surf_a", "surf_b", *_TWO_TERM),
    "prescribed": ("surf_a1", "surf_a3", *_TWO_TERM),
}
SURFACE_METHODS = ("none", *SURFACE_COLUMNS, "marginalized", "ratios", "epsilon")
MODEL_ERROR_METHODS = ("none", "add", "scale", "percentile")


def read_toml(path):
    """Read options from a TOML file into a flat dict; section names other than [labels] are ignored."""
    with open(path, "rb") as file:
        content = tomllib.load(file)
    params = {}
    for name, value in content.items():
        options = value if isinstance(value, dict) and name != "labels" else {name: value}
        repeated = params.keys() & options.keys()
        if repeated:
            raise ValueError(f"option(s) set more than once in {path}: {', '.join(sorted(repeated))}")
        params |= options
    return params


DEFAULTS = read_toml(Path(__file__).with_name("defaults.toml"))


def read_labels(labels):
    """The default labels updated with ``labels``, as {column: {"label": text, "factor": number}}."""
    if not isinstance(labels, dict):
        raise ValueError("'labels' must be a table with the names of columns")
    misplaced = sorted(labels.keys() & Config.__dataclass_fields__.keys())
    if misplaced:
        raise ValueError(f"option(s) in the section [labels], which is for columns: {', '.join(misplaced)}")
    result = {}
    for column, value in (DEFAULTS["labels"] | labels).items():
        entry = {"factor": 1} | (value if isinstance(value, dict) else {"label": value})
        label, factor = entry.get("label"), entry["factor"]
        if entry.keys() != {"label", "factor"} or not isinstance(label, str):
            raise ValueError(f"the label of '{column}' must be text, or have a 'label' and a 'factor'")
        if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not 0 < factor < np.inf:
            raise ValueError(f"the factor of '{column}' in 'labels' must be a positive number")
        if not label.isprintable():
            raise ValueError(f"the label of '{column}' has a special character: {label!r}. "
                             "In TOML, write labels with a backslash in single quotes")
        # find mistakes now, not when the figures are drawn after the scan
        if column in labels and is_math_text(label):
            try:
                MathTextParser("path").parse(label)
            except ValueError as error:
                raise ValueError(f"the label of '{column}' is not valid math text: {label}") from error
        result[column] = entry
    return result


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
    identifiers: tuple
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

    interpolated_models: int

    output_dir: str
    save_summary: bool
    save_echelle: bool
    save_models: bool

    labels: dict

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
    surface_ratios: tuple
    surface_epsilon_terms: int
    surface_lowest_modes: int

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
        for name in ("observables", "parameters", "identifiers", "corner"):
            object.__setattr__(self, name, tuple(str(column) for column in getattr(self, name)))
        object.__setattr__(self, "labels", read_labels(self.labels))
        for name in ("observables", "corner"):
            shown = [self.labels[column]["label"] for column in getattr(self, name) if column in self.labels]
            if len(set(shown)) < len(shown):
                raise ValueError(f"two columns in '{name}' have the same label: {shown}")

        for name, default in DEFAULTS.items():
            # a quoted "false" would count as true
            if isinstance(default, bool) and isinstance(getattr(self, name), str):
                raise ValueError(f"'{name}' must be true or false, without quotes")
        if not (self.use_classical or self.use_seismic):
            raise ValueError("at least one of 'use_classical' and 'use_seismic' must be True")
        if self.workers < 1:
            raise ValueError("'workers' must be at least 1")
        if not isinstance(self.interpolated_models, int) or self.interpolated_models < 0:
            raise ValueError("'interpolated_models' must be a whole number, 0 or larger")
        if self.interpolated_models and self.use_seismic and self.track_n_column is None:
            raise ValueError("'interpolated_models' needs 'track_n_column', to tell which l=0 modes are the same")
        if self.use_seismic:
            self._validate_seismic()

        clash = {*self.parameters, *self.identifiers} & {*self.derived_columns, *self.weight_columns}
        if clash:
            raise ValueError(f"parameter name(s) reserved for computed columns: {sorted(clash)}")
        # catch this now, not after the whole grid has been scanned
        available = {*self.parameters, *self.identifiers, *self.derived_columns}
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
        if (self.marginalize_surface or self.compare_phases) and self.model_error_method == "percentile":
            raise ValueError("model_error_method 'percentile' would count the surface effect as a model error, as "
                             f"surface_method '{self.surface_method}' does not correct the frequencies; use 'add' or 'scale'")
        if self.compare_phases:
            object.__setattr__(self, "surface_ratios", tuple(self.surface_ratios))
            if not self.surface_ratios or not set(self.surface_ratios) <= RATIOS.keys():
                raise ValueError(f"'surface_ratios' must be a list with some of {list(RATIOS)}")
            if {"r01", "r10"} <= set(self.surface_ratios):
                raise ValueError("'surface_ratios' cannot have both r01 and r10: they hold the same information")
            if self.surface_epsilon_terms < 2:
                raise ValueError("'surface_epsilon_terms' must be at least 2")
            if self.surface_lowest_modes < 0:
                raise ValueError("'surface_lowest_modes' must not be negative")
        if self.marginalize_surface:
            if self.surface_max_offset <= 0:
                raise ValueError("'surface_max_offset' must be positive")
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
    def compare_phases(self):
        """Whether quantities that do not depend on the surface are compared, instead of frequencies."""
        return self.use_seismic and self.surface_method in ("ratios", "epsilon")

    @property
    def weight_columns(self):
        """Columns that say how much each model counts, and with which others it belongs together."""
        return ("prior", "track") if self.interpolated_models else ("prior",) if self.use_age_prior else ()

    @property
    def stored_columns(self):
        """Columns of the tracks to keep: the parameters, the identifiers, and the observables in use."""
        computed = {*self.derived_columns, *self.weight_columns}
        observables = self.observables if self.use_classical else ()
        return tuple(dict.fromkeys((*self.parameters, *self.identifiers,
                                    *(name for name in observables if name not in computed))))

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
        """Columns to estimate: those that have a median and errors in the summary files."""
        return tuple(name for name in (*self.parameters, *self.derived_columns) if name not in self.identifier_columns)

    @property
    def identifier_columns(self):
        """Columns that say which model it is, so that only the value of the best model has a meaning."""
        track = [self.track_id_column] if self.track_id_column in self.parameters else []
        return tuple(dict.fromkeys((*track, *self.identifiers)))
