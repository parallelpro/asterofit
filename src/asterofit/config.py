"""Run configuration. The options and their defaults are documented in defaults.toml."""

import tomllib
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["Config", "DEFAULTS", "SURFACE_COLUMNS", "read_toml"]

REQUIRED = ("observables", "estimators", "estimators_to_plot", "filepath_stellar_params", "col_starIDs")

# Columns each surface-correction formula adds to the results.
_TWO_TERM = ("surf_corr_at_numax", "surf_corr_at_1p1_numax")
SURFACE_COLUMNS = {
    "cubic": ("surf_a3", "surf_corr_at_numax"),
    "combined": ("surf_a1", "surf_a3", *_TWO_TERM),
    "kjeldsen": ("surf_a", "surf_b", *_TWO_TERM),
    "prescribed": ("surf_a1", "surf_a3", *_TWO_TERM),
}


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

    observables: tuple
    estimators: tuple
    estimators_to_plot: tuple
    filepath_stellar_params: str
    col_starIDs: str
    filepath_stellar_freqs: str | None = None
    col_obs_freq: str
    col_obs_e_freq: str
    col_obs_l: str
    col_obs_Dnu: str
    col_obs_numax: str

    filepath_output: str
    if_plot: bool
    if_plot_echelle: bool
    if_data: bool

    Nthread: int
    max_results_memory_gb: float
    executor_class: Any = ProcessPoolExecutor

    if_classical: bool
    weight_classical: float
    if_classical_independent: bool
    col_age_name: str

    if_seismic: bool
    weight_seismic: float
    if_reduce_seis_chi2: bool
    col_mode_freq: str
    col_mode_l: str
    col_mode_inertia: str
    col_mode_n: str | None = None
    col_acoustic_cutoff: str

    if_correct_surface: bool
    surface_correction_formula: str
    require_negative_surface_correction: bool
    require_absolute_surface_correction_increase_with_nu: bool
    surface_prescription: tuple | None = None
    col_model_numax: str | None = None
    col_model_teff: str | None = None
    col_model_feh: str | None = None

    if_add_model_error: bool
    add_model_error_method: int
    rescale_percentile: float
    col_model_error: str

    if_regularize: bool
    weight_reg: float
    Nreg: int
    if_reduce_seis_reg_chi2: bool

    @classmethod
    def from_toml(cls, path, **changes):
        """Read a TOML file; ``changes`` are options that take precedence over it.

        >>> Config.from_toml("run.toml", Nthread=8)
        """
        return cls.from_params(read_toml(path) | changes)

    @classmethod
    def from_params(cls, params):
        """Build a Config from a dict of options, which is left unmodified."""
        missing = [name for name in REQUIRED if params.get(name) is None]
        if missing:
            raise ValueError(f"missing required parameter(s): {', '.join(missing)}")
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(params) - known)
        if unknown:
            warnings.warn(f"ignoring unknown parameter(s): {', '.join(unknown)}", stacklevel=3)
        return cls(**{name: value for name, value in (DEFAULTS | params).items() if name in known})

    def __post_init__(self):
        for name in ("observables", "estimators", "estimators_to_plot"):
            object.__setattr__(self, name, tuple(str(column) for column in getattr(self, name)))

        for name, default in DEFAULTS.items():
            # a quoted "false" would count as true
            if isinstance(default, bool) and isinstance(getattr(self, name), str):
                raise ValueError(f"'{name}' must be true or false, without quotes")
        if not (self.if_classical or self.if_seismic):
            raise ValueError("at least one of 'if_classical' and 'if_seismic' must be True")
        if self.if_regularize:
            raise NotImplementedError("'if_regularize' is not implemented; set it to False")
        if self.Nthread < 1:
            raise ValueError("'Nthread' must be at least 1")
        if self.if_seismic:
            self._validate_seismic()

        clash = set(self.estimators) & set(self.derived_columns)
        if clash:
            raise ValueError(f"estimator name(s) reserved for computed columns: {sorted(clash)}")
        # catch this now, not after the whole grid has been scanned
        available = {*self.estimators, *self.derived_columns}
        unavailable = [c for c in self.estimators_to_plot
                       if c not in available and not c.startswith("chi2")]
        if self.if_plot and unavailable:
            raise ValueError(f"'estimators_to_plot' has column(s) that will not exist: {unavailable}")

    def _validate_seismic(self):
        if self.filepath_stellar_freqs is None:
            raise ValueError("'if_seismic' needs 'filepath_stellar_freqs'")
        if self.if_add_model_error and self.add_model_error_method not in (1, 2, 3):
            raise ValueError("'add_model_error_method' must be 1, 2 or 3")
        if not self.if_correct_surface:
            return
        if self.surface_correction_formula not in SURFACE_COLUMNS:
            raise ValueError(f"'surface_correction_formula' must be one of {list(SURFACE_COLUMNS)}")
        if self.surface_correction_formula == "prescribed":
            if self.surface_prescription is None or np.size(self.surface_prescription) != 8:
                raise ValueError("surface_correction_formula 'prescribed' needs "
                                 "'surface_prescription' (the 8 power-law parameters)")
            if None in (self.col_model_numax, self.col_model_teff, self.col_model_feh):
                raise ValueError("surface_correction_formula 'prescribed' needs "
                                 "'col_model_numax', 'col_model_teff' and 'col_model_feh'")
            object.__setattr__(self, "surface_prescription",
                               tuple(float(p) for p in np.ravel(self.surface_prescription)))

    @property
    def correct_surface(self):
        """Whether a surface correction is applied in this run."""
        return self.if_seismic and self.if_correct_surface

    @property
    def needs_model_error_column(self):
        """Whether the model error is read from the stellar parameter table."""
        return self.if_seismic and self.if_add_model_error and self.add_model_error_method in (2, 3)

    @property
    def surface_columns(self):
        return SURFACE_COLUMNS[self.surface_correction_formula] if self.correct_surface else ()

    @property
    def derived_columns(self):
        """Per-model scalars computed by the scan, in summary-table order."""
        columns = ("Dnu_freq", "eps") if self.if_seismic else ()
        if self.correct_surface:
            columns += ("Dnu_freq_sc", "eps_sc", *self.surface_columns)
        return columns

    @property
    def summary_columns(self):
        """Columns of the ``summary_*.txt`` tables."""
        return (*self.estimators, *self.derived_columns)
