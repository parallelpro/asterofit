"""The parameter template of earlier versions, kept so that existing scripts still work.

For new scripts, write a TOML file instead: see ``defaults.toml``.
"""

from .config import DEFAULTS

__all__ = ["user_setup_params"]

# Careful when moving a script from this template to a TOML file: the options below are
# not the defaults, so a file that leaves them out can give different results.
user_setup_params = DEFAULTS | {
    "observables": ["Teff", "FeH", "luminosity"],
    "estimators": ["star_age", "star_mass", "luminosity", "radius", "Teff", "Zinit",
                   "numax_scaling", "acoustic_cutoff"],
    "estimators_to_plot": ["star_mass", "luminosity", "radius", "Teff", "Zinit", "eps", "Dnu_freq"],
    "filepath_stellar_params": "test_samples/samples.csv",
    "filepath_stellar_freqs": "test_samples/modes.csv",
    "filepath_output": "test_output/",
    "col_starIDs": "KIC",
    "Nthread": 6,
    "if_seismic": True,
    "col_mode_n": "mode_n",
    "require_negative_surface_correction": True,
    "require_absolute_surface_correction_increase_with_nu": True,
    "add_model_error_method": 3,
    "rescale_percentile": 10,
}
