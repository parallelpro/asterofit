"""Option names of versions up to 0.2, kept so that existing scripts still work.

For new scripts, write a TOML file instead: see ``defaults.toml``.
"""

import warnings

__all__ = ["RENAMED", "translate", "user_setup_params"]

RENAMED = {
    "estimators": "parameters",
    "estimators_to_plot": "corner",
    "filepath_stellar_params": "stars_file",
    "filepath_stellar_freqs": "modes_file",
    "filepath_output": "output_dir",
    "col_starIDs": "star_id_column",
    "col_obs_Dnu": "star_dnu_column",
    "col_obs_numax": "star_numax_column",
    "col_model_error": "star_model_error_column",
    "col_obs_freq": "mode_freq_column",
    "col_obs_e_freq": "mode_error_column",
    "col_obs_l": "mode_l_column",
    "col_mode_freq": "track_freq_column",
    "col_mode_l": "track_l_column",
    "col_mode_n": "track_n_column",
    "col_mode_inertia": "track_inertia_column",
    "col_acoustic_cutoff": "track_cutoff_column",
    "col_model_numax": "track_numax_column",
    "col_model_teff": "track_teff_column",
    "col_model_feh": "track_feh_column",
    "col_age_name": "track_age_column",
    "col_track_id": "track_id_column",
    "if_plot": "save_summary",
    "if_plot_echelle": "save_echelle",
    "if_data": "save_models",
    "Nthread": "workers",
    "max_results_memory_gb": "model_memory_gb",
    "if_classical": "use_classical",
    "weight_classical": "classical_weight",
    "if_classical_independent": "use_covariances",  # with the opposite meaning
    "if_seismic": "use_seismic",
    "weight_seismic": "seismic_weight",
    "if_reduce_seis_chi2": "seismic_chi2_per_mode",
    "if_correct_surface": "surface_method",  # these two became one option
    "surface_correction_formula": "surface_method",
    "require_negative_surface_correction": "surface_negative_only",
    "require_absolute_surface_correction_increase_with_nu": "surface_growing_only",
    "if_add_model_error": "model_error_method",  # and these two
    "add_model_error_method": "model_error_method",
    "rescale_percentile": "model_error_percentile",
    "if_age_prior": "use_age_prior",
}
MODEL_ERROR_METHODS = {1: "percentile", 2: "add", 3: "scale"}
# never did anything, except that if_regularize = True raised an error
REMOVED = ("if_regularize", "weight_reg", "Nreg", "if_reduce_seis_reg_chi2")


def translate(params):
    """Options with their current names. Warns if there are old ones."""
    old = [name for name in params if name in RENAMED or name in REMOVED]
    if not old:
        return dict(params)
    for name in old:
        if name.startswith("if_") and isinstance(params[name], str):
            raise ValueError(f"'{name}' must be true or false, without quotes")
    if params.get("if_regularize"):
        raise NotImplementedError("'if_regularize' is not implemented")
    repeated = sorted({RENAMED[name] for name in old if name in RENAMED} & params.keys())
    if repeated:
        raise ValueError(f"option(s) set by both their old and new names: {', '.join(repeated)}")

    new = {name: value for name, value in params.items() if name not in old}
    new |= {RENAMED[name]: params[name] for name in old if name in RENAMED}
    if "if_classical_independent" in old:
        new["use_covariances"] = not params["if_classical_independent"]
    if "surface_method" in new and "surface_method" not in params:
        used = params.get("if_correct_surface", True)
        new["surface_method"] = params.get("surface_correction_formula", "cubic") if used else "none"
    if "model_error_method" in new and "model_error_method" not in params:
        method = params.get("add_model_error_method", 2)
        used = params.get("if_add_model_error", True)
        new["model_error_method"] = MODEL_ERROR_METHODS.get(method, method) if used else "none"
    warnings.warn("options were renamed, see defaults.toml: "
                  + ", ".join(f"{name} -> {RENAMED.get(name, '(removed)')}" for name in old),
                  FutureWarning, stacklevel=4)
    return new


# The parameter template of earlier versions. Careful when moving a script from it to a
# TOML file: some of these are not the defaults, so a file that leaves them out can give
# different results.
user_setup_params = {
    "observables": ["Teff", "FeH", "luminosity"],
    "estimators": ["star_age", "star_mass", "luminosity", "radius", "Teff", "Zinit",
                   "numax_scaling", "acoustic_cutoff"],
    "estimators_to_plot": ["star_mass", "luminosity", "radius", "Teff", "Zinit", "eps", "Dnu_freq"],
    "filepath_stellar_params": "test_samples/samples.csv",
    "filepath_stellar_freqs": "test_samples/modes.csv",
    "filepath_output": "test_output/",
    "col_starIDs": "KIC",
    "col_obs_freq": "fc",
    "col_obs_e_freq": "e_fc",
    "col_obs_l": "l",
    "col_obs_Dnu": "Dnu",
    "col_obs_numax": "numax",
    "if_plot": True,
    "if_plot_echelle": True,
    "if_data": True,
    "Nthread": 6,
    "if_classical": True,
    "weight_classical": 1.0,
    "if_classical_independent": True,
    "col_age_name": "star_age",
    "if_seismic": True,
    "weight_seismic": 1.0,
    "if_reduce_seis_chi2": True,
    "col_mode_freq": "mode_freq",
    "col_mode_l": "mode_l",
    "col_mode_inertia": "mode_inertia",
    "col_mode_n": "mode_n",
    "col_acoustic_cutoff": "acoustic_cutoff",
    "if_correct_surface": True,
    "surface_correction_formula": "cubic",
    "require_negative_surface_correction": True,
    "require_absolute_surface_correction_increase_with_nu": True,
    "if_add_model_error": True,
    "add_model_error_method": 3,
    "rescale_percentile": 10,
    "col_model_error": "mod_e_freq",
    "if_regularize": False,
    "weight_reg": 1.0,
    "Nreg": 0,
    "if_reduce_seis_reg_chi2": True,
}
