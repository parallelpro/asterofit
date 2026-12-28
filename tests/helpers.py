"""Synthetic tracks and stars shared by the tests."""

import numpy as np
import pandas as pd
from astropy.table import Table

DEGREES = np.repeat([0, 1, 2], 5)
ORDERS = np.tile(np.arange(16, 21), 3)
TARGET = 2  # the model of track 100 that the synthetic stars are copies of


def object_column(arrays):
    column = np.empty(len(arrays), dtype=object)
    column[:] = arrays
    return column


def make_track(seed, n_model=6):
    """A track of models with differing numbers of l = 0, 1, 2 modes."""
    rng = np.random.default_rng(seed)
    modes = {"mode_freq": [], "mode_l": [], "mode_n": [], "mode_inertia": []}
    for i in range(n_model):
        l, n = DEGREES[: 15 - i % 3], ORDERS[: 15 - i % 3]
        modes["mode_freq"].append(1200 + 15 * i + n * (58 + i / 2) + 6.5 * l + rng.normal(0, 0.05, len(l)))
        modes["mode_l"].append(l)
        modes["mode_n"].append(n)
        modes["mode_inertia"].append(rng.uniform(0.5, 2.0, len(l)))
    return Table({
        "Teff": 5700 + rng.normal(0, 80, n_model),
        "FeH": rng.normal(0, 0.1, n_model),
        "luminosity": 1 + rng.normal(0, 0.1, n_model),
        "star_age": np.linspace(1e9, 5e9, n_model),
        "star_mass": np.linspace(0.9, 1.3, n_model),
        "acoustic_cutoff": 4500 + rng.normal(0, 100, n_model),
        "numax": np.full(n_model, 2300.0),
        **{name: object_column(arrays) for name, arrays in modes.items()},
    })


def read_models(track):
    """At module level so that worker processes can import it."""
    return make_track(track)


def read_models_skipping_1(track):
    return None if track == 1 else make_track(track)


def write_stars(folder, sort_modes_by="l"):
    """Write tables for four stars observed in l=012, l=02, l=01, and not at all."""
    truth = make_track(100)
    freq, l = truth["mode_freq"][TARGET], truth["mode_l"][TARGET]
    dnu = 58 + TARGET / 2
    star = {name: float(truth[name][TARGET]) for name in ("Teff", "FeH", "luminosity")}
    star |= {"e_Teff": 50.0, "e_FeH": 0.05, "e_luminosity": 0.05, "mod_e_freq": 0.1,
             "Dnu": dnu, "numax": 1200 + 15 * TARGET + 18.5 * dnu}
    star |= {"c_Teff_Teff": 50.0**2, "c_FeH_FeH": 0.05**2, "c_luminosity_luminosity": 0.05**2,
             "c_Teff_FeH": 0.0, "c_FeH_luminosity": 0.0, "c_luminosity_Teff": 0.0}
    pd.DataFrame([{"KIC": kic, **star} for kic in (1001, 1002, 1003, 1004)]).to_csv(
        folder / "samples.csv", index=False)
    modes = [{"KIC": kic, "l": li, "fc": fi, "e_fc": 0.05 + 0.01 * li}
             for kic, observed in ((1001, (0, 1, 2)), (1002, (0, 2)), (1003, (0, 1)))
             for li, fi in zip(l, freq) if li in observed]
    pd.DataFrame(modes).sort_values(["KIC", sort_modes_by], kind="stable").to_csv(
        folder / "modes.csv", index=False)


def make_params(folder, **changes):
    return {
        "observables": ["Teff", "FeH", "luminosity"],
        "estimators": ["star_age", "star_mass", "Teff", "luminosity"],
        "estimators_to_plot": ["star_age", "star_mass"],
        "filepath_stellar_params": str(folder / "samples.csv"),
        "filepath_stellar_freqs": str(folder / "modes.csv"),
        "col_starIDs": "KIC",
        "col_mode_n": "mode_n",
        "filepath_output": str(folder / "output"),
        "if_plot": False,
        "if_data": False,
        "if_seismic": True,
        "if_correct_surface": False,
        "if_add_model_error": False,
        **changes,
    }
