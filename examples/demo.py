"""Model ten red giants with a grid of evolutionary tracks.

Needs the (untracked) folders test_samples/ and test_models/ in the repository root,
and `pip install -e ".[demo]"`. The options are in demo.toml. Run with `python examples/demo.py`.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table

from asterofit import Config, grid

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = "rg"  # "rg": red giants, "ms": main sequence
NSTAR = 10  # stars per batch
BATCH = 0


def read_models(filepath):
    return Table(np.load(filepath, allow_pickle=True))


def read_sample():
    """Select the stars to model, and their modes."""
    folder = ROOT / "test_samples"
    if SAMPLE == "ms":
        stars, modes = pd.read_excel(folder / "samples.xlsx"), pd.read_excel(folder / "modes.xlsx")
        degrees = [0, 1, 2]
    else:
        stars, modes = pd.read_csv(folder / "samples_rg.csv"), pd.read_csv(folder / "modes_rg.csv")
        degrees = [0, 2]

    done = np.loadtxt(ROOT / "exists.txt", dtype=int)
    use = (np.isfinite(stars["Dnu"]) & np.isfinite(stars["luminosity"])
           & stars["[M/H]"].between(-0.7, 0, inclusive="neither")
           & (stars["numax"] < 230) & ~stars["KIC"].isin(done))
    stars = stars[use].sort_values("[M/H]").iloc[BATCH * NSTAR : (BATCH + 1) * NSTAR].copy()
    stars["mod_e_freq"] = 0.1775 * (stars["numax"] / 3090) ** 0.4026
    return stars, modes[modes["KIC"].isin(stars["KIC"]) & modes["l"].isin(degrees)]


def main():
    inputs = ROOT / "inputs"
    inputs.mkdir(exist_ok=True)
    path_stars = inputs / f"samples_demo_{SAMPLE}_{BATCH}.csv"
    path_modes = inputs / f"modes_demo_{SAMPLE}_{BATCH}.csv"
    stars, modes = read_sample()
    stars.to_csv(path_stars, index=False)
    modes.to_csv(path_modes, index=False)

    tracks = sorted((ROOT / "test_models" / "calibrated").glob("*.npy"))

    config = Config.from_toml(
        Path(__file__).with_name("demo.toml"),
        filepath_stellar_params=path_stars,
        filepath_stellar_freqs=path_modes,
        filepath_output=ROOT / "demo_results",
    )
    grid(read_models, tracks, config).run()


if __name__ == "__main__":  # required by the worker processes
    main()
