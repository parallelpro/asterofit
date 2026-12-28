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
STARS = [10000207, 9936015, 3527032, 5525400, 11204531,
         7596701, 11564401, 10417364, 8172679, 11287012]  # KIC numbers


def read_models(filepath):
    tracks = Table(np.load(filepath, allow_pickle=True))
    # the column in the files is sqrt(M R^3), which is not a density
    tracks["density"] = tracks["star_mass"] / tracks["radius"] ** 3
    return tracks


def read_sample():
    """Read the stars to model, and their modes."""
    folder = ROOT / "test_samples"
    stars, modes = pd.read_csv(folder / "samples_rg.csv"), pd.read_csv(folder / "modes_rg.csv")
    stars = stars.set_index("KIC", drop=False).loc[STARS]
    stars["mod_e_freq"] = 0.1775 * (stars["numax"] / 3090) ** 0.4026
    return stars, modes[modes["KIC"].isin(STARS) & modes["l"].isin([0, 2])]


def main():
    inputs = ROOT / "inputs"
    inputs.mkdir(exist_ok=True)
    path_stars = inputs / "samples_demo.csv"
    path_modes = inputs / "modes_demo.csv"
    stars, modes = read_sample()
    stars.to_csv(path_stars, index=False)
    modes.to_csv(path_modes, index=False)

    tracks = sorted((ROOT / "test_models" / "calibrated").glob("*.npy"))

    config = Config.from_toml(
        Path(__file__).with_name("demo.toml"),
        stars_file=path_stars,
        modes_file=path_modes,
        output_dir=ROOT / "demo_results",
    )
    grid(read_models, tracks, config).run()


if __name__ == "__main__":  # required by the worker processes
    main()
