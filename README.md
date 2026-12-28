# asterofit

An asteroseismic grid modelling toolkit. `asterofit` estimates stellar
parameters (age, mass, radius, ...) by comparing a grid of stellar evolutionary
tracks against observed classical constraints (Teff, [Fe/H], luminosity, ...)
and/or seismic constraints (individual oscillation mode frequencies, Dnu), for
one or more stars at once.

## Installation

Requires Python 3.11 or later.

```bash
git clone https://github.com/parallelpro/asterofit.git
cd asterofit
pip install -e .
```

## Usage

Put the options in a file, e.g. `run.toml`:

```toml
stars_file = "samples.csv"
star_id_column = "KIC"
observables = ["Teff", "FeH", "luminosity"]
parameters = ["star_age", "star_mass", "radius"]
corner = ["star_age", "star_mass"]
output_dir = "results/"
workers = 8
```

All options, with explanations and default values, are in
[`src/asterofit/defaults.toml`](src/asterofit/defaults.toml).

```python
from asterofit import grid

def read_models(path):
    """Return one track as a table: one row per model, indexed by column name.
    Mode columns hold one array per model. Return None to skip a track."""

if __name__ == "__main__":  # required if workers > 1
    g = grid(read_models, tracks, "run.toml")   # tracks: a list of file paths
    g.run()
    g.star_results[0]["star_mass"]              # models kept for the first star
```

The figures assume the column names and units of MESA, e.g. `star_age` in years. If your
tracks have others, say so in the same file; everything else about the fit stays the same:

```toml
[labels]
star_age = 'age (Gyr)'                                 # already in Gyr in the tracks
Tc = { label = '$T_{\rm c}$ (MK)', factor = 1e-6 }     # in K in the tracks
```

To change options from Python, use `Config.from_toml("run.toml", workers=1)` in place of
the file name. A plain dict of options works too.

The names of the options changed after version 0.2. The old ones still work, with a
warning that gives the new ones.

See `examples/demo.py` for a complete example.

## How it works

1. **Scan** (`scan.py`): every model of every track is scored against every star. Models can
   be added between those of a track by interpolation (`tables.py`), see
   `interpolated_models` in the options.
   A model is kept if its classical chi2 is below 16 and, for seismic runs, if
   its modes can be matched to the observed ones and give a Dnu within 15% of the
   observed value. Model frequencies can be corrected for the surface effect
   (`surface.py`).
2. **Chi2** (`chi2.py`): the seismic chi2 of the kept models is computed, including
   an optional systematic error of the models, and added to the classical chi2. It can
   be marginalized over the surface effect instead of correcting for it (`marginal.py`),
   or compare quantities in which the surface effect cancels: ratios of separations, or
   the phases epsilon (`phases.py`). See `surface_method` in the options.
3. **Output** (`output.py`): `summary.csv` has the results of all stars, and each star
   gets a folder in `output_dir`.

| File | Content |
| --- | --- |
| `summary.csv` | one row per star, for every parameter `X`: the median `X`, its errors `X_err`, `X_minus` and `X_plus`, and the best model `X_best`; also chi2 of the best model, numbers of models, and `flag` |
| `<star>/summary.txt` | the same for one star, with one row per parameter, and also the results of the classical and seismic constraints alone |
| `<star>/posterior.png` | corner plot: all constraints, and the classical and seismic ones alone |
| `<star>/echelle.png` | echelle diagram, and model minus observed frequency of every mode; also the ratios or epsilon, if they are compared instead |
| `<star>/constraints.png` | observed values with their posterior, and chi2 of the models against each parameter |
| `<star>/data.h5` | all columns of all kept models, including interpolated ones |
| `<star>/log.txt` | the reason, if there were too few models |

`minus` and `plus` are the distances from the median to the ends of the 68% interval (the 16
and 84% quantiles), and `err` is their average. Models are weighted by exp(-chi2/2), and by
the prior, if any. The best model is the one with the lowest chi2. For columns that say which
model it is (`identifiers`), only the best model is given. Numbers are rounded to three digits
of the smaller error; `data.h5` has them in full.

To read `summary.txt`:

```python
table = pd.read_csv("results/11564401/summary.txt", sep=r"\s+", index_col="parameter")
table.loc["star_mass", ["median", "err"]]
```

Read `flag` first; it is also at the top of every figure:

| Flag | Meaning |
| --- | --- |
| `few_effective_models` | fewer than 30 models carry the weight (`n_effective`): the grid is too coarse for this star, and the error bars are not reliable. With `interpolated_models`, tracks are counted instead, because models added to the same track are not independent |
| `poor_classical_fit` | the best model misses the observables by more than 3 sigma |
| `poor_seismic_fit` | the best model has a chi2 per mode (or per ratio) above 3 for some degree |
| `surface_wrong_sign` | the fitted surface correction raises the frequencies at numax, but the surface effect needs them lowered |
| `too_few_models` | there are no results, see `log.txt` |

The scan is split over `workers` processes. To use another backend, set
`executor_class` to any class with the `concurrent.futures.Executor` interface.

## Memory

- **Tracks**: each worker holds one track file at a time. If memory is short, split
  large files or lower `workers`.
- **Kept models**: up to `model_memory_gb` in total stays in memory during the
  scan. The rest goes to a temporary file in `output_dir`, which is deleted when
  the `grid` object is. Expect a peak of up to 5 times this value, because of the copies
  made when moving results between processes. With `interpolated_models`, there are more
  kept models, so more goes to the file, and `data.h5` is larger.
- **Output**: each worker then loads the kept models of one star at a time.

## Development

```bash
pip install -e ".[test]"
pytest
```

## Not implemented yet

- Priors other than the one uniform in age (`use_age_prior`): mass, distance, IMF, ...
- Separately weighted low-order modes
- Mixed mode surface correction
- Improved sampling
- Fitting several stars together (binaries, clusters)
- Extinction

## License

MIT License, see [LICENSE](LICENSE).
