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
observables = ["Teff", "FeH", "luminosity"]
estimators = ["star_age", "star_mass", "radius"]
estimators_to_plot = ["star_age", "star_mass"]
filepath_stellar_params = "samples.csv"
col_starIDs = "KIC"
filepath_output = "results/"
Nthread = 8
```

All options, with explanations and default values, are in
[`src/asterofit/defaults.toml`](src/asterofit/defaults.toml).

```python
from asterofit import grid

def read_models(path):
    """Return one track as a table: one row per model, indexed by column name.
    Mode columns hold one array per model. Return None to skip a track."""

if __name__ == "__main__":  # required if Nthread > 1
    g = grid(read_models, tracks, "run.toml")   # tracks: a list of file paths
    g.run()
    g.star_results[0]["star_mass"]              # models kept for the first star
```

To change options from Python, use `Config.from_toml("run.toml", Nthread=1)` in place of
the file name. A plain dict of options works too.

See `examples/demo.py` for a complete example.

## How it works

1. **Scan** (`scan.py`): every model of every track is scored against every star.
   A model is kept if its classical chi2 is below 16 and, for seismic runs, if
   its modes can be matched to the observed ones and give a Dnu within 15% of the
   observed value. Model frequencies can be corrected for the surface effect.
2. **Chi2** (`chi2.py`): the seismic chi2 of the kept models is computed, including
   an optional systematic error of the models, and added to the classical chi2.
3. **Output** (`output.py`): each star gets a folder in `filepath_output`.

| File | Content |
| --- | --- |
| `summary_prob.txt` | 16, 50 and 84% quantiles, weighted by exp(-chi2/2) |
| `summary_prob_classical.txt`, `summary_prob_seismic.txt` | the same, using one part of chi2 only |
| `summary_best.txt` | the models with the lowest chi2 |
| `corner_prob*.png`, `echelle_top10_prob_seismic.png` | plots |
| `data.h5` | all columns of all kept models |
| `log.txt` | the reason, if there were too few models |

The scan is split over `Nthread` worker processes. To use another backend, set
`executor_class` to any class with the `concurrent.futures.Executor` interface.

## Memory

- **Tracks**: each worker holds one track file at a time. If memory is short, split
  large files or lower `Nthread`.
- **Kept models**: up to `max_results_memory_gb` in total stays in memory during the
  scan. The rest goes to a temporary file in `filepath_output`, which is deleted when
  the `grid` object is. Expect a peak of up to 5 times this value, because of the copies
  made when moving results between processes.
- **Output**: each worker then loads the kept models of one star at a time.

## Development

```bash
pip install -e ".[test]"
pytest
```

## Not implemented yet

- Priors on age and mass, and customizable priors (distance, IMF, ...)
- Separately weighted low-order modes (`if_regularize`)
- Mixed mode surface correction
- Improved sampling
- Fitting several stars together (binaries, clusters)
- Extinction

## License

MIT License, see [LICENSE](LICENSE).
