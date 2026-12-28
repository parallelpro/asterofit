# Changelog

## Unreleased

- Options have new names, listed in `defaults.toml`. The old names still work, with a
  warning that gives the new ones. Pairs of a switch and a method became one option:
  `surface_method` and `model_error_method`, both with the choice `"none"`. The options of
  the regularization, which was never implemented, are gone.
- New figures in the style of soloist: `posterior.png`, `echelle.png` and
  `constraints.png` instead of `corner_prob*.png` and `echelle_top10_prob_seismic.png`.
  The package `corner` is no longer needed.
- Labels and units in the figures can be set in the new section `[labels]` of the options,
  for tracks with other columns or units than those of MESA.
- `summary.csv` has the results of all stars, with flags for doubtful ones.
- `summary.txt` replaces `summary_prob*.txt` and `summary_best.txt`. It has one row per
  parameter, with the median, its errors (`err`, `minus`, `plus`) and the best model.
- Only the best model is given for columns that say which model it is, such as the number of
  a track. They are listed in the new option `identifiers`.
- `data.h5` also has the observables. A "/" in a column name becomes "_" there.
- `use_age_prior` weights each model by the time it stands for on its track, which is a
  prior uniform in age. It is off by default. Tables holding several tracks also need
  `track_id_column`. The weight is saved as the column `prior` in `data.h5`.
- `interpolated_models` adds models between those of each track, for grids in which the
  frequencies change by more from one model to the next than their errors. It is off by
  default. `n_effective` then counts tracks. The number of the track is saved as the column
  `track` in `data.h5`, and the weight of each model as `prior`. For p modes only.
- `surface_method = "marginalized"` integrates the likelihood over an unknown offset of
  each mode instead of correcting the frequencies (Kallinger 2026, MNRAS 548, stag736).
  Eq. 17 of the paper has a sign error, which is not reproduced here.
- `surface_method = "ratios"` compares ratios of small to large separations, with their
  covariances (Roxburgh & Vorontsov 2003, 2013; Roxburgh 2018). `surface_method =
  "epsilon"` compares the phases epsilon after removing a smooth function of frequency
  common to all degrees (Roxburgh 2016). In both the surface effect cancels. Models are
  interpolated to the observed frequencies, and the lowest l=0 mode is also compared
  directly, to constrain the mean density (`surface_lowest_modes`). Both are for p modes.
- `results.py` was missing from the repository, so that a fresh clone did not work.

## 0.2.0

A rewrite. `grid(read_models, tracks, params).run()`, the parameter names and the
output files are unchanged. The package moved from `asterofit/src/` to
`src/asterofit/`: **run `pip install -e .` again after updating**. Imports from
`asterofit.src.*` no longer work; use the names exported by `asterofit`.

### New

- Options can be read from a TOML file: `grid(read_models, tracks, "run.toml")`. Every
  option is documented in `src/asterofit/defaults.toml`, which also sets the defaults.
  Dicts still work, and so does `user_setup_params`. Careful when moving from that
  template to a file: some of its values are not the defaults (see `params.py`).
- Memory use no longer grows with the number of stars times the size of the grid: see
  `max_results_memory_gb`, and "Memory" in the README.

### Changes to results

- Quantiles in `summary_prob*.txt` count every model. Before, the weight of the
  model with the largest value of a parameter was dropped, which mattered (or gave
  NaN) if that model was among the most probable. Quantiles are now always the
  value of a model, without interpolation towards improbable neighbours.
- Observed and model modes are always matched in the same order. Before,
  neighbouring modes could be swapped in models far from the observed frequencies,
  which inflated their chi2.
- `require_negative_surface_correction` and
  `require_absolute_surface_correction_increase_with_nu` compare each mode before
  and after its own correction. Before, valid models were discarded if an observed
  mode was matched to another model mode after the correction.
- `surf_corr_at_numax` and `surf_corr_at_1p1_numax` are interpolated over radial
  modes only. Before, they were interpolated over an unsorted list of all modes.
- `add_model_error_method` 1 adds the rms frequency difference in quadrature.
  Before, it added the square of the mean squared difference.
- `surface_correction_formula` 'kjeldsen' works; it always gave NaN before. It is now
  the power law in frequency of Kjeldsen et al. (2008), without mode inertia.
- The model Dnu and epsilon are fitted with modes weighted by the Gaussian power
  envelope. Before, `np.polyfit` squared these weights, which made the envelope
  narrower by a factor 1.4. This also moves the cut on Dnu (within 15% of the
  observed value) a little.

### Fixed crashes

- `read_models` returning None in a seismic run
- `if_classical_independent` not being set
- plotting echelle diagrams with Matplotlib 3.11
- a corner-plot parameter without finite values
- a surface correction that the observed modes do not constrain
- a star without modes in a run without classical constraints
- `filepath_output` with missing parent folders; a missing trailing slash also put
  results in the wrong place
- `corner` and `h5py` missing from the dependencies

### Other changes

- The scan works on arrays of models instead of one model at a time, and tracks are
  spread evenly over all workers.
- Configuration errors are raised before the scan, and unknown parameters are
  reported. `if_regularize=True`, which never worked, is rejected.
- Stars that no model can match (a missing observable, or fewer than 3 radial modes)
  are named in a warning.
- `astropy` is no longer required, and `params` is no longer modified.
- `star_results[istar]` is a dict of arrays, assembled when it is asked for.
- Python 3.11 or later is required.
