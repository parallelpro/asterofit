import copy
import gc
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from helpers import (
    TARGET,
    make_params,
    make_track,
    read_models,
    read_models_skipping_1,
    write_stars,
)

import asterofit
from asterofit.config import read_toml
from asterofit.params import RENAMED, translate
from asterofit.summary import model_weights, quantile

TRACKS = [100, 0, 1, 2, 3]


@pytest.fixture(autouse=True)
def tables(tmp_path):
    write_stars(tmp_path)


def run(folder, reader=read_models, tracks=TRACKS, **changes):
    grid = asterofit.grid(reader, tracks, make_params(folder, **changes))
    grid.run()
    return grid


def assert_same_results(a, b):
    for x, y in zip(a.star_results, b.star_results, strict=True):
        assert x.keys() == y.keys()
        for name in x:
            np.testing.assert_array_equal(x[name], y[name])


def test_true_model_is_the_best(tmp_path):
    grid = run(tmp_path)
    assert grid.starIDs.tolist() == ["1001", "1002", "1003", "1004"]
    for columns in grid.star_results[:3]:
        assert columns["star_mass"][np.argmin(columns["chi2"])] == pytest.approx(1.06)
    assert len(grid.star_results[3]["chi2"]) == 0  # no observed modes


@pytest.mark.parametrize("changes", [
    {"workers": 2},
    {"workers": 2, "executor_class": ThreadPoolExecutor},
    {"workers": 9, "executor_class": ThreadPoolExecutor}])
def test_parallel_equals_serial(tmp_path, changes):
    assert_same_results(run(tmp_path), run(tmp_path, **changes))


def test_order_of_the_mode_table_does_not_matter(tmp_path):
    by_degree = run(tmp_path)
    write_stars(tmp_path, sort_modes_by="fc")
    degrees = pd.read_csv(tmp_path / "modes.csv").query("KIC == 1001")["l"]
    assert not degrees.is_monotonic_increasing  # or this would test nothing
    assert_same_results(by_degree, run(tmp_path))


def test_skipped_tracks(tmp_path):
    skipped = run(tmp_path, read_models_skipping_1)
    assert_same_results(skipped, run(tmp_path, tracks=[t for t in TRACKS if t != 1]))
    assert len(run(tmp_path, read_models_skipping_1, tracks=[1]).star_results[0]["chi2"]) == 0


@pytest.mark.parametrize("changes", [{"use_seismic": False}, {"use_classical": False}])
def test_one_kind_of_constraint(tmp_path, changes):
    grid = run(tmp_path, **changes)
    assert len(grid.star_results[0]["chi2"]) > 0


def test_params_are_not_modified(tmp_path):
    params = make_params(tmp_path)
    before = copy.deepcopy(params)
    asterofit.grid(read_models, TRACKS, params)
    assert params == before


@pytest.mark.parametrize("nthread", [1, 2])
def test_output_files(tmp_path, nthread):
    # no trailing slash, and a parent folder that does not exist
    output = tmp_path / "a" / "b"
    log = output / "1001" / "log.txt"
    log.parent.mkdir(parents=True)
    log.write_text("from an earlier, failed run")
    grid = run(tmp_path, tracks=[100] * 4, workers=nthread, output_dir=str(output), save_summary=True,
               save_models=True, surface_method="cubic", model_error_method="add", use_age_prior=True)

    assert sorted(p.name for p in output.iterdir()) == ["1001", "1002", "1003", "1004", "summary.csv"]
    assert sorted(p.name for p in log.parent.iterdir()) == [
        "constraints.png", "data.h5", "echelle.png", "posterior.png", "summary.txt"]
    assert [p.name for p in (output / "1004").iterdir()] == ["log.txt"]

    with h5py.File(log.parent / "data.h5") as file:
        assert set(file) == set(grid.star_results[0])
        assert np.all(file["prior"][:] > 0)
        np.testing.assert_array_equal(file["mod_freq_sc"], grid.star_results[0]["mod_freq_sc"])
    names = ["star_age", "star_mass", "Teff", "luminosity", "Dnu_freq", "eps", "Dnu_freq_sc", "eps_sc",
             "surf_a3", "surf_corr_at_numax"]
    table = pd.read_csv(log.parent / "summary.txt", sep=r"\s+", index_col="parameter")
    assert table.index.tolist() == [*names, "chi2"]
    ends = ["median", "err", "minus", "plus", "best"]
    assert table.columns.tolist() == [prefix + end for prefix in ("", "classical_", "seismic_") for end in ends]
    assert table.dtypes.eq(float).all()
    columns = grid.star_results[0]
    for prefix, chi2 in (("", "chi2"), ("classical_", "chi2_classical"), ("seismic_", "chi2_seismic")):
        assert table.loc["chi2", prefix + "best"] == pytest.approx(columns[chi2].min(), rel=1e-5)
        low, median, high = quantile(columns["star_age"], [0.16, 0.5, 0.84], model_weights(columns, chi2))
        expected = [median, (high - low) / 2, median - low, high - median, columns["star_age"][columns[chi2].argmin()]]
        assert table.loc["star_age", [prefix + end for end in ends]].tolist() == pytest.approx(expected, rel=0.01)

    summary = pd.read_csv(output / "summary.csv", index_col="KIC")
    assert summary.index.tolist() == [1001, 1002, 1003, 1004]
    first = summary.loc[1001]
    for name in names:  # both files have the same digits
        assert first[[name, *(f"{name}_{end}" for end in ends[1:])]].tolist() == table.loc[name, ends].tolist()
    assert summary.loc[1004, "flag"] == "too_few_models" and np.isnan(summary.loc[1004, "star_age"])


def read_numbered_models(track):
    table = make_track(track)
    table["track number"], table["profile"] = track, np.arange(len(table)) + 0.0
    return table


@pytest.mark.parametrize("changes", [
    {"identifiers": ["track number", "profile"]},
    {"identifiers": ["profile"], "track_id_column": "track number",
     "parameters": ["track number", "profile", "star_age", "star_mass", "Teff", "luminosity"]}])
def test_only_the_best_model_is_given_for_identifiers(tmp_path, changes):
    grid = run(tmp_path, read_numbered_models, save_summary=True, **changes)
    table = pd.read_csv(tmp_path / "output" / "1001" / "summary.txt", sep=r"\s+", index_col="parameter")
    assert table.index.tolist() == [
        "star_age", "star_mass", "Teff", "luminosity", "Dnu_freq", "eps", "track_number", "profile", "chi2"]
    assert table.loc["track_number", "best"] == 100 and table.loc["profile", "best"] == TARGET
    assert table.loc["track_number", ["median", "err", "minus", "plus"]].isna().all()
    best = grid.star_results[0]["chi2"].argmin()
    assert grid.star_results[0]["track number"][best] == 100

    summary = pd.read_csv(tmp_path / "output" / "summary.csv", dtype=str)
    assert summary.loc[0, ["track number_best", "profile_best"]].tolist() == ["100", str(TARGET)]  # not 100.0
    assert not {"track number", "track number_err", "profile"} & set(summary)


@pytest.mark.parametrize("changes", [{"use_seismic": False}, {"use_classical": False}])
def test_summary_with_one_kind_of_constraint(tmp_path, changes):
    run(tmp_path, save_summary=True, **changes)
    table = pd.read_csv(tmp_path / "output" / "1001" / "summary.txt", sep=r"\s+", index_col="parameter")
    assert table.columns.tolist() == ["median", "err", "minus", "plus", "best"]


@pytest.mark.parametrize("changes, error, match", [
    ({"star_id_column": None}, ValueError, "star_id_column"),
    ({"use_seismic": False, "use_classical": False}, ValueError, "at least one"),
    ({"modes_file": None}, ValueError, "modes_file"),
    ({"surface_method": "x"}, ValueError, "must be one of"),
    ({"surface_method": "prescribed"}, ValueError, "prescription"),
    ({"save_summary": True, "corner": ["radius"]}, ValueError, "radius"),
    ({"parameters": ["eps"], "corner": ["eps"]}, ValueError, "reserved"),
    ({"identifiers": ["eps"]}, ValueError, "reserved"),
    ({"observables": ["Teff", "logg"]}, ValueError, "logg"),
    ({"save_summary": "false"}, ValueError, "without quotes"),
    ({"model_error_method": "add", "star_model_error_column": "nope"}, ValueError, "nope")])
def test_configuration_errors_are_raised_before_scanning(tmp_path, changes, error, match):
    with pytest.raises(error, match=match):
        asterofit.grid(read_models, TRACKS, make_params(tmp_path, **changes))


def test_unknown_parameters_are_reported(tmp_path):
    with pytest.warns(UserWarning, match="if_sesmic"):
        asterofit.grid(read_models, TRACKS, make_params(tmp_path, if_sesmic=True))


def test_old_template_still_works():
    with pytest.warns(FutureWarning, match="Nthread -> workers"):
        config = asterofit.Config.from_params(asterofit.user_setup_params | {"Nthread": 3})
    assert config.workers == 3
    assert config.model_error_method == "scale" and config.surface_method == "cubic"


def test_old_option_names(tmp_path):
    new = make_params(tmp_path)
    current = {new_name: old for old, new_name in RENAMED.items()}
    merged = ("surface_method", "model_error_method")
    old = {current.get(name, name): value for name, value in new.items() if name not in merged}
    old |= {"if_correct_surface": False, "if_add_model_error": False, "if_classical_independent": True}
    with pytest.warns(FutureWarning):
        assert asterofit.Config.from_params(old) == asterofit.Config.from_params(new)
    assert set(RENAMED.values()) <= {f.name for f in fields(asterofit.Config)}


@pytest.mark.filterwarnings("ignore:options were renamed")
@pytest.mark.parametrize("old, new", [
    ({"if_correct_surface": True}, {"surface_method": "cubic"}),
    ({"surface_correction_formula": "combined"}, {"surface_method": "combined"}),
    ({"if_correct_surface": False, "surface_correction_formula": "combined"}, {"surface_method": "none"}),
    ({"if_add_model_error": False, "add_model_error_method": 3}, {"model_error_method": "none"}),
    ({"add_model_error_method": 1}, {"model_error_method": "percentile"}),
    ({"if_classical_independent": False}, {"use_covariances": True}),
    ({"if_regularize": False, "Nreg": 0}, {})])
def test_old_options_that_were_merged(old, new):
    assert translate(old) == new


def test_contradicting_old_options_are_errors():
    with pytest.raises(ValueError, match="workers"):
        translate({"Nthread": 1, "workers": 2})
    with pytest.raises(ValueError, match="without quotes"):
        translate({"if_correct_surface": "false"})
    with pytest.raises(NotImplementedError):
        translate({"if_regularize": True})


@pytest.mark.filterwarnings("ignore:options were renamed")
def test_changes_replace_options_of_a_file_under_either_name(tmp_path):
    path = tmp_path / "run.toml"
    params = {name: value for name, value in make_params(tmp_path).items() if name != "surface_method"}
    lines = [f"{name} = {json.dumps(value)}" for name, value in params.items()]
    path.write_text("\n".join([*lines, "Nthread = 2", 'surface_correction_formula = "combined"']))
    config = asterofit.Config.from_toml(path, workers=5, surface_method="none")
    assert (config.workers, config.surface_method) == (5, "none")
    assert asterofit.Config.from_toml(path, if_correct_surface=False).surface_method == "none"
    assert asterofit.Config.from_toml(path).surface_method == "combined"
    path.write_text("\n".join([*lines, "workers = 2"]))
    assert asterofit.Config.from_toml(path, Nthread=5).workers == 5


def test_defaults_file_documents_every_option(tmp_path):
    text = (Path(asterofit.__file__).parent / "defaults.toml").read_text()
    path = tmp_path / "all.toml"
    path.write_text(re.sub(r"^# (\w+ = )", r"\1", text, flags=re.MULTILINE))
    documented = read_toml(path)
    assert documented.keys() == {f.name for f in fields(asterofit.Config)} - {"executor_class"}
    asterofit.Config.from_params(documented)  # the example values are valid too


def test_toml_file(tmp_path):
    params = make_params(tmp_path)
    lines = [f"{name} = {json.dumps(value)}" for name, value in params.items()]
    path = tmp_path / "run.toml"
    path.write_text("\n".join([*lines[:5], "[any_section]", *lines[5:]]))
    from_file = asterofit.grid(read_models, TRACKS, path)
    assert from_file.config == asterofit.Config.from_params(params)
    assert asterofit.Config.from_toml(path, workers=3).workers == 3

    path.write_text("workers = 1\n[computing]\nworkers = 2")
    with pytest.raises(ValueError, match="more than once.*workers"):
        read_toml(path)


@pytest.mark.parametrize("nthread", [1, 2])
@pytest.mark.parametrize("limit", [0, 5e-6])  # GB: move every track to file, or some of them
def test_results_do_not_depend_on_the_memory_limit(tmp_path, nthread, limit):
    changes = {"surface_method": "cubic", "use_age_prior": True, "workers": nthread}
    in_memory = run(tmp_path, **changes)
    assert list((tmp_path / "output").glob(".scan-*")) == []
    limited = run(tmp_path, model_memory_gb=limit, **changes)
    assert len(list((tmp_path / "output").glob(".scan-*/*"))) > 0  # or this would test nothing
    assert_same_results(in_memory, limited)
    del limited
    gc.collect()
    assert list((tmp_path / "output").glob(".scan-*")) == []


def test_star_results_behave_like_a_list(tmp_path):
    results = run(tmp_path).star_results
    assert len(results) == len(list(results)) == len(results[:]) == 4
    assert np.array_equal(results[-4]["chi2"], results[0]["chi2"])
    with pytest.raises(IndexError):
        results[4]


def test_stars_that_cannot_be_matched_are_named(tmp_path, caplog):
    asterofit.grid(read_models, TRACKS, make_params(tmp_path))
    assert "1004" in caplog.text and "1001" not in caplog.text
