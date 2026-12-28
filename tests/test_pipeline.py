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
from helpers import make_params, read_models, read_models_skipping_1, write_stars

import asterofit
from asterofit.config import read_toml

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
    {"Nthread": 2},
    {"Nthread": 2, "executor_class": ThreadPoolExecutor},
    {"Nthread": 9, "executor_class": ThreadPoolExecutor}])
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


@pytest.mark.parametrize("changes", [{"if_seismic": False}, {"if_classical": False}])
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
    grid = run(tmp_path, tracks=[100] * 4, Nthread=nthread, filepath_output=str(output), if_plot=True,
               if_data=True, if_correct_surface=True, if_add_model_error=True)

    assert sorted(p.name for p in output.iterdir()) == ["1001", "1002", "1003", "1004"]
    assert sorted(p.name for p in log.parent.iterdir()) == [
        "corner_prob.png", "corner_prob_classical.png", "corner_prob_seismic.png", "data.h5",
        "echelle_top10_prob_seismic.png", "summary_best.txt", "summary_prob.txt",
        "summary_prob_classical.txt", "summary_prob_seismic.txt"]
    assert [p.name for p in (output / "1004").iterdir()] == ["log.txt"]

    with h5py.File(log.parent / "data.h5") as file:
        assert set(file) == set(grid.star_results[0])
        np.testing.assert_array_equal(file["mod_freq_sc"], grid.star_results[0]["mod_freq_sc"])
    names = ["star_age", "star_mass", "Teff", "luminosity", "Dnu_freq", "eps", "Dnu_freq_sc", "eps_sc",
             "surf_a3", "surf_corr_at_numax"]
    quantiles = pd.read_csv(log.parent / "summary_prob.txt")
    assert list(quantiles) == names and len(quantiles) == 3
    best = pd.read_csv(log.parent / "summary_best.txt")
    assert list(best) == ["best_model_by", "chi2", *names]
    assert best["best_model_by"].tolist() == ["chi2", "chi2_classical", "chi2_seismic"]
    assert best["chi2"][0] == pytest.approx(grid.star_results[0]["chi2"].min())


@pytest.mark.parametrize("changes, error, match", [
    ({"col_starIDs": None}, ValueError, "col_starIDs"),
    ({"if_seismic": False, "if_classical": False}, ValueError, "at least one"),
    ({"if_regularize": True}, NotImplementedError, "if_regularize"),
    ({"filepath_stellar_freqs": None}, ValueError, "filepath_stellar_freqs"),
    ({"if_correct_surface": True, "surface_correction_formula": "x"}, ValueError, "must be one of"),
    ({"if_correct_surface": True, "surface_correction_formula": "prescribed"}, ValueError, "prescription"),
    ({"if_plot": True, "estimators_to_plot": ["radius"]}, ValueError, "radius"),
    ({"estimators": ["eps"], "estimators_to_plot": ["eps"]}, ValueError, "reserved"),
    ({"observables": ["Teff", "logg"]}, ValueError, "logg"),
    ({"if_plot": "false"}, ValueError, "without quotes"),
    ({"if_add_model_error": True, "col_model_error": "nope"}, ValueError, "nope")])
def test_configuration_errors_are_raised_before_scanning(tmp_path, changes, error, match):
    with pytest.raises(error, match=match):
        asterofit.grid(read_models, TRACKS, make_params(tmp_path, **changes))


def test_unknown_parameters_are_reported(tmp_path):
    with pytest.warns(UserWarning, match="if_sesmic"):
        asterofit.grid(read_models, TRACKS, make_params(tmp_path, if_sesmic=True))


def test_old_template_still_works():
    config = asterofit.Config.from_params(asterofit.user_setup_params)
    assert config.add_model_error_method == 3 and config.surface_correction_formula == "cubic"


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
    assert asterofit.Config.from_toml(path, Nthread=3).Nthread == 3

    path.write_text("Nthread = 1\n[computing]\nNthread = 2")
    with pytest.raises(ValueError, match="more than once.*Nthread"):
        read_toml(path)


@pytest.mark.parametrize("nthread", [1, 2])
@pytest.mark.parametrize("limit", [0, 5e-6])  # GB: move every track to file, or some of them
def test_results_do_not_depend_on_the_memory_limit(tmp_path, nthread, limit):
    changes = {"if_correct_surface": True, "Nthread": nthread}
    in_memory = run(tmp_path, **changes)
    assert list((tmp_path / "output").glob(".scan-*")) == []
    limited = run(tmp_path, max_results_memory_gb=limit, **changes)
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
