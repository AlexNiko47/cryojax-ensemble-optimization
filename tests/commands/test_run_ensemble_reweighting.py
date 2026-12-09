"""Smoke tests for the `run_ensemble_reweighting` command.

This command needs no OpenMM: it only evaluates likelihoods and optimizes
weights, so it stays importable without the optional MD dependency.
"""

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from cryojax_eo.commands._run_ensemble_reweighting import add_args, main
from cryojax_eo.io import partial_likelihoods_filename

from .conftest import REMOVE, deep_update, run_command


def run_reweighting(tmp_path, config, *, name="config.yaml", **namespace):
    """Invoke the command, defaulting any flag not given to its CLI default.

    Taking the defaults from `add_args` rather than spelling them out keeps the
    tests working when a new flag is added, and exercises the same namespace the
    command line builds.
    """
    defaults = vars(
        add_args(argparse.ArgumentParser()).parse_args(["--config", "placeholder"])
    )
    defaults.pop("config")
    defaults.update(namespace)
    return run_command(main, tmp_path, config, name=name, **defaults)


@pytest.fixture
def base_config(distinct_pdb_copies, simulated_particle_stack, tmp_path):
    return {
        "path_to_structural_files": list(distinct_pdb_copies),
        "path_to_output_dir": str(tmp_path / "reweighting_output"),
        "atom_selection": "not element H",
        "loads_b_factors": False,
        "data_params": {
            "path_to_starfile": simulated_particle_stack["path_to_starfile"],
            "path_to_relion_project": simulated_particle_stack["path_to_relion_project"],
            "loads_envelope": False,
            "path_to_volumetric_mask": None,
            "data_sign": "light-on-dark",
        },
        "max_iter": 50,
        "tol": 1e-4,
        "n_images_in_parallel": 1,
        "max_volume_repr_resolution": None,
        "estimates_poses": False,
    }


def assert_weights_written(config, n_models):
    out_dir = config["path_to_output_dir"]
    weights_path = os.path.join(out_dir, "optimized_weights.yaml")
    assert os.path.exists(weights_path), f"{weights_path} was not written"
    with open(weights_path) as f:
        weights = yaml.safe_load(f)
    assert len(weights) == n_models
    assert sum(weights.values()) == pytest.approx(1.0)
    return weights


def test_all_options(
    base_config, tmp_path, sample_path_mrc_file, simulated_particle_stack
):
    """Every option this command accepts, set explicitly in one run."""
    config = deep_update(
        base_config,
        {
            "loads_b_factors": True,
            "data_params": {
                "loads_envelope": True,
                "path_to_volumetric_mask": sample_path_mrc_file,
                "data_sign": "dark-on-light",
            },
            "max_iter": 20,
            "tol": 1e-6,
            "n_images_in_parallel": 2,
            "max_volume_repr_resolution": 8.0,
        },
    )
    run_reweighting(tmp_path, config)
    assert_weights_written(config, n_models=3)

    matrix_path = os.path.join(config["path_to_output_dir"], "log_likelihood_matrix.npz")
    assert os.path.exists(matrix_path)
    with np.load(matrix_path) as matrix:
        assert len(matrix.files) == 3
        for key in matrix.files:
            assert matrix[key].shape == (simulated_particle_stack["number_of_images"],)


def test_minimal_options(base_config, tmp_path):
    """Every optional field left at its default."""
    config = deep_update(
        base_config,
        {
            "atom_selection": REMOVE,
            "loads_b_factors": REMOVE,
            "data_params": {
                "loads_envelope": REMOVE,
                "path_to_volumetric_mask": REMOVE,
                "data_sign": REMOVE,
            },
            "tol": REMOVE,
            "n_images_in_parallel": REMOVE,
            "max_volume_repr_resolution": REMOVE,
            "estimates_poses": REMOVE,
        },
    )
    run_reweighting(tmp_path, config)
    assert_weights_written(config, n_models=3)


def test_structural_files_from_mrc(base_config, tmp_path, sample_path_mrc_file):
    """A real-space voxel grid can be scored directly, with no atomic model."""
    config = deep_update(
        base_config, {"path_to_structural_files": [sample_path_mrc_file]}
    )
    run_reweighting(tmp_path, config)
    assert_weights_written(config, n_models=1)


def test_structural_files_mixed_formats(
    base_config, tmp_path, distinct_pdb_copies, sample_path_mrc_file
):
    config = deep_update(
        base_config,
        {"path_to_structural_files": [distinct_pdb_copies[0], sample_path_mrc_file]},
    )
    run_reweighting(tmp_path, config)
    assert_weights_written(config, n_models=2)


@pytest.mark.parametrize("data_sign", ["dark-on-light", "light-on-dark"])
def test_data_sign(base_config, tmp_path, data_sign):
    config = deep_update(base_config, {"data_params": {"data_sign": data_sign}})
    run_reweighting(tmp_path, config)
    assert_weights_written(config, n_models=3)


def test_loads_envelope(base_config, tmp_path):
    config = deep_update(base_config, {"data_params": {"loads_envelope": True}})
    run_reweighting(tmp_path, config)
    assert_weights_written(config, n_models=3)


def test_volumetric_mask(base_config, tmp_path, sample_path_mrc_file):
    config = deep_update(
        base_config, {"data_params": {"path_to_volumetric_mask": sample_path_mrc_file}}
    )
    run_reweighting(tmp_path, config)
    assert_weights_written(config, n_models=3)


def test_max_volume_repr_resolution(base_config, tmp_path):
    """A resolution cutoff low-pass filters the volume before scoring."""
    config = deep_update(base_config, {"max_volume_repr_resolution": 8.0})
    run_reweighting(tmp_path, config)
    assert_weights_written(config, n_models=3)


def test_n_images_in_parallel(base_config, tmp_path):
    config = deep_update(base_config, {"n_images_in_parallel": 2})
    run_reweighting(tmp_path, config)
    assert_weights_written(config, n_models=3)


def test_loads_b_factors(base_config, tmp_path):
    config = deep_update(base_config, {"loads_b_factors": True})
    run_reweighting(tmp_path, config)
    assert_weights_written(config, n_models=3)


def test_estimates_poses(
    base_config, tmp_path, distinct_pdb_copies, simulated_particle_stack
):
    """Pose search writes the estimated poses to a new starfile per structure."""
    config = deep_update(
        base_config,
        {
            "path_to_structural_files": distinct_pdb_copies[:1],
            "estimates_poses": True,
            "pose_search_params": {
                "n_rounds": 0,
                "initial_resolution": 1,
                "n_candidates": 2,
                "n_angles_in_parallel": 2,
                "shift_search_range_in_angstroms": 2.0,
            },
        },
    )
    run_reweighting(tmp_path, config)
    assert_weights_written(config, n_models=1)

    stem = Path(distinct_pdb_copies[0]).stem
    starfile = os.path.join(config["path_to_output_dir"], f"{stem}_starfile.star")
    assert os.path.exists(starfile), f"{starfile} was not written"


def test_estimates_poses_with_mask(
    base_config, tmp_path, distinct_pdb_copies, sample_path_mrc_file
):
    """The masked pose search falls back to the data mask, warns that the
    structures are assumed aligned to it, and writes the overlap plots."""
    config = deep_update(
        base_config,
        {
            "path_to_structural_files": distinct_pdb_copies[:1],
            "data_params": {"path_to_volumetric_mask": sample_path_mrc_file},
            "estimates_poses": True,
            "pose_search_params": {
                "n_rounds": 0,
                "initial_resolution": 1,
                "n_candidates": 2,
                "n_angles_in_parallel": 2,
                "shift_search_range_in_angstroms": 2.0,
                "uses_mask": True,
            },
        },
    )
    with pytest.warns(UserWarning, match="assumed to be aligned to the mask"):
        run_reweighting(tmp_path, config)
    assert_weights_written(config, n_models=1)

    stem = Path(distinct_pdb_copies[0]).stem
    plot = os.path.join(
        config["path_to_output_dir"], "diagnostics", f"{stem}_mask_overlap.png"
    )
    assert os.path.exists(plot), f"{plot} was not written"


def test_estimates_poses_with_mask_requires_a_mask(base_config, tmp_path):
    config = deep_update(
        base_config,
        {"estimates_poses": True, "pose_search_params": {"uses_mask": True}},
    )
    with pytest.raises(ValueError, match="no mask was given"):
        run_reweighting(tmp_path, config)


@pytest.mark.parametrize("explicit_path", [False, True])
def test_from_likelihoods(base_config, tmp_path, explicit_path):
    """`--from-likelihoods` re-optimizes without recomputing the likelihoods."""
    run_reweighting(tmp_path, base_config)
    first = assert_weights_written(base_config, n_models=3)

    matrix_path = os.path.join(
        base_config["path_to_output_dir"], "log_likelihood_matrix.npz"
    )
    from_likelihoods = matrix_path if explicit_path else True
    run_reweighting(
        tmp_path,
        base_config,
        name="config_rerun.yaml",
        from_likelihoods=from_likelihoods,
    )
    second = assert_weights_written(base_config, n_models=3)

    # Weight optimization is deterministic given the same likelihood matrix.
    assert second == pytest.approx(first)


def test_from_likelihoods_missing_file(base_config, tmp_path):
    with pytest.raises(FileNotFoundError, match="No pre-computed likelihoods found"):
        run_reweighting(tmp_path, base_config, from_likelihoods=True)


def _likelihood_matrix(config):
    """The image x structure log-likelihoods a run wrote, as one array."""
    path = os.path.join(config["path_to_output_dir"], "log_likelihood_matrix.npz")
    assert os.path.exists(path), f"{path} was not written"
    with np.load(path) as z:
        return np.stack([z[k] for k in sorted(z.files)], axis=1)


@pytest.mark.parametrize("metric", ["iso_gaussian_marg", "iso_gaussian_marg_in_mask"])
def test_likelihood_metric(base_config, tmp_path, metric):
    config = deep_update(base_config, {"likelihood_metric": metric})
    run_reweighting(tmp_path, config)
    assert_weights_written(config, n_models=3)


def test_likelihood_metrics_agree_without_a_mask(base_config, tmp_path):
    """Without a mask every weight is one, so the two metrics coincide.

    This is what makes `iso_gaussian_marg_in_mask` safe to add: it cannot change
    any result that was computed without a mask.
    """
    matrices = {}
    for metric in ("iso_gaussian_marg", "iso_gaussian_marg_in_mask"):
        config = deep_update(
            base_config,
            {
                "likelihood_metric": metric,
                "path_to_output_dir": str(tmp_path / f"unmasked_{metric}"),
            },
        )
        run_reweighting(tmp_path, config)
        matrices[metric] = _likelihood_matrix(config)

    np.testing.assert_allclose(
        matrices["iso_gaussian_marg"],
        matrices["iso_gaussian_marg_in_mask"],
        rtol=1e-5,
        atol=0.0,
    )


def test_likelihood_metrics_differ_with_a_mask(
    base_config, tmp_path, sample_path_mrc_file
):
    """With a mask they must differ.

    `iso_gaussian_marg` counts every pixel in the box as an observation and sums
    the residual over the box. `iso_gaussian_marg_in_mask` weights the fit and the
    residual by the projected mask and uses the total weight as the number of
    observations, so pixels outside the mask do not count.
    """
    matrices = {}
    for metric in ("iso_gaussian_marg", "iso_gaussian_marg_in_mask"):
        config = deep_update(
            base_config,
            {
                "likelihood_metric": metric,
                "path_to_output_dir": str(tmp_path / f"masked_{metric}"),
                "data_params": {"path_to_volumetric_mask": sample_path_mrc_file},
            },
        )
        run_reweighting(tmp_path, config)
        matrices[metric] = _likelihood_matrix(config)

    assert not np.allclose(
        matrices["iso_gaussian_marg"], matrices["iso_gaussian_marg_in_mask"]
    )


def test_structure_index_writes_a_partial(base_config, tmp_path, distinct_pdb_copies):
    """`--structure-index` evaluates one structure and optimizes no weights."""
    config = deep_update(
        base_config, {"path_to_output_dir": str(tmp_path / "partial_only")}
    )
    run_reweighting(tmp_path, config, structure_index=1)

    out_dir = config["path_to_output_dir"]
    stem = Path(distinct_pdb_copies[1]).stem
    partial = os.path.join(out_dir, partial_likelihoods_filename(1, stem))
    assert os.path.exists(partial), f"{partial} was not written"
    with np.load(partial) as z:
        assert z.files == [stem]

    assert not os.path.exists(os.path.join(out_dir, "optimized_weights.yaml"))
    assert not os.path.exists(os.path.join(out_dir, "log_likelihood_matrix.npz"))


def test_combine_partials_matches_a_single_run(
    base_config, tmp_path, distinct_pdb_copies
):
    """A job array followed by `--combine-partials` reproduces one whole run."""
    whole = deep_update(base_config, {"path_to_output_dir": str(tmp_path / "whole")})
    run_reweighting(tmp_path, whole, name="config_whole.yaml")
    expected = assert_weights_written(whole, n_models=3)

    split = deep_update(base_config, {"path_to_output_dir": str(tmp_path / "split")})
    for index in range(len(distinct_pdb_copies)):
        run_reweighting(
            tmp_path, split, name=f"config_{index}.yaml", structure_index=index
        )
    run_reweighting(tmp_path, split, name="config_combine.yaml", combine_partials=True)

    assert assert_weights_written(split, n_models=3) == pytest.approx(expected)
    np.testing.assert_allclose(
        _likelihood_matrix(split), _likelihood_matrix(whole), rtol=1e-6, atol=0.0
    )


def test_combine_partials_without_partials(base_config, tmp_path):
    config = deep_update(base_config, {"path_to_output_dir": str(tmp_path / "empty")})
    with pytest.raises(FileNotFoundError, match="No partial_"):
        run_reweighting(tmp_path, config, combine_partials=True)


def test_combine_partials_with_a_missing_structure(base_config, tmp_path):
    """Combining before every task has finished names the structures still missing."""
    config = deep_update(
        base_config, {"path_to_output_dir": str(tmp_path / "incomplete")}
    )
    run_reweighting(tmp_path, config, structure_index=0)
    with pytest.raises(KeyError, match="No partial likelihoods found"):
        run_reweighting(
            tmp_path, config, name="config_combine.yaml", combine_partials=True
        )


def test_structure_index_out_of_range(base_config, tmp_path):
    with pytest.raises(IndexError, match="out of range"):
        run_reweighting(tmp_path, base_config, structure_index=3)


def test_modes_are_mutually_exclusive(base_config, tmp_path):
    with pytest.raises(ValueError, match="mutually exclusive"):
        run_reweighting(
            tmp_path, base_config, structure_index=0, combine_partials=True
        )


def test_duplicate_structure_stems_are_rejected(
    base_config, tmp_path, distinct_pdb_copies
):
    """Likelihoods are keyed by filename stem, so duplicates would collide."""
    duplicate_dir = tmp_path / "duplicate"
    duplicate_dir.mkdir()
    duplicate = duplicate_dir / Path(distinct_pdb_copies[0]).name
    shutil.copyfile(distinct_pdb_copies[0], duplicate)

    config = deep_update(
        base_config,
        {"path_to_structural_files": [distinct_pdb_copies[0], str(duplicate)]},
    )
    with pytest.raises(ValueError, match="must have distinct filenames"):
        run_reweighting(tmp_path, config)
