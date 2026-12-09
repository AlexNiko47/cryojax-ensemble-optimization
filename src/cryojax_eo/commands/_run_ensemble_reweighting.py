#!/usr/bin/env python3
import argparse
import datetime
import logging
import os
from pathlib import Path
from typing import Literal

import cryojax.ndimage as cxim
import cryojax.simulator as cxs
import equinox as eqx
import jax.numpy as jnp
import mrcfile
import numpy as np
import yaml
from cryojax.io import read_array_from_mrc
from cryojax.jax_util import filter_bmap
from cryospax import (
    RelionParticleDataset,
    RelionParticleParameterFile,
)
from jaxtyping import Array, Float
from matplotlib.figure import Figure
from tqdm import tqdm

import cryojax_eo as cxeo
from cryojax_eo.internal import ReweightingConfig
from cryojax_eo.io import load_partial_likelihoods, save_partial_likelihoods
from cryojax_eo.simulator import DilatedMask

from ._utils import make_likelihood_fn, make_pose_search, read_pose_search_mask


RELION_DATASET_IN_AXES = dict(
    images=eqx.if_array(0),
    parameters=dict(
        image_config=None, transfer_theory=eqx.if_array(0), pose=eqx.if_array(0)
    ),
)


def add_args(parser):
    parser.add_argument(
        "--config", type=str, help="Path to the config (yaml) file", required=True
    )
    parser.add_argument(
        "--from-likelihoods",
        nargs="?",
        const=True,
        default=None,
        metavar="PATH",
        help=(
            "Skip likelihood computation and re-optimize weights from a pre-computed "
            "log_likelihood_matrix.npz. If PATH is omitted, looks for the file in "
            "the output directory specified by the config. "
            "Useful for tuning max_iter or tol without recomputing likelihoods."
        ),
    )
    parser.add_argument(
        "--structure-index",
        type=int,
        default=None,
        metavar="K",
        help=(
            "Compute the likelihoods of structure K only (0-based index into "
            "path_to_structural_files) "
            "and write them to a partial_*.npz instead of optimizing the weights. "
            "Intended for job arrays, one structure per task; combine the partials "
            "afterwards with --combine-partials."
        ),
    )
    parser.add_argument(
        "--combine-partials",
        action="store_true",
        help=(
            "Merge the partial_*.npz files written by --structure-index runs into a "
            "log_likelihood_matrix.npz and optimize the weights from it. Computes "
            "no likelihoods of its own."
        ),
    )
    return parser


def mkbasedir(out):
    if not os.path.exists(out):
        try:
            os.makedirs(out)
        except (FileExistsError, PermissionError):
            raise ValueError("Output path does not exist and cannot be created.")
    return


def warnexists(out):
    if os.path.exists(out):
        Warning(f"Warning: {out} already exists. Overwriting.")
    return


@eqx.filter_jit
def _gmm_volume_to_voxel_grid(
    gmm_volume: cxs.GaussianMixtureVolume, image_config: cxs.BasicImageConfig
) -> Float[Array, " z_dim y_dim x_dim"]:
    box_size = image_config.shape[0]
    render_fn = cxs.GaussianMixtureRenderFn(
        (box_size, box_size, box_size), image_config.pixel_size
    )
    return render_fn(gmm_volume)


def _make_compute_likelihoods_fn(likelihood_fn):
    """Build the batched, jitted likelihood for one choice of metric.

    `likelihood_fn` is closed over rather than passed as an argument so that it
    stays static under `eqx.filter_jit`. Build it once, outside the loop over
    structural files.
    """

    @eqx.filter_jit
    @eqx.filter_vmap(in_axes=(None, RELION_DATASET_IN_AXES, None, None))
    def _compute_likelihoods_fn(volume, relion_stack, dilated_mask, image_sign):
        return likelihood_fn(
            volume=volume,
            image=relion_stack["images"],
            image_config=relion_stack["parameters"]["image_config"],
            pose=relion_stack["parameters"]["pose"],
            transfer_theory=relion_stack["parameters"]["transfer_theory"],
            integrator=cxs.AutoVolumeProjection(),
            dilated_mask=dilated_mask,
            image_sign=image_sign,
            per_particle_args=None,
        )

    return _compute_likelihoods_fn


@eqx.filter_vmap(in_axes=(None, 0, None, eqx.if_array(0), None, None))
def _estimate_pose(
    volume: cxs.AbstractVolumeRepresentation,
    image: Float[Array, "y_dim x_dim"],
    image_config: cxs.BasicImageConfig,
    transfer_theory: cxs.ContrastTransferTheory,
    pose_search: cxeo.HierarchicalSO3GridSearch,
    integrator: cxs.AbstractVolumeIntegrator,
) -> cxs.QuaternionPose:
    return pose_search(volume, image, image_config, transfer_theory, integrator)


@eqx.filter_jit
def estimate_poses(
    volume: cxs.AbstractVolumeRepresentation,
    images: Float[Array, "y_dim x_dim"],
    image_config: cxs.BasicImageConfig,
    transfer_theory: cxs.ContrastTransferTheory,
    pose_search: cxeo.HierarchicalSO3GridSearch,
    integrator: cxs.AbstractVolumeIntegrator,
    *,
    n_images_in_parallel: int,
) -> cxs.QuaternionPose:
    return filter_bmap(
        lambda x: _estimate_pose(
            volume, x[0], image_config, x[1], pose_search, integrator
        ),
        xs=(images, transfer_theory),
        batch_size=n_images_in_parallel,
    )


def _plot_structure_mask_overlap(
    voxel_grid: Float[Array, "z y x"],
    mask: Float[Array, "z y x"],
    path_to_figure: str | Path,
    title: str,
) -> None:
    """Save sum-projections of a structure along x, y and z, with the outline
    of the mask's projection drawn on top.
    """
    voxel_grid = np.asarray(voxel_grid)
    mask = np.asarray(mask)

    fig = Figure(figsize=(12, 4.5), layout="constrained")
    axes = fig.subplots(1, 3)
    # Voxel grids are indexed as (z, y, x)
    for ax, axis, label in zip(axes, (2, 1, 0), ("x", "y", "z")):
        mask_projection = mask.sum(axis=axis)
        ax.imshow(voxel_grid.sum(axis=axis), cmap="gray", origin="lower")
        ax.contour(
            mask_projection,
            levels=[1e-2 * mask_projection.max()],
            colors="tab:orange",
            linewidths=1.5,
        )
        ax.set_title(f"Projection along {label}")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{title} (orange: pose search mask)")
    fig.savefig(path_to_figure, dpi=150)
    return


@eqx.filter_vmap
def _convert_quat_to_euler(quat_pose: cxs.QuaternionPose) -> cxs.EulerAnglePose:
    return cxs.EulerAnglePose.from_rotation_and_translation(
        quat_pose.rotation, quat_pose.offset_in_angstroms
    )


def _load_voxel_grid(
    path_to_structure: str | Path,
    image_config: cxs.BasicImageConfig,
    selection_string: str,
    max_volume_repr_resolution: float | None,
) -> Float[Array, "z y x"]:
    """Load a structural file as a voxel grid, low-pass filtered if requested."""
    if Path(path_to_structure).suffix in [".pdb", ".cif"]:
        gmm_volume = cxs.load_tabulated_volume(
            path_to_structure,
            output_type=cxs.GaussianMixtureVolume,
            tabulation="peng",
            include_b_factors=True,
            selection_string=selection_string,
            # BOX CENTERING: keep the map-frame placement instead of centring each
            # model on its own centre of mass...
            pdb_options=dict(center=False),
        )
        # ...then move it into the cryojax frame (origin at the box centre), the same
        # shift for every model, so models stay where they were fitted to the map.
        box_center = image_config.shape[0] * float(image_config.pixel_size) / 2.0
        gmm_volume = eqx.tree_at(
            lambda v: v.positions, gmm_volume, gmm_volume.positions - box_center
        )
        voxel_grid = _gmm_volume_to_voxel_grid(gmm_volume, image_config)

    elif Path(path_to_structure).suffix in [".mrc"]:
        voxel_grid = read_array_from_mrc(path_to_structure, loads_grid_spacing=False)

    else:
        raise NotImplementedError(
            f"Structural file format {Path(path_to_structure).suffix} not supported."
        )

    if max_volume_repr_resolution is not None:
        box_size = image_config.shape[0]
        nyquist_freq = 1.0 / (2.0 * image_config.pixel_size)
        cutoff_freq = 1.0 / max_volume_repr_resolution
        frequency_cutoff_fraction = cutoff_freq / nyquist_freq

        lowpass_filter = cxim.LowpassFilter(
            frequency_grid=cxim.make_frequency_grid(
                (box_size, box_size, box_size),
            ),
            frequency_cutoff_fraction=frequency_cutoff_fraction,
        )
        voxel_grid = jnp.fft.irfftn(lowpass_filter(jnp.fft.rfftn(voxel_grid)))

    return voxel_grid


def write_mask_diagnostics(
    paths_to_structures: list[str | Path],
    image_config: cxs.BasicImageConfig,
    selection_string: str,
    max_volume_repr_resolution: float | None,
    pose_search_mask: Float[Array, "z y x"],
    path_to_outputdir: str,
) -> None:
    """Write the mask overlap plot of every structural file to `diagnostics/`,
    so they can be checked before the (long) likelihood computation starts.
    """
    path_to_diagnostics = os.path.join(path_to_outputdir, "diagnostics")
    os.makedirs(path_to_diagnostics, exist_ok=True)
    for path_to_structure in tqdm(paths_to_structures, desc="Mask diagnostics"):
        voxel_grid = _load_voxel_grid(
            path_to_structure, image_config, selection_string, max_volume_repr_resolution
        )
        if voxel_grid.shape != pose_search_mask.shape:
            logging.warning(
                f"Skipping the mask overlap plot for {path_to_structure}: its shape "
                f"{voxel_grid.shape} differs from the mask's {pose_search_mask.shape}."
            )
            continue
        _plot_structure_mask_overlap(
            voxel_grid,
            pose_search_mask,
            os.path.join(
                path_to_diagnostics, Path(path_to_structure).stem + "_mask_overlap.png"
            ),
            title=Path(path_to_structure).name,
        )
    logging.info(f"Mask diagnostics written to {path_to_diagnostics}")
    return


def compute_likelihoods_for_structural_file(
    path_to_structure: str | Path,
    relion_dataset: RelionParticleDataset,
    selection_string: str,
    dilated_mask: DilatedMask | None,
    data_sign: Literal["dark-on-light", "light-on-dark"],
    n_images_in_parallel: int,
    max_volume_repr_resolution: float | None,
    pose_search: cxeo.HierarchicalSO3GridSearch | None,
    path_to_outputdir: str,
    compute_likelihoods_fn=None,
) -> Float[Array, " n_images"]:
    if compute_likelihoods_fn is None:
        compute_likelihoods_fn = _make_compute_likelihoods_fn(
            cxeo.likelihood_iso_gaussian_marg
        )
    image_sign = -1.0 if data_sign == "dark-on-light" else 1.0
    image_config = relion_dataset.parameter_file[0]["image_config"]
    voxel_grid = _load_voxel_grid(
        path_to_structure, image_config, selection_string, max_volume_repr_resolution
    )
    voxel_volume = cxs.FourierVoxelGridVolume.from_real_voxel_grid(voxel_grid)

    likelihoods = []
    dataloader = cxeo.dataset.create_dataloader(
        relion_dataset,
        batch_size=n_images_in_parallel,
        shuffle=False,
    )
    image_config = relion_dataset.parameter_file[0]["image_config"]
    mask = cxim.CircularCosineMask(
        image_config.get_coordinate_grid(physical=False),
        radius=image_config.shape[0] // 2,
        rolloff_width=1.0,
    )

    if pose_search is not None:
        max_n_batches = np.ceil(len(relion_dataset) / n_images_in_parallel).astype(int)
        path_to_starfile = os.path.join(
            path_to_outputdir, Path(path_to_structure).stem + "_starfile.star"
        )
        new_parameter_file = RelionParticleParameterFile(
            path_to_starfile=path_to_starfile,
            mode="w",
            exist_ok=True,
            max_optics_groups=max_n_batches + 10,
        )
    for batch in tqdm(dataloader, desc="batches", leave=False):
        if pose_search is not None:
            poses = estimate_poses(
                volume=voxel_volume,
                images=batch["particle_stack"]["images"] * mask.get()[None, ...],
                image_config=batch["particle_stack"]["parameters"]["image_config"],
                transfer_theory=batch["particle_stack"]["parameters"]["transfer_theory"],
                pose_search=pose_search,
                integrator=cxs.AutoVolumeProjection(),
                n_images_in_parallel=10,
            )
            batch["particle_stack"]["parameters"]["pose"] = _convert_quat_to_euler(poses)
            new_parameter_file.append(batch["particle_stack"]["parameters"])

        batch_likelihoods = compute_likelihoods_fn(
            voxel_volume,
            batch["particle_stack"],
            dilated_mask,
            image_sign,
        )
        likelihoods.append(batch_likelihoods)

    if pose_search is not None:
        new_parameter_file.particle_data["rlnImageName"] = (
            relion_dataset.parameter_file.particle_data["rlnImageName"]
        )
        new_parameter_file.save(overwrite=True)

    return jnp.concatenate(likelihoods)


def _optimize_and_save_weights(
    likelihoods_dict: dict,
    config: dict,
) -> Float[Array, " n_models"]:
    """Optimize the mixture weights from a likelihood matrix and write them out.

    Shared by every entry point so that the weights, the logging and the
    `optimized_weights.yaml` are identical however the likelihoods were obtained.
    """
    likelihood_matrix = np.column_stack(list(likelihoods_dict.values()))
    weights = cxeo.optimize_weights(
        log_likelihood_matrix=jnp.array(likelihood_matrix),
        max_iter=config["max_iter"],
        tol=config["tol"],
    )

    weight_dict = {}
    logging.info("Final weights:")
    for key, w in zip(likelihoods_dict.keys(), weights):
        weight_dict[key] = float(w)
        logging.info(f"  {key}: {w:.4f}")
        print(f"  {key}: {w:.4f}")

    # save the weights as a yaml file
    with open(
        os.path.join(config["path_to_output_dir"], "optimized_weights.yaml"), "w"
    ) as f:
        yaml.dump(weight_dict, f)

    return weights


def run_ensemble_reweighting_from_scratch(
    ensemble_opt_config: ReweightingConfig,
    structure_index: int | None = None,
) -> Float[Array, " n_models"] | None:
    """Compute the likelihoods of the ensemble and optimize the mixture weights.

    **Arguments:**

    - `ensemble_opt_config`: The validated reweighting configuration.
    - `structure_index`: If given, only the structure at this index of
                         `path_to_structural_files` is evaluated and its
                         likelihoods are written to a partial file, for use in a
                         job array. The weights are not optimized; combine the
                         partials with `run_ensemble_reweighting_from_partials`.

    **Returns:**

    The optimized weights, or `None` when `structure_index` is given.
    """
    config = dict(ensemble_opt_config.model_dump())

    structural_files = config["path_to_structural_files"]
    if structure_index is None:
        structure_indices = list(range(len(structural_files)))
    else:
        if not 0 <= structure_index < len(structural_files):
            raise IndexError(
                f"structure_index {structure_index} is out of range for the "
                f"{len(structural_files)} structural files in the config."
            )
        structure_indices = [structure_index]

    logging.debug("Loading experimental data...")
    # Load experimental data: images, mask, and consensus volume
    relion_dataset = RelionParticleDataset(
        RelionParticleParameterFile(
            path_to_starfile=config["data_params"]["path_to_starfile"],
            options=dict(
                loads_envelope=config["data_params"]["loads_envelope"],
            ),
        ),
        path_to_relion_project=config["data_params"]["path_to_relion_project"],
    )
    logging.debug("Experimental data loaded.")

    logging.debug("Computing whitening filter...")
    image_config = relion_dataset.parameter_file[0]["image_config"]
    mask = cxim.CircularCosineMask(
        image_config.get_coordinate_grid(physical=False),
        radius=image_config.shape[0] // 2,
        rolloff_width=1.0,
    )
    logging.debug("Whitening filter computed.")

    if config["data_params"]["path_to_volumetric_mask"] is not None:
        logging.debug("Loading volumetric mask...")
        mask = jnp.asarray(
            mrcfile.open(
                config["data_params"]["path_to_volumetric_mask"],
                mode="r",
            ).data
        ).copy()
        dilated_mask = DilatedMask(mask)  # type: ignore
        logging.debug("Volumetric mask loaded.")

    else:
        dilated_mask = None

    pose_search_params = config["pose_search_params"]
    if config["estimates_poses"] and pose_search_params["uses_mask"]:
        logging.debug("Loading pose search mask...")
        pose_search_mask = read_pose_search_mask(
            pose_search_params["path_to_mask"], image_config
        )
        logging.debug("Pose search mask loaded.")
        logging.warning(
            "The pose search uses a mask. The structural files are assumed to be "
            "aligned to the mask; check the plots in the diagnostics/ folder of the "
            "output directory."
        )
        # Before the likelihoods, so a misaligned mask can be caught right away
        write_mask_diagnostics(
            [structural_files[i] for i in structure_indices],
            image_config,
            config["atom_selection"],
            config["max_volume_repr_resolution"],
            pose_search_mask,
            config["path_to_output_dir"],
        )
    else:
        pose_search_mask = None

    pose_search = make_pose_search(
        config["estimates_poses"],
        pose_search_params,
        dilated_mask=(
            None if pose_search_mask is None else DilatedMask(pose_search_mask)
        ),
    )

    # Built once: the metric is closed over, so it stays static under jit.
    logging.info(f"Likelihood metric: {config['likelihood_metric']}")
    compute_likelihoods_fn = _make_compute_likelihoods_fn(
        make_likelihood_fn(config["likelihood_metric"])
    )

    # Running the optimization

    progress_bar = tqdm(structure_indices, desc="Computing likelihoods")
    likelihoods_dict = {}
    for i in progress_bar:
        file = structural_files[i]
        logging.info(f"Computing likelihoods for {file}...")
        likelihoods = compute_likelihoods_for_structural_file(
            path_to_structure=file,
            relion_dataset=relion_dataset,
            selection_string=config["atom_selection"],
            dilated_mask=dilated_mask,
            n_images_in_parallel=config["n_images_in_parallel"],
            data_sign=config["data_params"]["data_sign"],
            max_volume_repr_resolution=config["max_volume_repr_resolution"],
            pose_search=pose_search,
            path_to_outputdir=config["path_to_output_dir"],
            compute_likelihoods_fn=compute_likelihoods_fn,
        )
        # make the key in the dictionary the filename without the path and extension
        dict_key = Path(file).stem
        likelihoods_dict[dict_key] = np.asarray(likelihoods)

    if structure_index is not None:
        stem = Path(structural_files[structure_index]).stem
        path_to_partial = save_partial_likelihoods(
            config["path_to_output_dir"],
            structure_index,
            stem,
            likelihoods_dict[stem],
        )
        logging.info(f"Saved the partial likelihoods to {path_to_partial}.")
        return None

    np.savez(
        os.path.join(config["path_to_output_dir"], "log_likelihood_matrix.npz"),
        **likelihoods_dict,
    )

    return _optimize_and_save_weights(likelihoods_dict, config)


def run_ensemble_reweighting_from_likelihoods(
    ensemble_opt_config: ReweightingConfig,
    path_to_npz: str | None = None,
) -> Float[Array, " n_models"]:
    config = dict(ensemble_opt_config.model_dump())

    if path_to_npz is None:
        path_to_npz = os.path.join(
            config["path_to_output_dir"], "log_likelihood_matrix.npz"
        )
    if not os.path.exists(path_to_npz):
        raise FileNotFoundError(
            f"No pre-computed likelihoods found at {path_to_npz}. "
            "Run without --from-likelihoods first to compute them."
        )

    logging.info(f"Loading pre-computed likelihoods from {path_to_npz}...")
    data = np.load(path_to_npz)

    keys = [Path(f).stem for f in config["path_to_structural_files"]]
    try:
        likelihoods_dict = {key: data[key] for key in keys}
    except KeyError as e:
        raise KeyError(
            f"Key {e} not found in {path_to_npz}. "
            "Ensure path_to_structural_files matches the original run."
        ) from e

    return _optimize_and_save_weights(likelihoods_dict, config)


def run_ensemble_reweighting_from_partials(
    ensemble_opt_config: ReweightingConfig,
) -> Float[Array, " n_models"]:
    """Merge the partial files of a job array and optimize the mixture weights.

    Each partial is written by a `--structure-index` run. They are merged into a
    `log_likelihood_matrix.npz` in the order of `path_to_structural_files`, so
    the weights can afterwards be re-optimized with `--from-likelihoods` without
    recomputing anything.
    """
    config = dict(ensemble_opt_config.model_dump())

    logging.info("Merging the partial likelihoods...")
    likelihoods_dict, _ = load_partial_likelihoods(
        config["path_to_output_dir"], config["path_to_structural_files"]
    )
    path_to_npz = os.path.join(
        config["path_to_output_dir"], "log_likelihood_matrix.npz"
    )
    np.savez(path_to_npz, **likelihoods_dict)
    logging.info(f"Merged likelihoods written to {path_to_npz}.")

    return _optimize_and_save_weights(likelihoods_dict, config)


def main(args):
    with open(args.config) as f:
        config_dict = yaml.safe_load(f)
        config = ReweightingConfig(**config_dict)

    n_modes = sum(
        [
            args.from_likelihoods is not None,
            args.structure_index is not None,
            args.combine_partials,
        ]
    )
    if n_modes > 1:
        raise ValueError(
            "--from-likelihoods, --structure-index and --combine-partials are "
            "mutually exclusive."
        )

    warnexists(config.path_to_output_dir)
    mkbasedir(config.path_to_output_dir)

    logger = logging.getLogger()
    logger.handlers.clear()

    logger_fname = datetime.datetime.now().strftime("%Y-%m-%d")
    if args.structure_index is not None:
        # One file per task: the jobs of an array all log at the same time.
        logger_fname += f"_structure{args.structure_index:04d}"
    logger_fname = os.path.join(config.path_to_output_dir, logger_fname + ".log")

    fhandler = logging.FileHandler(filename=logger_fname, mode="a")
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    fhandler.setFormatter(formatter)
    logger.addHandler(fhandler)
    logger.setLevel(logging.INFO)

    if args.structure_index is None:
        # Skipped for the tasks of an array, which would otherwise race each
        # other writing the same file. The --combine-partials run writes it.
        config_fname = os.path.basename(args.config)
        with open(os.path.join(config.path_to_output_dir, config_fname), "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False)

        logging.info(
            f"A copy of the used config file has been written "
            f"to {os.path.join(config.path_to_output_dir, config_fname)}"
        )

    if args.combine_partials:
        logging.info("Combining the partial likelihoods...")
        run_ensemble_reweighting_from_partials(config)
        logging.info("Weight optimization complete.")
    elif args.from_likelihoods is not None:
        path = None if args.from_likelihoods is True else args.from_likelihoods
        logging.info("Re-computing weights from pre-computed likelihoods...")
        run_ensemble_reweighting_from_likelihoods(config, path_to_npz=path)
        logging.info("Weight optimization complete.")
    elif args.structure_index is not None:
        logging.info(
            f"Computing the likelihoods of structure {args.structure_index} only..."
        )
        run_ensemble_reweighting_from_scratch(
            config, structure_index=args.structure_index
        )
        logging.info("Partial likelihood computation complete.")
    else:
        logging.info("Running ensemble reweighting from scratch...")
        run_ensemble_reweighting_from_scratch(config)
        logging.info("Ensemble reweighting complete.")

    return


def main_cli():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=yaml.dump(ReweightingConfig.model_json_schema(), indent=4),
    )
    main(add_args(parser).parse_args())


if __name__ == "__main__":
    main_cli()
