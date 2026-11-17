#!/usr/bin/env python3
import argparse
import datetime
import logging
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import mdtraj
import mrcfile
import numpy as np
import optax
import yaml
from cryojax.io import read_array_from_mrc
from cryojax.ndimage import fourier_crop_to_shape
from cryospax import (
    RelionParticleDataset,
    RelionParticleParameterFile,
)

import cryojax_eo as cxeo
from cryojax_eo.ensemble_optimization import (
    EnsembleOptimizationPipeline,
    EnsembleSteeredMDSimulator,
    ImagesToEnsembleLikelihoodFn,
    IterativeEnsembleLikelihoodOptimizer,
    MargGaussianWhiteLogLikelihoodFn,
    SteeredMDSimulator,
    md_params_config_to_openmm_overrides,
)
from cryojax_eo.internal import EnsOptMDConfig
from cryojax_eo.io import read_walkers_from_pdbs
from cryojax_eo.simulator import DilatedMask
from cryojax_eo.utils import ModelToVolumeAligner


def add_args(parser):
    parser.add_argument(
        "--config", type=str, help="Path to the config (yaml) file", required=True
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


def _make_atom_list(atom_selection, topology) -> np.ndarray:
    suffix = Path(atom_selection).suffix
    if suffix in [".txt", ".npy"]:
        atom_list = np.loadtxt(atom_selection, dtype=int)
    else:
        atom_list = topology.select(atom_selection)
    return np.array(atom_list)


def run_ensemble_optimization_with_md(ensemble_opt_config: EnsOptMDConfig):
    config = dict(ensemble_opt_config.model_dump())

    # Load the initial walkers and reference structure

    logging.debug("Loading atomic models...")
    initial_walkers, variances, amplitudes = read_walkers_from_pdbs(
        config["path_to_atomic_models"],
        loads_b_factors=config["loads_b_factors"],
    )

    ref_structure = mdtraj.load(
        str(config["alignment_params"]["path_to_prealigned_atomic_model"])
    )
    # LOCAL PATCH (CryoEngine): the reference is NOT centred on its centre of mass here;
    # it is shifted into the particle frame by the box centre once the particle stack is
    # loaded (see below), so a model fitted to the map stays where it was fitted.

    atom_list = _make_atom_list(config["atom_selection"], ref_structure.topology)
    variances = variances[atom_list]
    amplitudes = amplitudes[atom_list]

    logging.debug("Atomic models loaded.")

    logging.debug("Loading experimental data...")
    # Load experimental data: images, mask, and consensus volume
    stack_dataset = RelionParticleDataset(
        RelionParticleParameterFile(
            path_to_starfile=config["data_params"]["path_to_starfile"],
            options=dict(
                loads_envelope=config["data_params"]["loads_envelope"],
            ),
        ),
        path_to_relion_project=config["data_params"]["path_to_relion_project"],
    )

    # LOCAL PATCH (CryoEngine): keep the prealigned model where it was fitted to the map.
    # PDB coordinates are measured from the map corner (MRC origin 0); cryojax measures
    # from the box centre. Shift by the particle box centre, exactly as cryoengine's
    # `centering: box` does for reweighting, instead of centring on the model's own
    # centre of mass. Box and pixel size come from the particle stack.
    image_config = stack_dataset.parameter_file[0]["image_config"]
    box_center_angstrom = image_config.shape[0] * float(image_config.pixel_size) / 2.0
    ref_structure.xyz -= box_center_angstrom / 10.0  # Angstrom -> nm (mdtraj units)
    logging.info(
        f"Prealigned model shifted by the particle box centre: "
        f"{box_center_angstrom:.3f} A per axis (box {image_config.shape[0]} px, "
        f"{float(image_config.pixel_size):.4f} A/px)."
    )

    key = jax.random.PRNGKey(config["rng_seed"])
    key_data, key_pipeline = jax.random.split(key)

    dataloader = cxeo.dataset.create_dataloader(
        stack_dataset,
        batch_size=config["likelihood_optimizer_params"]["batch_size"],
        shuffle=True,
        drop_last=False,
        jax_prng_key=key_data,
    )
    logging.debug("Experimental data loaded.")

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
        mask = None
        dilated_mask = None

    if config["alignment_params"]["path_to_reference_volume"] is not None:
        logging.debug("Loading consensus volume for alignment...")
        volume_for_alignment, voxel_size = read_array_from_mrc(
            config["alignment_params"]["path_to_reference_volume"],
            loads_grid_spacing=True,
        )

        if config["alignment_params"]["reference_volume_voxel_size"] is not None:
            voxel_size = config["alignment_params"]["reference_volume_voxel_size"]

        box_size_ds = int(config["alignment_params"]["downsample_box_size"])

        voxel_size = voxel_size * volume_for_alignment.shape[0] / box_size_ds
        volume_for_alignment = fourier_crop_to_shape(
            volume_for_alignment, (box_size_ds, box_size_ds, box_size_ds)
        )

        model_aligner = ModelToVolumeAligner(volume_for_alignment, voxel_size)
        logging.debug("Consensus volume loaded.")
    else:
        model_aligner = None

    # Construct prior projector
    projector_list = []

    parameters_for_md = md_params_config_to_openmm_overrides(
        config["projector_params"]["md_params"]
    )
    parameters_for_md["platform"] = config["projector_params"]["platform"]
    parameters_for_md["properties"] = config["projector_params"]["platform_properties"]

    for i in range(initial_walkers.shape[0]):
        projector_list.append(
            SteeredMDSimulator(
                path_to_initial_pdb=config["path_to_atomic_models"][i],
                n_steps=config["projector_params"]["n_steps"],
                restrain_atom_list=atom_list.tolist(),
                parameters_for_md=parameters_for_md,
                base_state_file_path=os.path.join(
                    config["path_to_output"], f"states_proj_{i}/state_"
                ),
            )
        )
    md_projector = EnsembleSteeredMDSimulator(projector_list)

    # Construct likelihood optimizer
    img_to_walker_log_likelihood_fn = MargGaussianWhiteLogLikelihoodFn(
        amplitudes,
        variances,
        data_sign=config["data_params"]["data_sign"],
        dilated_mask=dilated_mask,
    )
    # NOTE (CryoEngine): n_images_in_parallel is deliberately left at the upstream value.
    # The reverse-mode gradient materialises a dense f32[n_images, image_dim, n_gaussians]
    # Jacobian -- here 400 x 109135 (21827 atoms x 5 Peng Gaussians) = ~175 MB PER IMAGE,
    # with forward and transpose copies live at once. At 500 it asks for 81 GiB and OOMs an
    # 80 GB A100; at 50 it is ~8.7 GB. Memory, not launch overhead, is the binding constraint.
    ensemble_likelihood_fn = ImagesToEnsembleLikelihoodFn(
        img_to_walker_log_likelihood_fn, n_walkers_in_parallel=1, n_images_in_parallel=50
    )
    if config["likelihood_optimizer_params"]["estimates_pose"]:
        raise NotImplementedError(
            "Pose estimation inside the MD ensemble"
            " optimization pipeline is not yet implemented."
        )

    # LOCAL PATCH (CryoEngine): build the mobile-atom mask over the SELECTED atoms.
    free_atom_mask = None
    if config.get("mobile_selection") is not None:
        mobile_full = set(
            _make_atom_list(config["mobile_selection"], ref_structure.topology).tolist()
        )
        free_atom_mask = jnp.asarray(
            [1.0 if int(i) in mobile_full else 0.0 for i in atom_list], dtype=float
        )
        logging.info(
            f"Mobile atoms: {int(free_atom_mask.sum())} of {len(atom_list)} "
            f"(selection: {config['mobile_selection']!r})"
        )

    likelihood_optimizer = IterativeEnsembleLikelihoodOptimizer(
        step_size=config["likelihood_optimizer_params"]["step_size"],
        n_steps=config["likelihood_optimizer_params"]["n_steps"],
        n_batches_per_step=config["likelihood_optimizer_params"]["n_batches_per_step"],
        ensemble_likelihood_fn=ensemble_likelihood_fn,
        pose_search=None,
        free_atom_mask=free_atom_mask,
    )

    runs_postprocessing = True if initial_walkers.shape[0] > 1 else False

    # Construct the ensemble optimization pipeline
    ensemble_refinement_pipeline = EnsembleOptimizationPipeline(
        prior_projector=md_projector,
        likelihood_optimizer=likelihood_optimizer,
        n_steps=config["n_steps"],
        prealigned_structure=ref_structure,
        atom_indices_for_opt=jnp.asarray(atom_list, dtype=int),
        model_to_volume_aligner=model_aligner,
        runs_postprocessing=runs_postprocessing,
    )

    # Running the optimization

    if isinstance(config["projector_params"]["bias_constant_in_kjpermol"], float):
        bias_constant_scheduler = optax.constant_schedule(
            config["projector_params"]["bias_constant_in_kjpermol"]
        )
    elif (
        isinstance(config["projector_params"]["bias_constant_in_kjpermol"], list)
        and len(config["projector_params"]["bias_constant_in_kjpermol"]) == 2
    ):
        bias_constant_scheduler = optax.linear_schedule(
            init_value=config["projector_params"]["bias_constant_in_kjpermol"][0],
            end_value=config["projector_params"]["bias_constant_in_kjpermol"][1],
            transition_steps=config["n_steps"],
        )
    else:
        raise ValueError(
            "bias_constant_in_kjpermol must be a float or a list of two floats."
        )

    initial_weights = jnp.array(config["likelihood_optimizer_params"]["initial_weights"])

    walkers, weights = ensemble_refinement_pipeline.run(
        key=key_pipeline,
        initial_walkers=initial_walkers,
        initial_weights=initial_weights,
        dataloader=dataloader,
        bias_constant_scheduler=bias_constant_scheduler,
        output_directory=config["path_to_output"],
        initial_state_for_projector=config["projector_params"]["path_to_initial_states"],
    )

    jnp.savez(
        os.path.join(config["path_to_output"], "final_ensemble.npz"),
        walkers=walkers,
        weights=weights,
    )

    return walkers, weights


def main(args):
    with open(args.config) as f:
        config_dict = yaml.safe_load(f)
        config = EnsOptMDConfig(**config_dict)

    warnexists(config.path_to_output)
    mkbasedir(config.path_to_output)

    logger = logging.getLogger()
    logger.handlers.clear()

    logger_fname = datetime.datetime.now().strftime("%Y-%m-%d")
    logger_fname = os.path.join(config.path_to_output, logger_fname + ".log")

    fhandler = logging.FileHandler(filename=logger_fname, mode="a")
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    fhandler.setFormatter(formatter)
    logger.addHandler(fhandler)
    logger.setLevel(logging.INFO)

    config_fname = os.path.basename(args.config)
    with open(os.path.join(config.path_to_output, config_fname), "w") as f:
        yaml.dump(config_dict, f, default_flow_style=False)

    logging.info(
        f"A copy of the used config file has been written "
        f"to {os.path.join(config.path_to_output, config_fname)}"
    )

    logging.info("Running ensemble optimization...")
    _, _ = run_ensemble_optimization_with_md(config)
    logging.info("Ensemble optimization complete.")

    return


def main_cli():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=yaml.dump(EnsOptMDConfig.model_json_schema(), indent=4),
    )
    main(add_args(parser).parse_args())


if __name__ == "__main__":
    main_cli()
