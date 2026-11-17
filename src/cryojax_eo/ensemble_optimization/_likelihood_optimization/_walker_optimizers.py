"""
Weight and position optimizers for ensemble refinement.
"""

from typing import Any, cast
from typing_extensions import override

import cryojax.simulator as cxs
import equinox as eqx
import jax
import jax.numpy as jnp
import jax_dataloader as jdl
from jaxtyping import Array, Float

from .._pose_search import HierarchicalSO3GridSearch
from . import ImagesToEnsembleLikelihoodFn
from ._utils import _estimate_poses
from ._weights_optimizer import MultGradWeightOptimizer
from .base_optimizer import AbstractEnsembleParameterOptimizer


class IterativeEnsembleLikelihoodOptimizer(AbstractEnsembleParameterOptimizer):
    step_size: Float
    n_steps: int
    n_batches_per_step: int
    ensemble_likelihood_fn: ImagesToEnsembleLikelihoodFn
    pose_search: HierarchicalSO3GridSearch | None
    weight_optimizer: MultGradWeightOptimizer
    # LOCAL PATCH (CryoEngine): optional per-atom mask of which atoms may move.
    # None = all atoms free (upstream behaviour).
    free_atom_mask: Float[Array, " n_atoms"] | None

    def __init__(
        self,
        step_size: Float,
        n_steps: int,
        n_batches_per_step: int,
        ensemble_likelihood_fn: ImagesToEnsembleLikelihoodFn,
        pose_search: HierarchicalSO3GridSearch | None = None,
        free_atom_mask: Float[Array, " n_atoms"] | None = None,
    ):
        assert step_size > 0, "Step size must be positive."
        assert n_steps > 0, "Number of steps must be positive."
        assert n_batches_per_step > 0, "Number of batches per step must be positive."

        self.step_size = step_size
        self.n_steps = n_steps
        self.n_batches_per_step = n_batches_per_step
        self.ensemble_likelihood_fn = ensemble_likelihood_fn  # type: ignore
        self.pose_search = pose_search
        self.weight_optimizer = MultGradWeightOptimizer(
            ensemble_likelihood_fn=ensemble_likelihood_fn,
            pose_search=pose_search,
        )
        self.free_atom_mask = free_atom_mask

    @override
    def __call__(
        self,
        walkers: Float[Array, "n_walkers n_atoms 3"],
        weights: Float[Array, " n_walkers"],
        dataloader: jdl.DataLoader,
    ) -> tuple[float, Float[Array, "n_walkers n_atoms 3"], Float[Array, " n_walkers"]]:
        loss = 0.0
        # LOCAL PATCH (CryoEngine): one iterator reused across the whole call. Upstream did
        # `next(iter(dataloader))` inside the accumulation loop, which rebuilds the iterator
        # every time and therefore RESAMPLES at random -- accumulating N batches never
        # guaranteed N distinct batches, so a full pass over the dataset was impossible.
        # Reusing the iterator walks the dataset; it is re-created when exhausted.
        _it = iter(dataloader)
        for _ in range(self.n_steps):
            gradients = jnp.zeros_like(walkers)
            weights = jnp.ones_like(weights) / weights.shape[0]
            loss = 0.0
            for _ in range(self.n_batches_per_step):
                try:
                    batch = next(_it)
                except StopIteration:
                    _it = iter(dataloader)
                    batch = next(_it)
                if self.pose_search is None:
                    poses_per_walker = jax.tree.map(
                        lambda x: jnp.repeat(
                            x[None, :], repeats=walkers.shape[0], axis=0
                        ),
                        batch["particle_stack"]["parameters"]["pose"],
                    )
                    poses_per_walker = cast(cxs.EulerAnglePose, poses_per_walker)
                else:
                    poses_per_walker = _estimate_poses_per_walker(
                        walkers,
                        batch,
                        self.ensemble_likelihood_fn,
                        self.pose_search,
                    )

                tmp_loss, tmp_grads, tmp_weights = _compute_ensemble_gradients(
                    walkers,
                    weights,
                    batch["particle_stack"]["images"],
                    batch["particle_stack"]["parameters"]["image_config"],
                    poses_per_walker,
                    batch["particle_stack"]["parameters"]["transfer_theory"],
                    batch["per_particle_args"],
                    self.ensemble_likelihood_fn,
                    self.weight_optimizer,
                )
                gradients += tmp_grads
                weights += tmp_weights
                loss += tmp_loss

            gradients /= self.n_batches_per_step
            weights /= self.n_batches_per_step
            loss /= self.n_batches_per_step

            # LOCAL PATCH (CryoEngine): freeze atoms outside the mobile selection.
            # The scaffold (DDB1/DCAF15/DDA1) is identical in every pose and is not the
            # thing being refined; leaving it free let the optimiser lower the likelihood
            # by deforming it instead of repositioning RBM39. Zeroing here also means the
            # per-structure normalisation below spends the whole step_size budget on the
            # atoms that are allowed to move.
            if self.free_atom_mask is not None:
                gradients = gradients * self.free_atom_mask[None, :, None]

            # LOCAL PATCH (CryoEngine): per-STRUCTURE gradient normalisation.
            #
            # Upstream normalised per atom (axis=2), which rescales every atom's gradient to
            # unit length, so each atom moves exactly `step_size` regardless of whether its
            # gradient is strong signal or pure noise. That makes coherent rigid-body motion
            # of a domain impossible -- atoms follow their own local directions independently,
            # which is deformation by construction. Measured: RBM39 internal deformation of
            # 3-17 A while its centre barely moved, and step_size=20 destroyed the domain
            # (16.9 A internal).
            #
            # Normalising over (atoms, xyz) instead preserves relative magnitudes between
            # atoms, so well-determined atoms dominate the update and the domain can move as
            # a body. This is the variant left commented out upstream.
            # Normalise by the number of MOBILE atoms, not the total. With a mask, only
            # `n_mobile` atoms carry gradient; dividing by sqrt(n_total) amplified their step
            # by sqrt(n_total/n_mobile) -- for RBM39 that is sqrt(10939/717) = 3.9x, giving
            # ~7.8 A per likelihood step instead of `step_size`. After this fix `step_size`
            # means: RMS displacement of a mobile atom, in Angstrom, per likelihood step.
            _n_mobile = (
                gradients.shape[1]
                if self.free_atom_mask is None
                else jnp.maximum(self.free_atom_mask.sum(), 1.0)
            )
            norms = (
                jnp.linalg.norm(gradients, axis=(1, 2), keepdims=True) / _n_mobile**0.5
            )
            norms = jnp.where(norms < 1e-12, 1.0, norms)
            gradients /= norms

            walkers = walkers - self.step_size * gradients
        return loss, walkers, weights


def _estimate_poses_per_walker(
    walkers: Float[Array, "n_walkers n_atoms 3"],
    batch: Any,
    ensemble_likelihood_fn: ImagesToEnsembleLikelihoodFn,
    pose_search: HierarchicalSO3GridSearch,
):
    return _estimate_poses(
        walkers,
        ensemble_likelihood_fn.image_to_walker_likelihood_fn.amplitudes,
        ensemble_likelihood_fn.image_to_walker_likelihood_fn.variances,
        batch["particle_stack"]["images"],
        batch["particle_stack"]["parameters"]["image_config"],
        batch["particle_stack"]["parameters"]["transfer_theory"],
        pose_search,
        n_walkers_in_parallel=ensemble_likelihood_fn.n_walkers_in_parallel,
        n_images_in_parallel=ensemble_likelihood_fn.n_images_in_parallel,
    )


@eqx.filter_jit
def _compute_ensemble_gradients(
    walkers: Float[Array, "n_walkers n_atoms 3"],
    weights: Float[Array, " n_walkers"],
    images: Float[Array, "n_images y x"],
    image_config: cxs.BasicImageConfig,
    poses_per_walker: cxs.AbstractPose,
    transfer_theories: cxs.ContrastTransferTheory,
    per_particle_args: Any,
    ensemble_likelihood_fn: ImagesToEnsembleLikelihoodFn,
    weight_optimizer: MultGradWeightOptimizer,
) -> tuple[
    float,
    Float[Array, "n_walkers n_atoms 3"],
    Float[Array, " n_walkers"],
]:
    """
    Optimize the walkers and weights of the ensemble. First, the weights
    are optimized through projected gradient descent, and then the walkers
    are optimized with steepest descent.

    **Arguments:**
        walkers: The current positions of the walkers.
        weights: The current weights of the walkers.
        images: The images to optimize against.
        image_config: Configuration for the images.
        poses_per_walker: The poses associated with each walker.
        transfer_theories: The contrast transfer theories.
        per_particle_args: Additional arguments for each particle.
        ensemble_likelihood_fn: The likelihood function for the ensemble.

    **Returns:**
        The optimized walkers and weights of the ensemble.
    """

    def _loss_fn(walkers, weights):
        log_likelihood_matrix = ensemble_likelihood_fn.compute_log_likelihood_matrix(
            walkers,
            images,
            image_config,
            poses_per_walker,
            transfer_theories,
            per_particle_args,
        )

        weights = jax.lax.stop_gradient(
            weight_optimizer.optimize_with_precomputed_likelihood_matrix(
                log_likelihood_matrix
            )
        )
        weights = jax.nn.softmax(weights)
        return -ensemble_likelihood_fn.compute_from_log_likelihood_matrix(
            log_likelihood_matrix, weights
        ), weights

    (loss, weights), grads = jax.value_and_grad(_loss_fn, argnums=0, has_aux=True)(
        walkers,
        weights,
    )
    return loss, grads, weights
