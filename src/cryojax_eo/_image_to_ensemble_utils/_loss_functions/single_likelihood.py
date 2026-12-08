from typing import Any, Literal

import cryojax.simulator as cxs
import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from cryojax_eo.simulator import DilatedMask

from .common_functions import compute_optimal_scale_and_offset


class AbstractImageToWalkerLogLikelihoodFn(eqx.Module, strict=True):
    amplitudes: eqx.AbstractVar[Float[Array, "n_atoms n_gaussians_per_atom"]]
    variances: eqx.AbstractVar[Float[Array, "n_atoms n_gaussians_per_atom"]]
    image_sign: eqx.AbstractVar[Float[Array, ""]]
    dilated_mask: eqx.AbstractVar[DilatedMask | None]
    integrator: eqx.AbstractVar[cxs.GaussianMixtureProjection | cxs.AutoVolumeProjection]

    def __call__(
        self,
        walker: Float[Array, "n_atoms 3"],
        image: Float[Array, "y x"],
        image_config: cxs.BasicImageConfig,
        pose: cxs.AbstractPose,
        transfer_theory: cxs.ContrastTransferTheory,
        per_particle_args: Any,
    ) -> Float:
        raise NotImplementedError


class MargGaussianWhiteLogLikelihoodFn(AbstractImageToWalkerLogLikelihoodFn, strict=True):
    """A log likelihood function that models the likelihood of an image given a walker
    using a Gaussian noise model where the variance has been marginalized with
    Jeffrey's prior. This is useful when the variance is not known.

    **Arguments:**
    - `amplitudes`:
        The amplitudes for the GMM atomic volume representation.
    - `variances`:
        The variances for the GMM atomic volume representation.
    - `image_sign`: Set to dark-on-light if the experimental images are dark particles on
        a light background (most common for Relion stacks). Set to light-on-dark if the
        experimental images are light particles on a dark background (most common for
        cryoJAX generated data).
    - `dilated_mask`:
        An optional dilated mask to apply to the computed image and observed image.
    """

    amplitudes: Float[Array, "n_atoms n_gaussians_per_atom"]
    variances: Float[Array, "n_atoms n_gaussians_per_atom"]
    image_sign: Float[Array, ""]
    dilated_mask: DilatedMask | None
    integrator: cxs.GaussianMixtureProjection | cxs.AutoVolumeProjection

    def __init__(
        self,
        amplitudes: Float[Array, "n_atoms n_gaussians_per_atom"],
        variances: Float[Array, "n_atoms n_gaussians_per_atom"],
        data_sign: Literal["dark-on-light", "light-on-dark"],
        dilated_mask: DilatedMask | None = None,
        integrator: cxs.GaussianMixtureProjection | None = None,
    ):
        """Init the MargGaussianWhiteLogLikelihoodFn.

        **Arguments:**
        - `amplitudes`:
            The amplitudes for the GMM atomic volume representation.
        - `variances`:
            The variances for the GMM atomic volume representation.
        - `data_sign`:
            Set to dark-on-light if the experimental images are
            dark particles on a light background (most common for Relion stacks).
            Set to light-on-dark if the experimental images are light particles on a
            dark background (most common for cryoJAX generated data).
        - `dilated_mask`:
            An optional dilated mask to apply to the computed image and observed image.
        """
        assert (amplitudes > 0).all(), "Amplitudes must be positive."
        assert (variances > 0).all(), "Variances must be positive."
        assert data_sign in [
            "dark-on-light",
            "light-on-dark",
        ], "data_sign must be either 'dark-on-light' or 'light-on-dark'."
        image_sign = -1.0 if data_sign == "dark-on-light" else 1.0

        self.variances = variances
        self.amplitudes = amplitudes
        self.image_sign = jnp.asarray(image_sign)
        self.dilated_mask = dilated_mask
        if integrator is not None:
            self.integrator = integrator
        else:
            self.integrator = cxs.AutoVolumeProjection()

    def __call__(
        self,
        walker: Float[Array, "n_atoms 3"],
        image: Float[Array, "y x"],
        image_config: cxs.BasicImageConfig,
        pose: cxs.AbstractPose,
        transfer_theory: cxs.ContrastTransferTheory,
        per_particle_args: Any,
    ) -> Float:
        volume = cxs.GaussianMixtureVolume(
            walker,
            self.amplitudes,
            self.variances,
        )
        return likelihood_iso_gaussian_marg(
            volume=volume,
            image=image,
            image_config=image_config,
            pose=pose,
            transfer_theory=transfer_theory,
            dilated_mask=self.dilated_mask,
            image_sign=self.image_sign,
            integrator=self.integrator,
        )


class GaussianWhiteLogLikelihoodFn(AbstractImageToWalkerLogLikelihoodFn, strict=True):
    amplitudes: Float[Array, "n_atoms n_gaussians_per_atom"]
    variances: Float[Array, "n_atoms n_gaussians_per_atom"]
    image_sign: Float[Array, ""]
    dilated_mask: DilatedMask | None
    integrator: cxs.GaussianMixtureProjection | cxs.AutoVolumeProjection

    def __init__(
        self,
        amplitudes: Float[Array, "n_atoms n_gaussians_per_atom"],
        variances: Float[Array, "n_atoms n_gaussians_per_atom"],
        data_sign: Literal["dark-on-light", "light-on-dark"],
        dilated_mask: DilatedMask | None = None,
        integrator: cxs.GaussianMixtureProjection | None = None,
    ):
        """Init the GaussianWhiteLogLikelihoodFn.

        **Arguments:**
        - `amplitudes`:
            The amplitudes for the GMM atomic volume representation.
        - `variances`:
            The variances for the GMM atomic volume representation.
        - `data_sign`:
            Set to dark-on-light if the experimental images are
            dark particles on a light background (most common for Relion stacks).
            Set to light-on-dark if the experimental images are light particles on a
            dark background (most common for cryoJAX generated data).
        - `dilated_mask`:
            An optional dilated mask to apply to the computed image and observed image.
        """
        assert (amplitudes > 0).all(), "Amplitudes must be positive."
        assert (variances > 0).all(), "Variances must be positive."
        assert data_sign in [
            "dark-on-light",
            "light-on-dark",
        ], "data_sign must be either 'dark-on-light' or 'light-on-dark'."
        image_sign = -1.0 if data_sign == "dark-on-light" else 1.0

        self.variances = variances
        self.amplitudes = amplitudes
        self.image_sign = jnp.asarray(image_sign)
        self.dilated_mask = dilated_mask
        if integrator is not None:
            self.integrator = integrator
        else:
            self.integrator = cxs.AutoVolumeProjection()

    def __call__(
        self,
        walker: Float[Array, "n_atoms 3"],
        image: Float[Array, "y x"],
        image_config: cxs.BasicImageConfig,
        pose: cxs.AbstractPose,
        transfer_theory: cxs.ContrastTransferTheory,
        per_particle_args: Float[Array, ""],
    ) -> Float:
        volume = cxs.GaussianMixtureVolume(
            walker,
            self.amplitudes,
            self.variances,
        )
        return likelihood_gaussian_white_noise(
            volume=volume,
            image=image,
            image_config=image_config,
            pose=pose,
            transfer_theory=transfer_theory,
            dilated_mask=self.dilated_mask,
            integrator=self.integrator,
            image_sign=self.image_sign,
            per_particle_args=per_particle_args,
        )


def likelihood_gaussian_white_noise(
    volume: cxs.AbstractVolumeRepresentation,
    image: Float[Array, "y x"],
    image_config: cxs.BasicImageConfig,
    pose: cxs.AbstractPose,
    transfer_theory: cxs.ContrastTransferTheory,
    integrator: cxs.GaussianMixtureProjection | cxs.AutoVolumeProjection,
    dilated_mask: DilatedMask | None = None,
    image_sign: Float[Array, ""] = jnp.array(1.0),
    per_particle_args: Float[Array, ""] = jnp.array(1.0),
) -> Float:
    """
    Compute the likelihood of a walker given a Relion stack using an isotropic Gaussian
    likelihood function.

    **Arguments:**
    - `walker`: A `walker` that is, a point cloud representing an atomic model.
    - `relion_stack`: A cryojax `ParticleStack` object.
    - `amplitudes`: The amplitudes for the GMM atomic volume representation.
    - `variances`: The variances for the GMM atomic volume representation.
    - `dilated_mask`: An optional dilated mask to apply to the computed image.
    - `image_sign`: For this particular function the constant argument
        is the sign of the observed image. For typical Relion stacks this is -1.0.
        For data generated with cryoJAX this is 1.0.
    - `per_particle_args`: The noise variance for the likelihood function.

    **Returns:**
    - The log likelihood of the walker given the Relion stack.

    """

    noise_variance = per_particle_args

    image_model = cxs.make_image_model(
        volume,
        image_config,
        pose,
        transfer_theory,
        volume_integrator=integrator,
        normalizes_signal=True,
    )
    computed_image = image_model.simulate()
    observed_image = jnp.asarray(image)

    if dilated_mask is not None:
        mask2d = dilated_mask.project(pose, image_config)
    else:
        mask2d = jnp.ones_like(computed_image)

    computed_image = computed_image * mask2d
    observed_image = image_sign * observed_image * mask2d

    scale, offset = compute_optimal_scale_and_offset(computed_image, observed_image)

    return -jnp.sum((scale * computed_image - observed_image + offset) ** 2) / (
        2 * noise_variance
    )


def likelihood_iso_gaussian_marg(
    volume: cxs.AbstractVolumeRepresentation,
    image: Float[Array, "y x"],
    image_config: cxs.BasicImageConfig,
    pose: cxs.AbstractPose,
    transfer_theory: cxs.ContrastTransferTheory,
    integrator: cxs.GaussianMixtureProjection | cxs.AutoVolumeProjection,
    dilated_mask: DilatedMask | None = None,
    image_sign: Float[Array, ""] = jnp.array(1.0),
    per_particle_args: None = None,
) -> Float:
    """
    Compute the marginalized likelihood of a walker given a Relion stack using an
    isotropic Gaussian likelihood function where the variance has been marginalized.
    This is useful when the variance is not known or is not fixed.
    """
    assert per_particle_args is None, (
        "per_particle_args is not used in this function and should be None."
    )

    image_model = cxs.make_image_model(
        volume,
        image_config,
        pose,
        transfer_theory,
        volume_integrator=integrator,
        normalizes_signal=True,
    )
    computed_image = image_model.simulate()
    observed_image = jnp.asarray(image)

    if dilated_mask is not None:
        mask2d = dilated_mask.project(pose, image_config)
    else:
        mask2d = jnp.ones_like(computed_image)

    computed_image = computed_image * mask2d
    observed_image = image_sign * observed_image * mask2d

    scale, offset = compute_optimal_scale_and_offset(computed_image, observed_image)
    n_pixels = computed_image.size
    loss = -n_pixels * jnp.log(
        jnp.linalg.norm(scale * computed_image - observed_image + offset)
    )
    return loss


def likelihood_iso_gaussian_marg_in_mask(
    volume: cxs.AbstractVolumeRepresentation,
    image: Float[Array, "y x"],
    image_config: cxs.BasicImageConfig,
    pose: cxs.AbstractPose,
    transfer_theory: cxs.ContrastTransferTheory,
    integrator: cxs.GaussianMixtureProjection | cxs.AutoVolumeProjection,
    dilated_mask: DilatedMask | None = None,
    image_sign: Float[Array, ""] = jnp.array(1.0),
    per_particle_args: None = None,
) -> Float:
    """As `likelihood_iso_gaussian_marg`, but evaluated inside the mask.

    `likelihood_iso_gaussian_marg` multiplies the projected mask into both images
    and then takes every statistic over the whole box: the scale and offset come
    from unweighted means that include the zeroed region, the residual is summed
    over the box so each masked-out pixel contributes the fitted offset, and the
    number in front of the log is `computed_image.size`. Marginalising the variance
    under Jeffreys' prior puts the number of observations there, and the zeroed
    pixels are not observations -- they are identically zero in both images by
    construction. For a mask covering a fraction f of the box that inflates every
    log-likelihood by roughly 1/f.

    Here the projected mask is used as a *weight* instead. The images are left
    untouched, the fit and the residual are weighted by the mask, and the number in
    front of the log is the total mask weight. Negative values are clipped away
    first: the Fourier-slice projection of a sharp-edged mask rings, and a negative
    weight would subtract from both the fit and the residual sum.

    The total weight is the effective sample size, which is a convention rather
    than the result of the marginalisation -- that would be the count of pixels
    carrying any weight. The count is not used because, with the ringing, deciding
    which pixels those are needs a threshold, and the likelihood would then depend
    on an arbitrary constant. For a mask covering ~15% of the box the two differ by
    about 1.2x.

    With no mask every weight is one and this reduces exactly to
    `likelihood_iso_gaussian_marg`.
    """
    assert per_particle_args is None, (
        "per_particle_args is not used in this function and should be None."
    )

    image_model = cxs.make_image_model(
        volume,
        image_config,
        pose,
        transfer_theory,
        volume_integrator=integrator,
        normalizes_signal=True,
    )
    computed_image = image_model.simulate()
    observed_image = image_sign * jnp.asarray(image)

    if dilated_mask is not None:
        weights = jnp.clip(dilated_mask.project(pose, image_config), 0.0, None)
    else:
        weights = jnp.ones_like(computed_image)

    total_weight = jnp.sum(weights)
    c = jnp.sum(weights * computed_image) / total_weight
    o = jnp.sum(weights * observed_image) / total_weight
    cc = jnp.sum(weights * computed_image**2) / total_weight
    co = jnp.sum(weights * computed_image * observed_image) / total_weight

    scale = (co - c * o) / (cc - c**2)
    offset = o - scale * c

    residual = scale * computed_image + offset - observed_image
    loss = -0.5 * total_weight * jnp.log(jnp.sum(weights * residual**2))
    return loss
