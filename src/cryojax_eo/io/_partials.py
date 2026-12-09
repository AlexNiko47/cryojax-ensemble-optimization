from pathlib import Path

import numpy as np
from jaxtyping import Float


_PARTIAL_GLOB = "partial_*.npz"


def partial_likelihoods_filename(structure_index: int, stem: str) -> str:
    """Name of the partial file holding one structure's log-likelihoods."""
    return f"partial_{structure_index:04d}_{stem}.npz"


def save_partial_likelihoods(
    path_to_output_dir: str | Path,
    structure_index: int,
    stem: str,
    likelihoods: Float[np.ndarray, " n_images"],
) -> Path:
    """
    Writes the per-image log-likelihoods of a single structure to its own `.npz`.

    Each structure gets a separate file so that independent jobs of a job array
    never write to the same path. Combine them with `load_partial_likelihoods`.

    **Arguments:**

    - `path_to_output_dir`: Directory the partial file is written to. Created if
                            it does not exist.
    - `structure_index`: Index of the structure in `path_to_structural_files`.
                         Only used to make the filename unique and sortable.
    - `stem`: Key the likelihoods are stored under, i.e. the filename of the
              structural file without its path or extension.
    - `likelihoods`: Per-image log-likelihoods of this structure.

    **Returns:**

    The path the partial file was written to.
    """
    path_to_output_dir = Path(path_to_output_dir)
    path_to_output_dir.mkdir(parents=True, exist_ok=True)
    path_to_partial = path_to_output_dir / partial_likelihoods_filename(
        structure_index, stem
    )
    np.savez(path_to_partial, **{stem: np.asarray(likelihoods)})
    return path_to_partial


def load_partial_likelihoods(
    path_to_output_dir: str | Path,
    path_to_structural_files: list[str | Path],
) -> tuple[dict[str, np.ndarray], Float[np.ndarray, "n_images n_walkers"]]:
    """
    Merges the partial files of a job array into one log-likelihood matrix.

    **Arguments:**

    - `path_to_output_dir`: Directory holding the `partial_*.npz` files.
    - `path_to_structural_files`: The structural files in the order their
                                  likelihoods should appear in the matrix. Their
                                  filename stems key into the partial files.

    **Returns:**

    A tuple of the per-structure likelihoods, keyed by stem in the order of
    `path_to_structural_files`, and the `(n_images, n_walkers)` matrix.
    """
    path_to_output_dir = Path(path_to_output_dir)
    paths_to_partials = sorted(path_to_output_dir.glob(_PARTIAL_GLOB))
    if len(paths_to_partials) == 0:
        raise FileNotFoundError(
            f"No {_PARTIAL_GLOB} files found in {path_to_output_dir}. "
            "Run the per-structure jobs with --structure-index first."
        )

    loaded = {}
    for path_to_partial in paths_to_partials:
        with np.load(path_to_partial) as data:
            loaded.update({key: data[key] for key in data.files})

    stems = [Path(file).stem for file in path_to_structural_files]
    missing = [stem for stem in stems if stem not in loaded]
    if len(missing) > 0:
        raise KeyError(
            f"No partial likelihoods found for {missing}. Run a job with "
            "--structure-index set to each missing structure before combining."
        )

    likelihoods_dict = {stem: loaded[stem] for stem in stems}
    likelihood_matrix = np.column_stack([likelihoods_dict[stem] for stem in stems])
    return likelihoods_dict, likelihood_matrix
