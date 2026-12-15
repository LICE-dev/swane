"""Phantom anatomy centroids — the pre-release "ground truth", built with the phantom.

The pre-release sweep grades every result against what the phantom *actually*
contains: the RAS-millimetre centre of mass of the brain, the motor cortex
(whole and per hemisphere), the corticospinal corridor, the venous sinuses (whole and per hemisphere) and the
SEEG contacts. All of these are a deterministic function of the very
:class:`~swane.tests.helpers.phantom.tissue.TissueModel` the generator renders
the DICOM from (plus the pure-geometry SEEG trajectories), so the ground truth
is a *property of the phantom*, not an independent quantity.

Because of that, it is computed once — at phantom build time, when the tissue
model is already in hand — and cached beside the DICOM as ``ground_truth.json``
under the phantom's own cache key. The pre-release run then loads it instead of
rebuilding the tissue model a second time. A phantom cached before this file
existed simply has no sidecar; :meth:`GroundTruth.load
<swane.tests.prerelease.checks.GroundTruth.load>` falls back to recomputing it,
so old caches keep working unchanged.

Nothing here reads FSL, its atlases, or the XTRACT data: the centroids come
from our own tissue model and our own closed-form SEEG geometry.
"""

from __future__ import annotations

import json
import os

import numpy as np

#: Sidecar file written into the phantom subject directory, next to the DICOM
#: and ``manifest.json``. Keyed implicitly by the phantom's cache directory,
#: which already hashes ``GENERATOR_VERSION`` + profile + anatomy fingerprint, so
#: a stale sidecar can never outlive the phantom it describes.
GROUND_TRUTH_FILENAME = "ground_truth.json"


def world_x_ras(shape, affine: np.ndarray) -> np.ndarray:
    """World-space RAS x coordinate of every voxel of ``shape``, given ``affine``.

    Computed from ``affine`` rather than assumed from array layout, so it is
    correct whatever the grid's orientation -- in particular for a *result*
    image that has been resampled onto the reference/T1 grid by registration,
    whose axis order/direction need not match the phantom's native grid.
    """
    ii, jj, kk = np.indices(shape, dtype=np.float32)
    return affine[0, 0] * ii + affine[0, 1] * jj + affine[0, 2] * kk + affine[0, 3]


def centre_of_mass_ras(weights: np.ndarray, affine: np.ndarray):
    """Intensity-weighted centre of mass, in RAS millimetres."""
    total = float(weights.sum())
    if not np.isfinite(total) or total <= 0:
        return None
    grid = np.indices(weights.shape, dtype=float)
    voxel = np.array([float((grid[i] * weights).sum()) / total for i in range(3)])
    return affine[:3, :3].dot(voxel) + affine[:3, 3]


def compute_centres(model) -> dict:
    """Feature centroids in RAS millimetres, derived from a built tissue model.

    Returns a ``feature -> (x, y, z)`` dict of numpy arrays. Features whose mask
    is empty in this model are simply omitted (their centre of mass is
    undefined). Used both at phantom build time (the model is already in hand)
    and by the ground-truth fallback (which rebuilds the model first), so the
    cached answer and the recomputed one are identical by construction.
    """
    from swane.tests.helpers.phantom.sequences import RS_POSTERIOR_BOX
    from swane.tests.helpers.phantom.tissue import TissueClass as TC

    sinus = model.labels == TC.VENOUS_SINUS
    # Same hemisphere split the phantom generator itself uses to opacify
    # ct_angiography2/ct_angiography3 one side each (world x > 0 = right; see
    # helpers/phantom/sequences.py:_apply_side_override), so the L/R ground
    # truth matches how the phantom was actually built.
    wx = world_x_ras(sinus.shape, model.affine)
    # The AF and OR corridors are bilateral; split them into hemispheres on the
    # RAS x sign, the same convention used for the venous sinuses above.
    af = getattr(model, "af", None)
    orad = getattr(model, "optic_radiation", None)
    # Posterior resting-state network: cortical grey matter inside the RAS box
    # the BOLD generator draws it from (the motor network is ``precentral``).
    ii, jj, kk = np.indices(model.labels.shape, dtype=np.float32)
    world = [
        model.affine[a, 0] * ii
        + model.affine[a, 1] * jj
        + model.affine[a, 2] * kk
        + model.affine[a, 3]
        for a in range(3)
    ]
    rs_posterior = np.isin(model.labels, [TC.CORTICAL_GM, TC.PRECENTRAL_GM])
    for coord, (low, high) in zip(world, (RS_POSTERIOR_BOX[k] for k in "ras")):
        rs_posterior &= (coord >= low) & (coord <= high)
    features = [
        ("brain", np.isin(model.labels, [TC.CORTICAL_GM, TC.DEEP_GM, TC.WM])),
        ("precentral", model.precentral),
        # Per hemisphere too: the task fMRI phantom activates the left motor
        # cortex for condition A and the right one for B (sequences.py).
        ("precentral_L", model.precentral & (wx < 0)),
        ("precentral_R", model.precentral & (wx > 0)),
        ("cst", model.cst),
        ("rs_posterior", rs_posterior),
        ("venous_sinus", sinus),
        ("venous_sinus_L", sinus & (wx < 0)),
        ("venous_sinus_R", sinus & (wx > 0)),
    ]
    if af is not None:
        features += [("af_l", af & (wx < 0)), ("af_r", af & (wx > 0))]
    if orad is not None:
        features += [("or_l", orad & (wx < 0)), ("or_r", orad & (wx > 0))]

    centres = {}
    for name, mask in features:
        centre = centre_of_mass_ras(np.asarray(mask, dtype=float), model.affine)
        if centre is not None:
            centres[name] = centre

    # SEEG contacts are pure RAS-mm geometry (see
    # helpers/phantom/dataset.py:seeg_trajectories), not derived from the tissue
    # model -- their centroid needs no affine/voxel grid.
    from swane.tests.helpers.phantom.dataset import seeg_contact_points

    centres["seeg"] = seeg_contact_points().mean(axis=0)
    return centres


def build_centres() -> dict:
    """Build the phantom tissue model from scratch and return its feature centres.

    The fallback path for a phantom cache that predates the on-disk sidecar:
    rebuilds the tissue model (the expensive step this cache is meant to avoid)
    and derives the centroids from it.
    """
    from swane.tests.helpers.phantom.tissue import build_tissue_model

    return compute_centres(build_tissue_model())


def save_ground_truth(subject_dir: str, centres: dict) -> str:
    """Serialise feature centres as ``ground_truth.json`` in ``subject_dir``."""
    path = os.path.join(subject_dir, GROUND_TRUTH_FILENAME)
    payload = {
        name: np.asarray(centre, dtype=float).tolist()
        for name, centre in centres.items()
    }
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)
    return path


def load_centres(subject_dir: str) -> dict | None:
    """Read cached feature centres from ``subject_dir``, or ``None`` if absent.

    ``None`` means "this phantom cache predates the sidecar" (or was written by
    an interrupted build): the caller recomputes the centres instead.
    """
    path = os.path.join(subject_dir, GROUND_TRUTH_FILENAME)
    if not os.path.isfile(path):
        return None
    with open(path) as handle:
        payload = json.load(handle)
    return {name: np.asarray(value, dtype=float) for name, value in payload.items()}
