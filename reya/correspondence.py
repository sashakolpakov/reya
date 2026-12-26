"""End-to-end soft registration with a global orientation check."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ._validation import as_faces, as_points, vertex_area_weights
from .robust import SoftRegistration, register_soft_nonrigid
from .soft import SoftCorrespondence
from .subsampling import SubsampledRefinement, refine_with_subsampling


@dataclass(frozen=True)
class SoftRegistrationResult:
    """Soft matches and the evidence for changing the geodesic orientation.

    The two fractions measure the source and target areas on which the
    sampling proposal differs substantially from the geodesic choice.
    """

    initial: SoftRegistration
    refinement: SubsampledRefinement
    source_disagreement: float
    target_disagreement: float

    @property
    def changed(self) -> bool:
        """Whether the final map changed from the geodesic choice."""
        return min(self.source_disagreement, self.target_disagreement) > 0.5

    @property
    def correspondence(self) -> SoftCorrespondence:
        if self.changed:
            return self.refinement.correspondence
        return self.refinement.geodesic.correspondence


def _disagreement(base, proposal, x, f, y, g):
    """Area fractions moving farther than 0.10 in normalized coordinates."""
    x, y = as_points(x), as_points(y)
    a = vertex_area_weights(x, as_faces(f, len(x)))
    b = vertex_area_weights(y, as_faces(g, len(y)))
    x = (x - x.mean(axis=0)) / np.sqrt(a.sum())
    y = (y - y.mean(axis=0)) / np.sqrt(b.sum())
    forward = np.linalg.norm(base.forward @ y - proposal.forward @ y, axis=1)
    backward = np.linalg.norm(base.backward @ x - proposal.backward @ x, axis=1)
    return float(a @ (forward > 0.10) / a.sum()), float(b @ (backward > 0.10) / b.sum())


def register_soft(
    src_vertices: np.ndarray,
    src_faces: np.ndarray,
    dst_vertices: np.ndarray,
    dst_faces: np.ndarray,
    *,
    k: int = 8,
    landmarks: ArrayLike | None = None,
    seed: int = 0,
) -> SoftRegistrationResult:
    """Register two meshes and use sampled patches to resolve global ambiguity.

    First run soft registration and geodesic refinement. Accept the patch
    vote only for a change affecting over half the area in each direction.
    This protects local parts from a decision based on whole-mesh averages.
    The optional seed controls patch sampling. The original registration
    route and any chart failure are available on the initial result.
    """
    meshes = src_vertices, src_faces, dst_vertices, dst_faces
    initial = register_soft_nonrigid(*meshes, k=k, landmarks=landmarks)
    check = refine_with_subsampling(initial.correspondence, *meshes, landmarks=landmarks, seed=seed)
    fractions = (0.0, 0.0)
    if check.changed:
        fractions = _disagreement(check.geodesic.correspondence, check.correspondence, *meshes)
    return SoftRegistrationResult(initial, check, *fractions)
