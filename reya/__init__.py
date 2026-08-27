"""Non-rigid correspondence for closed genus-zero triangle meshes."""

from .mobius import (
    CenteringResult,
    apply_mobius_sequence,
    mobius_center,
    mobius_transform,
)
from .completion import BoundaryCompletion, cap_boundary_loops
from .inertia import InertiaAlignment, register_weighted_sphere, weighted_inertia
from .parameterization import ParameterizationResult, spherical_parameterize
from .registration import (
    RegistrationResult,
    RotationRefinement,
    register_nonrigid,
    register_parameterizations,
    register_spherical_maps,
)
from .transfer import SurfaceTransfer, locate_spherical_points
from .topology_repair import (
    CancelingFacePair,
    CancelingFacePairNormalization,
    GeneratorCycle,
    HandleCompression,
    VertexLinkNormalization,
    VertexLinkSplit,
    compress_handles,
    normalize_canceling_face_pairs,
    normalize_vertex_links,
)

__all__ = [
    "CenteringResult",
    "BoundaryCompletion",
    "InertiaAlignment",
    "ParameterizationResult",
    "RegistrationResult",
    "RotationRefinement",
    "SurfaceTransfer",
    "CancelingFacePair",
    "CancelingFacePairNormalization",
    "GeneratorCycle",
    "HandleCompression",
    "VertexLinkNormalization",
    "VertexLinkSplit",
    "mobius_center",
    "mobius_transform",
    "apply_mobius_sequence",
    "cap_boundary_loops",
    "compress_handles",
    "locate_spherical_points",
    "register_weighted_sphere",
    "register_nonrigid",
    "normalize_canceling_face_pairs",
    "normalize_vertex_links",
    "register_parameterizations",
    "register_spherical_maps",
    "spherical_parameterize",
    "weighted_inertia",
]
