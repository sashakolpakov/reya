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
    select_registration_sign_candidate,
)
from .soft import SoftCorrespondence, refine_soft_correspondence
from .sign_sync import (
    BidirectionalSignConsensus,
    RegistrationCollectionSignRefinement,
    SignSynchronization,
    refine_registration_collection_signs,
    synchronize_bidirectional_registration_signs,
    synchronize_registration_signs,
    synchronize_sign_candidates,
)
from .transfer import SurfaceTransfer, locate_spherical_points
from .topology_repair import (
    CancelingFacePair,
    CancelingFacePairNormalization,
    DegenerateFaceFlip,
    DegenerateFaceNormalization,
    GeneratorCycle,
    HandleCompression,
    VertexLinkNormalization,
    VertexLinkSplit,
    compress_handles,
    normalize_canceling_face_pairs,
    normalize_degenerate_faces,
    normalize_vertex_links,
)

__all__ = [
    "CenteringResult",
    "BoundaryCompletion",
    "BidirectionalSignConsensus",
    "InertiaAlignment",
    "ParameterizationResult",
    "RegistrationResult",
    "RegistrationCollectionSignRefinement",
    "RotationRefinement",
    "SignSynchronization",
    "SoftCorrespondence",
    "SurfaceTransfer",
    "CancelingFacePair",
    "CancelingFacePairNormalization",
    "DegenerateFaceFlip",
    "DegenerateFaceNormalization",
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
    "normalize_degenerate_faces",
    "normalize_vertex_links",
    "register_parameterizations",
    "register_spherical_maps",
    "refine_registration_collection_signs",
    "refine_soft_correspondence",
    "select_registration_sign_candidate",
    "spherical_parameterize",
    "synchronize_registration_signs",
    "synchronize_bidirectional_registration_signs",
    "synchronize_sign_candidates",
    "weighted_inertia",
]
