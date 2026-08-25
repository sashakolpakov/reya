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
    register_nonrigid,
    register_parameterizations,
    register_spherical_maps,
)
from .transfer import SurfaceTransfer, locate_spherical_points
from .topology_repair import (
    GeneratorCycle,
    HandleCompression,
    VertexLinkNormalization,
    VertexLinkSplit,
    compress_handles,
    normalize_vertex_links,
)
from .bulk import (
    BULK_CHARGE_SIZE,
    BulkAlignment,
    BulkCharge,
    BulkTransfer,
    SheetedSurface,
    register_continuous_bulk,
    sheeted_surface_from_repair,
)
from .bulk_hierarchy import (
    BulkHierarchy,
    HierarchicalBulkMap,
    HierarchicalBulkRegistration,
    HierarchySampleCertificate,
    HierarchyRound,
    IntrinsicUniformizationReceipt,
    NativeEvaluationReceipt,
    PhysicalQuadrature,
    ProxyMesh,
    build_bulk_hierarchy,
    uniformize_bulk_hierarchy,
    validate_bulk_hierarchy,
)

__all__ = [
    "CenteringResult",
    "BoundaryCompletion",
    "InertiaAlignment",
    "ParameterizationResult",
    "RegistrationResult",
    "SurfaceTransfer",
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
    "normalize_vertex_links",
    "register_parameterizations",
    "register_spherical_maps",
    "spherical_parameterize",
    "weighted_inertia",
    "BULK_CHARGE_SIZE",
    "BulkAlignment",
    "BulkCharge",
    "BulkTransfer",
    "SheetedSurface",
    "register_continuous_bulk",
    "sheeted_surface_from_repair",
    "BulkHierarchy",
    "HierarchicalBulkMap",
    "HierarchicalBulkRegistration",
    "HierarchySampleCertificate",
    "HierarchyRound",
    "IntrinsicUniformizationReceipt",
    "NativeEvaluationReceipt",
    "PhysicalQuadrature",
    "ProxyMesh",
    "build_bulk_hierarchy",
    "uniformize_bulk_hierarchy",
    "validate_bulk_hierarchy",
]
