"""Non-rigid correspondence for closed genus-zero triangle meshes."""

from .mobius import CenteringResult, mobius_center, mobius_transform
from .completion import BoundaryCompletion, cap_boundary_loops
from .inertia import InertiaAlignment, register_weighted_sphere, weighted_inertia
from .parameterization import ParameterizationResult, spherical_parameterize
from .registration import (
    RegistrationResult,
    register_nonrigid,
    register_spherical_maps,
)
from .transfer import SurfaceTransfer, locate_spherical_points

__all__ = [
    "CenteringResult",
    "BoundaryCompletion",
    "InertiaAlignment",
    "ParameterizationResult",
    "RegistrationResult",
    "SurfaceTransfer",
    "mobius_center",
    "mobius_transform",
    "cap_boundary_loops",
    "locate_spherical_points",
    "register_weighted_sphere",
    "register_nonrigid",
    "register_spherical_maps",
    "spherical_parameterize",
    "weighted_inertia",
]
