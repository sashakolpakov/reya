Python API
==========

High-level registration
-----------------------

.. autofunction:: reya.register_nonrigid

.. autofunction:: reya.register_parameterizations

.. autoclass:: reya.RegistrationResult
   :members:

.. autoclass:: reya.RotationRefinement
   :members:

Spherical alignment
-------------------

.. autofunction:: reya.register_spherical_maps

.. autofunction:: reya.register_weighted_sphere

.. autoclass:: reya.InertiaAlignment
   :members:

Uniformization and transfer
---------------------------

.. autofunction:: reya.spherical_parameterize

.. autoclass:: reya.ParameterizationResult
   :members:

.. autofunction:: reya.locate_spherical_points

.. autoclass:: reya.SurfaceTransfer
   :members:

Explicit topology adapters
--------------------------

These opt-in operations preserve the raw vertex array as an exact prefix and
append any new vertices. They change topology and must not be interpreted as a
geometric reconstruction certificate.

.. autofunction:: reya.cap_boundary_loops

.. autoclass:: reya.BoundaryCompletion
   :members:

.. autofunction:: reya.normalize_vertex_links

.. autoclass:: reya.VertexLinkNormalization
   :members:

.. autoclass:: reya.VertexLinkSplit
   :members:

.. autofunction:: reya.compress_handles

.. autoclass:: reya.HandleCompression
   :members:

.. autoclass:: reya.GeneratorCycle
   :members:

Möbius centering
----------------

.. autofunction:: reya.mobius_center

.. autoclass:: reya.CenteringResult
   :members:

.. autofunction:: reya.mobius_transform
