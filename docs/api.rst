Python API
==========

Point clouds
------------

See :doc:`point-clouds` for data preparation and evaluation.

.. autofunction:: reya.pointcloud.register_point_clouds

.. autofunction:: reya.pointcloud.register_point_coupling

.. autofunction:: reya.pointcloud.match_point_features

.. autofunction:: reya.pointcloud.supported_point_pairs

.. autofunction:: reya.pointcloud.rank_point_pairs

.. autofunction:: reya.pointcloud.expand_point_candidates

.. autofunction:: reya.pointcloud.point_site_features

.. autofunction:: reya.pointcloud.supplement_point_candidates

.. autofunction:: reya.pointcloud.rank_point_sites

.. autofunction:: reya.pointcloud.point_site_weights

.. autofunction:: reya.pointcloud.rank_site_weights

.. autoclass:: reya.pointcloud.SiteEvidence
   :members:

.. autofunction:: reya.pointcloud.rank_site_consensus

.. py:class:: reya.pointcloud.PointCloudRegistration

   The registration returns a :class:`reya.soft.SoftCorrespondence` in
   ``correspondence`` and a four-dimensional orthogonal matrix in
   ``rotation``. The matrix acts on balanced, lifted row vectors.
   Use ``transform`` to apply the complete map to original coordinates.

   .. automethod:: reya.pointcloud.PointCloudRegistration.transform

   .. automethod:: reya.pointcloud.PointCloudRegistration.density

   .. automethod:: reya.pointcloud.PointCloudRegistration.refine

   .. automethod:: reya.pointcloud.PointCloudRegistration.refine_density

   .. automethod:: reya.pointcloud.PointCloudRegistration.residual_scales

.. autoclass:: reya.pointcloud.PointCloudRefinement
   :members:

Surface registration
--------------------

.. autofunction:: reya.register_nonrigid

.. autofunction:: reya.register_parameterizations

.. autoclass:: reya.RegistrationResult
   :members:

.. autoclass:: reya.RotationRefinement
   :members:

Soft correspondence
-------------------

Use the same vertex ordering in all stages. The optional geodesic step
can refine either a spherical or an intrinsic result. See the
:ref:`orientation checks <geodesic-orientation>`
for the selection rule.

.. autofunction:: reya.correspondence.register_soft

.. autoclass:: reya.correspondence.SoftRegistrationResult
   :members:

.. autofunction:: reya.robust.register_soft_nonrigid

.. autoclass:: reya.robust.SoftRegistration
   :members:

.. autofunction:: reya.refine_soft_correspondence

.. autoclass:: reya.soft.SoftCorrespondence
   :members:

.. autofunction:: reya.geodesic.refine_with_geodesics

.. autoclass:: reya.geodesic.GeodesicRefinement
   :members:

.. autoclass:: reya.geodesic.MapQuality
   :members:

.. autofunction:: reya.subsampling.refine_with_subsampling

.. autoclass:: reya.subsampling.SubsampledRefinement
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
