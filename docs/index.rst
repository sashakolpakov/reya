REYA
====

REYA aligns unordered 3D point clouds and deforming triangle meshes.
Both interfaces return sparse maps for transferring measurements
between inputs of different sizes.

.. code-block:: console

   $ python -m pip install git+https://github.com/sashakolpakov/reya.git

**Point clouds.** Start with one position per row. The
:doc:`point cloud guide <point-clouds>` covers density fitting, directed
networks and matching groups of sites such as synapses on a neuron.

.. code-block:: python

   from reya.pointcloud import register_point_clouds

   fit = register_point_clouds(source, target)
   aligned = fit.transform(source)
   values_on_source = fit.correspondence.forward @ target_values

**Meshes.** Supply connected, closed, orientable surfaces of genus zero.
Use soft correspondence for interpolation or conformal registration
for target faces and barycentric coordinates.

.. code-block:: python

   from reya.correspondence import register_soft

   result = register_soft(source_vertices, source_faces, target_vertices, target_faces)
   matches = result.correspondence
   target_indices = matches.src_to_dst
   values_on_source = matches.forward @ target_values

:doc:`Try the runnable examples <getting-started>`, browse the :doc:`api`,
:doc:`read the results <results-overview>` or :doc:`run the offline kits <reproduce>`.

.. toctree::
   :maxdepth: 1
   :caption: Using REYA

   getting-started
   point-clouds
   api
   reproduce
   soft-benchmarks

.. toctree::
   :maxdepth: 1
   :caption: Methods

   method
   variational-uniformizer
   rivin
   terms
   cloud-scaffolds
   theory
   failure-modes

.. toctree::
   :maxdepth: 1
   :caption: Benchmarks and research

   results-overview
   evidence
   faust
   surface-audit
   becos
   benchmark-plan
   manuscript

`Source code <https://github.com/sashakolpakov/reya>`_ ·
`Report an issue <https://github.com/sashakolpakov/reya/issues>`_
