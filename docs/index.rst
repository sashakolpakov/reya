REYA
====

Align :doc:`unordered point clouds <point-clouds>` by position and optionally
use extra measurements and connections to rank the matches. REYA also
matches deforming triangle meshes. The meshes can have different
vertex counts, triangulations and poses. Each surface must be connected,
closed, orientable and genus zero.

Use **soft correspondence** to interpolate vertex data in either direction.
For target face indices and barycentric coordinates, use **conformal
registration**. The two methods can select different orientations.

.. code-block:: console

   $ python -m pip install git+https://github.com/sashakolpakov/reya.git

.. code-block:: python

   from reya.correspondence import register_soft

   result = register_soft(source_vertices, source_faces, target_vertices, target_faces)
   matches = result.correspondence
   target_indices = matches.src_to_dst
   values_on_source = matches.forward @ target_values

:doc:`Get started with a runnable example <getting-started>`, browse the
:doc:`api`, or :doc:`reproduce the benchmarks <reproduce>`.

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
