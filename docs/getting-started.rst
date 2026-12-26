Getting started
===============

Install
-------

REYA 0.1.0 requires Python 3.10 or later, NumPy and SciPy. To install
from the repository with Git available, run

.. code-block:: console

   $ python -m pip install git+https://github.com/sashakolpakov/reya.git

For development, clone the repository and install the test and documentation
dependencies in a virtual environment. See :doc:`reproduce` for the commands.

Match unordered points
----------------------

This example shuffles and moves a cloud. It uses the known order to
check the result after fitting.

.. code-block:: python

   import numpy as np
   from reya.pointcloud import register_point_clouds

   rng = np.random.default_rng(42)
   source = rng.normal(size=(256, 3)) * [1.5, 0.8, 0.4]
   order = rng.permutation(len(source))
   target = 2 * source[order] + [3, 1, -2]
   fit = register_point_clouds(source, target)
   matches = fit.correspondence
   np.testing.assert_array_equal(order[matches.src_to_dst], np.arange(len(source)))

   target_values = source[order, 0]
   np.testing.assert_allclose(matches.forward @ target_values, source[:, 0])

For noisy samples, try ``fit.refine()``. To explore the other point
cloud workflows, run these examples from a clone or the extracted
point cloud kit. They generate their own inputs.

.. code-block:: sh

   python -m examples.point_clouds
   python -m examples.point_density
   python -m examples.partial_points
   python -m examples.point_sites --resample

The examples cover extra measurements, density fitting without an
initial pose, directed graphs with missing points and resampled sites
around identical centers. See :doc:`point-clouds` for the corresponding
interfaces and the fruit fly brain experiments.

Match a bent surface
--------------------

The example creates an asymmetric ellipsoid, bends it, shuffles its
vertices and moves it into a different coordinate frame. It runs without
downloads. The known permutation lets us evaluate the result.

.. code-block:: python

   import numpy as np
   from scipy.spatial import ConvexHull
   from reya.correspondence import register_soft

   rng = np.random.default_rng(17)
   p = rng.normal(size=(320, 3))
   p /= np.linalg.norm(p, axis=1, keepdims=True)
   faces = ConvexHull(p).simplices
   x = p * [1.4, 0.8, 1.1]
   x[:, 1] += 0.18 * x[:, 0] ** 2

   bent = x.copy()
   bent[:, 2] += 0.07 * x[:, 0] ** 2
   order = rng.permutation(len(x))
   y = bent[order] + [0.5, 2.0, -1.0]
   target_faces = np.argsort(order)[faces]

   result = register_soft(x, faces, y, target_faces)
   matches = result.correspondence
   expected = y[np.argsort(order)]
   error = np.linalg.norm(matches.forward @ y - expected, axis=1)
   print("Mean position error", error.mean())

With your own data, supply floating-point vertex arrays with three
coordinates per row and integer triangle arrays with three zero-based
indices per row. Each face array must refer to its own vertex order.
Use the point cloud interface directly when only positions are available.

Transfer measurements
---------------------

For a source with :math:`n` vertices and a target with :math:`m` vertices,
``matches.forward`` has shape :math:`n \times m`. Each row lists the target
vertices and weights used to interpolate a measurement at one source
vertex. The reverse map is fitted separately. Keep the data in the
corresponding mesh's vertex order.

.. code-block:: python

   target_values = y[:, 2]
   source_values = matches.forward @ target_values
   target_estimate = matches.backward @ source_values
   assert source_values.shape == (len(x),)
   assert target_estimate.shape == (len(y),)
   np.testing.assert_allclose(matches.forward @ np.ones(len(y)), 1.0)

   # Transfer a discrete label using the strongest individual match.
   target_labels = (y[:, 2] > -1).astype(int)
   source_labels = target_labels[matches.src_to_dst]

Both maps preserve constant fields. A round trip can smooth details, and
the weighted mean of several target positions can lie off the surface.
Use the conformal route below if you need a point on a target triangle.

Check orientation
-----------------

``result.initial.method`` reports how the first map was obtained.
``"flash"`` means the spherical charts succeeded. If both initializers fail,
``"intrinsic"`` uses surface eigenfunctions and normals. Inspect
``result.initial.flash_failure`` for the reason. The intrinsic route has no
spherical chart.

The geodesic step proposes orientations using distances along mesh edges.
A second check compares local surface patches in both directions. Each
alternative earns one vote for every draw on which it improves both
directions. A proposed change needs at least eight wins out of nine and
more than 3% lower mean patch error. The final decision also requires a
substantial change over most of both surfaces. See
:ref:`the orientation tests <geodesic-orientation>` for details.

.. code-block:: python

   print(result.initial.method)
   print("Votes", result.refinement.votes)
   print("Patch proposal", result.refinement.changed)
   print("Accepted change", result.changed)
   print("Areas in disagreement", result.source_disagreement, result.target_disagreement)

Empty votes mean there was no close alternative to compare. A unanimous
vote can still favor the wrong side. Exact symmetries require an external
cue if the two orientations have different meanings. If you know one
matching vertex pair away from the symmetry axes, supply it as a landmark.
The example uses the known permutation to simulate that information.

.. code-block:: python

   i = int(np.argmax(x[:, 0]))
   j = int(np.argsort(order)[i])
   guided = register_soft(x, faces, y, target_faces, landmarks=[(i, j)])

Landmarks guide selection. They do not force interpolation at the given
vertices. The soft map has no guarantee of being one-to-one.

Find points on target triangles
-------------------------------

The conformal registration returns a separate transfer. It can raise an
error if the spherical map fails. For each query, use the target face and
its three weights to reconstruct the position.

.. code-block:: python

   from reya import register_nonrigid

   registration = register_nonrigid(x, faces, y, target_faces)
   transfer = registration.surface_transfer
   triangles = y[registration.target_parameterization.faces[transfer.face_indices]]
   positions = np.einsum("ij,ijk->ik", transfer.barycentric, triangles)
   np.testing.assert_allclose(positions, transfer.surface_points, atol=1e-10)

The soft solver can select a different rotation. Use the transfer returned
by the conformal registration only with that registration.
