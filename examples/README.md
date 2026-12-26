# Examples

From the repository root, install the package and run the offline examples.

```sh
python -m pip install .
python examples/point_clouds.py
python examples/point_density.py
python examples/partial_points.py
python examples/point_sites.py
python examples/soft_correspondence.py
```

## Point clouds

All four examples also run in the extracted point cloud kit. Use
`python -m examples.point_density`, for instance, to load the kit's own
copy of REYA. The full offline benchmark records the density, network
and resampled site results alongside its two geometry profiles.

`point_clouds.py` bends and shuffles a cloud, then adds noise. It compares the
global conformal map and local refinement on position matching and scalar
transfer. Both stages see only coordinates. The known shuffle is used to
attach the test field and evaluate the matches. The last comparison adds
three synthetic measurements per point with independent observation noise.
It ranks targets using both the fitted positions and these measurements.

`point_density.py` fits two partial observations of interleaved populations
with different displacements. It compares uniform and reciprocal mass,
then shows how noisy measurements help local refinement.

`partial_points.py` observes one synthetic network twice. Each view has
missing points, missing edges and noisy measurements. It uses directed
partners to distinguish similar points and computes a reverse map.
It compares precision and recall at two cutoffs on the reciprocal scores.

`point_sites.py` gives pairs of objects identical centers but different
directions of spread. The two instruments sample different numbers
of sites around each object. Starting with just one candidate per row,
REYA aligns the site coordinates and uses them to expand both maps.
The example counts true pairs before expansion, after expansion and
after one-to-one assignment. It reports how many accepted matches
came from the wider search alone.
Run `python examples/point_sites.py --resample` to pool ten seeds
with 36 and 50 sites per point, then 12 and 17. Each trial uses
300 known identities and independent observations on each side.

## Triangle meshes

`soft_correspondence.py` independently samples 384 and 640 points on a surface with an
asymmetric bump. It bends and rotates the target, then transfers a scalar
field to the source. The field is the original horizontal coordinate. Only
the final error calculation uses this known relationship.

The script checks constant-field preservation and reports the mean absolute
error in the original coordinate units. To use your own data, replace the
two calls to `surface` with your mesh loader and supply one value or one
vector per target vertex.
