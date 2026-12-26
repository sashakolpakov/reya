# Examples

From the repository root, install the package and run the offline examples.

```sh
python -m pip install .
python examples/point_clouds.py
python examples/soft_correspondence.py
```

## Point clouds

`point_clouds.py` bends and shuffles a cloud, then adds noise. It compares the
global conformal map and local refinement on position matching and scalar
transfer. Both stages see only coordinates. The known shuffle is used to
attach the test field and evaluate the matches. The last comparison adds
three synthetic measurements per point with independent observation noise.
It ranks targets using both the fitted positions and these measurements.

## Triangle meshes

`soft_correspondence.py` independently samples 384 and 640 points on a surface with an
asymmetric bump. It bends and rotates the target, then transfers a scalar
field to the source. The field is the original horizontal coordinate. Only
the final error calculation uses this known relationship.

The script checks constant-field preservation and reports the mean absolute
error in the original coordinate units. To use your own data, replace the
two calls to `surface` with your mesh loader and supply one value or one
vector per target vertex.
