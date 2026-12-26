# Examples

From the repository root, install the package and run the offline example.

```sh
python -m pip install .
python examples/soft_correspondence.py
```

The example independently samples 384 and 640 points on a surface with an
asymmetric bump. It bends and rotates the target, then transfers a scalar
field to the source. The field is the original horizontal coordinate. Only
the final error calculation uses this known relationship.

The script checks constant-field preservation and reports the mean absolute
error in the original coordinate units. To use your own data, replace the
two calls to `surface` with your mesh loader and supply one value or one
vector per target vertex.
