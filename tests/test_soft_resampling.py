import numpy as np
import pytest
from scipy.sparse import isspmatrix_csr

from benchmarks.soft_resampling import resample
from reya._validation import orient_outward, validate_closed_genus_zero
from ._meshes import asymmetric_surface, rotation


@pytest.mark.parametrize("count", [20, 66])
def test_resampling_on_original_faces_preserves_template_truth(count):
    vertices, faces = asymmetric_surface()
    points, triangles, weights = resample(vertices, faces, count, seed=91)
    assert points.shape == (count, 3)
    assert triangles.shape == (2 * count - 4, 3)
    validate_closed_genus_zero(points, triangles)
    np.testing.assert_array_equal(orient_outward(points, triangles), triangles)
    assert isspmatrix_csr(weights)
    assert weights.shape == (count, len(vertices))
    assert np.all(np.diff(weights.indptr) == 3)
    assert np.all(weights.data > 0)
    np.testing.assert_allclose(np.asarray(weights.sum(axis=1)).ravel(), 1)
    supports = weights.indices.reshape(count, 3)
    original = {tuple(sorted(row)) for row in faces}
    assert all(tuple(sorted(row)) in original for row in supports)
    np.testing.assert_array_equal(points, weights @ vertices)
    transform = rotation() * 2.5
    offset = np.array([2, -1, 4])
    np.testing.assert_allclose(
        weights @ (vertices @ transform + offset), points @ transform + offset
    )


def test_resampling_is_seeded_and_independent_of_global_rng():
    vertices, faces = asymmetric_surface(3)
    first = resample(vertices, faces, 94, 101)
    other = resample(vertices, faces, 94, 102)
    repeated = resample(vertices, faces, 94, 101)
    for i in (0, 1):
        np.testing.assert_array_equal(first[i], repeated[i])
        assert not np.array_equal(first[i], other[i])
    assert (first[2] != repeated[2]).nnz == 0
    # Different survivor sets, not merely different index permutations.
    assert set(first[2].argmax(axis=1).A1) != set(other[2].argmax(axis=1).A1)


def test_resampling_refuses_invalid_inputs():
    vertices, faces = asymmetric_surface()
    for count in (3, 12.5, len(vertices) + 1):
        with pytest.raises(ValueError, match="count"):
            resample(vertices, faces, count, 0)
    with pytest.raises(ValueError, match="closed"):
        resample(vertices, faces[:-1], 24, 0)
    vertices[faces[0, 0]] = vertices[faces[0, 1]]
    with pytest.raises(ValueError, match="degenerate"):
        resample(vertices, faces, 24, 0)
