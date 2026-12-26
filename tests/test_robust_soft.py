import numpy as np
import pytest
from scipy.sparse import isspmatrix_csr

from reya import refine_soft_correspondence, register_nonrigid
from reya.robust import register_soft_nonrigid
from ._meshes import asymmetric_surface, rotation


@pytest.fixture
def exhausted_flash(monkeypatch):
    message = "FLASH failed all 8 anchor trials: test exhaustion"

    def fail(*args, **kwargs):
        raise RuntimeError(message)

    # Exercise the real wrapper that combines both initializer failures.
    monkeypatch.setattr("reya.parameterization.flash_spherical_map", fail)
    return (
        "FLASH cotangent and mean-value initializers both failed; "
        f"cotangent: {message}; mean-value: {message}"
    )


def test_success_matches_direct_flash_and_refinement():
    source, faces = asymmetric_surface()
    target = source.copy()
    target[:, 1] += 0.05 * target[:, 0] ** 2
    args = source, faces, target, faces
    options = dict(k=4, landmarks=[(3, 3), (22, 22)])
    direct = register_nonrigid(*args, compute_surface_transfer=False)
    expected = refine_soft_correspondence(direct, source, target, **options)

    actual = register_soft_nonrigid(*args, **options)
    assert actual.method == "flash"
    assert actual.flash_failure is None
    assert actual.registration is not None
    np.testing.assert_allclose(actual.registration.rotation, direct.rotation)
    matches = actual.correspondence
    assert matches.selected_candidate == expected.selected_candidate
    assert matches.candidate_scores == pytest.approx(expected.candidate_scores)
    np.testing.assert_allclose(matches.forward.toarray(), expected.forward.toarray())
    np.testing.assert_allclose(matches.backward.toarray(), expected.backward.toarray())


def test_both_initializers_exhausted_recovers_permuted_similarity(exhausted_flash):
    source, faces = asymmetric_surface(3)
    permutation = np.random.default_rng(17).permutation(len(source))
    inverse = np.argsort(permutation)
    target = 2.5 * source[permutation] @ rotation().T + [3, -1, 2]
    actual = register_soft_nonrigid(source, faces, target, inverse[faces], k=5)
    assert actual.method == "intrinsic"
    assert actual.registration is None
    assert actual.flash_failure == exhausted_flash
    matches = actual.correspondence
    np.testing.assert_array_equal(matches.src_to_dst, inverse)
    np.testing.assert_array_equal(matches.dst_to_src, permutation)
    assert len(matches.candidate_scores) == 8
    assert matches.selected_candidate == min(
        matches.candidate_scores, key=matches.candidate_scores.get
    )
    for matrix in (matches.forward, matches.backward):
        assert isspmatrix_csr(matrix)
        assert matrix.shape == (len(source), len(target))
        assert np.isfinite(matrix.data).all()
        assert np.all(matrix.data > 0)
        assert np.all(np.diff(matrix.indptr) <= 5)
        np.testing.assert_allclose(np.asarray(matrix.sum(axis=1)).ravel(), 1)
    np.testing.assert_allclose(matches.forward @ target, target[inverse], atol=1e-10)
    np.testing.assert_allclose(matches.backward @ source, source[permutation], atol=1e-10)


def test_recovery_checks_target_when_source_flash_fails(exhausted_flash):
    vertices, faces = asymmetric_surface()
    with pytest.raises(ValueError, match="closed edge-manifold"):
        register_soft_nonrigid(vertices, faces, vertices, faces[:-1])


def test_unrelated_registration_error_propagates(monkeypatch):
    vertices, faces = asymmetric_surface()
    error = RuntimeError("conformal centering failed to converge")

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr("reya.robust.register_nonrigid", fail)
    with pytest.raises(RuntimeError) as caught:
        register_soft_nonrigid(vertices, faces, vertices, faces)
    assert caught.value is error
