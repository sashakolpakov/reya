from dataclasses import replace

import numpy as np
import pytest
from scipy.sparse import eye

from reya.geodesic import _extrema, _operators, refine_with_geodesics
from reya.registration import _soft_neighbors
from reya.robust import _mesh
from reya.soft import SoftCorrespondence
from ._meshes import asymmetric_surface, octasphere, rotation


def _star(directions):
    axes = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
    peaks = np.exp(5 * (directions @ axes.T - 1)) @ [1.65, 1.5, 1.3, 1.1]
    return directions * (1 + peaks[:, None]) * [1, 1.02, 0.95]


def _identity(n):
    return SoftCorrespondence(eye(n, format="csr"), eye(n, format="csr"), "test", {"test": 0})


@pytest.mark.parametrize("level,angle", [(3, 0.22), (4, 0.33)])
def test_geodesic_replaces_reflection_on_independent_samples(level, angle):
    p, f = octasphere(3)
    q, g = octasphere(level)
    x = _star(p)
    permutation = np.random.default_rng(8).permutation(len(q))
    y = _star(q @ rotation(angle))[permutation]
    y[:, 0] += 0.025 * y[:, 1] ** 2
    reflection = x * [-1, 1, 1]
    initial = SoftCorrespondence(
        _soft_neighbors(reflection, y, 5), _soft_neighbors(y, reflection, 5),
        "reflection", {"reflection": 0},
    )
    posed = 2.5 * y @ rotation().T + [0.5, -1.4, 2.7]
    result = refine_with_geodesics(initial, x, f, posed, np.argsort(permutation)[g][:, ::-1])
    assert result.changed
    assert 4 <= len(result.alternatives) <= 5
    assert result.initial_quality.normal_agreement < 0
    assert result.quality.normal_agreement > 0.8
    assert result.quality.nonpositive_area < 0.05
    assert result.quality.score < 0.95 * result.initial_quality.score
    matches = result.correspondence
    assert result.quality == result.alternatives[matches.selected_candidate]
    assert matches.candidate_scores[matches.selected_candidate] == min(matches.candidate_scores.values())
    assert np.mean(np.linalg.norm(matches.forward @ y - x, axis=1)) < 0.15
    assert np.mean(np.linalg.norm(matches.backward @ x - y, axis=1)) < 0.15
    for matrix in (matches.forward, matches.backward):
        assert np.max(np.diff(matrix.indptr)) <= 5
        assert np.all(matrix.data > 0)
        np.testing.assert_allclose(np.asarray(matrix.sum(axis=1)), 1.0)


def test_oriented_operator_changes_sign_when_winding_reverses():
    p, f = octasphere(3)
    mesh = _mesh(_star(p), f, 32)
    _, distances = _extrema(mesh)
    forward = _operators(mesh, distances)
    reverse = _operators(replace(mesh, faces=mesh.faces[:, ::-1]), distances)
    np.testing.assert_allclose(forward.multiplication, reverse.multiplication)
    np.testing.assert_allclose(forward.derivative, -reverse.derivative, atol=1e-12)
    assert np.linalg.norm(forward.derivative) > 0


def test_geodesic_retains_initial_on_good_fit_and_on_small_meshes():
    for level in (2, 3):
        p, f = octasphere(level)
        x = _star(p)
        first = _identity(len(x))
        result = refine_with_geodesics(first, x, f, x, f, landmarks=[(0, 0)])
        assert result.correspondence is first
        assert not result.changed
        assert bool(result.alternatives) == (level == 3)
        assert result.initial_quality == result.quality
        assert result.quality.spectral_residual < 1e-10
        assert result.quality.landmark_error == 0


def test_geodesic_rejects_bad_maps_and_missing_landmarks():
    x, f = asymmetric_surface()
    first = _identity(len(x))
    with pytest.raises(ValueError, match="matching"):
        refine_with_geodesics(_identity(10), x, f, x, f)
    for scale in [-1, np.nan, 0.5]:
        bad = replace(first, backward=scale * first.backward)
        with pytest.raises(ValueError, match="finite weights"):
            refine_with_geodesics(bad, x, f, x, f)
    guided = replace(first, landmark_penalties={"test": 0.2})
    with pytest.raises(ValueError, match="landmarks"):
        refine_with_geodesics(guided, x, f, x, f)
    with pytest.raises(ValueError, match="landmarks"):
        refine_with_geodesics(first, x, f, x, f, landmarks=[[len(x), 0]])


@pytest.mark.parametrize("family,seed,sizes", [
    ("twist", 71103, (384, 640)), ("bend", 85278, (640, 384)),
])
def test_geodesic_preserves_moment_choice_on_resampled_analytic_meshes(family, seed, sizes):
    from benchmarks.benchmark_soft_holdout import analytic
    from reya.robust import register_soft_nonrigid

    x, f, y, g, truth, scale = analytic(family, seed, sizes)
    initial = register_soft_nonrigid(x, f, y, g).correspondence
    assert initial.selected_candidate != min(initial.geometric_scores, key=initial.geometric_scores.get)
    checked = refine_with_geodesics(initial, x, f, y, g)
    assert not checked.changed
    errors = np.linalg.norm(y[checked.correspondence.src_to_dst] - truth, axis=1) / scale
    assert np.median(errors) < 0.04
