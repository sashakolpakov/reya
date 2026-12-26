import numpy as np
import pytest
from scipy.sparse import eye
from scipy.spatial import cKDTree

from reya import subsampling
from reya.geodesic import refine_with_geodesics
from reya.robust import _mesh
from reya.soft import _Maps, SoftCorrespondence
from ._meshes import octasphere, rotation
from .test_geodesic import _identity, _star


def _bijection(a, b, ids):
    forward = eye(len(ids), format="csr")[ids]
    return _Maps(forward, forward.T.tocsr(), a.mass, b.mass)


def test_sample_rows_interpolate_independent_triangle_interiors():
    x, f = octasphere(3)
    a = _mesh(_star(x), f, 32)
    rng = np.random.default_rng(0)
    samples, neighbors = subsampling._patches(a, rng)
    assert samples.shape == (256, len(x))
    assert neighbors.shape == (256, 12)
    assert np.all(neighbors != np.arange(256)[:, None])
    assert np.all(np.diff(samples.indptr) == 3)
    assert np.all(samples.data > 0)
    np.testing.assert_allclose(samples @ np.ones(len(x)), 1)
    other, _ = subsampling._patches(a, rng)
    assert (samples != other).nnz > 0


@pytest.mark.parametrize("seed", [0, 17])
def test_patches_reject_reflection_even_when_edge_lengths_agree(seed):
    x, f = octasphere(3)
    x *= [1.3, 1.0, 0.8]
    perm = np.random.default_rng(29).permutation(len(x))
    inv = np.argsort(perm)
    y = 2.4 * x[perm] @ rotation().T + [3, -1, 2]
    a = _mesh(x, f, 32)
    b = _mesh(y, inv[f][:, ::-1], 32)
    reflected = cKDTree(x).query(x * [-1, 1, 1])[1]
    wrong = _bijection(a, b, inv[reflected])
    exact = _bijection(a, b, inv)
    candidates = {"wrong": wrong, "exact": exact}
    best, votes, scores = subsampling._compare(a, b, candidates, np.random.default_rng(seed))
    assert best == "exact" and votes["exact"] == 9
    assert scores["exact"] < 1e-10 < scores["wrong"]
    reverse = {
        name: _Maps(m.backward, m.forward, b.mass, a.mass) for name, m in candidates.items()
    }
    assert subsampling._compare(b, a, reverse, np.random.default_rng(seed))[0] == best


def test_true_rotational_symmetry_retains_the_incumbent():
    x, f = octasphere(3)
    a = _mesh(x, f, 32)
    half_turn = cKDTree(x).query(x * [-1, -1, 1])[1]
    maps = {
        "initial": _bijection(a, a, np.arange(len(x))),
        "half-turn": _bijection(a, a, half_turn),
    }
    best, wins, scores = subsampling._compare(a, a, maps, np.random.default_rng(7))
    assert best == "initial"
    assert wins["half-turn"] == 0
    assert max(scores.values()) < 1e-10


@pytest.mark.parametrize("level", [2, 3])
def test_subsampling_preserves_geodesic_baseline(level):
    p, f = octasphere(level)
    x = _star(p)
    initial = _identity(len(x))
    inputs = initial, x, f, x, f
    direct = refine_with_geodesics(*inputs)
    checked = subsampling.refine_with_subsampling(*inputs)
    assert checked.geodesic.changed == direct.changed
    assert checked.geodesic.quality.score == pytest.approx(direct.quality.score)
    assert checked.geodesic.alternatives.keys() == direct.alternatives.keys()
    assert checked.correspondence is initial
    assert not checked.changed
    if level == 2:
        assert not checked.votes and not checked.scores


def test_repeated_wins_must_be_bidirectional(monkeypatch):
    x, f = octasphere(3)
    mesh = _mesh(x, f, 32)
    mapping = _bijection(mesh, mesh, np.arange(len(x)))
    candidates = {"base": mapping, "challenger": mapping}
    # The large improvement in one direction cannot compensate for a loss
    # in the other, even though the overall average improves on every draw.
    draws = iter([[0.5, 0.1], [0.5, 0.6]] * 9)
    monkeypatch.setattr(subsampling, "_patch_errors", lambda *args: next(draws))
    winner, votes, scores = subsampling._compare(mesh, mesh, candidates, None)
    assert votes["challenger"] == 0 and winner == "base"
    assert scores["challenger"] < scores["base"]


def test_subsampling_requires_original_landmarks_and_map_shapes():
    x, f = octasphere(2)
    matrix = eye(len(x), format="csr")
    initial = SoftCorrespondence(
        matrix, matrix, "initial", {"initial": 1.0}, landmark_penalties={"initial": 0.2}
    )
    with pytest.raises(ValueError, match="landmarks"):
        subsampling.refine_with_subsampling(initial, x, f, x, f)
    with pytest.raises(ValueError, match="matching"):
        subsampling.refine_with_subsampling(_identity(10), x, f, x, f)


def test_geodesic_replay_matches_direct_choice_on_changed_map():
    p, f = octasphere(3)
    x = _star(p)
    y = _star(p @ rotation(0.22))
    from reya.registration import _soft_neighbors
    mirrored = x * [-1, 1, 1]
    initial = SoftCorrespondence(
        _soft_neighbors(mirrored, y, 5), _soft_neighbors(y, mirrored, 5),
        "reflection", {"reflection": 0},
    )
    inputs = initial, x, f, y, f
    direct = refine_with_geodesics(*inputs)
    tested = subsampling.refine_with_subsampling(*inputs)
    assert tested.geodesic.changed and direct.changed
    assert tested.geodesic.correspondence.selected_candidate == direct.correspondence.selected_candidate
    np.testing.assert_allclose(tested.geodesic.correspondence.forward @ y, direct.correspondence.forward @ y)
    np.testing.assert_allclose(tested.geodesic.correspondence.backward @ x, direct.correspondence.backward @ x)


@pytest.mark.parametrize("votes,ratio,changed", [
    (7, 0.9, False), (8, 0.995, False), (8, 0.90, True),
])
def test_subsampling_requires_both_margin_and_consistent_wins(monkeypatch, votes, ratio, changed):
    x, f = octasphere(2)
    mesh = _mesh(x, f, 8)
    mapping = _bijection(mesh, mesh, np.arange(len(x)))
    candidates = {"base": mapping, "challenger": mapping}
    errors = iter([[1, ratio]] * (2 * votes) + [[1, 1]] * (2 * (9 - votes)))
    monkeypatch.setattr(subsampling, "_patch_errors", lambda *args: next(errors))
    winner, wins, _ = subsampling._compare(mesh, mesh, candidates, None)
    assert wins["challenger"] == votes
    assert (winner == "challenger") == changed


def test_end_to_end_returns_initial_matches_when_no_contest():
    from reya.correspondence import register_soft
    from ._meshes import asymmetric_surface

    x, f = asymmetric_surface(2)
    perm = np.random.default_rng(3).permutation(len(x))
    inv = np.argsort(perm)
    y = 1.5 * x[perm] @ rotation().T + [2.0, 1.0, -2.0]
    result = register_soft(x, f, y, inv[f], k=4, landmarks=[(1, inv[1])], seed=9)
    assert not result.changed and not result.refinement.changed
    assert result.correspondence is result.initial.correspondence
    np.testing.assert_array_equal(result.correspondence.src_to_dst, inv)
    np.testing.assert_array_equal(result.correspondence.dst_to_src, perm)


def test_global_guard_requires_area_disagreement_in_each_direction():
    from reya.correspondence import _disagreement, SoftRegistrationResult
    from reya.geodesic import GeodesicRefinement
    from reya.robust import SoftRegistration

    x, f = octasphere(3)
    y = 5 * x @ rotation().T + [7, 3, 2]
    base = _identity(len(x))
    turn = cKDTree(x).query(x * [-1, -1, 1])[1]
    local = np.arange(len(x))
    local[x[:, 2] > 0.8] = turn[x[:, 2] > 0.8]
    for forward, backward, accept in (
        (local, local, False), (turn, local, False), (local, turn, False), (turn, turn, True),
    ):
        proposal = SoftCorrespondence(
            base.forward[forward], base.backward[backward], "test", {"test": 0}
        )
        fractions = _disagreement(base, proposal, x, f, y, f)
        reverse = _disagreement(
            base, SoftCorrespondence(proposal.backward, proposal.forward, "test", {"test": 0}),
            y, f, x, f,
        )
        np.testing.assert_allclose(fractions, reverse[::-1])
        geodesic = GeodesicRefinement(base, None, None, {}, False)
        check = subsampling.SubsampledRefinement(proposal, geodesic, {}, {}, True)
        result = SoftRegistrationResult(SoftRegistration(base, None, "test"), check, *fractions)
        assert result.changed is accept
        assert result.correspondence is (proposal if accept else base)
