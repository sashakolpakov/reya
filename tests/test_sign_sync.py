from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from reya.sign_sync import (
    refine_registration_collection_signs,
    synchronize_bidirectional_registration_signs,
    synchronize_registration_signs,
    synchronize_sign_candidates,
)


def _surface_refinement(selected: int, preferred: int) -> SimpleNamespace:
    scores = np.full(4, 2.0)
    scores[selected] = 1.0
    scores[preferred] = 0.98
    return SimpleNamespace(
        selected_candidate_index=selected,
        candidate_surface_intrinsic_edge_scores=scores.copy(),
        candidate_surface_one_ring_metric_scores=scores.copy(),
        candidate_surface_area_scores=scores.copy(),
        candidate_conflict_surface_edge_scores=scores.copy(),
        candidate_conflict_surface_sparse_procrustes_scores=scores.copy(),
        candidate_conflict_surface_procrustes_scores=scores.copy(),
    )


def _collection():
    nodes = tuple(f"shape-{index}" for index in range(8))
    orientations = np.asarray((-1, 1, -1, 1, 1, -1, 1, -1))
    states = []
    for index, orientation in enumerate(orientations):
        allowed = [
            signs
            for signs in product((-1, 1), repeat=3)
            if np.prod(signs) == orientation
        ]
        states.append(np.asarray(allowed[index % 4], dtype=int))
    candidates = {}
    truth = {}
    selected = {}
    for source_index, source in enumerate(nodes):
        for target_index, target in enumerate(nodes):
            if source == target:
                continue
            pair = (source, target)
            values = np.asarray(
                [
                    signs
                    for signs in product((-1, 1), repeat=3)
                    if np.prod(signs)
                    == orientations[source_index] * orientations[target_index]
                ],
                dtype=int,
            )
            relative = states[source_index] * states[target_index]
            candidate = int(np.flatnonzero(np.all(values == relative, axis=1))[0])
            candidates[pair] = values
            truth[pair] = candidate
            selected[pair] = candidate
    for pair in (
        ("shape-0", "shape-3"),
        ("shape-1", "shape-6"),
        ("shape-4", "shape-2"),
        ("shape-7", "shape-5"),
    ):
        selected[pair] = 3 - selected[pair]
    return candidates, truth, selected


def test_spectral_sign_sync_recovers_sparse_directional_outliers() -> None:
    candidates, truth, selected = _collection()

    result = synchronize_sign_candidates(candidates, selected)

    assert result.proposed_candidate_indices == truth
    assert set(result.switched_pairs) == {
        pair for pair in truth if selected[pair] != truth[pair]
    }
    assert result.observed_agreement_fraction == pytest.approx(52 / 56)
    assert np.all(result.coordinate_eigengaps > 0.0)
    assert result.node_signs.flags.writeable is False


def test_registration_sign_sync_reads_retained_einit_signs() -> None:
    candidates, truth, selected = _collection()
    registrations = {
        pair: SimpleNamespace(
            alignment=SimpleNamespace(candidate_signs=values),
            rotation_refinement=SimpleNamespace(
                selected_candidate_index=selected[pair]
            ),
        )
        for pair, values in candidates.items()
    }

    result = synchronize_registration_signs(registrations)

    assert result.proposed_candidate_indices == truth
    assert result.accepted_candidate_indices == selected
    assert result.collection_proposal_accepted is False
    assert set(result.vetoed_pairs) == {
        pair for pair in truth if selected[pair] != truth[pair]
    }


def test_sparse_surface_consensus_orients_an_ambiguous_collection() -> None:
    candidates, truth, selected = _collection()
    registrations = {
        pair: SimpleNamespace(
            alignment=SimpleNamespace(candidate_signs=values),
            rotation_refinement=_surface_refinement(
                selected[pair], truth[pair]
            ),
        )
        for pair, values in candidates.items()
    }

    result = synchronize_registration_signs(registrations)

    assert result.observed_agreement_fraction == pytest.approx(52 / 56)
    assert result.inference_agreement_fraction == pytest.approx(1.0)
    assert result.synchronization_basis == "sparse-surface-consensus"
    assert result.collection_proposal_accepted is True
    assert result.accepted_candidate_indices == truth
    assert result.vetoed_pairs == ()


def test_sparse_consensus_vetoes_unanimous_low_coverage_degradation() -> None:
    candidates, truth, selected = _collection()
    guarded_pair = ("shape-0", "shape-3")
    registrations = {}
    for pair, values in candidates.items():
        refinement = _surface_refinement(selected[pair], truth[pair])
        if pair == guarded_pair:
            low_scores = np.ones(4)
            low_scores[truth[pair]] = 1.04
            refinement.candidate_surface_edge_scores = low_scores.copy()
            refinement.candidate_surface_procrustes_scores = low_scores.copy()
            refinement.candidate_surface_sparse_procrustes_scores = (
                low_scores.copy()
            )
            refinement.candidate_surface_area_scores = low_scores.copy()
        registrations[pair] = SimpleNamespace(
            alignment=SimpleNamespace(candidate_signs=values),
            rotation_refinement=refinement,
        )

    result = synchronize_registration_signs(registrations)

    assert result.synchronization_basis == "sparse-surface-consensus"
    assert result.proposed_candidate_indices[guarded_pair] == truth[guarded_pair]
    assert result.accepted_candidate_indices[guarded_pair] == selected[guarded_pair]
    assert result.vetoed_pairs == (guarded_pair,)


def test_sparse_consensus_preserves_decisive_near_collapse_branch() -> None:
    candidates, truth, selected = _collection()
    guarded_pair = ("shape-0", "shape-3")
    registrations = {}
    for pair, values in candidates.items():
        refinement = _surface_refinement(selected[pair], truth[pair])
        if pair == guarded_pair:
            incumbent = selected[pair]
            alternative = truth[pair]
            core = np.full(4, 2.0)
            core[alternative] = 1.0
            core[incumbent] = 0.7
            edge = core.copy()
            edge[incumbent] = 0.99
            unique = np.full(4, 0.5)
            unique[alternative] = 1.0
            unique[incumbent] = 0.82
            refinement.surface_conflict_rescue_observed_unique_target_fraction = 0.34
            refinement.candidate_surface_intrinsic_edge_scores = core.copy()
            refinement.candidate_surface_one_ring_metric_scores = core.copy()
            refinement.candidate_surface_area_scores = core.copy()
            refinement.candidate_conflict_surface_edge_scores = edge
            refinement.candidate_conflict_surface_sparse_procrustes_scores = (
                core.copy()
            )
            refinement.candidate_conflict_surface_procrustes_scores = core.copy()
            refinement.candidate_surface_conflict_unique_target_fractions = unique
        registrations[pair] = SimpleNamespace(
            alignment=SimpleNamespace(candidate_signs=values),
            rotation_refinement=refinement,
        )

    result = synchronize_registration_signs(registrations)

    assert result.proposed_candidate_indices[guarded_pair] == truth[guarded_pair]
    assert result.accepted_candidate_indices[guarded_pair] == selected[guarded_pair]
    assert result.vetoed_pairs == (guarded_pair,)


def test_registration_sign_sync_vetoes_catastrophic_local_regression() -> None:
    candidates, truth, selected = _collection()
    guarded_pair = ("shape-0", "shape-3")
    registrations = {}
    for pair, values in candidates.items():
        refinement = SimpleNamespace(selected_candidate_index=selected[pair])
        if pair == guarded_pair:
            intrinsic = np.ones(4)
            unique = np.full(4, 0.5)
            intrinsic[truth[pair]] = 1.09
            unique[truth[pair]] = 0.46
            refinement.candidate_surface_intrinsic_edge_scores = intrinsic
            refinement.candidate_surface_conflict_unique_target_fractions = unique
        registrations[pair] = SimpleNamespace(
            alignment=SimpleNamespace(candidate_signs=values),
            rotation_refinement=refinement,
        )

    result = synchronize_registration_signs(
        registrations, minimum_observed_agreement_fraction=0.9
    )

    assert result.proposed_candidate_indices == truth
    assert result.accepted_candidate_indices[guarded_pair] == selected[guarded_pair]
    assert result.vetoed_pairs == (guarded_pair,)
    assert result.collection_proposal_accepted is True
    assert guarded_pair in result.switched_pairs
    assert guarded_pair not in result.accepted_switched_pairs


def test_collection_guard_retains_dense_supported_global_proposal() -> None:
    candidates, truth, selected = _collection()
    guarded_pair = ("shape-0", "shape-3")
    registrations = {}
    for pair, values in candidates.items():
        refinement = SimpleNamespace(selected_candidate_index=selected[pair])
        if pair == guarded_pair:
            intrinsic = np.ones(4)
            unique = np.full(4, 0.5)
            dense = np.ones(4)
            intrinsic[truth[pair]] = 1.09
            unique[truth[pair]] = 0.46
            dense[truth[pair]] = 0.9
            refinement.candidate_surface_intrinsic_edge_scores = intrinsic
            refinement.candidate_surface_conflict_unique_target_fractions = unique
            refinement.candidate_conflict_surface_procrustes_scores = dense
        registrations[pair] = SimpleNamespace(
            alignment=SimpleNamespace(candidate_signs=values),
            rotation_refinement=refinement,
        )

    result = synchronize_registration_signs(
        registrations, minimum_observed_agreement_fraction=0.9
    )

    assert result.accepted_candidate_indices[guarded_pair] == truth[guarded_pair]
    assert result.vetoed_pairs == ()


def test_sign_sync_rejects_a_disconnected_observation_graph() -> None:
    values = np.asarray(
        [signs for signs in product((-1, 1), repeat=3) if np.prod(signs) == 1]
    )
    candidates = {
        ("a", "b"): values,
        ("b", "a"): values,
        ("c", "d"): values,
        ("d", "c"): values,
    }
    selected = {pair: 0 for pair in candidates}

    with pytest.raises(ValueError, match="connected"):
        synchronize_sign_candidates(candidates, selected)


def test_bidirectional_sign_consensus_unifies_unanimous_directions() -> None:
    signs = np.asarray(
        [item for item in product((-1, 1), repeat=3) if np.prod(item) == 1]
    )
    registrations = {
        ("a", "b"): SimpleNamespace(
            alignment=SimpleNamespace(candidate_signs=signs),
            rotation_refinement=_surface_refinement(0, 0),
        ),
        ("b", "a"): SimpleNamespace(
            alignment=SimpleNamespace(candidate_signs=signs.copy()),
            rotation_refinement=_surface_refinement(3, 0),
        ),
    }

    result = synchronize_bidirectional_registration_signs(registrations)

    assert result.selected_candidate_indices == {("a", "b"): 0, ("b", "a"): 0}
    assert result.switched_pairs == (("b", "a"),)
    assert result.directional_consensus_pairs == (("a", "b"),)


def test_bidirectional_sign_consensus_accepts_strict_paired_improvement() -> None:
    signs = np.asarray(
        [item for item in product((-1, 1), repeat=3) if np.prod(item) == 1]
    )
    registrations = {
        pair: SimpleNamespace(
            alignment=SimpleNamespace(candidate_signs=signs.copy()),
            rotation_refinement=_surface_refinement(0, 3),
        )
        for pair in (("a", "b"), ("b", "a"))
    }

    result = synchronize_bidirectional_registration_signs(registrations)

    assert result.selected_candidate_indices == {("a", "b"): 3, ("b", "a"): 3}
    assert result.switched_pairs == (("a", "b"), ("b", "a"))
    assert result.paired_consensus_pairs == (("a", "b"),)


def test_bidirectional_sign_consensus_accepts_near_collapse_procrustes() -> None:
    signs = np.asarray(
        [item for item in product((-1, 1), repeat=3) if np.prod(item) == 1]
    )
    registrations = {}
    for pair in (("a", "b"), ("b", "a")):
        scores = np.full(4, 2.0)
        scores[0] = 1.0
        sparse = scores.copy()
        dense = scores.copy()
        sparse[3] = 0.8
        dense[3] = 0.8
        registrations[pair] = SimpleNamespace(
            alignment=SimpleNamespace(candidate_signs=signs.copy()),
            rotation_refinement=SimpleNamespace(
                selected_candidate_index=0,
                surface_conflict_rescue_observed_unique_target_fraction=0.34,
                candidate_surface_intrinsic_edge_scores=scores.copy(),
                candidate_surface_one_ring_metric_scores=scores.copy(),
                candidate_surface_area_scores=scores.copy(),
                candidate_conflict_surface_edge_scores=scores.copy(),
                candidate_conflict_surface_sparse_procrustes_scores=sparse,
                candidate_conflict_surface_procrustes_scores=dense,
            ),
        )

    result = synchronize_bidirectional_registration_signs(registrations)

    assert result.selected_candidate_indices == {("a", "b"): 3, ("b", "a"): 3}
    assert result.near_collapse_consensus_pairs == (("a", "b"),)


def test_collection_sign_refinement_materializes_both_stages(monkeypatch) -> None:
    candidates, truth, selected = _collection()
    registrations = {
        pair: SimpleNamespace(
            alignment=SimpleNamespace(candidate_signs=values),
            rotation_refinement=_surface_refinement(selected[pair], truth[pair]),
            surface_transfer=None,
        )
        for pair, values in candidates.items()
    }

    def fake_select(result, candidate, **_options):
        refinement = SimpleNamespace(**vars(result.rotation_refinement))
        refinement.selected_candidate_index = candidate
        return SimpleNamespace(
            alignment=result.alignment,
            rotation_refinement=refinement,
            surface_transfer=None,
        )

    monkeypatch.setattr(
        "reya.registration.select_registration_sign_candidate", fake_select
    )

    result = refine_registration_collection_signs(registrations)

    assert {
        pair: item.rotation_refinement.selected_candidate_index
        for pair, item in result.registrations.items()
    } == truth
    assert result.bidirectional_consensus.switched_pairs
    assert result.collection_synchronization.collection_proposal_accepted is True
