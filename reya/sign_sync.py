"""Label-free synchronization of REYA's four discrete inertia signs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

import numpy as np


Pair = tuple[str, str]

_CATASTROPHIC_INTRINSIC_DEGRADATION_RATIO = 1.08
_CATASTROPHIC_UNIQUE_TARGET_RETENTION_RATIO = 0.94
_BIDIRECTIONAL_DIRECTIONAL_SCORE_RATIO = 0.98
_BIDIRECTIONAL_PAIRED_SCORE_RATIO = 0.99
_BIDIRECTIONAL_NEAR_COLLAPSE_MAXIMUM_UNIQUE_FRACTION = 0.35
_BIDIRECTIONAL_NEAR_COLLAPSE_PROCRUSTES_RATIO = 0.85
_SPARSE_ANCHOR_SCORE_RATIO = 0.99
_MINIMUM_SPARSE_ANCHOR_AGREEMENT_FRACTION = 0.99
_SPARSE_LOW_COVERAGE_UNANIMOUS_DEGRADATION_RATIO = 1.03
_SPARSE_NEAR_COLLAPSE_MAXIMUM_UNIQUE_FRACTION = 0.35
_SPARSE_NEAR_COLLAPSE_INTRINSIC_RATIO = 0.95
_SPARSE_NEAR_COLLAPSE_ONE_RING_RATIO = 0.95
_SPARSE_NEAR_COLLAPSE_EDGE_RATIO = 1.02
_SPARSE_NEAR_COLLAPSE_PROCRUSTES_RATIO = 0.75
_SPARSE_NEAR_COLLAPSE_AREA_RATIO = 1.0
_SPARSE_NEAR_COLLAPSE_UNIQUE_TARGET_RATIO = 0.80
_MINIMUM_GLOBAL_SIGN_AGREEMENT_FRACTION = 0.95


@dataclass(frozen=True)
class SignSynchronization:
    """A globally consistent proposal for a collection of pairwise signs."""

    node_ids: tuple[str, ...]
    node_signs: np.ndarray
    proposed_candidate_indices: dict[Pair, int]
    switched_pairs: tuple[Pair, ...]
    accepted_candidate_indices: dict[Pair, int]
    accepted_switched_pairs: tuple[Pair, ...]
    vetoed_pairs: tuple[Pair, ...]
    coordinate_leading_eigenvalues: np.ndarray
    coordinate_eigengaps: np.ndarray
    observed_agreement_fraction: float
    accepted_agreement_fraction: float
    minimum_observed_agreement_fraction: float | None
    collection_proposal_accepted: bool
    synchronization_basis: str = "complete-pairwise"
    inference_pairs: tuple[Pair, ...] = ()
    inference_agreement_fraction: float | None = None
    minimum_inference_agreement_fraction: float | None = None


@dataclass(frozen=True)
class BidirectionalSignConsensus:
    """Conservative sign decisions shared by forward and reverse maps."""

    selected_candidate_indices: dict[Pair, int]
    switched_pairs: tuple[Pair, ...]
    directional_consensus_pairs: tuple[Pair, ...]
    paired_consensus_pairs: tuple[Pair, ...]
    near_collapse_consensus_pairs: tuple[Pair, ...]
    maximum_directional_score_ratio: float
    maximum_paired_score_ratio: float


@dataclass(frozen=True)
class RegistrationCollectionSignRefinement:
    """Materialized result of local then collection-level sign refinement."""

    registrations: dict[Pair, object]
    bidirectional_consensus: BidirectionalSignConsensus
    collection_synchronization: SignSynchronization


def _positive_four_scores(refinement: object, name: str) -> np.ndarray | None:
    values = getattr(refinement, name, None)
    if values is None:
        return None
    array = np.asarray(values, dtype=float)
    if (
        array.shape != (4,)
        or np.any(array <= 0.0)
        or not np.all(np.isfinite(array))
    ):
        raise ValueError(
            "surface sign diagnostics must contain four finite positive scores"
        )
    return array


def _project_candidate_indices(
    candidate_signs: Mapping[Pair, np.ndarray],
    node_ids: tuple[str, ...],
    node_signs: np.ndarray,
) -> dict[Pair, int]:
    """Project one synchronized node state onto every observed pair."""
    node_index = {node: index for index, node in enumerate(node_ids)}
    projected: dict[Pair, int] = {}
    for pair, values in candidate_signs.items():
        if pair[0] not in node_index or pair[1] not in node_index:
            raise ValueError("synchronized state omitted an observed node")
        relative = node_signs[node_index[pair[0]]] * node_signs[node_index[pair[1]]]
        matches = np.flatnonzero(np.all(np.asarray(values, dtype=int) == relative, axis=1))
        if len(matches) != 1:
            raise ValueError("a synchronized relative sign is absent from a pair")
        projected[pair] = int(matches[0])
    return projected


def _connected_pair_cover(pairs: tuple[Pair, ...], nodes: set[str]) -> bool:
    if len(nodes) < 3 or not pairs:
        return False
    adjacency = {node: set() for node in nodes}
    for source, target in pairs:
        adjacency[source].add(target)
        adjacency[target].add(source)
    reached = {next(iter(nodes))}
    frontier = list(reached)
    while frontier:
        source = frontier.pop()
        for target in adjacency[source]:
            if target not in reached:
                reached.add(target)
                frontier.append(target)
    return reached == nodes


def _sparse_surface_anchor_pairs(
    registrations: Mapping[Pair, object],
    selected: Mapping[Pair, int],
    *,
    maximum_score_ratio: float,
) -> tuple[Pair, ...]:
    """Return bidirectional edges with unanimous, margin-separated evidence."""
    attributes = (
        "candidate_surface_intrinsic_edge_scores",
        "candidate_surface_one_ring_metric_scores",
        "candidate_surface_area_scores",
        "candidate_conflict_surface_edge_scores",
        "candidate_conflict_surface_sparse_procrustes_scores",
        "candidate_conflict_surface_procrustes_scores",
    )
    anchors: list[Pair] = []
    for forward in sorted(selected):
        source, target = forward
        if source >= target:
            continue
        reverse = (target, source)
        if reverse not in selected or selected[forward] != selected[reverse]:
            continue
        forward_signs = getattr(
            getattr(registrations[forward], "alignment", None),
            "candidate_signs",
            None,
        )
        reverse_signs = getattr(
            getattr(registrations[reverse], "alignment", None),
            "candidate_signs",
            None,
        )
        if forward_signs is None or reverse_signs is None:
            continue
        if not np.array_equal(
            np.asarray(forward_signs, dtype=int),
            np.asarray(reverse_signs, dtype=int),
        ):
            raise ValueError("forward and reverse candidate signs do not align")
        candidate = selected[forward]
        supported = True
        for attribute in attributes:
            forward_scores = _positive_four_scores(
                getattr(registrations[forward], "rotation_refinement", None),
                attribute,
            )
            reverse_scores = _positive_four_scores(
                getattr(registrations[reverse], "rotation_refinement", None),
                attribute,
            )
            if forward_scores is None or reverse_scores is None:
                supported = False
                break
            combined = np.sqrt(forward_scores * reverse_scores)
            alternatives = np.delete(combined, candidate)
            if combined[candidate] / np.min(alternatives) > maximum_score_ratio:
                supported = False
                break
        if supported:
            anchors.extend((forward, reverse))
    return tuple(anchors)


def _observed_surface_coverage(refinement: object) -> float | None:
    value = getattr(
        refinement,
        "surface_conflict_rescue_observed_unique_target_fraction",
        None,
    )
    if value is None:
        value = getattr(refinement, "observed_unique_target_fraction", None)
    if value is None:
        return None
    result = float(value)
    if not np.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError("surface coverage must be finite and lie in [0, 1]")
    return result


def _directed_near_collapse_surface_support(
    refinement: object,
    incumbent: int,
    alternative: int,
) -> bool:
    """Whether one near-collapse direction decisively supports its incumbent."""
    if alternative != 3 - incumbent:
        return False
    coverage = _observed_surface_coverage(refinement)
    if (
        coverage is None
        or coverage > _SPARSE_NEAR_COLLAPSE_MAXIMUM_UNIQUE_FRACTION
    ):
        return False
    attributes = {
        "intrinsic": "candidate_surface_intrinsic_edge_scores",
        "one_ring": "candidate_surface_one_ring_metric_scores",
        "edge": "candidate_conflict_surface_edge_scores",
        "sparse": "candidate_conflict_surface_sparse_procrustes_scores",
        "dense": "candidate_conflict_surface_procrustes_scores",
        "area": "candidate_surface_area_scores",
        "unique": "candidate_surface_conflict_unique_target_fractions",
    }
    scores = {
        name: _positive_four_scores(refinement, attribute)
        for name, attribute in attributes.items()
    }
    if any(values is None for values in scores.values()):
        return False

    def ratio(name: str) -> float:
        values = scores[name]
        assert values is not None
        return float(values[incumbent] / values[alternative])

    return bool(
        ratio("intrinsic") <= _SPARSE_NEAR_COLLAPSE_INTRINSIC_RATIO
        and ratio("one_ring") <= _SPARSE_NEAR_COLLAPSE_ONE_RING_RATIO
        and ratio("edge") <= _SPARSE_NEAR_COLLAPSE_EDGE_RATIO
        and ratio("sparse") <= _SPARSE_NEAR_COLLAPSE_PROCRUSTES_RATIO
        and ratio("dense") <= _SPARSE_NEAR_COLLAPSE_PROCRUSTES_RATIO
        and ratio("area") <= _SPARSE_NEAR_COLLAPSE_AREA_RATIO
        and ratio("unique") >= _SPARSE_NEAR_COLLAPSE_UNIQUE_TARGET_RATIO
    )


def _bidirectional_near_collapse_surface_support(
    registrations: Mapping[Pair, object],
    pair: Pair,
    selected: Mapping[Pair, int],
    proposed: Mapping[Pair, int],
) -> bool:
    """Whether reverse sparse/dense evidence decisively supports an incumbent."""
    source, target = pair
    reverse = (target, source)
    if reverse not in selected:
        return False
    incumbent = selected[pair]
    alternative = proposed[pair]
    if (
        selected[reverse] != incumbent
        or proposed.get(reverse) != alternative
        or alternative != 3 - incumbent
    ):
        return False
    forward_refinement = getattr(
        registrations[pair], "rotation_refinement", None
    )
    reverse_refinement = getattr(
        registrations[reverse], "rotation_refinement", None
    )
    coverages = (
        _observed_surface_coverage(forward_refinement),
        _observed_surface_coverage(reverse_refinement),
    )
    if any(value is None for value in coverages) or max(
        float(value) for value in coverages if value is not None
    ) > _SPARSE_NEAR_COLLAPSE_MAXIMUM_UNIQUE_FRACTION:
        return False
    for attribute in (
        "candidate_conflict_surface_sparse_procrustes_scores",
        "candidate_conflict_surface_procrustes_scores",
    ):
        forward = _positive_four_scores(forward_refinement, attribute)
        reverse_values = _positive_four_scores(reverse_refinement, attribute)
        if forward is None or reverse_values is None:
            return False
        combined = np.sqrt(forward * reverse_values)
        if (
            combined[incumbent] / combined[alternative]
            > _BIDIRECTIONAL_NEAR_COLLAPSE_PROCRUSTES_RATIO
        ):
            return False
    return True


def synchronize_bidirectional_registration_signs(
    registrations: Mapping[Pair, object],
    *,
    maximum_directional_score_ratio: float = (
        _BIDIRECTIONAL_DIRECTIONAL_SCORE_RATIO
    ),
    maximum_paired_score_ratio: float = _BIDIRECTIONAL_PAIRED_SCORE_RATIO,
) -> BidirectionalSignConsensus:
    """Share a sign only when forward/reverse surface evidence is unanimous.

    This is a local, unordered-pair consensus; it is distinct from global
    collection synchronization.  If the two directions selected different
    signs, intrinsic-edge and dense-Procrustes scores must both prefer the
    same incumbent by at least two percent in the geometrically averaged
    reverse audit.  If they selected the same sign, its algebraic paired
    branch must improve intrinsic-edge, mapped-edge, sparse-Procrustes, and
    dense-Procrustes scores by at least one percent.

    Pairs without a reverse observation or the full surface diagnostics are
    retained unchanged.  Candidate indices are compared only after verifying
    that forward and reverse registrations retained the same E-Init signs.
    """
    if not 0.0 < maximum_directional_score_ratio <= 1.0:
        raise ValueError("maximum directional score ratio must be in (0, 1]")
    if not 0.0 < maximum_paired_score_ratio <= 1.0:
        raise ValueError("maximum paired score ratio must be in (0, 1]")
    selected: dict[Pair, int] = {}
    for pair, result in registrations.items():
        if (
            not isinstance(pair, tuple)
            or len(pair) != 2
            or pair[0] == pair[1]
        ):
            raise ValueError("sign consensus pairs must contain distinct nodes")
        refinement = getattr(result, "rotation_refinement", None)
        candidate = getattr(refinement, "selected_candidate_index", None)
        if not isinstance(candidate, (int, np.integer)) or int(candidate) not in range(4):
            raise ValueError("every registration must retain its selected sign index")
        selected[pair] = int(candidate)

    directional: list[Pair] = []
    paired: list[Pair] = []
    near_collapse: list[Pair] = []
    score_names = {
        "intrinsic": "candidate_surface_intrinsic_edge_scores",
        "one_ring": "candidate_surface_one_ring_metric_scores",
        "area": "candidate_surface_area_scores",
        "edge": "candidate_conflict_surface_edge_scores",
        "sparse": "candidate_conflict_surface_sparse_procrustes_scores",
        "dense": "candidate_conflict_surface_procrustes_scores",
    }
    for forward in sorted(selected):
        source, target = forward
        if source >= target:
            continue
        reverse = (target, source)
        if reverse not in selected:
            continue
        forward_result = registrations[forward]
        reverse_result = registrations[reverse]
        forward_signs = getattr(
            getattr(forward_result, "alignment", None), "candidate_signs", None
        )
        reverse_signs = getattr(
            getattr(reverse_result, "alignment", None), "candidate_signs", None
        )
        if forward_signs is None or reverse_signs is None:
            continue
        if not np.array_equal(
            np.asarray(forward_signs, dtype=int),
            np.asarray(reverse_signs, dtype=int),
        ):
            raise ValueError("forward and reverse candidate signs do not align")
        forward_refinement = getattr(forward_result, "rotation_refinement")
        reverse_refinement = getattr(reverse_result, "rotation_refinement")
        scores: dict[str, np.ndarray] = {}
        for key, attribute in score_names.items():
            forward_values = _positive_four_scores(
                forward_refinement, attribute
            )
            reverse_values = _positive_four_scores(
                reverse_refinement, attribute
            )
            if forward_values is None or reverse_values is None:
                scores = {}
                break
            scores[key] = np.sqrt(forward_values * reverse_values)
        if not scores:
            continue

        forward_candidate = selected[forward]
        reverse_candidate = selected[reverse]
        if forward_candidate != reverse_candidate:
            options = (forward_candidate, reverse_candidate)
            votes: list[int] = []
            ratios: list[float] = []
            for key in ("intrinsic", "dense"):
                values = scores[key]
                winner, loser = sorted(options, key=lambda index: values[index])
                votes.append(winner)
                ratios.append(float(values[winner] / values[loser]))
            if (
                len(set(votes)) == 1
                and max(ratios) <= maximum_directional_score_ratio
            ):
                selected[forward] = votes[0]
                selected[reverse] = votes[0]
                directional.append(forward)
            continue

        proposal = 3 - forward_candidate
        strict_paired = all(
            scores[key][proposal] / scores[key][forward_candidate]
            <= maximum_paired_score_ratio
            for key in ("intrinsic", "edge", "sparse", "dense")
        )
        near_collapse_paired = False
        if not strict_paired:
            forward_coverage = getattr(
                forward_refinement,
                "surface_conflict_rescue_observed_unique_target_fraction",
                None,
            )
            reverse_coverage = getattr(
                reverse_refinement,
                "surface_conflict_rescue_observed_unique_target_fraction",
                None,
            )
            if forward_coverage is None:
                forward_coverage = getattr(
                    forward_refinement, "observed_unique_target_fraction", None
                )
            if reverse_coverage is None:
                reverse_coverage = getattr(
                    reverse_refinement, "observed_unique_target_fraction", None
                )
            if forward_coverage is not None and reverse_coverage is not None:
                coverages = np.asarray(
                    [forward_coverage, reverse_coverage], dtype=float
                )
                if not np.all(np.isfinite(coverages)):
                    raise ValueError("bidirectional coverage must be finite")
                near_collapse_paired = bool(
                    np.max(coverages)
                    <= _BIDIRECTIONAL_NEAR_COLLAPSE_MAXIMUM_UNIQUE_FRACTION
                    and all(
                        scores[key][proposal]
                        / scores[key][forward_candidate]
                        <= _BIDIRECTIONAL_NEAR_COLLAPSE_PROCRUSTES_RATIO
                        for key in ("sparse", "dense")
                    )
                )
        if strict_paired or near_collapse_paired:
            selected[forward] = proposal
            selected[reverse] = proposal
            if strict_paired:
                paired.append(forward)
            else:
                near_collapse.append(forward)

    switched = tuple(
        sorted(
            pair
            for pair, candidate in selected.items()
            if candidate
            != int(
                getattr(
                    getattr(registrations[pair], "rotation_refinement"),
                    "selected_candidate_index",
                )
            )
        )
    )
    return BidirectionalSignConsensus(
        selected_candidate_indices=selected,
        switched_pairs=switched,
        directional_consensus_pairs=tuple(directional),
        paired_consensus_pairs=tuple(paired),
        near_collapse_consensus_pairs=tuple(near_collapse),
        maximum_directional_score_ratio=maximum_directional_score_ratio,
        maximum_paired_score_ratio=maximum_paired_score_ratio,
    )


def synchronize_sign_candidates(
    candidate_signs: Mapping[Pair, np.ndarray],
    selected_candidate_indices: Mapping[Pair, int],
) -> SignSynchronization:
    """Synchronize pairwise E-Init signs over a connected shape collection.

    Each pair supplies the four sign triples retained by weighted E-Init and
    its current label-free selection. The three sign coordinates are elements
    of :math:`Z_2`; spectral synchronization estimates one sign triple per
    shape, then proposes the relative triple for every observed edge. No point
    identities or correspondence labels are accepted by this API.

    Both directed observations may be supplied. Their signed evidence is
    averaged, so a forward/reverse disagreement loses influence rather than
    being counted twice. At least three nodes and a connected observation
    graph are required.
    """
    if set(candidate_signs) != set(selected_candidate_indices):
        raise ValueError("candidate signs and selected indices must cover equal pairs")
    if not candidate_signs:
        raise ValueError("sign synchronization requires pair observations")

    nodes = tuple(
        sorted({node for pair in candidate_signs for node in pair})
    )
    if len(nodes) < 3:
        raise ValueError("sign synchronization requires at least three nodes")
    node_index = {node: index for index, node in enumerate(nodes)}
    observations: dict[Pair, np.ndarray] = {}
    normalized_candidates: dict[Pair, np.ndarray] = {}
    adjacency = np.zeros((len(nodes), len(nodes)), dtype=bool)
    for pair, values in candidate_signs.items():
        if (
            not isinstance(pair, tuple)
            or len(pair) != 2
            or not all(isinstance(node, str) and node for node in pair)
            or pair[0] == pair[1]
        ):
            raise ValueError("sign synchronization pairs must be distinct string IDs")
        array = np.asarray(values, dtype=int)
        selected = selected_candidate_indices[pair]
        if (
            array.shape != (4, 3)
            or not np.all(np.isin(array, (-1, 1)))
            or len({tuple(row) for row in array}) != 4
            or not isinstance(selected, (int, np.integer))
            or int(selected) not in range(4)
        ):
            raise ValueError("each pair must contain four unique signs and one index")
        normalized_candidates[pair] = array
        observations[pair] = array[int(selected)]
        source = node_index[pair[0]]
        target = node_index[pair[1]]
        adjacency[source, target] = True
        adjacency[target, source] = True

    reached = {0}
    frontier = [0]
    while frontier:
        source = frontier.pop()
        for target in np.flatnonzero(adjacency[source]):
            candidate = int(target)
            if candidate not in reached:
                reached.add(candidate)
                frontier.append(candidate)
    if len(reached) != len(nodes):
        raise ValueError("sign synchronization observation graph must be connected")

    node_signs = np.empty((len(nodes), 3), dtype=int)
    leading = np.empty(3, dtype=float)
    eigengaps = np.empty(3, dtype=float)
    for coordinate in range(3):
        evidence = np.zeros((len(nodes), len(nodes)), dtype=float)
        counts = np.zeros((len(nodes), len(nodes)), dtype=float)
        for pair, signs in observations.items():
            source = node_index[pair[0]]
            target = node_index[pair[1]]
            evidence[source, target] += float(signs[coordinate])
            counts[source, target] += 1.0
        directed = np.divide(
            evidence,
            counts,
            out=np.zeros_like(evidence),
            where=counts > 0.0,
        )
        matrix = 0.5 * (directed + directed.T)
        eigenvalues, eigenvectors = np.linalg.eigh(matrix)
        leading[coordinate] = float(eigenvalues[-1])
        eigengaps[coordinate] = float(eigenvalues[-1] - eigenvalues[-2])
        if eigengaps[coordinate] <= 64.0 * np.finfo(float).eps * max(
            abs(leading[coordinate]), 1.0
        ):
            raise ValueError("sign synchronization has an ambiguous leading state")
        node_signs[:, coordinate] = np.where(
            eigenvectors[:, -1] >= 0.0, 1, -1
        )

    proposed: dict[Pair, int] = {}
    switched = []
    agreement = 0
    for pair, values in normalized_candidates.items():
        relative = (
            node_signs[node_index[pair[0]]]
            * node_signs[node_index[pair[1]]]
        )
        matches = np.flatnonzero(np.all(values == relative, axis=1))
        if len(matches) != 1:
            raise ValueError("a synchronized relative sign is absent from a pair")
        proposal = int(matches[0])
        proposed[pair] = proposal
        if proposal == int(selected_candidate_indices[pair]):
            agreement += 1
        else:
            switched.append(pair)

    node_signs.setflags(write=False)
    leading.setflags(write=False)
    eigengaps.setflags(write=False)
    return SignSynchronization(
        node_ids=nodes,
        node_signs=node_signs,
        proposed_candidate_indices=proposed,
        switched_pairs=tuple(sorted(switched)),
        accepted_candidate_indices=dict(proposed),
        accepted_switched_pairs=tuple(sorted(switched)),
        vetoed_pairs=(),
        coordinate_leading_eigenvalues=leading,
        coordinate_eigengaps=eigengaps,
        observed_agreement_fraction=agreement / len(proposed),
        accepted_agreement_fraction=agreement / len(proposed),
        minimum_observed_agreement_fraction=None,
        collection_proposal_accepted=True,
        synchronization_basis="complete-pairwise",
        inference_pairs=tuple(sorted(proposed)),
        inference_agreement_fraction=agreement / len(proposed),
        minimum_inference_agreement_fraction=None,
    )


def synchronize_registration_signs(
    registrations: Mapping[Pair, object],
    *,
    catastrophic_local_guard: bool = True,
    sparse_surface_consensus: bool = True,
    maximum_sparse_anchor_score_ratio: float = _SPARSE_ANCHOR_SCORE_RATIO,
    minimum_sparse_anchor_agreement_fraction: float = (
        _MINIMUM_SPARSE_ANCHOR_AGREEMENT_FRACTION
    ),
    minimum_observed_agreement_fraction: float = (
        _MINIMUM_GLOBAL_SIGN_AGREEMENT_FRACTION
    ),
) -> SignSynchronization:
    """Synchronize selected branches and veto catastrophic local regressions.

    The collection proposal is inferred exclusively from the retained E-Init
    signs.  When a connected bidirectional subgraph is unanimously supported
    by all six retained surface scores with a one-percent margin, that sparse
    graph defines the collection state; its own agreement must be at least
    99%.  Otherwise the complete observation graph is accepted only when at
    least 95% of directed observations agree with its inferred state.  This
    separation lets high-confidence edges orient a collection without letting
    ambiguous symmetry edges vote equally.

    When available, the default local guard rejects an accepted proposal only
    when it simultaneously worsens intrinsic-edge consistency by more than 8%,
    retains less than 94% of the incumbent's target utilization, and fails to
    improve dense surface Procrustes fit.  Missing dense diagnostics preserve
    the conservative veto.  Callers can disable either the sparse inference or
    the local guard explicitly.
    """
    candidates: dict[Pair, np.ndarray] = {}
    selected: dict[Pair, int] = {}
    for pair, result in registrations.items():
        alignment = getattr(result, "alignment", None)
        refinement = getattr(result, "rotation_refinement", None)
        signs = getattr(alignment, "candidate_signs", None)
        candidate = getattr(refinement, "selected_candidate_index", None)
        if signs is None or candidate is None:
            raise ValueError(
                "every registration must retain candidate signs and its selected index"
            )
        candidates[pair] = np.asarray(signs, dtype=int)
        selected[pair] = int(candidate)
    if not 0.0 < minimum_observed_agreement_fraction <= 1.0:
        raise ValueError("minimum observed agreement fraction must be in (0, 1]")
    if not 0.0 < maximum_sparse_anchor_score_ratio <= 1.0:
        raise ValueError("maximum sparse-anchor score ratio must be in (0, 1]")
    if not 0.0 < minimum_sparse_anchor_agreement_fraction <= 1.0:
        raise ValueError(
            "minimum sparse-anchor agreement fraction must be in (0, 1]"
        )

    synchronization = synchronize_sign_candidates(candidates, selected)
    sparse_accepted = False
    if sparse_surface_consensus and (
        synchronization.observed_agreement_fraction
        < minimum_observed_agreement_fraction
    ):
        anchor_pairs = _sparse_surface_anchor_pairs(
            registrations,
            selected,
            maximum_score_ratio=maximum_sparse_anchor_score_ratio,
        )
        nodes = {node for pair in candidates for node in pair}
        if _connected_pair_cover(anchor_pairs, nodes):
            anchor_candidates = {pair: candidates[pair] for pair in anchor_pairs}
            anchor_selected = {pair: selected[pair] for pair in anchor_pairs}
            anchor_sync = synchronize_sign_candidates(
                anchor_candidates, anchor_selected
            )
            if (
                anchor_sync.observed_agreement_fraction
                >= minimum_sparse_anchor_agreement_fraction
            ):
                proposed = _project_candidate_indices(
                    candidates,
                    anchor_sync.node_ids,
                    anchor_sync.node_signs,
                )
                switched = tuple(
                    sorted(
                        pair
                        for pair, candidate in proposed.items()
                        if candidate != selected[pair]
                    )
                )
                agreement = 1.0 - len(switched) / len(proposed)
                synchronization = replace(
                    anchor_sync,
                    proposed_candidate_indices=proposed,
                    switched_pairs=switched,
                    accepted_candidate_indices=dict(proposed),
                    accepted_switched_pairs=switched,
                    observed_agreement_fraction=agreement,
                    accepted_agreement_fraction=agreement,
                    synchronization_basis="sparse-surface-consensus",
                    inference_pairs=anchor_pairs,
                    inference_agreement_fraction=(
                        anchor_sync.observed_agreement_fraction
                    ),
                    minimum_inference_agreement_fraction=(
                        minimum_sparse_anchor_agreement_fraction
                    ),
                )
                sparse_accepted = True

    if not sparse_accepted and (
        synchronization.observed_agreement_fraction
        < minimum_observed_agreement_fraction
    ):
        return replace(
            synchronization,
            accepted_candidate_indices=dict(selected),
            accepted_switched_pairs=(),
            vetoed_pairs=synchronization.switched_pairs,
            accepted_agreement_fraction=1.0,
            minimum_observed_agreement_fraction=(
                minimum_observed_agreement_fraction
            ),
            minimum_inference_agreement_fraction=(
                minimum_observed_agreement_fraction
            ),
            collection_proposal_accepted=False,
        )
    if not catastrophic_local_guard:
        return replace(
            synchronization,
            minimum_observed_agreement_fraction=(
                minimum_observed_agreement_fraction
            ),
            minimum_inference_agreement_fraction=(
                minimum_sparse_anchor_agreement_fraction
                if sparse_accepted
                else minimum_observed_agreement_fraction
            ),
        )

    accepted = dict(synchronization.proposed_candidate_indices)
    vetoed: list[Pair] = []
    for pair in synchronization.switched_pairs:
        refinement = getattr(registrations[pair], "rotation_refinement", None)
        intrinsic = getattr(
            refinement, "candidate_surface_intrinsic_edge_scores", None
        )
        unique = getattr(
            refinement,
            "candidate_surface_conflict_unique_target_fractions",
            None,
        )
        incumbent = selected[pair]
        proposal = accepted[pair]
        veto = bool(
            sparse_accepted
            and (
                _directed_near_collapse_surface_support(
                    refinement, incumbent, proposal
                )
                or _bidirectional_near_collapse_surface_support(
                    registrations,
                    pair,
                    selected,
                    synchronization.proposed_candidate_indices,
                )
            )
        )
        if not veto and intrinsic is not None and unique is not None:
            intrinsic_array = np.asarray(intrinsic, dtype=float)
            unique_array = np.asarray(unique, dtype=float)
            dense_array = _positive_four_scores(
                refinement,
                "candidate_conflict_surface_procrustes_scores",
            )
            if (
                intrinsic_array.shape != (4,)
                or unique_array.shape != (4,)
                or np.any(intrinsic_array <= 0.0)
                or np.any(unique_array <= 0.0)
                or not np.all(np.isfinite(intrinsic_array))
                or not np.all(np.isfinite(unique_array))
            ):
                raise ValueError(
                    "surface sign diagnostics must contain four finite positive scores"
                )
            veto = bool(
                intrinsic_array[proposal] / intrinsic_array[incumbent]
                > _CATASTROPHIC_INTRINSIC_DEGRADATION_RATIO
                and unique_array[proposal] / unique_array[incumbent]
                < _CATASTROPHIC_UNIQUE_TARGET_RETENTION_RATIO
                and (
                    dense_array is None
                    or dense_array[proposal] >= dense_array[incumbent]
                )
            )
        if not veto and sparse_accepted:
            low_coverage_scores = tuple(
                _positive_four_scores(refinement, attribute)
                for attribute in (
                    "candidate_surface_edge_scores",
                    "candidate_surface_procrustes_scores",
                    "candidate_surface_sparse_procrustes_scores",
                    "candidate_surface_area_scores",
                )
            )
            if all(values is not None for values in low_coverage_scores):
                ratios = np.asarray(
                    [
                        values[proposal] / values[incumbent]
                        for values in low_coverage_scores
                        if values is not None
                    ]
                )
                veto = bool(
                    np.all(ratios > 1.0)
                    and np.max(ratios)
                    > _SPARSE_LOW_COVERAGE_UNANIMOUS_DEGRADATION_RATIO
                )
        if veto:
            accepted[pair] = incumbent
            vetoed.append(pair)

    accepted_switched = tuple(
        sorted(pair for pair, candidate in accepted.items() if candidate != selected[pair])
    )
    return replace(
        synchronization,
        accepted_candidate_indices=accepted,
        accepted_switched_pairs=accepted_switched,
        vetoed_pairs=tuple(sorted(vetoed)),
        accepted_agreement_fraction=(
            1.0 - len(accepted_switched) / len(accepted)
        ),
        minimum_observed_agreement_fraction=(
            minimum_observed_agreement_fraction
        ),
        minimum_inference_agreement_fraction=(
            minimum_sparse_anchor_agreement_fraction
            if sparse_accepted
            else minimum_observed_agreement_fraction
        ),
    )


def refine_registration_collection_signs(
    registrations: Mapping[Pair, object],
    *,
    destination_vertices: Mapping[str, np.ndarray] | None = None,
    correspondence_feature_weight: float = 1.0,
) -> RegistrationCollectionSignRefinement:
    """Run and materialize REYA's complete label-free collection sign stage.

    Pairwise registrations must already have retained all four refined E-Init
    rotations.  The routine first applies conservative forward/reverse
    consensus, then sparse-or-complete collection synchronization, and finally
    materializes every accepted branch.  If any registration already carries
    a continuous surface transfer, ``destination_vertices`` must provide the
    target coordinates under its node ID so that transfer is rebuilt too.
    """
    if not registrations:
        raise ValueError("collection sign refinement requires registrations")
    if correspondence_feature_weight < 0.0:
        raise ValueError("correspondence feature weight must be non-negative")
    from .registration import select_registration_sign_candidate

    def materialize(
        source: Mapping[Pair, object],
        indices: Mapping[Pair, int],
        reason: str,
    ) -> dict[Pair, object]:
        updated: dict[Pair, object] = {}
        for pair, result in source.items():
            target_vertices = None
            if getattr(result, "surface_transfer", None) is not None:
                if destination_vertices is None or pair[1] not in destination_vertices:
                    raise ValueError(
                        "destination vertices are required for every retained "
                        "continuous surface transfer"
                    )
                target_vertices = np.asarray(destination_vertices[pair[1]], dtype=float)
            updated[pair] = select_registration_sign_candidate(
                result,
                indices[pair],
                correspondence_feature_weight=correspondence_feature_weight,
                dst_vertices=target_vertices,
                selection_reason=reason,
            )
        return updated

    bidirectional = synchronize_bidirectional_registration_signs(registrations)
    locally_refined = materialize(
        registrations,
        bidirectional.selected_candidate_indices,
        "label-free bidirectional sign consensus",
    )
    synchronization = synchronize_registration_signs(locally_refined)
    globally_refined = materialize(
        locally_refined,
        synchronization.accepted_candidate_indices,
        f"label-free {synchronization.synchronization_basis} sign synchronization",
    )
    return RegistrationCollectionSignRefinement(
        registrations=globally_refined,
        bidirectional_consensus=bidirectional,
        collection_synchronization=synchronization,
    )
