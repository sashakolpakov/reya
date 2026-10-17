from copy import deepcopy

from benchmarks import benchmark_registered_scape as runner
from benchmarks import evaluate_registered_scape_v3 as evaluator


def _metric(median: float, pck: float) -> dict[str, float]:
    return {"median": median, "pck_0.10": pck}


def _row(
    pair_id: str,
    baseline_median: float,
    candidate_median: float,
    baseline_pck: float,
    candidate_pck: float,
    *,
    switched: bool,
) -> dict:
    return {
        "pair_id": pair_id,
        "methods": {
            evaluator.BASELINE: _metric(baseline_median, baseline_pck),
            evaluator.CANDIDATE: _metric(candidate_median, candidate_pck),
        },
        "diagnostics": {
            "baseline_reconstruction": (
                "recomputed_pre_v3_incumbent_branch"
                if switched
                else "identical_unswitched_map"
            ),
            "rotation_refinement": {
                "selected_candidate_index": 1 if switched else 0,
                "pre_surface_conflict_rescue_selected_candidate_index": 0,
                "surface_conflict_rescue_evaluated": switched,
                "surface_conflict_rescue_switched": switched,
                "surface_conflict_rescue_path": "balanced" if switched else None,
                "surface_conflict_selector_version": (
                    evaluator.FROZEN_SELECTOR_VERSION if switched else None
                ),
                "surface_conflict_rescue_shared_sampling_eligible": switched,
                "symmetric_cycle_retry_activated": False,
            },
        },
    }


def test_registered_scape_pair_space_and_endpoint_exclusion_are_frozen():
    mesh_ids = [f"mesh{index:03d}" for index in range(71)]
    pair_ids = runner._candidate_pair_ids(mesh_ids)

    assert len(pair_ids) == 4970
    assert sum(runner._novel_pair(pair_id) for pair_id in pair_ids) == 4692
    assert sum(not runner._novel_pair(pair_id) for pair_id in pair_ids) == 278
    shards = [runner._shard_pair_ids(pair_ids, 8, index) for index in range(8)]
    assert sorted(len(shard) for shard in shards) == [621] * 6 + [622] * 2
    assert len({pair_id for shard in shards for pair_id in shard}) == len(pair_ids)
    assert {
        pair_id for shard in shards for pair_id in shard
    } == set(pair_ids)


def test_scape_summary_and_acceptance_count_resolved_failures():
    rows = [
        _row("mesh002-to-mesh003", 0.25, 0.10, 0.4, 0.8, switched=True),
        _row("mesh002-to-mesh004", 0.05, 0.05, 0.9, 0.9, switched=False),
    ]

    summary = evaluator._summary(rows)
    acceptance = evaluator._acceptance(summary)

    assert summary["switch_count"] == 1
    assert summary["switches_with_lower_pair_median"] == 1
    assert summary["switches_with_higher_pair_median"] == 0
    assert summary["threshold_counts"]["median_at_least_0.20"] == {
        "baseline": 1,
        "candidate": 0,
        "resolved": 1,
        "created": 0,
    }
    assert acceptance["passed"] is True
    assert all(evaluator._row_selector_contract(row) for row in rows)


def test_scape_acceptance_rejects_one_created_failure_and_pck_loss():
    row = _row("mesh002-to-mesh003", 0.10, 0.21, 0.8, 0.4, switched=True)
    summary = evaluator._summary([row])
    acceptance = evaluator._acceptance(summary)

    assert summary["switches_with_higher_pair_median"] == 1
    assert summary["threshold_counts"]["median_at_least_0.20"]["created"] == 1
    assert acceptance["passed"] is False

    broken = deepcopy(row)
    broken["diagnostics"]["rotation_refinement"][
        "symmetric_cycle_retry_activated"
    ] = True
    assert evaluator._row_selector_contract(broken) is False
