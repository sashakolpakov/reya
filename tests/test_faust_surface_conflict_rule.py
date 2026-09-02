from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.evaluate_faust_surface_conflict_rule import (
    _acceptance,
    _canonical_rows_sha256,
    _decision,
    _manifest_decision,
    _resolved_manifest,
    _summary,
    evaluate,
)


SELECTOR = {
    "path_priority": [
        "legacy_dense_guard",
        "dense_surface_dominance",
        "descriptor_conflict_extension",
        "strong_sparse_core",
    ],
    "legacy_dense_guard": {
        "dense_procrustes_maximum": 1.0,
        "any_of": {
            "strict_descriptor_conflict": {
                "intrinsic_edge_maximum": 0.99,
                "descriptor_minimum": 1.2,
                "angular_median_minimum": 1.0,
                "surface_edge_maximum": 1.04,
            },
            "surface_consensus": {
                "intrinsic_edge_maximum": 0.97,
                "descriptor_minimum": 1.0,
                "angular_median_minimum": 0.9,
                "surface_edge_maximum": 1.0,
                "sparse_procrustes_maximum": 1.2,
                "dense_procrustes_maximum": 1.2,
            },
        },
    },
    "dense_surface_dominance": {
        "intrinsic_edge_maximum": 0.97,
        "one_ring_metric_maximum": 0.97,
        "surface_edge_maximum": 1.0,
        "sparse_procrustes_maximum": 1.0,
        "dense_procrustes_maximum": 1.0,
    },
    "descriptor_conflict_extension": {
        "intrinsic_edge_maximum": 0.97,
        "one_ring_metric_maximum": 1.0,
        "descriptor_minimum": 1.1,
        "angular_median_minimum": 0.8,
        "surface_edge_maximum": 1.04,
        "sparse_procrustes_maximum": 1.2,
        "dense_procrustes_maximum": 1.0,
    },
    "strong_sparse_core": {
        "intrinsic_edge_maximum": 0.92,
        "descriptor_minimum": 1.0,
        "angular_median_minimum": 0.8,
        "surface_edge_maximum": 1.04,
        "sparse_procrustes_maximum": 1.0,
        "dense_procrustes_maximum": 1.2,
    },
}

V2_MANIFEST = {
    "protocol": "faust-surface-conflict-rule-v2",
    "selector": SELECTOR,
    "selector_revision": {
        "path_priority": [
            "balanced_surface_evidence",
            "strong_dense_conflict",
        ],
        "balanced_surface_evidence": {
            "thresholds": {
                "descriptor_minimum": 1.05,
                "sparse_procrustes_maximum": 1.0,
                "dense_procrustes_maximum": 1.0,
            }
        },
        "strong_dense_conflict": {
            "thresholds": {
                "one_ring_metric_maximum": 1.0,
                "descriptor_minimum": 1.1,
                "dense_procrustes_maximum": 0.9,
            }
        },
    },
}


def _metric(median: float, pck: float) -> dict[str, float]:
    return {"median": median, "pck_0.10": pck}


def _row(**ratios: float) -> dict[str, object]:
    names = {
        "intrinsic_edge": "candidate_surface_intrinsic_edge_scores",
        "one_ring_metric": "candidate_surface_one_ring_metric_scores",
        "descriptor": "candidate_symmetric_descriptor_residual_scores",
        "angular_median": "candidate_angular_medians",
        "surface_edge": "candidate_conflict_surface_edge_scores",
        "sparse_procrustes": "candidate_surface_sparse_procrustes_scores",
        "dense_procrustes": "candidate_surface_procrustes_scores",
    }
    row: dict[str, object] = {
        "pair_id": "000-to-001",
        "source": "000",
        "target": "001",
        "pre_surface_conflict_rescue_selected_candidate_index": 0,
        "surface_conflict_rescue_proposed_candidate_index": 1,
        "current_metrics": _metric(0.25, 0.2),
        "candidate_metrics_by_index": [
            _metric(0.25, 0.2),
            _metric(0.05, 0.9),
            _metric(0.50, 0.1),
            _metric(0.60, 0.0),
        ],
    }
    defaults = {
        "intrinsic_edge": 0.95,
        "one_ring_metric": 1.10,
        "descriptor": 0.90,
        "angular_median": 0.70,
        "surface_edge": 1.10,
        "sparse_procrustes": 1.30,
        "dense_procrustes": 1.30,
    }
    defaults.update(ratios)
    for name, key in names.items():
        # Candidate 1 is the unique intrinsic minimum. Other unused branches
        # remain positive and deliberately worse than the incumbent.
        row[key] = [1.0, defaults[name], 1.4, 1.5]
    return row


@pytest.mark.parametrize(
    ("expected_path", "ratios"),
    [
        (
            "legacy_dense_guard",
            {
                "descriptor": 1.21,
                "angular_median": 1.0,
                "surface_edge": 1.04,
                "dense_procrustes": 1.0,
            },
        ),
        (
            "dense_surface_dominance",
            {
                "one_ring_metric": 0.97,
                "surface_edge": 1.0,
                "sparse_procrustes": 1.0,
                "dense_procrustes": 1.0,
            },
        ),
        (
            "descriptor_conflict_extension",
            {
                "one_ring_metric": 1.0,
                "descriptor": 1.1,
                "angular_median": 0.8,
                "surface_edge": 1.04,
                "sparse_procrustes": 1.2,
                "dense_procrustes": 1.0,
            },
        ),
        (
            "strong_sparse_core",
            {
                "intrinsic_edge": 0.92,
                "descriptor": 1.0,
                "angular_median": 0.8,
                "surface_edge": 1.04,
                "sparse_procrustes": 1.0,
                "dense_procrustes": 1.2,
            },
        ),
    ],
)
def test_frozen_surface_conflict_paths(
    expected_path: str, ratios: dict[str, float]
) -> None:
    decision = _decision(_row(**ratios), SELECTOR)

    assert decision["switched"] is True
    assert decision["assigned_path"] == expected_path
    assert decision["selected_candidate_index"] == 1


def test_dense_guard_rejects_historical_conflict_when_surface_fit_worsens() -> None:
    row = _row(
        descriptor=1.21,
        angular_median=1.0,
        surface_edge=1.04,
        dense_procrustes=1.001,
    )

    decision = _decision(row, SELECTOR)

    assert decision["switched"] is False
    assert decision["selected_candidate_index"] == 0


def test_v2_balanced_path_vetoes_sparse_surface_worsening() -> None:
    accepted = _row(
        descriptor=1.21,
        angular_median=1.0,
        surface_edge=1.04,
        sparse_procrustes=1.0,
        dense_procrustes=1.0,
    )
    rejected = _row(
        descriptor=1.21,
        angular_median=1.0,
        surface_edge=1.04,
        sparse_procrustes=1.001,
        dense_procrustes=1.0,
    )

    accepted_decision = _manifest_decision(accepted, V2_MANIFEST)
    rejected_decision = _manifest_decision(rejected, V2_MANIFEST)

    assert accepted_decision["assigned_path"] == "balanced_surface_evidence"
    assert accepted_decision["v1_assigned_path"] == "legacy_dense_guard"
    assert rejected_decision["switched"] is False


def test_v2_strong_dense_path_can_extend_the_v1_selector() -> None:
    row = _row(
        intrinsic_edge=0.99,
        one_ring_metric=1.0,
        descriptor=1.1,
        angular_median=0.7,
        surface_edge=1.1,
        sparse_procrustes=1.3,
        dense_procrustes=0.9,
    )

    decision = _manifest_decision(row, V2_MANIFEST)

    assert decision["v1_assigned_path"] is None
    assert decision["assigned_path"] == "strong_dense_conflict"
    assert decision["selected_candidate_index"] == 1


def test_v2_manifest_pins_its_v1_base(tmp_path: Path) -> None:
    base_path = tmp_path / "v1.json"
    base = {"protocol": "faust-surface-conflict-rule-v1", "selector": SELECTOR}
    encoded = json.dumps(base).encode()
    base_path.write_bytes(encoded)
    v2_path = tmp_path / "v2.json"
    v2_path.write_text(
        json.dumps(
            {
                "protocol": "faust-surface-conflict-rule-v2",
                "extends": {
                    "filename": base_path.name,
                    "sha256": hashlib.sha256(encoded).hexdigest(),
                },
                "selector_revision": V2_MANIFEST["selector_revision"],
                "final_test_acceptance": {},
            }
        )
    )

    resolved = _resolved_manifest(v2_path)

    assert resolved["protocol"] == "faust-surface-conflict-rule-v2"
    assert resolved["selector"] == SELECTOR

    base_path.write_text("{}")
    with pytest.raises(ValueError, match="frozen v1 base"):
        _resolved_manifest(v2_path)


def test_decision_does_not_consult_exact_benchmark_metrics() -> None:
    row = _row(
        one_ring_metric=0.97,
        surface_edge=1.0,
        sparse_procrustes=1.0,
        dense_procrustes=1.0,
    )
    altered = deepcopy(row)
    altered["candidate_metrics_by_index"][1] = _metric(0.90, 0.0)  # type: ignore[index]

    original = _decision(row, SELECTOR)
    changed = _decision(altered, SELECTOR)

    assert changed["selected_candidate_index"] == original["selected_candidate_index"]
    assert changed["assigned_path"] == original["assigned_path"]
    assert changed["ratios"] == original["ratios"]


def test_summary_reports_resolved_and_created_threshold_crossings() -> None:
    resolved = _decision(
        _row(
            one_ring_metric=0.97,
            surface_edge=1.0,
            sparse_procrustes=1.0,
            dense_procrustes=1.0,
        ),
        SELECTOR,
    )
    created_row = _row(
        one_ring_metric=0.97,
        surface_edge=1.0,
        sparse_procrustes=1.0,
        dense_procrustes=1.0,
    )
    created_row["pair_id"] = "000-to-002"
    created_row["current_metrics"] = _metric(0.05, 0.9)
    created_row["candidate_metrics_by_index"][0] = _metric(0.05, 0.9)  # type: ignore[index]
    created_row["candidate_metrics_by_index"][1] = _metric(0.25, 0.2)  # type: ignore[index]
    created = _decision(created_row, SELECTOR)

    summary = _summary([resolved, created])

    assert summary["switches_with_higher_pair_median"] == 1
    assert summary["threshold_counts"]["median_at_least_0.20"] == {
        "current": 1,
        "selected": 1,
        "resolved": 1,
        "created": 1,
        "persistent_pair_ids": [],
    }
    assert _acceptance(summary)["passed"] is False


def test_evaluator_enforces_the_frozen_candidate_generator(tmp_path: Path) -> None:
    rows = []
    for source in range(3):
        row = _row()
        row["pair_id"] = f"{source:03d}-to-099"
        row["source"] = f"{source:03d}"
        row["target"] = "099"
        rows.append(row)
    manifest = {
        "protocol": "faust-surface-conflict-rule-v1",
        "candidate_generator": {
            "baseline_sha256": "baseline",
            "analyzer_code_sha256": "analyzer",
            "minimum_unique_target_fraction_exclusive": 1.0 / 3.0,
            "maximum_unique_target_fraction_inclusive": 0.45,
        },
        "selector": SELECTOR,
        "development_freeze_state": {
            "canonical_rows_sha256": _canonical_rows_sha256(rows[:1]),
        },
        "split": {
            "development_maximum_source_exclusive": 1,
            "validation_maximum_source_exclusive": 2,
            "development_candidate_rows": 1,
            "validation_candidate_rows": 1,
            "final_test_candidate_rows": 1,
            "incidental_prefreeze_validation_exclusions": [],
        },
        "prior_inspected_panels": [],
        "prior_panel_union": {"directed_pair_ids": 0},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    audit = {
        "definition": {
            "minimum_unique_fraction_exclusive": 1.0 / 3.0,
            "maximum_unique_fraction_inclusive": 0.45,
            "ground_truth_used_for_selection": False,
        },
        "integrity": {
            "baseline_sha256": "baseline",
            "analyzer_code_sha256": "analyzer",
        },
        "rows": rows,
    }
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps(audit))

    receipt = evaluate(audit_path, manifest_path, [], stage="final")

    assert receipt["candidate_row_counts_present"] == {
        "development": 1,
        "validation": 1,
        "final_test": 1,
    }
    assert receipt["deployment_acceptance"]["passed"] is False
    audit["integrity"]["analyzer_code_sha256"] = "changed"
    audit_path.write_text(json.dumps(audit))
    with pytest.raises(ValueError, match="frozen label-free generator"):
        evaluate(audit_path, manifest_path, [], stage="final")
