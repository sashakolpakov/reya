from __future__ import annotations

from copy import deepcopy
import json

import pytest

from benchmarks.benchmark_protocol import (
    MANIFEST_PATH,
    PANEL_ID,
    SOFTWARE_NO_REGRESSION_GATE_SCOPE,
    SOFTWARE_NO_REGRESSION_PAIR_IDS,
    load_manifest,
    validate_manifest,
)


EXPECTED_SOFTWARE_GATES = {
    "shrec07-5-to-6": {
        "normalized_euclidean_median_max": 0.10,
        "pck_0.10_min": 0.60,
    },
    "scape-mesh000-to-mesh001": {
        "normalized_euclidean_median_max": 0.05,
        "pck_0.10_min": 0.90,
    },
    "tosca-cat0-to-cat1": {
        "normalized_euclidean_median_max": 0.12,
        "pck_0.10_min": 0.45,
    },
}


def test_v2_is_the_active_fail_closed_smoke_panel() -> None:
    manifest = load_manifest()
    pairs = {pair["id"]: pair for pair in manifest["pairs"]}

    assert MANIFEST_PATH.name == "full_reya_smoke_v2.json"
    assert manifest["panel_id"] == PANEL_ID == "full-reya-five-pair-smoke-v2"
    assert SOFTWARE_NO_REGRESSION_PAIR_IDS == frozenset(EXPECTED_SOFTWARE_GATES)
    for pair_id, expected_gates in EXPECTED_SOFTWARE_GATES.items():
        assert pairs[pair_id]["quality_gate_scope"] == (
            SOFTWARE_NO_REGRESSION_GATE_SCOPE
        )
        assert pairs[pair_id]["quality_gates"] == expected_gates

    for pair_id in {"tosca-wolf0-to-wolf1", "tosca-wolf0-to-wolf2"}:
        assert "quality_gate_scope" not in pairs[pair_id]


def test_v1_is_preserved_as_the_exact_semantic_predecessor() -> None:
    v1_path = MANIFEST_PATH.with_name("full_reya_smoke_v1.json")
    v1 = json.loads(v1_path.read_text())
    v2_without_new_protocol = deepcopy(load_manifest())
    v2_without_new_protocol["panel_id"] = v1["panel_id"]
    for pair in v2_without_new_protocol["pairs"]:
        if pair["id"] in SOFTWARE_NO_REGRESSION_PAIR_IDS:
            pair.pop("quality_gate_scope")
            pair.pop("quality_gates")

    assert v2_without_new_protocol == v1


def test_v2_rejects_gate_scope_threshold_and_field_drift() -> None:
    changed_threshold = deepcopy(load_manifest())
    changed_threshold["pairs"][2]["quality_gates"][
        "normalized_euclidean_median_max"
    ] = 0.100001
    with pytest.raises(ValueError, match="quality gates changed"):
        validate_manifest(changed_threshold)

    unscoped = deepcopy(load_manifest())
    unscoped["pairs"][2].pop("quality_gate_scope")
    with pytest.raises(ValueError, match="software no-regression gate scope changed"):
        validate_manifest(unscoped)

    extended = deepcopy(load_manifest())
    extended["pairs"][2]["scientific_validation"] = True
    with pytest.raises(ValueError, match="fields outside the version-2 protocol"):
        validate_manifest(extended)

    legacy = json.loads(
        MANIFEST_PATH.with_name("full_reya_smoke_v1.json").read_text()
    )
    with pytest.raises(ValueError, match="unexpected panel_id"):
        validate_manifest(legacy)
