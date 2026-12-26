import json

import numpy as np
import pytest

from benchmarks import benchmark_soft_holdout as panel
from benchmarks.benchmark_soft_correspondence import DEFAULT_PAIRS
from reya import refine_soft_correspondence, register_nonrigid
from reya._validation import validate_closed_genus_zero


def test_holdout_has_no_soft_development_meshes_or_repeated_seeds():
    protocol = json.loads(panel.PROTOCOL.read_text())
    cases = list(panel.cases(protocol))
    assert len({seed for _, seed, _, _ in cases}) == len(cases) == 36
    training = {name for pair in DEFAULT_PAIRS for name in pair}
    assert training.isdisjoint(protocol["assets"])
    assert all(n != m for _, _, (n, m), _ in cases)


@pytest.mark.parametrize("family", ["twist", "bend"])
def test_analytic_inputs_and_truth_are_deterministic(family):
    first = panel.analytic(family, 17, (130, 160))
    second = panel.analytic(family, 17, (130, 160))
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a, b)
    x, f, y, g, truth, scale = first
    validate_closed_genus_zero(x, f)
    validate_closed_genus_zero(y, g)
    assert truth.shape == x.shape
    assert scale > 0
    assert panel.cKDTree(y).query(truth)[0].min() > 0


def test_disabling_axis_evidence_is_an_exact_selection_ablation():
    x, f, y, g, _, _ = panel.analytic("bend", 17, (130, 160))
    result = register_nonrigid(x, f, y, g, compute_surface_transfer=False)
    automatic = refine_soft_correspondence(result, x, y)
    geometry = refine_soft_correspondence(result, x, y, use_symmetry=False)
    assert geometry.geometric_scores == pytest.approx(automatic.geometric_scores)
    assert geometry.candidate_scores == geometry.geometric_scores
    assert set(geometry.symmetry_penalties.values()) == {0}
    with pytest.raises(ValueError, match="boolean"):
        refine_soft_correspondence(result, x, y, use_symmetry="false")


def test_holdout_preserves_rejected_pairs(tmp_path):
    protocol = json.loads(panel.PROTOCOL.read_text())
    protocol.update(families={}, pairs=protocol["pairs"][:1])
    records = panel.run(tmp_path, protocol)
    assert records[0]["failure_stage"] == "input"
    assert panel.aggregate(records) == {"planned": 1, "completed": 0}


def test_recovery_protocol_uses_disjoint_meshes_and_keeps_rejections():
    from benchmarks import benchmark_soft_recovery as recovery

    extra = json.loads(recovery.RECOVERY.read_text())
    previous = json.loads(panel.PROTOCOL.read_text())
    earlier = {name for pair in DEFAULT_PAIRS for name in pair} | previous["assets"].keys()
    assert earlier.isdisjoint(extra["assets"])
    assert len(list(panel.cases(extra))) == 6
    rejected = {"status": "rejected"}
    assert recovery.summarize([rejected]) == {
        "planned": 1, "completed": 0, "intrinsic": 0
    }


def test_checked_evaluation_preserves_full_population_and_protocol():
    from benchmarks import benchmark_soft_recovery as recovery

    original = json.loads(recovery.BASELINE.read_text())
    protocol = json.loads(panel.PROTOCOL.read_text())
    assert original["protocol_sha256"] == panel._sha256(panel.PROTOCOL)
    inputs = list(panel.cases(protocol))
    assert len(original["records"]) == len(inputs)
    for record, (group, seed, counts, pair) in zip(original["records"], inputs, strict=True):
        assert (record["family"], record["seed"], record["counts"], record["pair"]) == (
            group, seed, counts, pair
        )
    for family, summary in original["summary"].items():
        assert summary == panel.aggregate([r for r in original["records"] if r["family"] == family])

    checked = json.loads((recovery.BASELINE.parent / "soft_recovery_v1.json").read_text())
    assert checked["protocol_sha256"] == panel._sha256(recovery.RECOVERY)
    registered = [r for r in original["records"] if r["family"] == "registered"]
    for new, old in zip(checked["replay"]["records"], registered, strict=True):
        assert new["pair"] == old["pair"]
        assert new["mesh_and_truth_sha256"] == old["mesh_and_truth_sha256"]
        assert new["previous_status"] == old["status"]
    fresh = json.loads(recovery.RECOVERY.read_text())
    assert [r["pair"] for r in checked["fresh_resampling"]["records"]] == fresh["pairs"]
    for group in ("replay", "fresh_resampling"):
        assert checked[group]["summary"] == recovery.summarize(checked[group]["records"])
