import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from benchmarks import benchmark_flywire as panel
from reya import SoftCorrespondence


@pytest.fixture
def annotations(tmp_path, monkeypatch):
    path = tmp_path / "annotations.tsv"
    lines = [
        "side\tflow\tsoma_x\tsoma_y\tsoma_z\tcell_type\tcell_class",
        "left\tintrinsic\t10\t20\t\tincomplete\t",
        "center\tintrinsic\t10\t20\t30\tmidline\t",
        "right\tsensory\t10\t20\t30\tsensory\t",
    ]
    for i, name in enumerate(("A", "B", "C", "C", "D", "E", "E", "", "", "L")):
        cls = "X" if i < 2 else ""
        lines.append(f"left\tintrinsic\t{i}\t2\t3\t{name}\t{cls}")
        name = {6: "", 9: "R"}.get(i, name)
        cls = "X" if i == 0 else ""
        lines.append(f"right\tintrinsic\t{100-i}\t2\t3\t{name}\t{cls}")
    path.write_text("\n".join(lines))
    monkeypatch.setattr(panel, "SHA256", panel._sha256(path))
    return path


def test_verified_somata_are_shuffled_independently_in_micrometers(annotations):
    left, right = panel.load(annotations)
    assert left.xyz.shape == right.xyz.shape == (10, 3)
    np.testing.assert_allclose(left.xyz[left.cell_type == "B"], [[0.004, 0.008, 0.12]])
    np.testing.assert_array_equal(left.xyz, panel.load(annotations)[0].xyz)
    assert not np.allclose(left.xyz[:, 0], 0.4 - right.xyz[:, 0])
    annotations.write_text("changed revision")
    with pytest.raises(ValueError, match="SHA-256"):
        panel.load(annotations)


def test_proxy_metrics_use_full_unlabeled_inputs_and_sparse_support(
    annotations, monkeypatch, tmp_path, capsys
):
    def register(x, y, *, orientation, k):
        assert orientation == "reflected" and k == 8
        assert x.shape == y.shape == (10, 3)
        mirror = x * [-1, 1, 1] + [0.4, 0, 0]
        best = np.abs(mirror[:, None, 0] - y[:, 0]).argmin(axis=1)
        weights = np.eye(len(y))[best]
        # Of the singleton types, A is first, B is second and D is absent.
        a, b, _, _, d = np.argsort(x[:, 0])[:5]
        weights[b] = 0.75 * weights[a] + 0.25 * weights[b]
        weights[d] = weights[a]
        forward = csr_matrix(weights)
        matches = SoftCorrespondence(forward, forward.T.tocsr(), "test", {})
        return SimpleNamespace(
            refine=lambda: SimpleNamespace(aligned_source=mirror, correspondence=matches, method="local"),
            transform=lambda xyz: mirror + [0, 3, 4],
            correspondence=matches,
        )

    monkeypatch.setattr(panel, "register_point_clouds", register)
    output = tmp_path / "report.json"
    panel.main([str(annotations), "--output", str(output)])
    assert capsys.readouterr().out == output.read_text()
    report = json.loads(output.read_text())
    assert report["singleton_proxy_pairs"] == 3
    baseline = report["mirror_x_centroid"]
    assert baseline["singleton_median_distance_um"] == pytest.approx(0)
    assert baseline["singleton_top1_fraction"] == baseline["singleton_top8_fraction"] == 1
    assert baseline["same_cell_class"] == {"labeled_source": 2, "fraction": 0.5}
    assert baseline["same_cell_type"] == {"labeled_source": 8, "fraction": 6 / 8}
    assert report["refined"]["singleton_median_distance_um"] == pytest.approx(0)
    scores = report["reya"]
    assert scores["singleton_median_distance_um"] == pytest.approx(5)
    assert scores["singleton_top1_fraction"] == 1 / 3
    assert scores["singleton_top8_fraction"] == 2 / 3
    assert scores["same_cell_type"] == {"labeled_source": 8, "fraction": 4 / 8}
    assert scores["same_cell_class"] == {"labeled_source": 2, "fraction": 1}


def test_stability_preserves_proxy_identity_across_independent_subsamples(monkeypatch):
    from scipy.spatial import cKDTree

    def register(x, y, *, orientation, k, seed):
        # Only exact partners can be found. Other targets are distractors.
        assert k == 8 and orientation == "reflected"
        distance, index = cKDTree(y).query(x)
        same = distance == 0
        forward = csr_matrix(
            (np.ones(same.sum()), (np.flatnonzero(same), index[same])),
            shape=(len(x), len(y)),
        )
        matches = SoftCorrespondence(forward, forward.T.tocsr(), "test", {})

        def refine(method="auto"):
            return SimpleNamespace(
                method="robust" if method == "auto" else method,
                aligned_source=x, correspondence=matches,
            )

        return SimpleNamespace(refine=refine)

    monkeypatch.setattr(panel, "register_point_clouds", register)
    x = np.random.default_rng(17).normal(size=(96, 3))
    ids = np.arange(0, 96, 3)
    rows = panel.stability(x, x[::-1], ids, 95 - ids, "reflected")
    assert len(rows) == 4
    assert rows[0]["proxy_pairs"] == len(ids)
    for row in rows[1:]:
        assert row["source_count"] == row["target_count"] == 76
        assert 0 < row["proxy_pairs"] < len(ids)
    for row in rows:
        assert row["previous"]["method"] == "local"
        assert row["auto"]["method"] == "robust"
        for key in ("previous", "auto"):
            assert row[key]["median_um"] == 0
            assert row[key]["first"] == row[key]["in_eight"] == row["proxy_pairs"]
