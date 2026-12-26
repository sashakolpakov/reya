import json

import numpy as np
import pytest

from benchmarks import benchmark_hemibrain as panel


def test_cross_brain_registration_uses_coordinates_before_proxy_labels(tmp_path, monkeypatch):
    src = tmp_path / "flywire.tsv"
    dst = tmp_path / "hemibrain.csv"
    flywire = [
        "side\tflow\tsuper_class\tsoma_x\tsoma_y\tsoma_z\tcell_class\themibrain_type",
        "left\tintrinsic\tcentral\t1\t2\t3\t\tother",
        "right\tintrinsic\toptic\t1\t2\t3\t\tfiltered",
    ]
    hemibrain = ["side,somaLocation,type", 'left,"1,2,3",other', "right,,filtered"]
    # Same cloud in anisotropic and isotropic voxel units, translated and
    # reflected with a change of axes. Some entries lack comparable labels.
    names = ["A", "B", "", "E,F", "R", "R", "V", "W", "X", "Y", "Z"]
    points = np.random.default_rng(11).integers(1, 20, (len(names), 3))
    for (x, y, z), name in zip(points, names, strict=True):
        flywire.append(f"right\tintrinsic\tcentral\t{2*x}\t{2*y}\t{z}\t\t{name}")
        hemibrain.append(f'right,"{30-x},{5*z},{30-y}",{name.split(",")[0]}')
    src.write_text("\n".join(flywire))
    dst.write_text("\n".join(hemibrain))
    monkeypatch.setattr(panel.fw, "SHA256", panel._sha256(src))
    monkeypatch.setattr(panel, "SHA256", panel._sha256(dst))

    original = panel.register_point_clouds

    def verify(x, y, *, orientation, k):
        assert x.shape == y.shape == (len(names), 3)
        assert orientation == "either" and k == 8
        return original(x, y, orientation=orientation, k=k)

    monkeypatch.setattr(panel, "register_point_clouds", verify)
    output = tmp_path / "cross.json"
    panel.main(["--flywire", str(src), "--hemibrain", str(dst), "--output", str(output)])
    report = json.loads(output.read_text())
    assert report["singleton_proxy_pairs"] == 7
    assert report["selected_orientation"] == "reflected"
    for name in ("reya", "refined", "axes_centroid"):
        scores = report[name]
        assert scores["singleton_median_distance_um"] == pytest.approx(0, abs=1e-8)
        assert scores["singleton_top1_fraction"] == scores["singleton_top8_fraction"] == 1
        assert scores["same_cell_type"] == {"labeled_source": 9, "fraction": 1}
        assert "same_cell_class" not in scores
    dst.write_text("different release")
    with pytest.raises(ValueError, match="SHA-256"):
        panel.load(dst)
