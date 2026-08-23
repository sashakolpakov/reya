from __future__ import annotations

import json

from benchmarks.make_manifest import MANIFEST, build_manifest


def test_checked_benchmark_manifest_is_current() -> None:
    assert json.loads(MANIFEST.read_text()) == build_manifest()
