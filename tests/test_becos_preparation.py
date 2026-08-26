from __future__ import annotations

from benchmarks.prepare_becos_tosca_f2f_slice import (
    FAST_SIMPLIFICATION_ORIGINAL_HEADER_SHA256,
    FAST_SIMPLIFICATION_PATCH,
    FAST_SIMPLIFICATION_PATCH_SHA256,
    FAST_SIMPLIFICATION_SOURCE_SHA256,
    _sha256,
)


def test_deterministic_remesher_patch_is_hash_pinned_and_initialization_only() -> None:
    assert _sha256(FAST_SIMPLIFICATION_PATCH) == FAST_SIMPLIFICATION_PATCH_SHA256
    assert (
        FAST_SIMPLIFICATION_SOURCE_SHA256["fast_simplification/Simplify.h"]
        != FAST_SIMPLIFICATION_ORIGINAL_HEADER_SHA256
    )
    patch = FAST_SIMPLIFICATION_PATCH.read_text()
    assert "struct Triangle" in patch
    assert "struct Vertex" in patch
    assert "struct Ref" in patch
    assert "simplify_mesh(" not in patch
