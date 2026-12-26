"""Resolve close pairs using independently sampled point clouds around each point."""
import numpy as np

from reya.pointcloud import (
    expand_point_candidates, match_point_features, point_site_features, point_site_weights,
    rank_point_sites, rank_site_weights,
)


def main():
    rng = np.random.default_rng(27)
    # Some positions are unique. Others have two objects with the same
    # center and different directions of spread.
    centers = rng.uniform(-10, 10, (180, 3))
    positions = np.vstack((centers, centers[60:]))
    directions = rng.normal(size=positions.shape)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    def observe(count):
        order = rng.permutation(len(positions))
        x = positions[order] + rng.normal(scale=0.06, size=positions.shape)
        offsets = rng.uniform(-2, 2, size=(len(order), count, 1))
        points = positions[order, None, :] + offsets * directions[order, None, :]
        points += rng.normal(scale=0.08, size=points.shape)
        return x, np.repeat(np.arange(len(order)), count), points.reshape(-1, 3), order

    x, i, a, src = observe(36)
    y, j, b, dst = observe(50)
    # Primary positions share a frame. The two site instruments use
    # different origins and orientations.
    b = b[:, [1, 2, 0]] * [1.1, -1, 1] + [4, 3, 0]
    blank = np.zeros((len(x), 1))
    # Start with just the nearest center. Some true pairs are absent
    # from both maps and cannot be recovered by reranking alone.
    forward = match_point_features(x, y, blank, blank, k=1)
    backward = match_point_features(y, x, blank, blank, k=1)
    source_sites, target_sites = [(i, a)], [(j, b)]
    # Encode the two site clouds and repeat the same one-candidate search.
    # Omit distances to the primary points because the target instrument
    # uses a different coordinate frame from the primary observations.
    f, g = point_site_features(forward, backward, source_sites, target_sites, spacing=0.4)
    enriched = match_point_features(x, y, f, g, k=1)
    enriched_reverse = match_point_features(y, x, g, f, k=1)
    expanded, reverse = expand_point_candidates(
        forward, backward, source_sites, target_sites, k=8, spacing=0.4,
    )
    pairs, scores = rank_point_sites(
        expanded, reverse, source_sites, target_sites, spacing=0.4,
    )
    # Average all candidates before choosing one-to-one pairs.
    options = dict(spacing=0.4, mode="occupancy")
    short = point_site_weights(enriched, enriched_reverse, source_sites, target_sites, **options)
    wide = point_site_weights(expanded, reverse, source_sites, target_sites, **options)
    consensus, _ = rank_site_weights((short + wide) * .5, mode="occupancy")

    # Ground truth enters only here.
    best = np.asarray(forward.argmax(axis=1)).ravel()
    left, right = pairs.T
    print(f"Nearest position recovered {(src == dst[best]).sum()} of {len(src)}")
    rows, truth = np.arange(len(src)), np.argsort(dst)[src]
    for name, p, q in [("Original", forward, backward), ("Enriched", enriched, enriched_reverse),
                       ("Expanded", expanded, reverse)]:
        present = np.asarray(p[rows, truth]).ravel() * np.asarray(q[truth, rows]).ravel()
        print(f"{name} maps contain {np.count_nonzero(present)} true pairs in both directions")
    print(f"Site ranking recovered {(src[left] == dst[right]).sum()} of {len(src)}")
    selected = scores >= 0.85
    hits = (src[left[selected]] == dst[right[selected]]).sum()
    print(f"At cutoff 0.85 there were {hits} correct among {selected.sum()} accepted")
    left, right = consensus.T
    print(f"Consensus recovered {(src[left] == dst[right]).sum()} of {len(src)}")


if __name__ == "__main__":
    main()
