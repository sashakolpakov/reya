"""Resolve close pairs using independently sampled point clouds around each point."""
import argparse

import numpy as np

from reya.pointcloud import (
    expand_point_candidates, match_point_features, point_site_features, rank_point_sites,
)

CUTOFF = .775


def trial(seed, source_count, target_count, *, verbose=False):
    rng = np.random.default_rng(seed)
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

    x, i, a, src = observe(source_count)
    y, j, b, dst = observe(target_count)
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
        enriched, enriched_reverse, source_sites, target_sites,
        spacing=0.4, wide=(expanded, reverse),
    )

    # Ground truth enters only after ranking.
    if verbose:
        best = np.asarray(forward.argmax(axis=1)).ravel()
        print(f"Nearest position recovered {(src == dst[best]).sum()} of {len(src)}")
        rows, truth = np.arange(len(src)), np.argsort(dst)[src]
        for name, p, q in [("Original", forward, backward), ("Enriched", enriched, enriched_reverse),
                           ("Expanded", expanded, reverse)]:
            present = np.asarray(p[rows, truth]).ravel() * np.asarray(q[truth, rows]).ravel()
            print(f"{name} maps contain {np.count_nonzero(present)} true pairs in both directions")

    left, right = pairs.T
    correct = src[left] == dst[right]
    keep = scores >= CUTOFF
    short = enriched.multiply(enriched_reverse.T).tocsr()
    exclusive = keep & (np.asarray(short[left, right]).ravel() == 0)
    return (correct.sum(), len(src), correct[keep].sum(), keep.sum(),
            correct[exclusive].sum(), exclusive.sum())


def run(full=False, *, verbose=False):
    seeds = list(range(90, 100)) if full else [27]
    sizes = [(36, 50), (12, 17)] if full else [(36, 50)]
    records = []
    for n, m in sizes:
        if verbose:
            print(f"Sampling {n} source and {m} target sites per point over {len(seeds)} seed"
                  + ("s" if full else ""))
        trials = [trial(seed, n, m, verbose=verbose and not full) for seed in seeds]
        totals = np.sum(trials, axis=0).tolist()
        hits, total, correct, accepted, wide_hits, wide_accepted = totals
        records.append({
            "source_sites": n, "target_sites": m, "seeds": seeds, "cutoff": CUTOFF,
            "shared": total, "assigned_correct": hits, "accepted": accepted, "correct": correct,
            "wide_only_accepted": wide_accepted, "wide_only_correct": wide_hits,
        })
        if verbose:
            print(f"Recovered {hits} of {total}")
            print(f"At {CUTOFF}, accepted {accepted} ({correct} correct), "
                  f"including {wide_accepted} wide-only matches ({wide_hits} correct)")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resample", action="store_true",
                        help="Repeat ten seeds with both dense and sparse site observations")
    run(full=parser.parse_args().resample, verbose=True)


if __name__ == "__main__":
    main()
