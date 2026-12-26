"""Resolve close pairs using independently sampled point clouds around each point."""
import numpy as np

from reya.pointcloud import match_point_features, rank_point_sites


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
    forward = match_point_features(x, y, blank, blank)
    backward = match_point_features(y, x, blank, blank)
    pairs, scores = rank_point_sites(forward, backward, [(i, a)], [(j, b)], spacing=0.4)

    # Ground truth enters only here.
    best = np.asarray(forward.argmax(axis=1)).ravel()
    left, right = pairs.T
    print(f"Nearest position recovered {(src == dst[best]).sum()} of {len(src)}")
    print(f"Site ranking recovered {(src[left] == dst[right]).sum()} of {len(src)}")
    selected = scores >= 0.85
    hits = (src[left[selected]] == dst[right[selected]]).sum()
    print(f"At cutoff 0.85 there were {hits} correct among {selected.sum()} accepted")


if __name__ == "__main__":
    main()
