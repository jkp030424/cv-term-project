"""Step 3 — matching: nearest neighbour in descriptor space with Lowe's ratio test."""
import numpy as np


def match_descriptors(d1, d2, ratio=0.75):
    """For each descriptor in d1, its nearest neighbour in d2 (Euclidean distance).

    ratio : keep a match only if dist(1st NN) < ratio * dist(2nd NN); None turns the test off.
    Returns (K, 2) int array of index pairs (i into d1, j into d2) and (K,) distances.
    """
    d1 = np.asarray(d1, np.float32)
    d2 = np.asarray(d2, np.float32)
    if len(d1) == 0 or len(d2) < 2:
        return np.zeros((0, 2), int), np.zeros(0)
    sq = (d1 * d1).sum(1)[:, None] + (d2 * d2).sum(1)[None, :] - 2.0 * d1 @ d2.T
    dist = np.sqrt(np.maximum(sq, 0.0))
    two = np.argpartition(dist, 1, axis=1)[:, :2]
    rows = np.arange(len(d1))
    a, b = dist[rows, two[:, 0]], dist[rows, two[:, 1]]
    first = np.where(a <= b, two[:, 0], two[:, 1])
    d_first, d_second = np.minimum(a, b), np.maximum(a, b)
    keep = np.ones(len(d1), bool) if ratio is None else d_first < ratio * d_second
    return np.stack([rows[keep], first[keep]], 1), d_first[keep]
