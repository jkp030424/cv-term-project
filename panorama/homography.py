"""Step 4 — homography: the direct linear transform (A h = 0) inside RANSAC.

H maps a point of the first image to the second: [x', y', 1]^T ~ H [x, y, 1]^T.
"""
import numpy as np


def to_h(p):
    """(N, 2) -> (N, 3) homogeneous."""
    return np.c_[p, np.ones(len(p))]


def project(H, p):
    """Apply H to (N, 2) points; returns (N, 2)."""
    q = to_h(np.asarray(p, np.float64)) @ H.T
    return q[:, :2] / q[:, 2:3]


def normalization_matrix(p):
    """Hartley normalisation: move the centroid to the origin and scale so that the mean
    distance from it is sqrt(2). Returns the 3x3 matrix T (p_norm = T p)."""
    c = p.mean(axis=0)
    d = np.sqrt(((p - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2.0) / max(d, 1e-12)
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])


def dlt(src, dst, normalize=True):
    """Homography from >= 4 correspondences by the DLT.

    Each pair (x, y) -> (u, v) gives two rows of A:
        [-x, -y, -1,  0,  0,  0, u x, u y, u]
        [ 0,  0,  0, -x, -y, -1, v x, v y, v]
    h is the right singular vector of A with the smallest singular value (least-squares
    solution of A h = 0 with |h| = 1). With 4 points this is exact; with more it is the
    algebraic least-squares fit.
    normalize : apply Hartley normalisation to both point sets first, then undo it.
    """
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    if normalize:
        Ts, Td = normalization_matrix(src), normalization_matrix(dst)
        src_n, dst_n = project(Ts, src), project(Td, dst)
    else:
        src_n, dst_n = src, dst
    x, y = src_n[:, 0], src_n[:, 1]
    u, v = dst_n[:, 0], dst_n[:, 1]
    z, o = np.zeros_like(x), np.ones_like(x)
    A = np.empty((2 * len(x), 9))
    A[0::2] = np.stack([-x, -y, -o, z, z, z, u * x, u * y, u], 1)
    A[1::2] = np.stack([z, z, z, -x, -y, -o, v * x, v * y, v], 1)
    _, _, vt = np.linalg.svd(A)
    H = vt[-1].reshape(3, 3)
    if normalize:
        H = np.linalg.inv(Td) @ H @ Ts
    return H / H[2, 2] if abs(H[2, 2]) > 1e-12 else H


def transfer_error(H, src, dst):
    """Distance in pixels of the second image between H(src) and dst, per point."""
    return np.linalg.norm(project(H, src) - np.asarray(dst, np.float64), axis=1)


def required_iterations(inlier_ratio, p=0.99, s=4):
    """RANSAC iterations needed to draw at least one all-inlier sample of size s with
    probability p: N = log(1 - p) / log(1 - w^s)."""
    w = float(np.clip(inlier_ratio, 1e-9, 1 - 1e-12))
    return int(np.ceil(np.log(1 - p) / np.log(1 - w ** s)))


def ransac_homography(src, dst, n_iters=1000, tau=3.0, refit=True, normalize=True, seed=None):
    """RANSAC over 4-point samples.

    n_iters   : number of random 4-point samples
    tau       : inlier threshold in pixels (transfer error in the second image)
    refit     : after the best sample is found, re-estimate H from all of its inliers
                (the 4 points are the best sample, not the best homography)
    normalize : Hartley normalisation inside every DLT
    seed      : random seed, for reproducible runs
    Returns (H, inliers, info). info holds the 4-point model, the inlier counts of both
    models, the inlier ratio and the iterations RANSAC would need at that ratio.
    """
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    n = len(src)
    info = {"n_matches": int(n)}
    if n < 4:
        return None, np.zeros(n, bool), info
    rng = np.random.default_rng(seed)
    best_count, best_H, best_inl, best_iter = -1, None, None, 0
    for it in range(n_iters):
        idx = rng.choice(n, 4, replace=False)
        H = dlt(src[idx], dst[idx], normalize)
        if not np.all(np.isfinite(H)) or abs(np.linalg.det(H)) < 1e-12:
            continue
        inl = transfer_error(H, src, dst) < tau
        c = int(inl.sum())
        if c > best_count:
            best_count, best_H, best_inl, best_iter = c, H, inl, it + 1
    if best_H is None:
        return None, np.zeros(n, bool), info
    info.update({"H_4pt": best_H, "inliers_4pt": int(best_count), "found_at_iteration": best_iter})
    H, inl = best_H, best_inl
    if refit and best_count >= 4:
        H = dlt(src[best_inl], dst[best_inl], normalize)
        inl = transfer_error(H, src, dst) < tau
    info.update({"inliers": int(inl.sum()), "inlier_ratio": float(inl.mean()),
                 "iterations_needed_p99": required_iterations(inl.mean())})
    return H, inl, info
