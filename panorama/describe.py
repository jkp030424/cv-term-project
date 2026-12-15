"""Step 2 — the SIFT descriptor, exactly as in the lecture (baseline for E1b).

1. Dominant orientation: 36-bin histogram of gradient directions around the key-point,
   weighted by gradient magnitude and a Gaussian (sigma = 1.5 x key-point blur); the peak bin.
2. A 16x16 window turned to that orientation (sampled bilinearly from the key-point's
   Gaussian image, 1 octave-pixel spacing).
3. 4x4 cells of 4x4 pixels, an 8-bin orientation histogram in each (magnitude-weighted,
   directions measured relative to the dominant orientation) -> 128 numbers.
4. Normalised to unit length.
"""
import numpy as np

from .imgproc import bilinear_sample, gradients

TWO_PI = 2.0 * np.pi


def _hist(idx, weights, n_rows, n_bins):
    """Row-wise weighted histograms: idx (n, m) bin indices, weights (n, m) -> (n, n_bins)."""
    rows = np.repeat(np.arange(n_rows), idx.shape[1])
    flat = rows * n_bins + idx.ravel()
    return np.bincount(flat, weights=weights.ravel(), minlength=n_rows * n_bins).reshape(n_rows, n_bins)


def dominant_orientation(L, gx, gy, u, v, sigma, n_bins=36):
    """Peak of the 36-bin gradient-direction histogram around (u, v) in octave pixels."""
    sig = 1.5 * sigma
    r = int(np.round(3 * sig))
    d = np.arange(-r, r + 1)
    dy, dx = np.meshgrid(d, d, indexing="ij")
    h, w = L.shape
    xi = np.clip(np.round(u)[:, None, None].astype(int) + dx, 0, w - 1)
    yi = np.clip(np.round(v)[:, None, None].astype(int) + dy, 0, h - 1)
    mx, my = gx[yi, xi], gy[yi, xi]
    mag = np.hypot(mx, my) * np.exp(-(dx ** 2 + dy ** 2) / (2 * sig ** 2))
    ang = np.mod(np.arctan2(my, mx), TWO_PI)
    b = np.floor(ang / TWO_PI * n_bins).astype(int) % n_bins
    hist = _hist(b.reshape(len(u), -1), mag.reshape(len(u), -1), len(u), n_bins)
    return (np.argmax(hist, axis=1) + 0.5) * TWO_PI / n_bins


def rotated_patch(L, u, v, theta, size=16):
    """(n, size+2, size+2) samples of L on a grid centred at (u, v), turned by theta.
    One extra sample on each side so central differences give a size x size gradient field."""
    m = size + 2
    o = np.arange(m) - (m - 1) / 2.0          # -8.5 ... 8.5 for size 16
    b, a = np.meshgrid(o, o, indexing="ij")   # a along the patch x-axis, b along its y-axis
    c, s = np.cos(theta)[:, None, None], np.sin(theta)[:, None, None]
    x = u[:, None, None] + c * a - s * b
    y = v[:, None, None] + s * a + c * b
    return bilinear_sample(L, x, y)


def descriptor_from_patch(patch, n_cells=4, n_bins=8):
    """Gradient histograms of a rotated patch -> unit-length descriptors (n, n_cells*n_cells*n_bins)."""
    gx = 0.5 * (patch[:, 1:-1, 2:] - patch[:, 1:-1, :-2])
    gy = 0.5 * (patch[:, 2:, 1:-1] - patch[:, :-2, 1:-1])
    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), TWO_PI)
    n, size, _ = mag.shape
    cell = size // n_cells
    rr, cc = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    cell_id = (rr // cell) * n_cells + (cc // cell)                       # (size, size)
    b = np.floor(ang / TWO_PI * n_bins).astype(int) % n_bins
    idx = cell_id[None] * n_bins + b                                       # (n, size, size)
    desc = _hist(idx.reshape(n, -1), mag.reshape(n, -1), n, n_cells * n_cells * n_bins)
    norm = np.linalg.norm(desc, axis=1, keepdims=True)
    return (desc / np.maximum(norm, 1e-12)).astype(np.float32)


def sift_describe(kps, ss, window=16):
    """Lecture SIFT descriptor for every key-point. Returns (descriptors (N, 128), orientations (N,))."""
    n = len(kps)
    desc = np.zeros((n, 128), np.float32)
    theta = np.zeros(n)
    for o, l in sorted(set(zip(kps.octave.tolist(), kps.layer.tolist()))):
        sel = np.nonzero((kps.octave == o) & (kps.layer == l))[0]
        L = ss.gaussians[o][l]
        gx, gy = gradients(L)
        f = 2.0 ** o
        u, v = kps.xy[sel, 0] / f, kps.xy[sel, 1] / f
        th = dominant_orientation(L, gx, gy, u, v, ss.sigmas[l])
        desc[sel] = descriptor_from_patch(rotated_patch(L, u, v, th, window))
        theta[sel] = th
    return desc, theta
