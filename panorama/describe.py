"""Step 2 — the SIFT descriptor.

Default arguments give the lecture version (the E1b baseline):
1. Dominant orientation: 36-bin histogram of gradient directions around the key-point,
   weighted by gradient magnitude and a Gaussian (sigma = 1.5 x key-point blur); the peak bin.
2. A 16x16 window turned to that orientation (sampled bilinearly from the key-point's
   Gaussian image, 1 octave-pixel spacing).
3. 4x4 cells of 4x4 pixels, an 8-bin orientation histogram in each (magnitude-weighted,
   directions measured relative to the dominant orientation) -> 128 numbers.
4. Normalised to unit length.

E1b options (all off by default, each can be switched on alone; source: Lowe, IJCV 2004):
  scale_window  sample spacing 0.75 x sigma instead of 1 px, so the window grows with the
                key-point's scale (Lowe: each of the 4 cells is 3 sigma wide)              [Sec. 6.1]
  gaussian      weight gradient magnitudes by a Gaussian with sigma = half the window       [Sec. 6.1]
  trilinear     spread each sample over the 2 nearest cells in x, y and the 2 nearest
                orientation bins instead of one hard bin                                    [Sec. 6.1]
  clip          after normalising, cap every entry (Lowe: 0.2) and normalise again          [Sec. 6.1]
  peak_ratio    extra key-points for every other histogram peak >= ratio x max (Lowe 0.8)   [Sec. 5]
  interp_ori    fit a parabola to the 3 bins around a peak for a continuous orientation     [Sec. 5]
"""
import numpy as np

from .imgproc import bilinear_sample, gradients

TWO_PI = 2.0 * np.pi


def _hist(idx, weights, n_rows, n_bins):
    """Row-wise weighted histograms: idx (n, m) bin indices, weights (n, m) -> (n, n_bins)."""
    rows = np.repeat(np.arange(n_rows), idx.shape[1])
    flat = rows * n_bins + idx.ravel()
    return np.bincount(flat, weights=weights.ravel(), minlength=n_rows * n_bins).reshape(n_rows, n_bins)


def orientation_histogram(L, gx, gy, u, v, sigma, n_bins=36):
    """36-bin gradient-direction histograms around (u, v) in octave pixels; sigma per key-point."""
    sig = 1.5 * np.asarray(sigma, np.float64)
    r = int(np.round(3 * sig.max()))
    d = np.arange(-r, r + 1)
    dy, dx = np.meshgrid(d, d, indexing="ij")
    h, w = L.shape
    xi = np.clip(np.round(u)[:, None, None].astype(int) + dx, 0, w - 1)
    yi = np.clip(np.round(v)[:, None, None].astype(int) + dy, 0, h - 1)
    mx, my = gx[yi, xi], gy[yi, xi]
    g = np.exp(-(dx ** 2 + dy ** 2)[None] / (2 * sig[:, None, None] ** 2))
    mag = np.hypot(mx, my) * g
    ang = np.mod(np.arctan2(my, mx), TWO_PI)
    b = np.floor(ang / TWO_PI * n_bins).astype(int) % n_bins
    return _hist(b.reshape(len(u), -1), mag.reshape(len(u), -1), len(u), n_bins)


def dominant_orientations(hist, peak_ratio=None, interp_ori=False):
    """Peaks of the orientation histograms. Returns (row index per orientation, angle).
    peak_ratio None: only the highest bin. Otherwise every local maximum >= peak_ratio x max."""
    n, nb = hist.shape
    if peak_ratio is None:
        rows = np.arange(n)
        bins = np.argmax(hist, axis=1)
    else:
        left, right = np.roll(hist, 1, axis=1), np.roll(hist, -1, axis=1)
        peak = (hist > left) & (hist > right) & (hist >= peak_ratio * hist.max(axis=1, keepdims=True))
        rows, bins = np.nonzero(peak)
        missing = np.setdiff1d(np.arange(n), rows)            # flat histograms: keep the arg-max
        rows = np.concatenate([rows, missing])
        bins = np.concatenate([bins, np.argmax(hist[missing], axis=1)])
    centre = bins + 0.5
    if interp_ori:
        l_ = hist[rows, (bins - 1) % nb]
        c_ = hist[rows, bins]
        r_ = hist[rows, (bins + 1) % nb]
        den = l_ - 2 * c_ + r_
        off = np.where(np.abs(den) > 1e-12, 0.5 * (l_ - r_) / np.where(den == 0, 1, den), 0.0)
        centre = centre + np.clip(off, -0.5, 0.5)
    return rows, np.mod(centre * TWO_PI / nb, TWO_PI)


def rotated_patch(L, u, v, theta, size=16, spacing=1.0):
    """(n, size+2, size+2) samples of L on a grid centred at (u, v), turned by theta, with the
    given spacing (scalar or per key-point) in octave pixels. One extra sample on each side so
    central differences give a size x size gradient field."""
    m = size + 2
    o = np.arange(m) - (m - 1) / 2.0          # -8.5 ... 8.5 for size 16
    b, a = np.meshgrid(o, o, indexing="ij")   # a along the patch x-axis, b along its y-axis
    sp = np.broadcast_to(np.asarray(spacing, np.float64), np.shape(u))[:, None, None]
    c, s = np.cos(theta)[:, None, None], np.sin(theta)[:, None, None]
    x = u[:, None, None] + sp * (c * a - s * b)
    y = v[:, None, None] + sp * (s * a + c * b)
    return bilinear_sample(L, x, y)


def descriptor_from_patch(patch, n_cells=4, n_bins=8, gaussian=False, trilinear=False, clip=None):
    """Gradient histograms of a rotated patch -> unit-length descriptors (n, n_cells*n_cells*n_bins)."""
    gx = 0.5 * (patch[:, 1:-1, 2:] - patch[:, 1:-1, :-2])
    gy = 0.5 * (patch[:, 2:, 1:-1] - patch[:, :-2, 1:-1])
    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), TWO_PI)
    n, size, _ = mag.shape
    cell = size // n_cells
    rr, cc = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    if gaussian:
        half = size / 2.0
        mag = mag * np.exp(-((rr - (size - 1) / 2) ** 2 + (cc - (size - 1) / 2) ** 2) / (2 * half ** 2))[None]
    D = n_cells * n_cells * n_bins
    if not trilinear:
        cell_id = (rr // cell) * n_cells + (cc // cell)
        b = np.floor(ang / TWO_PI * n_bins).astype(int) % n_bins
        idx = cell_id[None] * n_bins + b
        desc = _hist(idx.reshape(n, -1), mag.reshape(n, -1), n, D)
    else:
        # continuous cell coordinates: cell i is centred at pixel i*cell + (cell-1)/2
        fr = (rr + 0.5) / cell - 0.5
        fc = (cc + 0.5) / cell - 0.5
        r0, c0 = np.floor(fr).astype(int), np.floor(fc).astype(int)
        wr, wc = fr - r0, fc - c0
        fo = ang / TWO_PI * n_bins - 0.5                    # bin k centred at (k + 0.5) x 45 degrees
        o0 = np.floor(fo).astype(int)
        wo = fo - o0
        desc = np.zeros((n, D))
        rows = np.repeat(np.arange(n), size * size).reshape(n, size, size)
        for dr in (0, 1):
            for dc in (0, 1):
                ri, ci = r0 + dr, c0 + dc
                inside = (ri >= 0) & (ri < n_cells) & (ci >= 0) & (ci < n_cells)
                wsp = (wr if dr else 1 - wr) * (wc if dc else 1 - wc) * inside
                for do in (0, 1):
                    oi = (o0 + do) % n_bins
                    wt = mag * wsp[None] * (wo if do else 1 - wo)
                    flat = rows * D + ((np.clip(ri, 0, n_cells - 1) * n_cells + np.clip(ci, 0, n_cells - 1))[None] * n_bins + oi)
                    desc += np.bincount(flat.ravel(), weights=wt.ravel(), minlength=n * D).reshape(n, D)
    norm = np.linalg.norm(desc, axis=1, keepdims=True)
    desc = desc / np.maximum(norm, 1e-12)
    if clip is not None:
        desc = np.minimum(desc, clip)
        desc = desc / np.maximum(np.linalg.norm(desc, axis=1, keepdims=True), 1e-12)
    return desc.astype(np.float32)


def sift_describe(kps, ss, window=16, scale_window=False, gaussian=False, trilinear=False, clip=None,
                  peak_ratio=None, interp_ori=False):
    """SIFT descriptor for every key-point (lecture version with the defaults).

    Returns (descriptors (M, 128), orientations (M,), key-points (M)). M > N only when
    peak_ratio adds key-points for secondary orientation peaks.
    """
    out_d, out_t, out_i = [], [], []
    for o, l in sorted(set(zip(kps.octave.tolist(), kps.layer.tolist()))):
        sel = np.nonzero((kps.octave == o) & (kps.layer == l))[0]
        L = ss.gaussians[o][l]
        gx, gy = gradients(L)
        f = 2.0 ** o
        u, v = kps.xy[sel, 0] / f, kps.xy[sel, 1] / f
        sig = kps.sigma[sel]
        hist = orientation_histogram(L, gx, gy, u, v, sig)
        rows, th = dominant_orientations(hist, peak_ratio, interp_ori)
        spacing = 0.75 * sig[rows] if scale_window else 1.0
        patch = rotated_patch(L, u[rows], v[rows], th, window, spacing)
        out_d.append(descriptor_from_patch(patch, gaussian=gaussian, trilinear=trilinear, clip=clip))
        out_t.append(th)
        out_i.append(sel[rows])
    if not out_d:
        return np.zeros((0, 128), np.float32), np.zeros(0), kps
    idx = np.concatenate(out_i)
    return np.concatenate(out_d), np.concatenate(out_t), kps.subset(idx)
