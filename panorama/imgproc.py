"""Small image helpers written with NumPy only (no cv2 filtering).

Every step of the pipeline builds on these: Gaussian blur, gradients, a max filter for
non-maximum suppression, and bilinear sampling.
"""
import numpy as np


def to_gray_float(img):
    """uint8 BGR or gray image -> float32 gray in [0, 1].
    Colour conversion uses the ITU-R BT.601 weights (the same as cv2.cvtColor)."""
    img = np.asarray(img)
    if img.ndim == 3:
        b, g, r = img[..., 0], img[..., 1], img[..., 2]
        img = 0.114 * b + 0.587 * g + 0.299 * r
    return (img.astype(np.float32) / 255.0) if img.dtype == np.uint8 else img.astype(np.float32)


def gaussian_kernel(sigma):
    """1-D Gaussian, radius ceil(3 sigma), summing to 1."""
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-x * x / (2.0 * sigma * sigma))
    return k / k.sum()


def convolve1d(img, kernel, axis):
    """Correlate `img` with a 1-D kernel along `axis`, reflecting at the borders."""
    r = len(kernel) // 2
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r, r)
    p = np.pad(img, pad, mode="reflect")
    out = np.zeros_like(img, dtype=np.float32)
    n = img.shape[axis]
    for i, w in enumerate(kernel):
        sl = [slice(None), slice(None)]
        sl[axis] = slice(i, i + n)
        out += w * p[tuple(sl)]
    return out


def gaussian_blur(img, sigma):
    """Separable Gaussian blur (rows, then columns)."""
    if sigma <= 0:
        return img.astype(np.float32, copy=True)
    k = gaussian_kernel(sigma)
    return convolve1d(convolve1d(img, k, axis=1), k, axis=0)


def gradients(img):
    """Central differences: gx = (I[x+1] - I[x-1]) / 2, gy likewise. Edges replicate."""
    p = np.pad(img, 1, mode="edge")
    gx = 0.5 * (p[1:-1, 2:] - p[1:-1, :-2])
    gy = 0.5 * (p[2:, 1:-1] - p[:-2, 1:-1])
    return gx, gy


def max_filter(img, radius):
    """Maximum over a (2r+1) x (2r+1) square, done separably. Borders are padded with -inf."""
    def along(a, axis):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (radius, radius)
        p = np.pad(a, pad, mode="constant", constant_values=-np.inf)
        out = np.full_like(a, -np.inf)
        n = a.shape[axis]
        for i in range(2 * radius + 1):
            sl = [slice(None), slice(None)]
            sl[axis] = slice(i, i + n)
            np.maximum(out, p[tuple(sl)], out=out)
        return out
    return along(along(img, 1), 0)


def min_filter(img, radius):
    return -max_filter(-img, radius)


def bilinear_sample(img, x, y):
    """Sample `img` at real-valued (x, y) arrays of any shape; coordinates are clamped to the image."""
    h, w = img.shape
    x = np.clip(x, 0.0, w - 1.0)
    y = np.clip(y, 0.0, h - 1.0)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    ax = (x - x0).astype(np.float32)
    ay = (y - y0).astype(np.float32)
    top = img[y0, x0] * (1 - ax) + img[y0, x1] * ax
    bot = img[y1, x0] * (1 - ax) + img[y1, x1] * ax
    return top * (1 - ay) + bot * ay
