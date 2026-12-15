"""Step 1 — key-point detection: Harris (fixed scale) and the SIFT detector (DoG extrema).

Both return (Keypoints, ScaleSpace). The ScaleSpace holds the blurred images that the
descriptor reads from, so the descriptor works the same way for either detector.
"""
from dataclasses import dataclass, field

import numpy as np

from .imgproc import gaussian_blur, gradients, max_filter, min_filter


@dataclass
class Keypoints:
    xy: np.ndarray        # (N, 2) position (x, y) in pixels of the input image
    octave: np.ndarray    # (N,) octave index o; octave pixels = input pixels / 2**o
    layer: np.ndarray     # (N,) index of the Gaussian image in that octave
    sigma: np.ndarray     # (N,) blur of that Gaussian image, in octave pixels
    response: np.ndarray  # (N,) Harris R or DoG value

    def __len__(self):
        return len(self.xy)

    def subset(self, idx):
        return Keypoints(self.xy[idx], self.octave[idx], self.layer[idx], self.sigma[idx], self.response[idx])

    @property
    def scale(self):
        """Blur in input-image pixels (sigma * 2**octave)."""
        return self.sigma * (2.0 ** self.octave)


@dataclass
class ScaleSpace:
    gaussians: list                       # gaussians[o][l]: float32 image
    sigmas: list                          # sigmas[l]: blur of layer l in octave pixels (same for every octave)
    dogs: list = field(default_factory=list)  # dogs[o][l] = gaussians[o][l+1] - gaussians[o][l]


def _empty():
    z = np.zeros(0)
    return Keypoints(np.zeros((0, 2)), z.astype(int), z.astype(int), z, z)


def harris(img, sigma_d=1.0, sigma_i=2.0, k=0.04, rel_thresh=0.01, nms_radius=4,
           max_points=2000, border=10, desc_sigma=1.6, init_sigma=0.5):
    """Harris corners at one fixed scale.

    img        : float32 gray image in [0, 1]
    sigma_d    : blur before taking derivatives
    sigma_i    : integration scale (window of the structure tensor M)
    R          = det(M) - k * trace(M)^2
    Keeps local maxima of R in a (2*nms_radius+1)^2 window that exceed rel_thresh * max(R),
    strongest first, at most max_points.
    The descriptor is read from the image blurred to desc_sigma (the same base blur as SIFT octave 0).
    """
    L = gaussian_blur(img, sigma_d)
    ix, iy = gradients(L)
    sxx = gaussian_blur(ix * ix, sigma_i)
    syy = gaussian_blur(iy * iy, sigma_i)
    sxy = gaussian_blur(ix * iy, sigma_i)
    R = sxx * syy - sxy * sxy - k * (sxx + syy) ** 2

    peak = (R == max_filter(R, nms_radius)) & (R > rel_thresh * R.max())
    peak[:border, :] = peak[-border:, :] = False
    peak[:, :border] = peak[:, -border:] = False
    ys, xs = np.nonzero(peak)
    resp = R[ys, xs]
    order = np.argsort(-resp)[:max_points]
    xs, ys, resp = xs[order], ys[order], resp[order]

    base = gaussian_blur(img, np.sqrt(max(desc_sigma ** 2 - init_sigma ** 2, 0.0)))
    ss = ScaleSpace(gaussians=[[base]], sigmas=[desc_sigma])
    n = len(xs)
    kps = Keypoints(np.stack([xs, ys], 1).astype(np.float64), np.zeros(n, int), np.zeros(n, int),
                    np.full(n, desc_sigma), resp.astype(np.float64))
    return kps, ss


def build_scale_space(img, n_octaves=4, s=3, sigma0=1.6, init_sigma=0.5, min_size=16):
    """Gaussian scale space with s intervals per octave (s + 3 images) and its DoG (s + 2 images).

    The input is assumed to carry a blur of init_sigma already. Layer l of every octave has blur
    sigma0 * 2**(l/s) in that octave's pixels. The next octave starts from layer s (blur 2*sigma0)
    taken at every second pixel, so octave pixel (u, v) is input pixel (u * 2**o, v * 2**o).
    """
    k = 2.0 ** (1.0 / s)
    sigmas = [sigma0 * k ** l for l in range(s + 3)]
    incr = [np.sqrt(sigmas[l] ** 2 - sigmas[l - 1] ** 2) for l in range(1, s + 3)]

    base = gaussian_blur(img, np.sqrt(max(sigma0 ** 2 - init_sigma ** 2, 0.0)))
    gaussians, dogs = [], []
    for o in range(n_octaves):
        if min(base.shape) < min_size:
            break
        octave = [base]
        for sg in incr:
            octave.append(gaussian_blur(octave[-1], sg))
        gaussians.append(octave)
        dogs.append([octave[l + 1] - octave[l] for l in range(s + 2)])
        base = octave[s][::2, ::2]
    return ScaleSpace(gaussians=gaussians, sigmas=sigmas, dogs=dogs)


def sift_detect(img, n_octaves=4, s=3, sigma0=1.6, init_sigma=0.5, contrast_threshold=0.0133, border=5):
    """SIFT detector: extrema of the DoG over their 26 neighbours (3x3 in the same layer and the
    layers above and below) with |D| above contrast_threshold. Intensities are in [0, 1].

    contrast_threshold 0.0133 = 0.04 / s, the value OpenCV uses after refinement. Lowe (2004) uses
    0.03, which on our frames leaves about 1,300 key-points per frame instead of about 3,000."""
    ss = build_scale_space(img, n_octaves, s, sigma0, init_sigma)
    out = []
    for o, D in enumerate(ss.dogs):
        mx = [max_filter(d, 1) for d in D]
        mn = [min_filter(d, 1) for d in D]
        for l in range(1, len(D) - 1):
            cube_max = np.maximum(np.maximum(mx[l - 1], mx[l]), mx[l + 1])
            cube_min = np.minimum(np.minimum(mn[l - 1], mn[l]), mn[l + 1])
            d = D[l]
            ext = ((d >= cube_max) & (d > contrast_threshold)) | ((d <= cube_min) & (d < -contrast_threshold))
            ext[:border, :] = ext[-border:, :] = False
            ext[:, :border] = ext[:, -border:] = False
            v, u = np.nonzero(ext)
            if len(u) == 0:
                continue
            f = 2.0 ** o
            n = len(u)
            out.append(Keypoints(np.stack([u * f, v * f], 1).astype(np.float64),
                                 np.full(n, o), np.full(n, l), np.full(n, ss.sigmas[l]),
                                 d[v, u].astype(np.float64)))
    if not out:
        return _empty(), ss
    kps = Keypoints(*(np.concatenate([getattr(k, a) for k in out]) for a in
                      ("xy", "octave", "layer", "sigma", "response")))
    return kps, ss
