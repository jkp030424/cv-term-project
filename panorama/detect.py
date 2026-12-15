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


def refine_keypoints(kps, ss, s, sigma0, contrast_threshold, edge_r=None, max_iter=5, border=5):
    """E1b option (Lowe 2004, Sec. 4 and 4.1): sub-pixel and sub-scale localisation.

    Fit a 3-D quadratic to the DoG around each extremum: offset = -H^-1 g, with g and H the
    gradient and Hessian in (x, y, scale) from finite differences. If an offset component is
    above 0.5 the extremum is closer to a neighbour sample, so move there and repeat (at most
    max_iter times). Keep the point if |D(offset)| = |D + 0.5 g.offset| > contrast_threshold.
    edge_r: also drop edge responses, trace(H2)^2 / det(H2) >= (r+1)^2 / r with H2 the 2-D Hessian.
    """
    keep_xy, keep_o, keep_l, keep_s, keep_r = [], [], [], [], []
    for x, y, o, l in zip(kps.xy[:, 0], kps.xy[:, 1], kps.octave, kps.layer):
        D = ss.dogs[o]
        f = 2.0 ** o
        u, v, l = int(round(x / f)), int(round(y / f)), int(l)
        h, w = D[0].shape
        ok = False
        for _ in range(max_iter):
            if not (1 <= l <= len(D) - 2 and border <= u < w - border and border <= v < h - border):
                break
            c, up, dn = D[l], D[l + 1], D[l - 1]
            val = c[v, u]
            g = np.array([(c[v, u + 1] - c[v, u - 1]) / 2, (c[v + 1, u] - c[v - 1, u]) / 2, (up[v, u] - dn[v, u]) / 2])
            dxx = c[v, u + 1] + c[v, u - 1] - 2 * val
            dyy = c[v + 1, u] + c[v - 1, u] - 2 * val
            dss = up[v, u] + dn[v, u] - 2 * val
            dxy = (c[v + 1, u + 1] - c[v + 1, u - 1] - c[v - 1, u + 1] + c[v - 1, u - 1]) / 4
            dxs = (up[v, u + 1] - up[v, u - 1] - dn[v, u + 1] + dn[v, u - 1]) / 4
            dys = (up[v + 1, u] - up[v - 1, u] - dn[v + 1, u] + dn[v - 1, u]) / 4
            H = np.array([[dxx, dxy, dxs], [dxy, dyy, dys], [dxs, dys, dss]])
            try:
                off = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            if np.all(np.abs(off) < 0.5):
                ok = True
                break
            u += int(round(off[0]))
            v += int(round(off[1]))
            l += int(round(off[2]))
        if not ok:
            continue
        value = val + 0.5 * g.dot(off)
        if abs(value) <= contrast_threshold:
            continue
        if edge_r is not None:
            tr, det = dxx + dyy, dxx * dyy - dxy * dxy
            if det <= 0 or tr * tr / det >= (edge_r + 1) ** 2 / edge_r:
                continue
        keep_xy.append(((u + off[0]) * f, (v + off[1]) * f))
        keep_o.append(o)
        keep_l.append(l)
        keep_s.append(sigma0 * 2.0 ** ((l + off[2]) / s))
        keep_r.append(value)
    if not keep_xy:
        return _empty()
    return Keypoints(np.array(keep_xy, np.float64), np.array(keep_o), np.array(keep_l),
                     np.array(keep_s, np.float64), np.array(keep_r, np.float64))


def sift_detect(img, n_octaves=4, s=3, sigma0=1.6, init_sigma=0.5, contrast_threshold=0.0133, border=5,
                refine=False, edge_r=None):
    """SIFT detector: extrema of the DoG over their 26 neighbours (3x3 in the same layer and the
    layers above and below) with |D| above contrast_threshold. Intensities are in [0, 1].

    refine (E1b): sub-pixel / sub-scale localisation, see refine_keypoints(); edge_r: edge test.
    contrast_threshold 0.0133 = 0.04 / s, the value OpenCV uses after refinement. Lowe (2004) uses
    0.03, which on our frames leaves about 1,300 key-points per frame instead of about 3,000."""
    ss = build_scale_space(img, n_octaves, s, sigma0, init_sigma)
    final_threshold = contrast_threshold
    if refine:                      # as in Lowe/OpenCV: loose pre-filter, real threshold after interpolation
        contrast_threshold = 0.5 * contrast_threshold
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
    if refine:
        kps = refine_keypoints(kps, ss, s, sigma0, final_threshold, edge_r, border=border)
    elif edge_r is not None:
        kps = edge_filter(kps, ss, edge_r)
    return kps, ss


def edge_filter(kps, ss, edge_r=10.0):
    """E1b option without refinement: Lowe's edge test with the 2-D DoG Hessian at the
    integer extremum. Drops points with trace^2 / det >= (r+1)^2 / r (one big curvature, one small)."""
    keep = np.zeros(len(kps.xy), bool)
    for i, (x, y, o, l) in enumerate(zip(kps.xy[:, 0], kps.xy[:, 1], kps.octave, kps.layer)):
        c = ss.dogs[o][l]
        f = 2.0 ** o
        u, v = int(round(x / f)), int(round(y / f))
        val = c[v, u]
        dxx = c[v, u + 1] + c[v, u - 1] - 2 * val
        dyy = c[v + 1, u] + c[v - 1, u] - 2 * val
        dxy = (c[v + 1, u + 1] - c[v + 1, u - 1] - c[v - 1, u + 1] + c[v - 1, u - 1]) / 4
        tr, det = dxx + dyy, dxx * dyy - dxy * dxy
        keep[i] = det > 0 and tr * tr / det < (edge_r + 1) ** 2 / edge_r
    return kps.subset(np.nonzero(keep)[0])
