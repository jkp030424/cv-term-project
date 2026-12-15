"""Step 6 — warping every frame onto one canvas.

canvas_frame()  bounding box of all warped frames -> translation T and canvas size, so that a
                frame i lands at T @ H(i->ref). Parts of a frame near or past 90 degrees from
                the reference view are cut off (a flat canvas would be unbounded there).
warp_inverse()  for every canvas pixel, go back into the source frame with (T H)^-1 and sample it
                (nearest or bilinear). Every canvas pixel inside the frame gets a value: no holes.
warp_forward()  for every source pixel, go to the canvas with T H and write it there (nearest:
                round to one pixel; bilinear: spread over the 4 neighbours by distance weights).
                Where the frame is stretched, some canvas pixels receive nothing: holes.
footprint()     canvas pixels whose inverse mapping falls inside the source frame (where a
                correct warp must have a value) - used to count holes.
"""
import numpy as np

from .imgproc import bilinear_sample


def _project(H, x, y):
    w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    return (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / w, (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / w


def corner_depths(Hs, shapes):
    """Third homogeneous coordinate of every warped frame corner. A value <= 0 means that corner
    is more than 90 degrees away from the reference view: it lands 'behind' the reference image
    plane, and a flat canvas cannot hold that frame at all."""
    out = []
    for H, (h, w) in zip(Hs, shapes):
        cx = np.array([0, w - 1, w - 1, 0], np.float64)
        cy = np.array([0, 0, h - 1, h - 1], np.float64)
        out.append(H[2, 0] * cx + H[2, 1] * cy + H[2, 2])
    return np.array(out)


def canvas_frame(Hs, shapes, min_depth=0.1, max_extent=(2.5, 1.0), ref_shape=None):
    """Translation T and (height, width) of a canvas that holds every frame warped by Hs.

    The bounding box is taken over points along every frame border, in reference-frame pixels.
    Near 90 degrees from the reference view a flat canvas stretches without limit, so border
    points with homogeneous depth < min_depth are dropped, and the box is clipped to
    max_extent = (ex, ey) reference-frame widths/heights beyond each side of the reference frame.
    What falls outside is cut off. Returns T, (height, width), and the fraction of border
    points that were cut.
    """
    rh, rw = ref_shape or shapes[0]
    lo_x, hi_x = -max_extent[0] * rw, (1 + max_extent[0]) * rw
    lo_y, hi_y = -max_extent[1] * rh, (1 + max_extent[1]) * rh
    xs, ys, cut, total = [], [], 0, 0
    for H, (h, w) in zip(Hs, shapes):
        t = np.linspace(0, 1, 200)
        bx = np.concatenate([t * (w - 1), np.full_like(t, w - 1), (1 - t) * (w - 1), np.zeros_like(t)])
        by = np.concatenate([np.zeros_like(t), t * (h - 1), np.full_like(t, h - 1), (1 - t) * (h - 1)])
        d = H[2, 0] * bx + H[2, 1] * by + H[2, 2]
        px, py = _project(H, bx, by)
        keep = (d > min_depth) & (px >= lo_x) & (px <= hi_x) & (py >= lo_y) & (py <= hi_y)
        cut += int((~keep).sum())
        total += len(d)
        xs.append(np.clip(px[d > min_depth], lo_x, hi_x))
        ys.append(np.clip(py[d > min_depth], lo_y, hi_y))
    xs, ys = np.concatenate(xs), np.concatenate(ys)
    x0, y0 = np.floor(xs.min()), np.floor(ys.min())
    W, Hh = int(np.ceil(xs.max()) - x0) + 1, int(np.ceil(ys.max()) - y0) + 1
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
    return T, (Hh, W), cut / total


def footprint(H, src_shape, canvas_shape):
    """Boolean canvas mask: pixels whose preimage under H lies inside the source frame."""
    h, w = src_shape
    Hi = np.linalg.inv(H)
    yy, xx = np.mgrid[0:canvas_shape[0], 0:canvas_shape[1]].astype(np.float64)
    sx, sy = _project(Hi, xx, yy)
    front = H[2, 0] * sx + H[2, 1] * sy + H[2, 2] > 0     # see warp_inverse
    return (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1) & front


def warp_inverse(img, H, canvas_shape, interp="bilinear"):
    """img (h, w[, c]) float32; H maps source -> canvas. Returns (warped, mask)."""
    h, w = img.shape[:2]
    Hi = np.linalg.inv(H)
    yy, xx = np.mgrid[0:canvas_shape[0], 0:canvas_shape[1]].astype(np.float64)
    sx, sy = _project(Hi, xx, yy)
    # A canvas pixel can also come back to a source pixel that lies more than 90 degrees from the
    # reference view (its homogeneous depth under H is negative): that pixel really belongs to the
    # opposite direction, and drawing it puts a mirrored, upside-down copy of the frame on the canvas.
    front = H[2, 0] * sx + H[2, 1] * sy + H[2, 2] > 0
    mask = (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1) & front
    chans = img[..., None] if img.ndim == 2 else img
    out = np.zeros(canvas_shape + (chans.shape[2],), np.float32)
    sxm, sym = sx[mask], sy[mask]
    for c in range(chans.shape[2]):
        if interp == "nearest":
            out[..., c][mask] = chans[np.rint(sym).astype(int), np.rint(sxm).astype(int), c]
        else:
            out[..., c][mask] = bilinear_sample(chans[..., c], sxm, sym)
    return (out[..., 0] if img.ndim == 2 else out), mask


def warp_forward(img, H, canvas_shape, interp="nearest"):
    """Push every source pixel to the canvas. Returns (warped, mask of pixels that got a value)."""
    h, w = img.shape[:2]
    chans = img[..., None] if img.ndim == 2 else img
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    tx, ty = _project(H, xx.ravel(), yy.ravel())
    behind = (H[2, 0] * xx.ravel() + H[2, 1] * yy.ravel() + H[2, 2]) <= 0
    tx[behind], ty[behind] = -1e9, -1e9                   # never draw pixels past 90 degrees
    vals = chans.reshape(-1, chans.shape[2])
    Hc, Wc = canvas_shape
    acc = np.zeros((Hc * Wc, chans.shape[2]), np.float64)
    wsum = np.zeros(Hc * Wc, np.float64)
    if interp == "nearest":
        targets = [(np.rint(tx), np.rint(ty), np.ones_like(tx))]
    else:
        x0, y0 = np.floor(tx), np.floor(ty)
        ax, ay = tx - x0, ty - y0
        targets = [(x0, y0, (1 - ax) * (1 - ay)), (x0 + 1, y0, ax * (1 - ay)),
                   (x0, y0 + 1, (1 - ax) * ay), (x0 + 1, y0 + 1, ax * ay)]
    for X, Y, wt in targets:
        ok = (X >= 0) & (X < Wc) & (Y >= 0) & (Y < Hc) & (wt > 0)
        idx = (Y[ok] * Wc + X[ok]).astype(np.int64)
        np.add.at(wsum, idx, wt[ok])
        for c in range(chans.shape[2]):
            np.add.at(acc[:, c], idx, wt[ok] * vals[ok, c])
    mask = wsum > 0
    out = np.zeros_like(acc, dtype=np.float32)
    out[mask] = (acc[mask] / wsum[mask, None]).astype(np.float32)
    out = out.reshape(Hc, Wc, chans.shape[2])
    return (out[..., 0] if img.ndim == 2 else out), mask.reshape(Hc, Wc)
