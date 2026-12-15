"""Step 7 — alpha blending where frames overlap.

The mosaic grows one frame at a time. In the overlap of the mosaic so far (I1) and the new
frame (I2) the result is  a*I1 + (1-a)*I2.  Frames follow each other sideways, so a changes
along x: in every row, the overlap spans [xl, xr] and its middle is xc = (xl + xr) / 2.
  band = None : a goes linearly from 1 to 0 across the whole overlap (as in class)
  band = 0    : hard seam at xc - each pixel comes from one frame only
  band = b    : a goes from 1 to 0 across a band of b px centred at xc, constant outside
The side of I1 (left or right of the new frame) is found from where each image lies alone.
"""
import numpy as np


def blend_into(mosaic, mmask, img, imask, band=None, return_alpha=False):
    """Blend img into mosaic (both canvas-sized, float32 HxWxC). Returns (mosaic, mask), and the
    alpha map and overlap mask too when return_alpha is set (used to measure seams and ghosting)."""
    over = mmask & imask
    out = mosaic.copy()
    only_new = imask & ~mmask
    out[only_new] = img[only_new]
    if not over.any():
        return (out, mmask | imask, None, over) if return_alpha else (out, mmask | imask)
    H, W = mmask.shape
    xx = np.arange(W)
    m_only_x = np.nonzero((mmask & ~imask).any(0))[0]
    n_only_x = np.nonzero(only_new.any(0))[0]
    # +1 when the mosaic lies to the left of the new frame
    side = 1.0 if (len(m_only_x) and len(n_only_x) and m_only_x.mean() < n_only_x.mean()) else -1.0
    alpha = np.zeros((H, W), np.float32)
    rows = np.nonzero(over.any(1))[0]
    for r in rows:
        cols = np.nonzero(over[r])[0]
        xl, xr = cols[0], cols[-1]
        xc = 0.5 * (xl + xr)
        if band is None:
            t = (xx - xl) / max(xr - xl, 1)            # 0 at the left edge of the overlap, 1 at the right
            a = 1 - t if side > 0 else t
        elif band == 0:
            a = ((xx < xc) if side > 0 else (xx >= xc)).astype(np.float32)
        else:
            t = np.clip((xx - (xc - band / 2)) / band, 0, 1)
            a = 1 - t if side > 0 else t
        alpha[r] = a
    a3 = alpha[..., None] if mosaic.ndim == 3 else alpha
    blended = a3 * mosaic + (1 - a3) * img
    out[over] = blended[over]
    if return_alpha:
        return out, mmask | imask, alpha, over
    return out, mmask | imask
