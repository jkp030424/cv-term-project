"""Step 5 — chaining pairwise homographies to one reference frame.

pair_H[i] maps pixel coordinates of frame i to frame i+1 (as estimated from the pair i, i+1).
A frame i before the reference r is carried forward:  H(i->r) = H(r-1) ... H(i+1) H(i).
A frame after it is carried back with inverses:       H(i->r) = H(r)^-1 ... H(i-1)^-1.
Every product is rescaled so that H[2,2] = 1. Errors of the pairwise estimates multiply along
the chain, so frames far from the reference collect the most error (E7, E8).
"""
import numpy as np


def _unit(H):
    return H / H[2, 2]


def chain_homographies(pair_H, ref):
    """pair_H: list of N-1 3x3 arrays. Returns a list of N homographies frame i -> frame ref."""
    n = len(pair_H) + 1
    if not 0 <= ref < n:
        raise ValueError(f"reference frame {ref} outside 0..{n-1}")
    out = [None] * n
    out[ref] = np.eye(3)
    for i in range(ref - 1, -1, -1):          # earlier frames: go forward through i+1
        out[i] = _unit(out[i + 1] @ pair_H[i])
    for i in range(ref + 1, n):               # later frames: go back through i-1
        out[i] = _unit(out[i - 1] @ np.linalg.inv(pair_H[i - 1]))
    return out
