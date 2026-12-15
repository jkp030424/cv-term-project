"""Drawing helpers (cv2 is allowed for drawing)."""
import cv2
import numpy as np


def draw_keypoints(img_bgr, kps, color=(0, 255, 255), with_scale=True):
    out = img_bgr.copy()
    for (x, y), s in zip(kps.xy, kps.scale):
        r = max(2, int(round(3 * s))) if with_scale else 3
        cv2.circle(out, (int(round(x)), int(round(y))), r, color, 1, cv2.LINE_AA)
    return out


def draw_matches(img_a, img_b, xy_a, xy_b, matches, ok=None, max_lines=300, seed=0):
    """Side by side, a line per match: green = correct/inlier, red = wrong (if `ok` is given)."""
    h = max(img_a.shape[0], img_b.shape[0])
    canvas = np.zeros((h, img_a.shape[1] + img_b.shape[1], 3), np.uint8)
    canvas[:img_a.shape[0], :img_a.shape[1]] = img_a
    canvas[:img_b.shape[0], img_a.shape[1]:] = img_b
    idx = np.arange(len(matches))
    if len(idx) > max_lines:
        idx = np.random.default_rng(seed).choice(idx, max_lines, replace=False)
    for k in idx:
        i, j = matches[k]
        p = tuple(np.round(xy_a[i]).astype(int))
        q = tuple(np.round(xy_b[j] + [img_a.shape[1], 0]).astype(int))
        c = (0, 200, 255) if ok is None else ((0, 200, 0) if ok[k] else (0, 0, 230))
        cv2.line(canvas, p, q, c, 1, cv2.LINE_AA)
        cv2.circle(canvas, p, 3, c, 1, cv2.LINE_AA)
        cv2.circle(canvas, q, 3, c, 1, cv2.LINE_AA)
    return canvas
