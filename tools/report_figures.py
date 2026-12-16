"""Picture figures for the report (one per experiment that only had a chart).

    python tools/report_figures.py      # writes results/report_figs/*.jpg

E1a: matches on the 2x downscaled copy, Harris vs SIFT (green = correct by test_pairs, red = wrong)
E1b: matches on Set 1 pair 0-1, lecture descriptor vs final (green = within 3 px of the reference H)
E2 : matches on pair 0-1 at ratio 0.6 vs 0.9 (green = RANSAC inlier)
E3 : check points on frame 3: marked vs projected by 4-point and refit+norm H (pair 2-3)
E4 : key-points of frame 2 used in pair 2-3, inlier vs outlier at tau 1 vs 10
E7 : check points on frame 2 after chaining pair 1-2 through every-15 vs every-60 frames
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run import (load, frame_paths, features, final_features, final_match, reference_homography,
                 _e1b_config, pair_homographies, FINAL_STEPS)
from panorama.match import match_descriptors
from panorama.homography import ransac_homography, transfer_error, project
from panorama.viz import draw_matches
from test_pairs import downscaled_copy, correct_matches

OUT = "results/report_figs"
os.makedirs(OUT, exist_ok=True)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def label(img, text, scale=1.1):
    img = img.copy()
    cv2.putText(img, text, (12, 40), FONT, scale, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(img, text, (12, 40), FONT, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def stack(rows, gap=10):
    w = max(r.shape[1] for r in rows)
    out = []
    for r in rows:
        if r.shape[1] < w:
            r = np.hstack([r, np.full((r.shape[0], w - r.shape[1], 3), 255, np.uint8)])
        out += [r, np.full((gap, w, 3), 255, np.uint8)]
    return np.vstack(out[:-1])


def save(name, img, long_side=2000):
    s = long_side / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(OUT, name), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("wrote", name, img.shape, flush=True)


def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


cols = [load(p) for p in frame_paths("data/set1_frames")]
grays = [gray(c) for c in cols]
cps = {k: np.array(v, np.float64) for k, v in json.load(open("data/checkpoints.json")).items()}
which = sys.argv[1:] or ["e1a", "e1b", "e2", "e3", "e4", "e7", "capture"]

# ---------------------------------------------------------------- E1a
if "e1a" in which:
    g = grays[0]
    copy, T = downscaled_copy(g, 2)
    ccol = cv2.resize(cols[0], (copy.shape[1], copy.shape[0]), interpolation=cv2.INTER_AREA)
    rows = []
    for det in ("harris", "sift"):
        ka, da = features(g, det)
        kb, db = features(copy, det)
        m, _ = match_descriptors(da, db, ratio=0.75)
        ok = correct_matches(ka.xy, kb.xy, m, T)
        img = draw_matches(cols[0], ccol, ka.xy, kb.xy, m, ok, max_lines=400)
        rows.append(label(img, f"{det.upper()}: {int(ok.sum())} correct / {len(m)} matches", 1.3))
    save("e1a_matches.jpg", stack(rows))

# ---------------------------------------------------------------- E1b
ref01 = None
if "e1b" in which or "e2" in which:
    ref01 = reference_homography(grays[0], grays[1])[0]
if "e1b" in which:
    rows = []
    for title, names in (("lecture", []), ("final (9 improvements)", FINAL_STEPS)):
        det, desc, mopt = _e1b_config(names)
        ka, da = features(grays[0], "sift", det, desc)
        kb, db = features(grays[1], "sift", det, desc)
        m, _ = match_descriptors(da, db, ratio=0.75, **mopt)
        ok = transfer_error(ref01, ka.xy[m[:, 0]], kb.xy[m[:, 1]]) < 3.0
        img = draw_matches(cols[0], cols[1], ka.xy, kb.xy, m, ok, max_lines=400)
        rows.append(label(img, f"{title}: {int(ok.sum())} correct / {len(m)} matches ({ok.mean():.0%})", 1.3))
    save("e1b_matches.jpg", stack(rows))

feats = None
if any(w in which for w in ("e2", "e3", "e4")):
    feats = [final_features(g) for g in grays]

# ---------------------------------------------------------------- E2
if "e2" in which:
    (ka, da), (kb, db) = feats[0], feats[1]
    rows = []
    for r in (0.6, 0.9):
        m = final_match(da, db, r)
        src, dst = ka.xy[m[:, 0]], kb.xy[m[:, 1]]
        best = None
        for s in range(5):
            H, inl, _ = ransac_homography(src, dst, 2000, 3.0, seed=s)
            if H is not None and (best is None or inl.sum() > best.sum()):
                best = inl
        img = draw_matches(cols[0], cols[1], ka.xy, kb.xy, m, best, max_lines=500)
        rows.append(label(img, f"ratio {r}: {len(m)} matches, {int(best.sum())} inliers ({best.mean():.0%})", 1.3))
    save("e2_matches.jpg", stack(rows))


def draw_cps(img, pts_true, projections):
    """pts_true: (N,2) marked; projections: list of (name, (N,2), BGR)."""
    out = img.copy()
    for k, (name, p, c) in enumerate(projections):
        size = 34 - 8 * k          # earlier markers drawn larger so overlapping ones stay visible
        for (x, y), (u, v) in zip(pts_true, p):
            cv2.line(out, (int(x), int(y)), (int(u), int(v)), c, 2, cv2.LINE_AA)
            cv2.drawMarker(out, (int(u), int(v)), c, cv2.MARKER_TILTED_CROSS, size, 3, cv2.LINE_AA)
    for x, y in pts_true:
        cv2.circle(out, (int(x), int(y)), 9, (0, 220, 0), 3, cv2.LINE_AA)
    y0 = out.shape[0] - 20 - 36 * len(projections)
    for k, (name, p, c) in enumerate([("marked", None, (0, 220, 0))] + projections):
        yy = y0 + 36 * k
        cv2.rectangle(out, (12, yy - 24), (40, yy + 4), c, -1)
        cv2.putText(out, name, (50, yy), FONT, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(out, name, (50, yy), FONT, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def crop_around(img, pts, pad=160):
    x0, y0 = np.maximum(pts.min(0) - pad, 0).astype(int)
    x1, y1 = np.minimum(pts.max(0) + pad, [img.shape[1], img.shape[0]]).astype(int)
    return img[y0:y1, x0:x1]


# ---------------------------------------------------------------- E3
if "e3" in which:
    (ka, da), (kb, db) = feats[2], feats[3]
    m = final_match(da, db, 0.75)
    src, dst = ka.xy[m[:, 0]], kb.xy[m[:, 1]]
    cp = cps["2-3"]
    proj = []
    for name, refit, c in (("4-point", False, (0, 0, 230)), ("refit + norm", True, (255, 140, 0))):
        H, _, _ = ransac_homography(src, dst, 1000, 3.0, refit=refit, normalize=refit, seed=0)
        p = project(H, cp[:, :2])
        e = np.hypot(*(p - cp[:, 2:]).T).mean()
        proj.append((f"{name} ({e:.1f} px)", p, c))
    Hr = reference_homography(grays[2], grays[3])[0]
    p = project(Hr, cp[:, :2])
    proj.append((f"OpenCV ref ({np.hypot(*(p - cp[:, 2:]).T).mean():.1f} px)", p, (0, 220, 255)))
    save("e3_checkpoints.jpg", draw_cps(cols[3], cp[:, 2:], proj), 1600)

# ---------------------------------------------------------------- E4
if "e4" in which:
    (ka, da), (kb, db) = feats[2], feats[3]
    m = final_match(da, db, 0.75)
    src, dst = ka.xy[m[:, 0]], kb.xy[m[:, 1]]
    rows = []
    for tau in (1.0, 10.0):
        H, inl, _ = ransac_homography(src, dst, 500, tau, seed=0)
        img = cols[2].copy()
        for (x, y), i in zip(src, inl):
            cv2.circle(img, (int(x), int(y)), 6, (0, 210, 0) if i else (0, 0, 230), -1 if i else 2, cv2.LINE_AA)
        rows.append(label(img, f"tau {tau:g} px: {int(inl.sum())} inliers / {len(m)} matches", 1.1))
    save("e4_inliers.jpg", np.hstack([rows[0], np.full((rows[0].shape[0], 10, 3), 255, np.uint8), rows[1]]))

# ---------------------------------------------------------------- E7
if "e7" in which:
    anchors = json.load(open("data/set1_frames/summary.json"))["selection"]["chosen_src_frames"]
    a = 1
    cp = cps[f"{a}-{a+1}"]
    proj = []
    for N, c in ((15, (0, 0, 230)), (60, (255, 140, 0))):
        folder = f"data/set1_every{N}"
        src = json.load(open(os.path.join(folder, "summary.json")))["selection"]["chosen_src_frames"]
        paths = frame_paths(folder)
        mid = [final_features(gray(load(paths[j]))) for j, s in enumerate(src) if anchors[a] < s < anchors[a + 1]]
        chain = [final_features(grays[a])] + mid + [final_features(grays[a + 1])]
        Hs, _ = pair_homographies(chain)
        H = np.eye(3)
        for Hp in Hs:
            H = Hp @ H
        p = project(H / H[2, 2], cp[:, :2])
        proj.append((f"every {N}: {len(Hs)} links ({np.hypot(*(p - cp[:, 2:]).T).mean():.1f} px)", p, c))
    save("e7_checkpoints.jpg", draw_cps(cols[a + 1], cp[:, 2:], proj), 1600)

# ---------------------------------------------------------------- E9 (Set 2: same spot in the three blendings)
# needs: results/e9/pano_set2.jpg + set2_ghost_crop.jpg (run.py --exp e9) and the band 0 / 50 finals
#   python run.py --exp final --frames data/set2_frames --band 0  --results results/e9_band0
#   python run.py --exp final --frames data/set2_frames --band 50 --results results/e9_band50
if "e9" in which:
    whole = cv2.imread("results/e9/pano_set2.jpg")
    crop = cv2.imread("results/e9/set2_ghost_crop.jpg")
    _, _, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(whole, crop, cv2.TM_CCOEFF_NORMED))
    h, w = crop.shape[:2]
    tiles = []
    for name, p in (("whole overlap", "results/e9/pano_set2.jpg"),
                    ("band 50px (final)", "results/e9_band50/final/panorama_set2_frames.jpg"),
                    ("band 0 (hard seam)", "results/e9_band0/final/panorama_set2_frames.jpg")):
        im = cv2.imread(p)   # cropped finals are shifted by 1-2 px: find the spot by its background strip
        _, _, _, (xx, yy) = cv2.minMaxLoc(cv2.matchTemplate(im, whole[y:y + 60, x:x + w], cv2.TM_CCOEFF_NORMED))
        tiles.append(label(im[yy:yy + h, xx:xx + w], name, 1.0))
    gap = np.full((h, 8, 3), 255, np.uint8)
    save("e9_set2_blend_crops.jpg", np.hstack([tiles[0], gap, tiles[1], gap, tiles[2]]), 1858)

# ---------------------------------------------------------------- capture frames (Fig. 1)
# Set 1: 4 frames as 2 x 2, Set 2: frames 0/3/6/9/12/15 as 2 x 3, so each frame is large enough to read.
if "capture" in which:
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 46)
    small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 52)
    GAP, W = 12, 2560

    def grid(imgs, names, ncol):
        cw = (W - GAP * (ncol - 1)) // ncol
        tiles = []
        for img, name in zip(imgs, names):
            t = cv2.resize(img, (cw, round(img.shape[0] * cw / img.shape[1])), interpolation=cv2.INTER_AREA)
            p = Image.fromarray(cv2.cvtColor(t, cv2.COLOR_BGR2RGB))
            ImageDraw.Draw(p).text((14, 8), name, font=small, fill="white", stroke_width=4, stroke_fill="black")
            tiles.append(cv2.cvtColor(np.array(p), cv2.COLOR_RGB2BGR))
        rows = []
        for i in range(0, len(tiles), ncol):
            r = tiles[i:i + ncol]
            parts = []
            for j, t in enumerate(r):
                parts.append(t)
                if j < len(r) - 1:
                    parts.append(np.full((t.shape[0], GAP, 3), 255, np.uint8))
            rows.append(np.hstack(parts))
        return stack(rows, GAP)

    def header(text):
        p = Image.new("RGB", (W, 72), "white")
        ImageDraw.Draw(p).text((4, 10), text, font=font, fill="black")
        return cv2.cvtColor(np.array(p), cv2.COLOR_RGB2BGR)

    s2 = [load(p) for p in frame_paths("data/set2_frames")]
    pick = [0, 3, 6, 9, 12, 15]
    img = stack([header("Set 1 (rotation, 4 frames)"),
                 grid(cols, [str(i) for i in range(len(cols))], 2),
                 np.full((20, W, 3), 255, np.uint8),
                 header(f"Set 2 (walking sideways, frames {'/'.join(map(str, pick))} of {len(s2)})"),
                 grid([s2[i] for i in pick], [str(i) for i in pick], 3)], gap=6)
    save("capture_frames.jpg", img, long_side=2560)
