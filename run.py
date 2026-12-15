"""Entry point: every step check and experiment is one flag.

    python run.py --exp features     # steps 1-3 on frames 0-1 of Set 1: key-points, matches, timing
    python run.py --exp homography   # step 4 on every adjacent pair: RANSAC inliers (cv2 only as a cross-check)

Results go to results/<exp>/ (figures as PNG, numbers as JSON).
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

from panorama.imgproc import to_gray_float
from panorama.detect import harris, sift_detect
from panorama.describe import sift_describe
from panorama.match import match_descriptors
from panorama.homography import ransac_homography
from panorama.viz import draw_keypoints, draw_matches

DETECTORS = {"harris": harris, "sift": sift_detect}


def load(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def features(gray_u8, detector):
    """Detection + description for one image. Returns (Keypoints, descriptors)."""
    kps, ss = DETECTORS[detector](to_gray_float(gray_u8))
    desc, _ = sift_describe(kps, ss)
    return kps, desc


def exp_features(args):
    out = os.path.join(args.results, "features")
    os.makedirs(out, exist_ok=True)
    a, b = load(os.path.join(args.frames, "frame_000.jpg")), load(os.path.join(args.frames, "frame_001.jpg"))
    ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    stats = {}
    for det in DETECTORS:
        t = time.time()
        ka, da = features(ga, det)
        t_one = time.time() - t
        kb, db = features(gb, det)
        m, _ = match_descriptors(da, db, ratio=0.75)
        # cross-check only (not part of the pipeline): how many matches a reference RANSAC accepts
        ref_inliers = None
        if len(m) >= 4:
            _, inl = cv2.findHomography(ka.xy[m[:, 0]], kb.xy[m[:, 1]], cv2.RANSAC, 3.0)
            ref_inliers = int(inl.sum()) if inl is not None else 0
        stats[det] = {"keypoints_frame0": len(ka), "keypoints_frame1": len(kb), "seconds_per_frame": round(t_one, 2),
                      "matches_ratio_0.75": int(len(m)), "cv2_ransac_inliers_crosscheck": ref_inliers}
        if det == "sift":
            stats[det]["keypoints_per_octave_frame0"] = np.bincount(ka.octave).tolist()
        cv2.imwrite(os.path.join(out, f"keypoints_{det}.jpg"), draw_keypoints(a, ka, with_scale=(det == "sift")))
        cv2.imwrite(os.path.join(out, f"matches_{det}.jpg"), draw_matches(a, b, ka.xy, kb.xy, m))
    with open(os.path.join(out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


def frame_paths(folder):
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.startswith("frame_") and f.endswith(".jpg"))


def exp_homography(args):
    out = os.path.join(args.results, "homography")
    os.makedirs(out, exist_ok=True)
    paths = frame_paths(args.frames)
    imgs = [load(p) for p in paths]
    feats = [features(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), args.detector) for im in imgs]
    stats = []
    for a in range(len(imgs) - 1):
        (ka, da), (kb, db) = feats[a], feats[a + 1]
        m, _ = match_descriptors(da, db, ratio=args.ratio)
        src, dst = ka.xy[m[:, 0]], kb.xy[m[:, 1]]
        H, inl, info = ransac_homography(src, dst, n_iters=args.iters, tau=args.tau, seed=args.seed)
        _, ref = cv2.findHomography(src, dst, cv2.RANSAC, args.tau)  # cross-check only
        row = {"pair": f"{a}-{a + 1}", "matches": info["n_matches"], "inliers_4pt": info.get("inliers_4pt"),
               "inliers_refit": info.get("inliers"), "inlier_ratio": round(info.get("inlier_ratio", 0), 3),
               "iterations_needed_p99": info.get("iterations_needed_p99"),
               "cv2_inliers_crosscheck": int(ref.sum()) if ref is not None else None,
               "H": None if H is None else np.round(H, 6).tolist()}
        stats.append(row)
        cv2.imwrite(os.path.join(out, f"inliers_{a}-{a + 1}.jpg"), draw_matches(imgs[a], imgs[a + 1], ka.xy, kb.xy, m, ok=inl))
        print({k: v for k, v in row.items() if k != "H"})
    with open(os.path.join(out, "stats.json"), "w") as f:
        json.dump({"settings": {"detector": args.detector, "ratio": args.ratio, "iters": args.iters, "tau": args.tau,
                                "seed": args.seed}, "pairs": stats}, f, indent=2)


EXPERIMENTS = {"features": exp_features, "homography": exp_homography}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", required=True, choices=sorted(EXPERIMENTS))
    p.add_argument("--frames", default="data/set1_frames")
    p.add_argument("--results", default="results")
    p.add_argument("--detector", default="sift", choices=sorted(DETECTORS))
    p.add_argument("--ratio", type=float, default=0.75)
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--tau", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    EXPERIMENTS[args.exp](args)


if __name__ == "__main__":
    main()
