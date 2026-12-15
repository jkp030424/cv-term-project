"""Entry point: every step check and experiment is one flag.

    python run.py --exp features     # steps 1-3 on frames 0-1 of Set 1: key-points, matches, timing
    python run.py --exp homography   # step 4 on every adjacent pair: RANSAC inliers (cv2 only as a cross-check)
    python run.py --exp e1a          # E1a: Harris vs SIFT on adjacent pairs and on 1.5x/2x/3x downscaled copies
    python run.py --exp e1a --factors 1.5,2,3,4 --results results/e1a_extra   # extra: also 4x
    python run.py --exp e1b          # E1b: SIFT descriptor improvements added one at a time, then ablation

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
from panorama.homography import ransac_homography, transfer_error
from test_pairs import downscaled_copy, rotated_copy, correct_matches, FACTORS, ANGLES
from panorama.viz import draw_keypoints, draw_matches

DETECTORS = {"harris": harris, "sift": sift_detect}


def load(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def features(gray_u8, detector, det_opts=None, desc_opts=None):
    """Detection + description for one image. Returns (Keypoints, descriptors).
    det_opts / desc_opts switch on E1b options (empty = lecture version)."""
    kps, ss = DETECTORS[detector](to_gray_float(gray_u8), **(det_opts or {}))
    desc, _, kps = sift_describe(kps, ss, **(desc_opts or {}))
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


def reference_homography(gray_a, gray_b, tau=3.0):
    """Judge only, never part of the pipeline: OpenCV SIFT + ratio 0.75 + cv2.findHomography RANSAC."""
    sift = cv2.SIFT_create()
    ka, da = sift.detectAndCompute(gray_a, None)
    kb, db = sift.detectAndCompute(gray_b, None)
    good = [x for x, y in cv2.BFMatcher().knnMatch(da, db, k=2) if x.distance < 0.75 * y.distance]
    pa = np.float32([ka[x.queryIdx].pt for x in good])
    pb = np.float32([kb[x.trainIdx].pt for x in good])
    H, inl = cv2.findHomography(pa, pb, cv2.RANSAC, tau)
    return H, int(inl.sum())


def exp_e1a(args):
    """Harris (fixed scale) vs SIFT detector, both with the lecture SIFT descriptor and ratio 0.75.

    Downscaled copies: correct = within 2 px of the exact transform (test_pairs.correct_matches).
    Adjacent pairs have no exact answer, so each pair gets one reference homography, used ONLY as a
    judge (cross-check, allowed by the assignment): OpenCV SIFT + ratio 0.75 + cv2.findHomography
    (RANSAC, 3 px), which has 250-320 inliers spread over the frame. A match counts as correct if it
    lies within 3 px of that reference. The same reference judges both detectors.
    (A reference fitted to our own matches was tried first and rejected: with 20-30 inliers in one
    band its corners moved by 80-700 px between fits.)
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = os.path.join(args.results, "e1a")
    os.makedirs(out, exist_ok=True)
    paths = frame_paths(args.frames)
    imgs = [load(p) for p in paths]
    grays = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in imgs]
    dets = ["harris", "sift"]
    rows = []

    # 1) downscaled copies of one frame
    g = grays[args.test_frame]
    base = {d: features(g, d) for d in dets}
    factors = [float(x) for x in args.factors.split(",")] if args.factors else list(FACTORS)
    for f in factors:
        small, T = downscaled_copy(g, f)
        for d in dets:
            ka, da = base[d]
            kb, db = features(small, d)
            m, _ = match_descriptors(da, db, ratio=args.ratio)
            ok = correct_matches(ka.xy, kb.xy, m, T)
            rows.append({"test": f"down {f}x", "detector": d, "kps_a": len(ka), "kps_b": len(kb),
                         "matches": int(len(m)), "correct": int(ok.sum()),
                         "precision": round(float(ok.mean()) if len(ok) else 0.0, 3)})
            if f == 2.0:
                cv2.imwrite(os.path.join(out, f"matches_down2x_{d}.jpg"),
                            draw_matches(imgs[args.test_frame], cv2.cvtColor(small, cv2.COLOR_GRAY2BGR), ka.xy, kb.xy, m, ok=ok))

    # 2) adjacent pairs, judged by one shared reference homography per pair
    feats = {d: [features(gr, d) for gr in grays] for d in dets}
    for a in range(len(grays) - 1):
        pair = {}
        for d in dets:
            (ka, da), (kb, db) = feats[d][a], feats[d][a + 1]
            m, _ = match_descriptors(da, db, ratio=args.ratio)
            pair[d] = (ka.xy[m[:, 0]], kb.xy[m[:, 1]], m, ka, kb)
        H_ref, ref_inliers = reference_homography(grays[a], grays[a + 1])
        for d in dets:
            s_, d_, m, ka, kb = pair[d]
            ok = transfer_error(H_ref, s_, d_) < 3.0 if len(m) else np.zeros(0, bool)
            rows.append({"test": f"pair {a}-{a + 1}", "detector": d, "kps_a": len(ka), "kps_b": len(kb), "ref_inliers": ref_inliers,
                         "matches": int(len(m)), "correct": int(ok.sum()),
                         "precision": round(float(ok.mean()) if len(ok) else 0.0, 3)})
            if a == 0:
                cv2.imwrite(os.path.join(out, f"matches_pair0-1_{d}.jpg"),
                            draw_matches(imgs[a], imgs[a + 1], ka.xy, kb.xy, m, ok=ok))

    with open(os.path.join(out, "stats.json"), "w") as f:
        json.dump({"settings": {"ratio": args.ratio, "test_frame": args.test_frame, "frames": args.frames}, "rows": rows}, f, indent=2)
    with open(os.path.join(out, "table.csv"), "w") as f:
        f.write("test,detector,kps_a,kps_b,matches,correct,precision\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in ["test", "detector", "kps_a", "kps_b", "matches", "correct", "precision"]) + "\n")

    # figure: correct matches and precision per test
    tests = list(dict.fromkeys(r["test"] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    x = np.arange(len(tests))
    for k, d in enumerate(dets):
        vals = {r["test"]: r for r in rows if r["detector"] == d}
        axes[0].bar(x + (k - 0.5) * 0.38, [vals[t]["correct"] for t in tests], 0.38, label=d)
        axes[1].bar(x + (k - 0.5) * 0.38, [vals[t]["precision"] for t in tests], 0.38, label=d)
    for ax, title in zip(axes, ["correct matches", "precision"]):
        ax.set_xticks(x)
        ax.set_xticklabels(tests, rotation=30, ha="right")
        ax.set_title(title)
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "e1a.png"), dpi=130)
    for r in rows:
        print(r)


# E1b: every improvement is one switch; "where" says if it lives in the detector, descriptor or matcher
E1B_STEPS = [
    ("scale_window", "desc", {"scale_window": True}),
    ("refine", "det", {"refine": True}),
    ("edge", "det", {"edge_r": 10}),
    ("gaussian", "desc", {"gaussian": True}),
    ("trilinear", "desc", {"trilinear": True}),
    ("clip", "desc", {"clip": 0.2}),
    ("multi_ori", "desc", {"peak_ratio": 0.8}),
    ("interp_ori", "desc", {"interp_ori": True}),
    ("mutual", "match", {"mutual": True}),
]


def _e1b_config(names):
    det, desc, match = {}, {}, {}
    for name, where, opts in E1B_STEPS:
        if name in names:
            {"det": det, "desc": desc, "match": match}[where].update(opts)
    return det, desc, match


def _e1b_evaluate(grays, test_frame, names, ratio, refs):
    det, desc, mopt = _e1b_config(names)
    g = grays[test_frame]
    ka, da = features(g, "sift", det, desc)
    row = {"kps": len(ka)}
    tests = [(f"down {f}x", downscaled_copy(g, f)) for f in FACTORS] + [(f"rot {a}", rotated_copy(g, a)) for a in ANGLES]
    for name, (copy, T) in tests:
        kb, db = features(copy, "sift", det, desc)
        m, _ = match_descriptors(da, db, ratio=ratio, **mopt)
        ok = correct_matches(ka.xy, kb.xy, m, T)
        row[name] = (int(ok.sum()), round(float(ok.mean()) if len(ok) else 0.0, 3))
    tot_c, tot_m = 0, 0
    feats = [features(gr, "sift", det, desc) for gr in grays]
    for a in range(len(grays) - 1):
        (k1, d1), (k2, d2) = feats[a], feats[a + 1]
        m, _ = match_descriptors(d1, d2, ratio=ratio, **mopt)
        ok = transfer_error(refs[a], k1.xy[m[:, 0]], k2.xy[m[:, 1]]) < 3.0 if len(m) else np.zeros(0, bool)
        tot_c += int(ok.sum())
        tot_m += len(m)
    row["pairs"] = (tot_c, round(tot_c / tot_m, 3) if tot_m else 0.0)
    return row


def exp_e1b(args):
    """Lecture SIFT descriptor, then each improvement added one at a time (cumulative), then
    every improvement removed from the final version one at a time (ablation).
    Same frame, same factors/angles and the same matcher settings for every row.
    Downscaled/rotated copies are judged by test_pairs.correct_matches (2 px); adjacent pairs by
    the OpenCV reference homography (3 px), summed over the pairs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = os.path.join(args.results, "e1b")
    os.makedirs(out, exist_ok=True)
    grays = [cv2.cvtColor(load(p), cv2.COLOR_BGR2GRAY) for p in frame_paths(args.frames)]
    refs = [reference_homography(grays[a], grays[a + 1])[0] for a in range(len(grays) - 1)]
    names_all = [n for n, _, _ in E1B_STEPS]
    runs = [("lecture", [])]
    for i in range(len(names_all)):
        runs.append(("+" + names_all[i], names_all[: i + 1]))
    for n in names_all:
        runs.append(("final -" + n, [x for x in names_all if x != n]))
    rows = []
    for label, names in runs:
        r = _e1b_evaluate(grays, args.test_frame, names, args.ratio, refs)
        r["config"] = label
        rows.append(r)
        print(label, {k: v for k, v in r.items() if k != "config"}, flush=True)
    cols = [f"down {f}x" for f in FACTORS] + [f"rot {a}" for a in ANGLES] + ["pairs"]
    with open(os.path.join(out, "stats.json"), "w") as f:
        json.dump({"settings": {"ratio": args.ratio, "test_frame": args.test_frame, "steps": [n for n, _, _ in E1B_STEPS]},
                   "rows": rows}, f, indent=2)
    with open(os.path.join(out, "table.csv"), "w") as f:
        f.write("config,kps," + ",".join(f"{c} correct,{c} precision" for c in cols) + "\n")
        for r in rows:
            f.write(f"{r['config']},{r['kps']}," + ",".join(f"{r[c][0]},{r[c][1]}" for c in cols) + "\n")
    add = [r for r in rows if not r["config"].startswith("final -")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for c in cols:
        axes[0].plot([r[c][0] for r in add], marker="o", label=c)
        axes[1].plot([r[c][1] for r in add], marker="o", label=c)
    for ax, t in zip(axes, ["correct matches", "precision"]):
        ax.set_xticks(range(len(add)))
        ax.set_xticklabels([r["config"] for r in add], rotation=40, ha="right")
        ax.set_title(t + " (improvements added one at a time)")
    axes[0].set_yscale("log")
    axes[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "e1b.png"), dpi=130)


EXPERIMENTS = {"features": exp_features, "homography": exp_homography, "e1a": exp_e1a, "e1b": exp_e1b}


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
    p.add_argument("--test-frame", type=int, default=0, help="frame used for the downscaled/rotated copies")
    p.add_argument("--factors", default="", help="downscale factors for e1a, e.g. 1.5,2,3,4 (default: test_pairs.FACTORS)")
    args = p.parse_args()
    EXPERIMENTS[args.exp](args)


if __name__ == "__main__":
    main()
