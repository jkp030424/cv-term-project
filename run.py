"""Entry point: every step check and experiment is one flag.

    python run.py --exp features     # steps 1-3 on frames 0-1 of Set 1: key-points, matches, timing
    python run.py --exp homography   # step 4 on every adjacent pair: RANSAC inliers (cv2 only as a cross-check)
    python run.py --exp e1a          # E1a: Harris vs SIFT on adjacent pairs and on 1.5x/2x/3x downscaled copies
    python run.py --exp e1a --factors 1.5,2,3,4 --results results/e1a_extra   # extra: also 4x
    python run.py --exp e1b          # E1b: SIFT descriptor improvements added one at a time, then ablation
    python run.py --exp e2           # E2: ratio test off / 0.6 / 0.75 / 0.9
    python run.py --exp e3           # E3: 4-point vs refit, with / without normalisation (check-point error)
    python run.py --exp e4           # E4: RANSAC iterations 20/100/500 x tau 1/3/10, 10 runs each
    python run.py --exp e4 --taus 30,60,100 --iters-list 500 --results results/e4_extra   # extra: larger tau
    python run.py --exp e5           # E5: forward / inverse x nearest / bilinear warping, holes
    python run.py --exp e6           # E6: blending band 0 / 10 / 50 / 200 px / whole overlap
    python run.py --exp e7           # E7: frame interval 5 / 15 / 30 / 60 (needs data/set1_every{N})
    python run.py --exp e8           # E8: reference frame first vs middle
    python run.py --exp e9           # E9: Set 2 (parallax)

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
from panorama.homography import ransac_homography, transfer_error, project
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


# ---------------------------------------------------------------- final pipeline pieces (from E1b)
FINAL_STEPS = [n for n, _, _ in E1B_STEPS]      # E1b final version: all nine switches on


def final_features(gray_u8):
    det, desc, _ = _e1b_config(FINAL_STEPS)
    return features(gray_u8, "sift", det, desc)


def final_match(d1, d2, ratio=0.75):
    _, _, mopt = _e1b_config(FINAL_STEPS)
    m, _ = match_descriptors(d1, d2, ratio=ratio, **mopt)
    return m


def _pairs_setup(args):
    """Grey frames, final features per frame, reference H per adjacent pair, check points."""
    grays = [cv2.cvtColor(load(p), cv2.COLOR_BGR2GRAY) for p in frame_paths(args.frames)]
    feats = [final_features(g) for g in grays]
    refs = [reference_homography(grays[a], grays[a + 1])[0] for a in range(len(grays) - 1)]
    cps = {}
    if args.checkpoints and os.path.exists(args.checkpoints):
        cps = {k: np.array(v, np.float64) for k, v in json.load(open(args.checkpoints)).items()}
    return grays, feats, refs, cps


def checkpoint_error(H, pts):
    """Mean distance (px) between H applied to the first-frame check points and the marked points."""
    if H is None or pts is None or len(pts) == 0:
        return float("nan")
    return float(np.mean(np.hypot(*(project(H, pts[:, :2]) - pts[:, 2:]).T)))


def _write_table(path, header, rows):
    with open(path, "w") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(str(r[h]) for h in header) + "\n")


def exp_e2(args):
    """E2 ratio test off / 0.6 / 0.75 / 0.9 on every adjacent pair: number of matches,
    RANSAC inlier ratio (best of 5 seeds, 2000 iterations, tau), iterations needed at p=0.99,
    and - as an extra - how many matches the reference homography calls correct (3 px)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = os.path.join(args.results, "e2")
    os.makedirs(out, exist_ok=True)
    grays, feats, refs, _ = _pairs_setup(args)
    rows = []
    for ratio in (None, 0.6, 0.75, 0.9):
        for a in range(len(grays) - 1):
            (k1, d1), (k2, d2) = feats[a], feats[a + 1]
            m = final_match(d1, d2, ratio)
            src, dst = k1.xy[m[:, 0]], k2.xy[m[:, 1]]
            best = max((ransac_homography(src, dst, 2000, args.tau, seed=s)[2] for s in range(5)),
                       key=lambda i: i.get("inliers", 0))
            ok = transfer_error(refs[a], src, dst) < 3.0
            rows.append({"ratio": "off" if ratio is None else ratio, "pair": f"{a}-{a+1}", "matches": len(m),
                         "inliers": best.get("inliers", 0), "inlier_ratio": round(best.get("inlier_ratio", 0), 3),
                         "iters_needed_p99": int(min(best.get("iterations_needed_p99", 1e9), 1e9)),
                         "correct_ref": int(ok.sum())})
            print(rows[-1], flush=True)
    _write_table(os.path.join(out, "table.csv"), list(rows[0]), rows)
    json.dump({"settings": {"tau": args.tau, "ransac_iters": 2000, "seeds": 5, "matcher": "final E1b (mutual on)"},
               "rows": rows}, open(os.path.join(out, "stats.json"), "w"), indent=2)
    labels = ["off", 0.6, 0.75, 0.9]
    agg = {k: [np.mean([r[k] for r in rows if r["ratio"] == l]) for l in labels]
           for k in ("matches", "inlier_ratio", "iters_needed_p99")}
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    for axi, (k, t) in zip(ax, [("matches", "matches (mean of 3 pairs)"), ("inlier_ratio", "RANSAC inlier ratio"),
                                ("iters_needed_p99", "iterations needed (p=0.99)")]):
        axi.bar([str(l) for l in labels], agg[k], color="#1f77b4")
        axi.set_title(t)
        axi.set_xlabel("ratio")
    ax[2].set_yscale("log")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "e2.png"), dpi=130)


E3_VARIANTS = [("4pt", False, False), ("4pt+norm", False, True), ("refit", True, False), ("refit+norm", True, True)]


def exp_e3(args):
    """E3 homography: 4-point RANSAC model vs refit on all inliers, with and without Hartley
    normalisation. Score: mean reprojection error on the hand-marked check points. Every variant
    sees the same matches and the same random samples (same seed); repeated over 10 seeds."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = os.path.join(args.results, "e3")
    os.makedirs(out, exist_ok=True)
    grays, feats, refs, cps = _pairs_setup(args)
    rows = []
    for a in range(len(grays) - 1):
        key = f"{a}-{a+1}"
        (k1, d1), (k2, d2) = feats[a], feats[a + 1]
        m = final_match(d1, d2, args.ratio)
        src, dst = k1.xy[m[:, 0]], k2.xy[m[:, 1]]
        for name, refit, norm in E3_VARIANTS:
            errs, inl = [], []
            for s in range(10):
                H, i, info = ransac_homography(src, dst, args.iters, args.tau, refit=refit, normalize=norm, seed=s)
                errs.append(checkpoint_error(H, cps.get(key)))
                inl.append(int(i.sum()))
            rows.append({"pair": key, "variant": name, "cp_err_mean": round(float(np.mean(errs)), 2),
                         "cp_err_std": round(float(np.std(errs)), 2), "inliers_mean": round(float(np.mean(inl)), 1)})
            print(rows[-1], flush=True)
        rows.append({"pair": key, "variant": "opencv_ref", "cp_err_mean": round(checkpoint_error(refs[a], cps.get(key)), 2),
                     "cp_err_std": 0, "inliers_mean": ""})
    _write_table(os.path.join(out, "table.csv"), list(rows[0]), rows)
    json.dump({"settings": {"ratio": args.ratio, "iters": args.iters, "tau": args.tau, "seeds": 10}, "rows": rows},
              open(os.path.join(out, "stats.json"), "w"), indent=2)
    names = [v[0] for v in E3_VARIANTS] + ["opencv_ref"]
    pairs = sorted({r["pair"] for r in rows})
    fig, ax = plt.subplots(figsize=(8, 3.6))
    w = 0.16
    for j, n in enumerate(names):
        vals = [next(r for r in rows if r["pair"] == p and r["variant"] == n) for p in pairs]
        ax.bar(np.arange(len(pairs)) + (j - 2) * w, [v["cp_err_mean"] for v in vals], w,
               yerr=[v["cp_err_std"] for v in vals], label=n, capsize=2)
    ax.set_xticks(range(len(pairs)))
    ax.set_xticklabels(pairs)
    ax.set_ylabel("check-point error (px)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "e3.png"), dpi=130)


def exp_e4(args):
    """E4 RANSAC: 20 / 100 / 500 iterations x tau 1 / 3 / 10 px (--taus, --iters-list). 10 runs
    (seeds 0-9) each: inliers (mean, std), check-point error (mean, std), and how many inliers the
    reference homography puts 10 px or more away (wrong matches, or parallax). Refit + normalisation."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = os.path.join(args.results, "e4")
    os.makedirs(out, exist_ok=True)
    TAUS = [float(t) for t in args.taus.split(",")]
    ITERS = [int(t) for t in args.iters_list.split(",")]
    grays, feats, refs, cps = _pairs_setup(args)
    rows = []
    for a in range(len(grays) - 1):
        key = f"{a}-{a+1}"
        (k1, d1), (k2, d2) = feats[a], feats[a + 1]
        m = final_match(d1, d2, args.ratio)
        src, dst = k1.xy[m[:, 0]], k2.xy[m[:, 1]]
        for tau in TAUS:
            for it in ITERS:
                inl, err, far = [], [], []
                for s in range(10):
                    H, i, _ = ransac_homography(src, dst, it, tau, seed=s)
                    inl.append(int(i.sum()))
                    err.append(checkpoint_error(H, cps.get(key)))
                    far.append(int((transfer_error(refs[a], src[i], dst[i]) >= 10).sum()))
                rows.append({"pair": key, "tau": tau, "iters": it, "matches": len(m),
                             "inliers_mean": round(float(np.mean(inl)), 1), "inliers_std": round(float(np.std(inl)), 1),
                             "cp_err_mean": round(float(np.mean(err)), 2), "cp_err_std": round(float(np.std(err)), 2),
                             "inliers_10px_off_ref": round(float(np.mean(far)), 1)})
                print(rows[-1], flush=True)
    _write_table(os.path.join(out, "table.csv"), list(rows[0]), rows)
    json.dump({"settings": {"ratio": args.ratio, "runs": 10, "refit": True, "normalize": True}, "rows": rows},
              open(os.path.join(out, "stats.json"), "w"), indent=2)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for tau, c in zip(TAUS, ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd")):
        for p, ls in zip(sorted({r["pair"] for r in rows}), ("-", "--", ":")):
            sel = [r for r in rows if r["tau"] == tau and r["pair"] == p]
            x = [r["iters"] for r in sel]
            ax[0].errorbar(x, [r["inliers_mean"] for r in sel], [r["inliers_std"] for r in sel], color=c, ls=ls,
                           marker="o", capsize=2, label=f"tau {tau:g}, pair {p}")
            ax[1].errorbar(x, [r["cp_err_mean"] for r in sel], [r["cp_err_std"] for r in sel], color=c, ls=ls,
                           marker="o", capsize=2)
    for axi, t in zip(ax, ("inliers (mean ± std, 10 runs)", "check-point error px (mean ± std)")):
        axi.set_xscale("log")
        axi.set_xticks(ITERS)
        axi.set_xticklabels([str(i) for i in ITERS])
        axi.set_xlabel("RANSAC iterations")
        axi.set_title(t)
    ax[1].set_yscale("log")
    ax[0].legend(fontsize=6, ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "e4.png"), dpi=130)


# ---------------------------------------------------------------- panorama (steps 5-7)
from panorama.chain import chain_homographies
from panorama.warp import canvas_frame, warp_inverse, warp_forward, footprint
from panorama.blend import blend_into


def pair_homographies(feats, ratio=0.75, iters=1000, tau=3.0, seed=0):
    """Our H for every adjacent pair (frame i -> i+1): final matcher, RANSAC, refit + normalisation."""
    Hs, infos = [], []
    for a in range(len(feats) - 1):
        (k1, d1), (k2, d2) = feats[a], feats[a + 1]
        m = final_match(d1, d2, ratio)
        H, inl, info = ransac_homography(k1.xy[m[:, 0]], k2.xy[m[:, 1]], iters, tau, seed=seed)
        if H is None:
            raise RuntimeError(f"pair {a}-{a+1}: no homography ({len(m)} matches)")
        info["matches"] = len(m)
        Hs.append(H)
        infos.append(info)
    return Hs, infos


def build_panorama(imgs, pair_H, ref, band=None, interp="bilinear", stats=None):
    """Chain to frame `ref`, size the canvas, inverse-warp every frame and alpha-blend them in order.
    stats (dict, optional) receives canvas size, cut fraction, per-frame warped area, and for every
    overlap the seam step and ghosting measure (see exp_e6)."""
    Hs = chain_homographies(pair_H, ref)
    shapes = [im.shape[:2] for im in imgs]
    T, shape, cut = canvas_frame(Hs, shapes, ref_shape=shapes[ref])
    Hs = [T @ H for H in Hs]
    mos, mm = None, None
    order = sorted(range(len(imgs)), key=lambda i: abs(i - ref))       # reference first, then outwards
    areas, seams, ghosts = {}, [], []
    for i in order:
        w, mk = warp_inverse(imgs[i], Hs[i], shape, interp)
        areas[i] = int(mk.sum())
        if mos is None:
            mos, mm = w, mk
            continue
        prev = mos.copy()
        mos, mm2, alpha, over = blend_into(mos, mm, w, mk, band, return_alpha=True)
        if alpha is not None and over.any():
            g1, g2 = prev.mean(axis=2), w.mean(axis=2)
            a = alpha[over]
            ghosts.append(float(np.mean(a * (1 - a) * np.abs(g1[over] - g2[over]))))
            out_g = mos.mean(axis=2)
            steps = []
            for r in np.nonzero(over.any(1))[0][::4]:
                cols = np.nonzero(over[r])[0]
                xc = int(round(0.5 * (cols[0] + cols[-1])))
                if xc - 4 >= 0 and xc + 4 < shape[1]:
                    steps.append(abs(out_g[r, xc - 4:xc - 1].mean() - out_g[r, xc + 1:xc + 4].mean())
                                 - abs(out_g[r, xc - 9:xc - 6].mean() - out_g[r, xc - 6:xc - 3].mean()))
            seams.append(float(np.mean(steps)) if steps else 0.0)
        mm = mm2
    if stats is not None:
        stats.update({"canvas": [int(shape[0]), int(shape[1])], "cut_fraction": round(float(cut), 3),
                      "areas": areas, "seam_step": seams, "ghosting": ghosts, "H": Hs, "shape": shape})
    return mos, mm


def _load_color(folder):
    return [load(p).astype(np.float32) for p in frame_paths(folder)]


def _save_small(path, img, long_side=2400):
    s = min(1.0, long_side / max(img.shape[:2]))
    cv2.imwrite(path, cv2.resize(np.clip(img, 0, 255).astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_AREA))


def exp_e5(args):
    """E5 warping: forward vs inverse x nearest vs bilinear, on the Set 1 chain with the middle
    reference. Holes = canvas pixels inside a frame's footprint that received no value."""
    out = os.path.join(args.results, "e5")
    os.makedirs(out, exist_ok=True)
    imgs = _load_color(args.frames)
    feats = [final_features(cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_BGR2GRAY)) for im in imgs]
    pair_H, _ = pair_homographies(feats, args.ratio, args.iters, args.tau)
    ref = len(imgs) // 2
    Hs = chain_homographies(pair_H, ref)
    shapes = [im.shape[:2] for im in imgs]
    T, shape, _ = canvas_frame(Hs, shapes, ref_shape=shapes[ref])
    rows, crops = [], []
    for i in range(len(imgs)):
        H = T @ Hs[i]
        fp = footprint(H, shapes[i], shape)
        for direction in ("forward", "inverse"):
            for interp in ("nearest", "bilinear"):
                t0 = time.time()
                if direction == "forward":
                    w, mk = warp_forward(imgs[i], H, shape, interp)
                else:
                    w, mk = warp_inverse(imgs[i], H, shape, interp)
                dt = time.time() - t0
                holes = int((fp & ~mk).sum())
                rows.append({"frame": i, "dist_from_ref": abs(i - ref), "warp": direction, "interp": interp,
                             "footprint_px": int(fp.sum()), "holes": holes,
                             "holes_pct": round(100 * holes / max(fp.sum(), 1), 2), "seconds": round(dt, 2)})
                print(rows[-1], flush=True)
                if i == 0:                     # most stretched frame: keep a crop for the figure
                    if direction == "forward" and interp == "nearest":
                        cy, cx = _textured_spot(imgs[i], H, shape, fp)
                    y0, y1, x0, x1 = max(cy - 120, 0), cy + 120, max(cx - 200, 0), cx + 200
                    c = w[y0:y1, x0:x1].copy()
                    c[~mk[y0:y1, x0:x1] & fp[y0:y1, x0:x1]] = (255, 0, 255)
                    c = cv2.resize(np.clip(c, 0, 255).astype(np.uint8), None, fx=1.5, fy=1.5, interpolation=cv2.INTER_NEAREST)
                    cv2.putText(c, f"{direction}/{interp}", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
                    cv2.putText(c, f"{direction}/{interp}", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
                    crops.append(c)
    _write_table(os.path.join(out, "table.csv"), list(rows[0]), rows)
    json.dump({"settings": {"ref": ref, "canvas": list(shape)}, "rows": rows}, open(os.path.join(out, "stats.json"), "w"), indent=2)
    h = min(c.shape[0] for c in crops)
    w_ = min(c.shape[1] for c in crops)
    crops = [c[:h, :w_] for c in crops]
    gap = 255 * np.ones((h, 6, 3), np.uint8)
    cv2.imwrite(os.path.join(out, "e5_crops.jpg"), np.vstack([np.hstack([crops[0], gap, crops[1]]),
                                                             255 * np.ones((6, 2 * w_ + 6, 3), np.uint8),
                                                             np.hstack([crops[2], gap, crops[3]])]))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.4))
    methods = [("forward", "nearest"), ("forward", "bilinear"), ("inverse", "nearest"), ("inverse", "bilinear")]
    frames = sorted({r["frame"] for r in rows if r["frame"] != ref})
    for j, (d, it) in enumerate(methods):
        vals = [next(r["holes_pct"] for r in rows if r["frame"] == f and r["warp"] == d and r["interp"] == it) for f in frames]
        ax.bar(np.arange(len(frames)) + (j - 1.5) * 0.2, vals, 0.2, label=f"{d}/{it}")
    stretch = {0: 5.5, 1: 1.9, 3: 1.8}
    ax.set_xticks(range(len(frames)))
    ax.set_xticklabels([f"frame {f}" + (f" (x{stretch[f]})" if f in stretch else "") for f in frames])
    ax.set_ylabel("holes (% of footprint)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "e5.png"), dpi=130)


def _textured_spot(img, H, shape, fp, win=(240, 400)):
    """Centre of the most textured window (by gradient energy of the inverse-warped frame) that lies
    fully inside the frame's footprint and on its far, most stretched side, so the crop shows
    structure (not flat sky) where the holes are."""
    w, mk = warp_inverse(img, H, shape, "bilinear")
    g = cv2.cvtColor(np.clip(w, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    e = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1))
    k = (win[1] // 4 * 2 + 1, win[0] // 4 * 2 + 1)
    energy = cv2.boxFilter(e, -1, (win[1], win[0]))
    inside = cv2.erode(fp.astype(np.uint8), np.ones((win[0] + 1, win[1] + 1), np.uint8)) > 0
    energy[~inside] = -1
    ys, xs = np.nonzero(fp)                 # stay on the far (most stretched) side, like the hole count
    far = np.percentile(xs, 40) if xs.mean() < shape[1] / 2 else np.percentile(xs, 60)
    cols = np.arange(shape[1])
    energy[:, cols > far if xs.mean() < shape[1] / 2 else cols < far] = -1
    cy, cx = np.unravel_index(np.argmax(energy), energy.shape)
    return int(cy), int(cx)


E6_BANDS = [0, 10, 50, 200, None]


def exp_e6(args):
    """E6 blending band width 0 / 10 / 50 / 200 px / whole overlap on Set 1 (middle reference).
    seam step: brightness jump right at the middle of the overlap minus the normal jump a few px
    away (big = visible seam). ghosting: mean of a(1-a)|I1 - I2| over the overlap, i.e. how much two
    disagreeing frames are mixed (big = double edges)."""
    out = os.path.join(args.results, "e6")
    os.makedirs(out, exist_ok=True)
    imgs = _load_color(args.frames)
    feats = [final_features(cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_BGR2GRAY)) for im in imgs]
    pair_H, _ = pair_homographies(feats, args.ratio, args.iters, args.tau)
    ref = len(imgs) // 2
    rows_out, crops = [], []
    for band in E6_BANDS:
        st = {}
        mos, _ = build_panorama(imgs, pair_H, ref, band, stats=st)
        name = "whole" if band is None else f"{band}px"
        rows_out.append({"band": name, "seam_step": round(float(np.mean(st["seam_step"])), 2),
                         "ghosting": round(float(np.mean(st["ghosting"])), 2)})
        print(rows_out[-1], flush=True)
        _save_small(os.path.join(out, f"pano_{name}.jpg"), mos)
        crops.append((name, mos))
    _write_table(os.path.join(out, "table.csv"), list(rows_out[0]), rows_out)
    # figure: the same window of every variant, at the seam where the two frames disagree most
    st = {}
    build_panorama(imgs, pair_H, ref, None, stats=st)
    shape, Hc = st["shape"], st["H"]
    best = None
    for i in range(len(imgs) - 1):
        w1, m1 = warp_inverse(imgs[i], Hc[i], shape)
        w2, m2 = warp_inverse(imgs[i + 1], Hc[i + 1], shape)
        over = m1 & m2
        if not over.any():
            continue
        diff = np.abs(w1 - w2).mean(axis=2) * over
        rows = np.nonzero(over.any(1))[0]
        xc = np.full(shape[0], -1)
        for r in rows:
            cols = np.nonzero(over[r])[0]
            xc[r] = int(round(0.5 * (cols[0] + cols[-1])))
        H_WIN = 300
        band = np.full(shape[0], -1.0)
        for r in rows:
            band[r] = diff[r, max(xc[r] - 6, 0):xc[r] + 6].mean()      # disagreement right on the seam
        valid = np.array([r >= H_WIN // 2 and r + H_WIN // 2 < shape[0] and (xc[r - H_WIN // 2:r + H_WIN // 2] >= 0).all()
                          for r in range(shape[0])])
        win = np.convolve(np.maximum(band, 0), np.ones(H_WIN), "same")
        win[~valid] = -1
        r0 = int(np.argmax(win))
        if win[r0] > 0 and (best is None or win[r0] > best[0]):
            best = (win[r0], i, r0, xc.copy(), diff)
    _, seam_i, cy, xc, diff = best
    cx = int(xc[cy])
    y0, y1 = cy - 150, cy + 150
    x0, x1 = max(cx - 250, 0), min(cx + 250, shape[1])

    def mark(tile, name):
        tile = np.clip(tile, 0, 255).astype(np.uint8).copy()
        tile = cv2.resize(tile, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_LINEAR)
        for yy, y_t in ((y0, 0), (y1 - 1, tile.shape[0] - 1)):
            xx = int((xc[yy] - x0) * 1.6)
            cv2.line(tile, (xx, y_t), (xx, y_t + (24 if y_t == 0 else -24)), (0, 0, 255), 5)
        cv2.putText(tile, name, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        return tile
    tiles = [mark(mos[y0:y1, x0:x1], name) for name, mos in crops]
    d = np.clip(diff[y0:y1, x0:x1] * 2, 0, 255).astype(np.uint8)
    tiles.append(mark(cv2.applyColorMap(d, cv2.COLORMAP_INFERNO), f"frame {seam_i} vs {seam_i+1} difference"))
    cv2.imwrite(os.path.join(out, "e6_crops.jpg"), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))
    json.dump({"settings": {"ref": ref, "figure_seam": f"{seam_i}-{seam_i+1}", "figure_window": [y0, y1, x0, x1]}, "rows": rows_out},
              open(os.path.join(out, "stats.json"), "w"), indent=2)


E7_ANCHORS_SRC = None


def exp_e7(args):
    """E7 frame interval: Set 1 extracted every 5 / 15 / 30 / 60 frames (data/set1_every{N}).
    inliers per pair: over all adjacent pairs of that set. Accumulated error: for each check-point
    pair (Set 1 frames, source frames s_a < s_b) the homography is built by chaining every
    extracted frame strictly between s_a and s_b (s_a and s_b themselves are the Set 1 frames),
    then scored on the hand-marked check points. More links = more chained errors."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = os.path.join(args.results, "e7")
    os.makedirs(out, exist_ok=True)
    anchors = json.load(open(os.path.join(args.frames, "summary.json")))["selection"]["chosen_src_frames"]
    anchor_g = [cv2.cvtColor(load(p), cv2.COLOR_BGR2GRAY) for p in frame_paths(args.frames)]
    anchor_f = [final_features(g) for g in anchor_g]
    cps = {k: np.array(v, np.float64) for k, v in json.load(open(args.checkpoints)).items()}
    rows, per_pair = [], []
    for N in (5, 15, 30, 60):
        folder = f"data/set1_every{N}"
        src = json.load(open(os.path.join(folder, "summary.json")))["selection"]["chosen_src_frames"]
        t0 = time.time()
        feats = [final_features(cv2.cvtColor(load(p), cv2.COLOR_BGR2GRAY)) for p in frame_paths(folder)]
        _, infos = pair_homographies(feats, args.ratio, args.iters, args.tau)
        inl = [i["inliers"] for i in infos]
        errs, links = [], []
        for a in range(len(anchors) - 1):
            sa, sb = anchors[a], anchors[a + 1]
            mid = [feats[j] for j, s in enumerate(src) if sa < s < sb]
            chain = [anchor_f[a]] + mid + [anchor_f[a + 1]]
            Hs, _ = pair_homographies(chain, args.ratio, args.iters, args.tau)
            H = np.eye(3)
            for Hp in Hs:
                H = Hp @ H
            e = checkpoint_error(H / H[2, 2], cps[f"{a}-{a+1}"])
            errs.append(e)
            links.append(len(Hs))
            per_pair.append({"every": N, "pair": f"{a}-{a+1}", "links": len(Hs), "cp_err": round(e, 2)})
        rows.append({"every": N, "frames": len(src), "inliers_mean": round(float(np.mean(inl)), 1),
                     "inliers_min": int(np.min(inl)), "inlier_ratio_mean": round(float(np.mean([i["inlier_ratio"] for i in infos])), 3),
                     "links_per_cp_pair": "/".join(map(str, links)), "cp_err_per_pair": "/".join(f"{e:.1f}" for e in errs),
                     "cp_err_mean": round(float(np.mean(errs)), 2), "cp_err_last_pair": round(errs[-1], 2),
                     "seconds": round(time.time() - t0, 1)})
        print(rows[-1], flush=True)
    _write_table(os.path.join(out, "table.csv"), list(rows[0]), rows)
    json.dump({"settings": {"anchors_src": anchors}, "rows": rows, "per_pair": per_pair},
              open(os.path.join(out, "stats.json"), "w"), indent=2)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    Ns = [r["every"] for r in rows]
    ax[0].plot(Ns, [r["inliers_mean"] for r in rows], "o-")
    ax[0].set_title("inliers per adjacent pair (mean)")
    for p in ("0-1", "1-2", "2-3"):
        ax[1].plot(Ns, [x["cp_err"] for x in per_pair if x["pair"] == p], "o-", label=f"pair {p}")
    ax[1].set_title("check-point error after chaining (px)")
    ax[1].legend()
    for a_ in ax:
        a_.set_xlabel("every N frames")
        a_.set_xticks(Ns)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "e7.png"), dpi=130)


def exp_e8(args):
    """E8 reference frame: first vs middle (and every other choice, for completeness) on Set 1.
    canvas size, fraction of frame borders cut off at the canvas limit, and area stretch of every
    frame (warped area inside the canvas / original area)."""
    out = os.path.join(args.results, "e8")
    os.makedirs(out, exist_ok=True)
    imgs = _load_color(args.frames)
    feats = [final_features(cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_BGR2GRAY)) for im in imgs]
    pair_H, _ = pair_homographies(feats, args.ratio, args.iters, args.tau)
    rows = []
    n = len(imgs)
    for ref in range(n):
        st = {}
        mos, _ = build_panorama(imgs, pair_H, ref, None, stats=st)
        A0 = imgs[0].shape[0] * imgs[0].shape[1]
        stretch = [round(st["areas"][i] / A0, 2) for i in range(n)]
        rows.append({"ref": ref, "label": "first" if ref == 0 else ("middle" if ref == n // 2 else ""),
                     "canvas_h": st["canvas"][0], "canvas_w": st["canvas"][1],
                     "canvas_mpx": round(st["canvas"][0] * st["canvas"][1] / 1e6, 1), "cut_fraction": st["cut_fraction"],
                     "area_stretch_per_frame": "/".join(map(str, stretch)), "max_stretch": max(stretch)})
        print(rows[-1], flush=True)
        _save_small(os.path.join(out, f"pano_ref{ref}.jpg"), mos)
    _write_table(os.path.join(out, "table.csv"), list(rows[0]), rows)
    json.dump({"rows": rows}, open(os.path.join(out, "stats.json"), "w"), indent=2)


def exp_e9(args):
    """E9 parallax: the same pipeline on Set 2 (walking sideways past a near object). Per pair:
    matches, inliers, inlier ratio, and ghosting in the overlap (whole-overlap blending); the
    same numbers for Set 1 for comparison. Panorama of Set 2 with the middle reference."""
    out = os.path.join(args.results, "e9")
    os.makedirs(out, exist_ok=True)
    rows = []
    for name, folder in (("set1", "data/set1_frames"), ("set2", "data/set2_frames")):
        imgs = _load_color(folder)
        feats = [final_features(cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_BGR2GRAY)) for im in imgs]
        pair_H, infos = pair_homographies(feats, args.ratio, args.iters, args.tau)
        st = {}
        try:
            mos, _ = build_panorama(imgs, pair_H, len(imgs) // 2, None, stats=st)
            _save_small(os.path.join(out, f"pano_{name}.jpg"), mos, 3000)
            ghosts = st["ghosting"]
        except Exception as e:                   # keep the per-pair numbers even if the panorama fails
            print(name, "panorama failed:", e)
            ghosts = []
        for a, info in enumerate(infos):
            rows.append({"set": name, "pair": f"{a}-{a+1}", "matches": info["matches"], "inliers": info["inliers"],
                         "inlier_ratio": round(info["inlier_ratio"], 3)})
            print(rows[-1], flush=True)
        rows.append({"set": name, "pair": "ghosting(mean)", "matches": "", "inliers": "",
                     "inlier_ratio": round(float(np.mean(ghosts)), 2) if ghosts else ""})
        # inliers and outliers of every pair, drawn on the first frame of the pair
        if name == "set2":
            for a in range(len(imgs) - 1):
                (k1, d1), (k2, d2) = feats[a], feats[a + 1]
                m = final_match(d1, d2, args.ratio)
                _, inl, _ = ransac_homography(k1.xy[m[:, 0]], k2.xy[m[:, 1]], args.iters, args.tau, seed=0)
                vis = imgs[a].astype(np.uint8).copy()
                for p, ok in zip(k1.xy[m[:, 0]], inl):
                    cv2.circle(vis, tuple(int(v) for v in p), 6, (0, 220, 0) if ok else (0, 0, 255), -1)
                cv2.imwrite(os.path.join(out, f"set2_inliers_{a:02d}-{a+1:02d}.jpg"), vis)
    _write_table(os.path.join(out, "table.csv"), list(rows[0]), rows)
    json.dump({"rows": rows}, open(os.path.join(out, "stats.json"), "w"), indent=2)


def exp_final(args):
    """Final panorama with the choices the experiments picked: SIFT + all E1b improvements, ratio 0.75
    + mutual, RANSAC (tau 3, refit + normalisation), middle reference (E8), inverse warping +
    bilinear (E5), band 50 px (E6). --frames picks the frame set (E7: every 60 frames worked best)."""
    out = os.path.join(args.results, "final")
    os.makedirs(out, exist_ok=True)
    imgs = _load_color(args.frames)
    feats = [final_features(cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_BGR2GRAY)) for im in imgs]
    pair_H, infos = pair_homographies(feats, args.ratio, args.iters, args.tau)
    ref = len(imgs) // 2
    st = {}
    mos, mm = build_panorama(imgs, pair_H, ref, args.band, stats=st)
    ys, xs = np.nonzero(mm)                                   # crop the empty canvas around the mosaic
    mos = mos[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    name = os.path.basename(os.path.normpath(args.frames))
    path = os.path.join(out, f"panorama_{name}.jpg")
    cv2.imwrite(path, np.clip(mos, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])
    info = {"frames": args.frames, "n_frames": len(imgs), "reference": ref, "band_px": args.band,
            "size": [int(mos.shape[0]), int(mos.shape[1])], "cut_fraction": st["cut_fraction"],
            "inliers_per_pair": [int(i["inliers"]) for i in infos],
            "ghosting_mean": round(float(np.mean(st["ghosting"])), 2) if st["ghosting"] else None}
    json.dump(info, open(os.path.join(out, f"stats_{name}.json"), "w"), indent=2)
    print(path, info)


EXPERIMENTS = {"features": exp_features, "homography": exp_homography, "e1a": exp_e1a, "e1b": exp_e1b,
               "e2": exp_e2, "e3": exp_e3, "e4": exp_e4, "e5": exp_e5, "e6": exp_e6, "e7": exp_e7,
               "e8": exp_e8, "e9": exp_e9, "final": exp_final}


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
    p.add_argument("--checkpoints", default="data/checkpoints.json", help="hand-marked check points (E3, E4)")
    p.add_argument("--taus", default="1,3,10", help="E4 inlier thresholds in px")
    p.add_argument("--iters-list", default="20,100,500", help="E4 RANSAC iteration counts")
    p.add_argument("--band", type=float, default=50, help="final panorama: blending band width in px")
    p.add_argument("--factors", default="", help="downscale factors for e1a, e.g. 1.5,2,3,4 (default: test_pairs.FACTORS)")
    args = p.parse_args()
    EXPERIMENTS[args.exp](args)


if __name__ == "__main__":
    main()
