#!/usr/bin/env python3
"""Camera intrinsics from frames of the checkerboard: find the corners, fit several lens models, keep the SMALLEST one that is enough.

    .venv/bin/python tools/calibration/calibrate.py calib_frames            # writes tools/calibration/intrinsics_<W>x<H>.json

Steps: (1) corners: found on a half-size copy (robust to blur), then refined to sub-pixel on the full-resolution image; cached in
<frames>/corners.npz. (1b) Frames that are SLOW enough: on every frame of a video (frame_0001, frame_0002, ... all consecutive), the
speed of the board is measured from the corners' shift to the previous and next frame, and only frames moving less than --max-speed
pixels per frame are kept (motion blur and rolling shutter shift the corners by pixels: on the first recording the error was 0.5 px
below 6 px/frame and 3 px above 13); near-duplicates are thinned (--min-move). (2) Models, from one parameter up (fx = fy and the principal point is estimated unless the name says otherwise):

    k1                    pinhole + radial k1                      (1 distortion parameter)
    k1,k2                 + k2
    k1,k2,k3              + k3
    k1,k2,p1,p2           + tangential
    rational              k1..k6 + p1,p2 (OpenCV's rational model)  (8)
    k1 / k1,k2 pp=centre  the principal point fixed at the image centre
    k1,k2 fx!=fy          separate focal lengths
    fisheye k1,k2 / k1-k4 OpenCV's equidistant fisheye model

(3) Each model is judged on frames it did NOT see: blocks of consecutive frames (neighbouring frames show nearly the same pose, so a
random split would leak) are held out in turn; the held-out board pose is re-estimated with the intrinsics fixed and the reprojection
error in pixels is measured. (4) The rule: the model with the fewest parameters whose held-out error is within 2 % of the best one's.
The chosen model is then re-fitted on every good frame and its uncertainty is estimated by resampling the blocks.

The board's square size does not enter: intrinsics are in pixels (translations come out in square units).
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

K_FOLDS = 5
TOLERANCE = 0.02                       # a simpler model is kept if its held-out error is within 2 % of the best model's


# -- corners ----------------------------------------------------------------------------------------------------------

def board_points(cols, rows):
    """The corners in the board's own frame, one unit per square (z = 0)."""
    p = np.zeros((cols * rows, 3), np.float32)
    p[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    return p


def find_corners(gray, cols, rows, scale=0.5):
    """Sub-pixel corners (N, 2) in full-resolution pixels, or None. Search on a reduced copy, then refine on the full image."""
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else gray
    ok, c = cv2.findChessboardCornersSB(small, (cols, rows), cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if not ok:
        return None
    c = (c.reshape(-1, 2) + 0.5) / scale - 0.5                       # pixel centres are at integers
    c = np.ascontiguousarray(c, np.float32).reshape(-1, 1, 2)
    cv2.cornerSubPix(gray, c, (13, 13), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.001))
    return c.reshape(-1, 2)


def sharpness(gray, corners, pad=40):
    x0, y0 = np.floor(corners.min(0) - pad).astype(int).clip(0)
    x1, y1 = np.ceil(corners.max(0) + pad).astype(int)
    return float(cv2.Laplacian(gray[y0:y1, x0:x1], cv2.CV_64F).var())


def detect_all(frames, cols, rows, cache, log=print):
    """-> names, corners [n, N, 2], sharpness [n], image size (w, h); cached."""
    files = sorted(glob.glob(os.path.join(frames, "*.jpg")) + glob.glob(os.path.join(frames, "*.png")))
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if list(z["files"]) == [os.path.basename(f) for f in files] and tuple(z["board"]) == (cols, rows):
            return list(z["names"]), z["corners"], z["sharp"], tuple(int(v) for v in z["size"])
    names, corners, sharp, size, t0 = [], [], [], None, time.time()
    for i, f in enumerate(files):
        gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        size = (gray.shape[1], gray.shape[0])
        c = find_corners(gray, cols, rows)
        if c is not None:
            names.append(os.path.basename(f))
            corners.append(c)
            sharp.append(sharpness(gray, c))
        if (i + 1) % 10 == 0:
            log(f"  {i + 1}/{len(files)} frames looked at, {len(names)} with the whole board ({time.time() - t0:.0f} s)")
    corners, sharp = np.array(corners, np.float64), np.array(sharp)
    np.savez(cache, files=[os.path.basename(f) for f in files], names=names, corners=corners, sharp=sharp, size=size, board=(cols, rows))
    return names, corners, sharp, size


# -- models -----------------------------------------------------------------------------------------------------------

def _flags(*fixed):
    f = 0
    for name in fixed:
        f |= getattr(cv2, "CALIB_" + name)
    return f


# name -> (kind, flags, number of intrinsic parameters, distortion count)
MODELS = {
    "k1":                  ("pinhole", _flags("FIX_ASPECT_RATIO", "ZERO_TANGENT_DIST", "FIX_K2", "FIX_K3"), 4 + 0, 1),
    "k1,k2":               ("pinhole", _flags("FIX_ASPECT_RATIO", "ZERO_TANGENT_DIST", "FIX_K3"), 5, 2),
    "k1,k2,k3":            ("pinhole", _flags("FIX_ASPECT_RATIO", "ZERO_TANGENT_DIST"), 6, 3),
    "k1,k2,p1,p2":         ("pinhole", _flags("FIX_ASPECT_RATIO", "FIX_K3"), 7, 4),
    "rational":            ("pinhole", _flags("FIX_ASPECT_RATIO", "RATIONAL_MODEL"), 11, 8),
    "k1 pp=centre":        ("pinhole", _flags("FIX_ASPECT_RATIO", "ZERO_TANGENT_DIST", "FIX_K2", "FIX_K3", "FIX_PRINCIPAL_POINT"), 2, 1),
    "k1,k2 pp=centre":     ("pinhole", _flags("FIX_ASPECT_RATIO", "ZERO_TANGENT_DIST", "FIX_K3", "FIX_PRINCIPAL_POINT"), 3, 2),
    "k1,k2 fx!=fy":        ("pinhole", _flags("ZERO_TANGENT_DIST", "FIX_K3"), 6, 2),
    "fisheye k1,k2":       ("fisheye", cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW | cv2.fisheye.CALIB_FIX_K3
                            | cv2.fisheye.CALIB_FIX_K4, 6, 2),
    "fisheye k1-k4":       ("fisheye", cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW, 8, 4),
}


def n_params(name):
    return MODELS[name][2]


class Fit:
    def __init__(self, name, K, dist, rms, std=None, per_view=None):
        self.name, self.K, self.dist, self.rms, self.std, self.per_view = name, K, dist, rms, std, per_view


def fit(name, obj, img, size):
    """Fit one model to views: obj (n, N, 3) and img (n, N, 2). Returns a Fit (rms: reprojection RMS in pixels on these views)."""
    kind, flags, _, _ = MODELS[name]
    objs = [np.ascontiguousarray(o, np.float32) for o in obj]
    imgs = [np.ascontiguousarray(i, np.float32) for i in img]
    if kind == "pinhole":
        K0 = cv2.initCameraMatrix2D(objs, imgs, size, 1.0)
        rms, K, dist, _, _, std, _, per_view = cv2.calibrateCameraExtended(
            objs, imgs, size, K0, None, flags=flags | cv2.CALIB_USE_INTRINSIC_GUESS,
            criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-10))
        return Fit(name, K, dist.ravel(), rms, std.ravel(), per_view.ravel())
    K0 = cv2.initCameraMatrix2D(objs, imgs, size, 1.0)
    K = K0.copy()
    D = np.zeros((4, 1))
    rms, K, D, _, _ = cv2.fisheye.calibrate([o.reshape(-1, 1, 3).astype(np.float64) for o in objs],
                                            [i.reshape(-1, 1, 2).astype(np.float64) for i in imgs], size, K, D,
                                            flags=flags | cv2.fisheye.CALIB_USE_INTRINSIC_GUESS,
                                            criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-10))
    return Fit(name, K, D.ravel(), rms)


def view_error(name, K, dist, obj, img):
    """RMS reprojection error (pixels) of one view whose board pose is re-estimated with the intrinsics held fixed."""
    kind = MODELS[name][0]
    obj, img = obj.astype(np.float64), img.astype(np.float64)
    if kind == "pinhole":
        ok, rv, tv = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        proj, _ = cv2.projectPoints(obj, rv, tv, K, dist)
    else:
        und = cv2.fisheye.undistortPoints(img.reshape(-1, 1, 2), K, dist.reshape(4, 1))
        ok, rv, tv = cv2.solvePnP(obj, und.reshape(-1, 2), np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)
        proj, _ = cv2.fisheye.projectPoints(obj.reshape(-1, 1, 3), rv, tv, K, dist.reshape(4, 1))
    return float(np.sqrt(((proj.reshape(-1, 2) - img) ** 2).sum(1).mean()))


def blocks(n, k):
    """Consecutive frames in k blocks (neighbouring frames show almost the same pose)."""
    return np.array_split(np.arange(n), k)


def cross_validate(name, obj, img, size, k=K_FOLDS):
    """Held-out RMS (pixels over all held-out corners) with k blocks left out in turn."""
    sq, count = 0.0, 0
    for held in blocks(len(img), k):
        train = np.setdiff1d(np.arange(len(img)), held)
        f = fit(name, obj[train], img[train], size)
        for i in held:
            e = view_error(name, f.K, f.dist, obj[i], img[i])
            sq += e * e * obj.shape[1]
            count += obj.shape[1]
    return float(np.sqrt(sq / count))


def bic(rms, n_views, n_points, k_intrinsic):
    """Bayesian information criterion of the fit (lower is better): residuals are 2 per corner; the poses cost 6 per view."""
    n = 2 * n_views * n_points
    return n * np.log(rms ** 2) + (k_intrinsic + 6 * n_views) * np.log(n)


def reject_outliers(name, obj, img, size, factor=3.0, floor=1.0, rounds=2):
    """Drop views whose error is far above the median (a wrong detection): returns the indices kept. The model used for it is a RICH one
    (a simple one would throw away exactly the frames that show the distortion at the edges), and the threshold is loose."""
    keep = np.arange(len(img))
    for _ in range(rounds):
        f = fit(name, obj[keep], img[keep], size)
        errs = np.array([view_error(name, f.K, f.dist, o, i) for o, i in zip(obj[keep], img[keep])])
        limit = max(factor * np.median(errs), floor)
        keep = keep[errs <= limit]
    return keep, limit


def board_speed(names, corners):
    """Mean corner shift (pixels per frame) to the previous and next frame, for frames whose neighbours were found too (else NaN).
    Needs the frames to be consecutive video frames, named with their number."""
    import re
    idx = [int(re.findall(r"\d+", n)[-1]) for n in names]
    pos = {i: k for k, i in enumerate(idx)}
    speed = np.full(len(names), np.nan)
    for k, i in enumerate(idx):
        if i - 1 in pos and i + 1 in pos:
            speed[k] = 0.5 * (np.abs(corners[k] - corners[pos[i - 1]]).mean() + np.abs(corners[k] - corners[pos[i + 1]]).mean())
    return speed


def slow_and_distinct(corners, speed, max_speed, min_move):
    """Indices of frames moving less than max_speed px/frame, thinned so that each is at least min_move px (mean corner shift) from the last kept."""
    keep = []
    for k in np.where(speed <= max_speed)[0]:
        if not keep or np.abs(corners[k] - corners[keep[-1]]).mean() >= min_move:
            keep.append(k)
    return np.array(keep, int)


def choose(results):
    """results: {name: dict(cv=..., params=...)}. The fewest parameters whose held-out error is within TOLERANCE of the best."""
    best = min(r["cv_rms"] for r in results.values())
    ok = [n for n, r in results.items() if r["cv_rms"] <= best * (1 + TOLERANCE)]
    return min(ok, key=lambda n: (results[n]["n_params"], results[n]["cv_rms"]))


def bootstrap(name, obj, img, size, rounds=30, k=K_FOLDS * 4, seed=0):
    """Resample whole blocks of frames; the spread of fx, fy, cx, cy and the distortion over the refits."""
    rng = np.random.default_rng(seed)
    parts, out = blocks(len(img), k), []
    for _ in range(rounds):
        pick = np.concatenate([parts[j] for j in rng.integers(0, len(parts), len(parts))])
        f = fit(name, obj[pick], img[pick], size)
        out.append([f.K[0, 0], f.K[1, 1], f.K[0, 2], f.K[1, 2], *f.dist])
    return np.std(out, axis=0)


def scale_intrinsics(K, factor):
    """The camera matrix of the same image resized by `factor` (pixel centres at integers): the principal point moves with the half pixel."""
    K2 = K.copy()
    K2[0, 0] *= factor
    K2[1, 1] *= factor
    K2[0, 2] = (K[0, 2] + 0.5) * factor - 0.5
    K2[1, 2] = (K[1, 2] + 0.5) * factor - 0.5
    return K2


def coverage_grid(img, size, nx=6, ny=4):
    h, _, _ = np.histogram2d(img[..., 1].ravel(), img[..., 0].ravel(), bins=[ny, nx], range=[[0, size[1]], [0, size[0]]])
    return h.astype(int)


def radial_residual(name, K, dist, obj, img, size, bins=5):
    """RMS residual (pixels) of the corners by distance from the principal point (a trend left here means missing distortion terms)."""
    r_all, e_all = [], []
    for o, i in zip(obj, img):
        kind = MODELS[name][0]
        o, i = o.astype(np.float64), i.astype(np.float64)
        if kind == "pinhole":
            ok, rv, tv = cv2.solvePnP(o, i, K, dist)
            p, _ = cv2.projectPoints(o, rv, tv, K, dist)
        else:
            und = cv2.fisheye.undistortPoints(i.reshape(-1, 1, 2), K, dist.reshape(4, 1))
            ok, rv, tv = cv2.solvePnP(o, und.reshape(-1, 2), np.eye(3), None)
            p, _ = cv2.fisheye.projectPoints(o.reshape(-1, 1, 3), rv, tv, K, dist.reshape(4, 1))
        e_all.append(np.linalg.norm(p.reshape(-1, 2) - i, axis=1))
        r_all.append(np.linalg.norm(i - K[:2, 2], axis=1))
    r, e = np.concatenate(r_all), np.concatenate(e_all)
    edges = np.linspace(0, np.hypot(*size) / 2, bins + 1)
    return [(float(edges[b]), float(edges[b + 1]), float(np.sqrt((e[(r >= edges[b]) & (r < edges[b + 1])] ** 2).mean()))
            if ((r >= edges[b]) & (r < edges[b + 1])).any() else None) for b in range(bins)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("frames", help="folder of frames (jpg / png)")
    ap.add_argument("--cols", type=int, default=9)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--out", help="result JSON (default tools/calibration/intrinsics_<W>x<H>.json next to this script)")
    ap.add_argument("--max-speed", type=float, default=6.0, help="video frames: keep frames where the board moves less than this many "
                    "pixels per frame (default 6; ignored when the frames are not consecutive)")
    ap.add_argument("--min-move", type=float, default=30.0, help="video frames: skip a frame closer than this many pixels (mean corner shift) "
                    "to the last one kept (default 30)")
    ap.add_argument("--min-sharpness", type=float, default=0.4, help="drop frames less sharp than this fraction of the median (default 0.4)")
    ap.add_argument("--models", help="comma-separated subset of the models, separated by '|' (default: all)")
    a = ap.parse_args(argv)

    names, corners, sharp, size = detect_all(a.frames, a.cols, a.rows, os.path.join(a.frames, "corners.npz"))
    print(f"{len(names)} frames with the whole {a.cols}x{a.rows} board, image {size[0]}x{size[1]}")
    keep = sharp >= a.min_sharpness * np.median(sharp)
    print(f"sharpness: dropping {int((~keep).sum())} blurred frames")
    names, corners = [n for n, k in zip(names, keep) if k], corners[keep]
    speed = board_speed(names, corners)
    if np.isfinite(speed).mean() > 0.2:
        pick = slow_and_distinct(corners, speed, a.max_speed, a.min_move)
        print(f"motion: median speed {np.nanmedian(speed):.1f} px/frame; keeping the {len(pick)} frames slower than {a.max_speed:g} px/frame "
              f"and {a.min_move:g} px apart (of {int(np.isfinite(speed).sum())} with neighbours)")
        names, corners = [names[k] for k in pick], corners[pick]
    else:
        print("motion: the frames are not consecutive video frames: no speed filter")
    obj0 = board_points(a.cols, a.rows).astype(np.float64)
    obj = np.repeat(obj0[None], len(corners), 0)

    kept, limit = reject_outliers("k1,k2,k3", obj, corners, size)
    print(f"outliers: dropping {len(corners) - len(kept)} frames with a pose error above {limit:.2f} px (rich model, loose threshold)")
    names, corners, obj = [names[i] for i in kept], corners[kept], obj[kept]
    print(f"{len(corners)} frames used")
    grid = coverage_grid(corners, size)
    print("corners per image region (6 x 4 grid, rows top to bottom):\n" + "\n".join("  " + " ".join(f"{v:4d}" for v in row) for row in grid))

    todo = a.models.split("|") if a.models else list(MODELS)
    results = {}
    print(f"\n{'model':<18}{'params':>7}{'train rms':>11}{'held-out rms':>14}{'BIC':>12}")
    for name in todo:
        f = fit(name, obj, corners, size)
        cv = cross_validate(name, obj, corners, size)
        results[name] = {"n_params": n_params(name), "train_rms": float(f.rms), "cv_rms": cv,
                         "bic": float(bic(f.rms, len(corners), obj.shape[1], n_params(name))),
                         "K": f.K.tolist(), "dist": f.dist.tolist()}
        print(f"{name:<18}{n_params(name):>7}{f.rms:>11.4f}{cv:>14.4f}{results[name]['bic']:>12.0f}", flush=True)
    pick = choose(results)
    print(f"\nchosen: {pick}  (fewest parameters within {TOLERANCE:.0%} of the best held-out error)")

    f = fit(pick, obj, corners, size)
    sd = bootstrap(pick, obj, corners, size)
    labels = ["fx", "fy", "cx", "cy"] + [f"d{i}" for i in range(len(f.dist))]
    vals = [f.K[0, 0], f.K[1, 1], f.K[0, 2], f.K[1, 2], *f.dist]
    print("\nparameter           value      std (resampled blocks)")
    for lab, v, s in zip(labels, vals, sd):
        print(f"  {lab:<8}{v:>16.6g}{s:>14.3g}")
    radial = radial_residual(pick, f.K, f.dist, obj, corners, size)
    print("\nresidual by distance from the principal point (px): " + "  ".join(
        f"{lo:.0f}-{hi:.0f}: {r:.2f}" if r is not None else f"{lo:.0f}-{hi:.0f}: -" for lo, hi, r in radial))

    out = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), f"intrinsics_{size[0]}x{size[1]}.json")
    kind = MODELS[pick][0]
    result = {"image_size": list(size), "model": pick, "kind": kind, "camera_matrix": f.K.tolist(),
              "dist_coeffs": f.dist.tolist(),
              "dist_order": "k1,k2,p1,p2,k3[,k4,k5,k6] (OpenCV)" if kind == "pinhole" else "k1,k2,k3,k4 (cv2.fisheye)",
              "reprojection_rms_px": float(f.rms), "held_out_rms_px": results[pick]["cv_rms"],
              "std_resampled": dict(zip(labels, [float(v) for v in sd])), "frames_used": len(corners),
              "camera_matrix_1280x720": scale_intrinsics(f.K, 1280 / size[0]).tolist(),
              "image_regions_with_corners_6x4": grid.tolist(),
              "board": {"inner_corners": [a.cols, a.rows], "unit": "one square"},
              "models": {n: {k: v for k, v in r.items() if k in ("n_params", "train_rms", "cv_rms", "bic")} for n, r in results.items()},
              "when": time.strftime("%Y-%m-%d")}
    with open(out, "w") as fh:
        json.dump(result, fh, indent=2)
        fh.write("\n")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
