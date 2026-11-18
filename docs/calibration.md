# Camera intrinsics

Measured on the Jetson's camera at **3840 x 2160, no zoom, no crop**, with a checkerboard (9 x 6 inner corners) shown on a screen.
Result: `tools/calibration/intrinsics_3840x2160.json`. Tools: `tools/calibration/` (`checkerboard.py` draws the board, `calibrate.py` does
the estimation; `calib.mkv` and the extracted frames are not in git).

## Result (2026-11-18)

Model **fisheye k1,k2** (OpenCV `cv2.fisheye`, 6 parameters: fx, fy, cx, cy, k1, k2; k3 = k4 = 0), 35 frames:

| | value |
|---|---|
| fx, fy | 1431.4, 1432.2 px (square pixels) |
| cx, cy | 1844.7, 1031.1 px (the image centre is 1919.5, 1079.5) |
| k1, k2 | 0.3447, 0.0433 |
| reprojection error | 0.58 px on the frames, 0.62 px on frames left out |
| field of view | about 112 degrees horizontal, 75 vertical (from the model's rays at the image edges; the model is extrapolated near the corners) |

`K = [[1431.39, 0, 1844.65], [0, 1432.23, 1031.09], [0, 0, 1]]`. For the 1280 x 720 stream (zoom 1) the same camera is
`[[477.13, 0, 614.55], [0, 477.41, 343.36], [0, 0, 1]]`. For any other zoom window, take the crop `(left, top, width)` of the 3840 x 2160
frame and the output width `w`: `s = w / width`, `fx' = fx * s`, `cx' = (cx - left + 0.5) * s - 0.5` (same for y). The distortion
coefficients stay the same. Use `cv2.fisheye.undistortPoints / projectPoints` with `D = [k1, k2, 0, 0]`.

## Which model, and why

Every model was fitted on all frames and judged on **frames left out** (blocks of consecutive frames in turn, the board pose
re-estimated with the intrinsics fixed). Held-out reprojection error, pixels:

| model | parameters | held out |
|---|---|---|
| k1 | 4 | 1.05 |
| k1,k2 | 5 | 0.85 |
| k1,k2,p1,p2 (tangential) | 7 | 0.79 |
| k1,k2, fx != fy | 6 | 0.87 |
| k1,k2, principal point forced to the centre | 3 | 1.56 |
| k1,k2,k3 | 6 | 0.64 |
| rational (k1 to k6, p1, p2) | 11 | 0.63 |
| **fisheye k1,k2** | **6** | **0.62** |
| fisheye k1 to k4 | 8 | 0.63 |

What this says: radial terms are needed and two are not enough for the polynomial model (a third buys 25 %); tangential terms and
fx != fy buy almost nothing (the pixels are square, the sensor is centred behind the lens); the principal point is clearly **not** at
the centre (a model that forces it there is twice as bad), so keep it free. The fisheye parametrisation reaches the best score with
the fewest distortion terms (2): k1 = 0.345 is close to 1/3, which is what an ideal rectilinear lens gives, so the lens is nearly rectilinear
and the few percent left are what k1 and k2 describe. Rule used: the model with the fewest parameters within 2 % of the best held-out error.

**Extrapolation is the other reason.** No corner was seen in the top quarter of the image and few at the left and right edges. The
polynomial models fitted on the same frames disagree with each other by up to 180 to 300 px in the unseen corners, because a polynomial
is free to run away where it has no data; the 2-term fisheye model is the only one bounded there. So the distortion in the uncovered
corners is an extrapolation whichever model is used.

## What limits it, and what to do next time

- **Motion.** The board was moving all the time (median 9 px between two frames at 20 fps). Reprojection error grows with speed: 0.5 px
  below 6 px per frame, 3 px above 13 (motion blur and rolling shutter). So only the 35 slowest, distinct frames were used. A recording
  that stops on each pose for a second would give hundreds of good frames.
- **Coverage.** Show the board in the top of the image and at the left and right edges, near and far. `calibrate.py` prints the
  number of corners per region of the image (6 x 4), and the result JSON keeps it.
- **Focus** must be fixed (the intrinsics change with it), and the screen must be flat, matte and steady.

Intrinsics are valid for this camera at its current focus. They do not depend on the board's size or on the gimbal.
