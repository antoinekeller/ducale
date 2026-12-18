"""Where on the ground is the thing the camera sees at a pixel? From the pixel, the camera's intrinsics and mount, the drone's position
and attitude, and the assumption that the ground is flat (at the height of the home point) and that the thing stands on it.

    model = load_model()                                              # ducale/geo/camera_model.json
    r = locate((x, y), pose, model)                                   # x, y: pixel of the 3840x2160 sensor (where the thing touches the ground)
    r["lat"], r["lon"], r["distance_m"], r["bearing_deg"], r["sigma_m"]

The chain, each step a rotation or a projection:
  1. pixel -> a ray in the camera frame (x right, y down, z forward): undo the lens, a fisheye model (OpenCV's cv2.fisheye, k1..k4) solved by Newton;
  2. camera frame -> the drone's frame (x forward, y right, z down): the camera looks `pitch_down_deg` below the nose (plus yaw and roll offsets: the
     camera turned to the right of the nose, or turned about its own optical axis);
  3. drone frame -> north, east, down: the autopilot's roll, pitch and heading;
  4. the ray from the drone, `height` metres above the ground, down to the plane z = 0: the point is height / (down part of the ray) along it;
  5. north / east metres -> latitude and longitude (flat earth, fine at the scale of tens of metres).

Pure Python (no numpy, no OpenCV), so it runs anywhere ducale does. Not modelled: the camera's offset from the GNSS antenna (the lever arm, tens of
centimetres), the delay between the picture and the attitude (the pose is read when the picture is taken), a ground that is not flat or not at home's height.
"""
import json
import math
import os

from .geometry import offset_latlon

MIN_HEIGHT_M = 0.5            # below this the drone is on the ground and a flat-ground intersection says nothing
MIN_DEPRESSION_DEG = 1.5      # a ray this close to the horizon (or above it) meets the ground very far away, or never
SIGMA_ANGLE_DEG = 1.5         # the angular error assumed in the camera's direction (attitude, mount, pixel together)
SIGMA_AZIMUTH_DEG = 2.0       # ... and in its heading
SIGMA_GNSS_M = 1.5            # ... and the drone's own position, horizontally
COMPASS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def load_model(path=None):
    """The camera model: ducale/geo/camera_model.json next to this file, or the file given."""
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "camera_model.json")
    with open(path) as f:
        return json.load(f)


def pixel_to_camera_ray(u, v, model):
    """Unit ray (x right, y down, z forward) through the pixel (u, v) of the sensor, with the fisheye lens undone."""
    K, D = model["intrinsics"]["camera_matrix"], model["intrinsics"]["dist_coeffs"]
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    xd, yd = (u - cx) / fx, (v - cy) / fy
    td = math.hypot(xd, yd)
    if td < 1e-12:
        return (0.0, 0.0, 1.0)
    k = (list(D) + [0.0] * 4)[:4]
    theta = td
    for _ in range(30):                                          # theta_d = theta (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8)
        t2 = theta * theta
        f = theta * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3])))) - td
        df = 1 + t2 * (3 * k[0] + t2 * (5 * k[1] + t2 * (7 * k[2] + t2 * 9 * k[3])))
        step = f / df
        theta -= step
        if abs(step) < 1e-13:
            break
    s = math.sin(theta) / td
    return (s * xd, s * yd, math.cos(theta))


def _matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _apply(m, v):
    return tuple(sum(m[i][k] * v[k] for k in range(3)) for i in range(3))


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return [[1, 0, 0], [0, c, -s], [0, s, c]]


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return [[c, 0, s], [0, 1, 0], [-s, 0, c]]


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return [[c, -s, 0], [s, c, 0], [0, 0, 1]]


def camera_to_body(mount):
    """Rotation from the camera's frame (x right, y down, z forward) to the drone's (x forward, y right, z down). Tilted down by pitch_down_deg:
    in the drone's frame a downward tilt is a NEGATIVE rotation about y (positive is nose up)."""
    swap = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]                     # a camera that looks along the drone's nose, upright
    r = _matmul(rot_z(math.radians(mount.get("yaw_deg", 0.0))),
                _matmul(rot_y(-math.radians(mount.get("pitch_down_deg", 0.0))), rot_x(math.radians(mount.get("roll_deg", 0.0)))))
    return _matmul(r, swap)


def body_to_ned(roll_deg, pitch_deg, heading_deg):
    """Rotation from the drone's frame to north-east-down (aerospace order: yaw, then pitch, then roll)."""
    return _matmul(rot_z(math.radians(heading_deg)), _matmul(rot_y(math.radians(pitch_deg)), rot_x(math.radians(roll_deg))))


def ray_to_ned(u, v, pose, model):
    """The direction (north, east, down; unit) of the ray through pixel (u, v), for a drone at `pose` (roll, pitch, heading in degrees)."""
    ray = pixel_to_camera_ray(u, v, model)
    body = _apply(camera_to_body(model["mount"]), ray)
    return _apply(body_to_ned(pose.roll, pose.pitch, pose.heading), body)


def azimuth_of(pixel, model=None):
    """How far a pixel looks to the right of the drone's nose (degrees, negative = to the left), whatever the pose: the ray through the pixel in the drone's frame."""
    model = model or load_model()
    fwd, right, _down = _apply(camera_to_body(model["mount"]), pixel_to_camera_ray(pixel[0], pixel[1], model))
    return math.degrees(math.atan2(right, fwd))


def compass(bearing_deg):
    return COMPASS[int((bearing_deg + 22.5) % 360 // 45)]


def locate(pixel, pose, model=None):
    """The ground point seen at `pixel` (u, v) from `pose` (a link.State: lat, lon, rel_alt, roll, pitch, heading).
    Returns {lat, lon, north_m, east_m, distance_m (horizontal), bearing_deg, range_m (along the ray), depression_deg (below the horizon),
    azimuth_deg (from the nose, positive = to the right), pixel, sigma_m};
    raises ValueError with the reason when there is no such point (on the ground, above the horizon, no position)."""
    model = model or load_model()
    if any(math.isnan(x) for x in (pose.lat, pose.lon)):
        raise ValueError("the drone has no GPS position")
    height = pose.rel_alt
    if height < MIN_HEIGHT_M:
        raise ValueError(f"the drone is at {height:.1f} m: too low to tell where the ground is hit (fly up first)")
    n, e, d = ray_to_ned(pixel[0], pixel[1], pose, model)
    depression = math.degrees(math.asin(max(-1.0, min(1.0, d))))
    if depression < MIN_DEPRESSION_DEG:
        raise ValueError(f"that point is {abs(depression):.1f} degrees {'below' if depression >= 0 else 'above'} the horizon: "
                         f"it is too far to place on a flat ground, or not on it")
    t = height / d                                               # along the ray, from the camera to the ground
    north, east = t * n, t * e
    dist = math.hypot(north, east)
    bearing = math.degrees(math.atan2(east, north)) % 360.0
    alpha = math.radians(depression)
    s_range = height * math.radians(SIGMA_ANGLE_DEG) / math.sin(alpha) ** 2        # d(distance) = h dalpha / sin^2 alpha
    s_side = dist * math.radians(SIGMA_AZIMUTH_DEG)
    sigma = math.sqrt(s_range ** 2 + s_side ** 2 + SIGMA_GNSS_M ** 2)
    lat, lon = offset_latlon(pose.lat, pose.lon, north, east)
    azimuth = (bearing - pose.heading + 180.0) % 360.0 - 180.0         # relative to the nose: positive = to the right
    return {"lat": lat, "lon": lon, "north_m": north, "east_m": east, "distance_m": dist, "bearing_deg": bearing,
            "range_m": t, "depression_deg": depression, "sigma_m": sigma, "azimuth_deg": azimuth, "pixel": (pixel[0], pixel[1])}


def describe(r, noun=None):
    """One line: 'the person: 48.123456, 2.123456 (12.3 m away, bearing 045 NE, +-1.6 m)'."""
    where = f"{r['lat']:.6f}, {r['lon']:.6f}"
    text = f"{where}  ({r['distance_m']:.1f} m away, bearing {r['bearing_deg']:03.0f}° {compass(r['bearing_deg'])}, ±{r['sigma_m']:.1f} m)"
    return f"{noun}: {text}" if noun else text
