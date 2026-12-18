# ducale

**D**rone **U**nderstanding **C**ommands, **A**nalysing **L**ive **E**nvironment (and an anagram of Claude).

A prompt menu for a PX4 drone with a Jetson Orin Nano on board. Type a sentence in English (the model is trained on English only since 2026-12-13; French input is a guess for it, see `docs/llm-training.md`):

```
> zoom on the car                the camera finds the car and zooms on it
> go forward by 10 m             the autopilot moves the drone 10 m ahead
> what is my battery level?      answered from the autopilot's telemetry
```

A small fine-tuned LLM (Qwen2.5-0.5B) turns the sentence into a command, a deterministic safety gate checks it, and
only then is it sent to the vehicle (MAVLink) or the camera. The VLM (moondream2, int8) answers questions about the
camera view and finds what to zoom on. Everything is meant to run on the drone.

Status: the command pipeline, the model server and the camera/VLM integration work on the Jetson. The MAVLink side has
only run against the PX4 simulator, never the real Pixhawk. Type `ducale` and the terminal UI opens (`ducale --plain` for
the line-by-line prompt). See `docs/architecture.md` for the plan.

## Run it

```
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt    # once, on the laptop (about 5.6 GB with torch)
ln -s "$PWD/ducale/bin/ducale" ~/.local/bin/ducale                          # once: then just type `ducale`
scripts/thor.sh pull qwen05_v22                                              # once: the Qwen model into models/runs/ (git-ignored)
ducale                      # finds the PX4 (SITL on UDP 14540, or the Jetson's) and the camera API by itself, in about 2 s,
                            # and keeps looking for whatever is missing: start the simulator or the drone before or after
ducale --dry-run            # nothing connected: simulated vehicle and camera
```

On the Jetson the launcher is installed by `scripts/deploy.sh ducale` (`docs/ducale.md`). `docs/testing.md` has the modes.

## Layout

```
ducale/            the product: command language, safety gate, executor, MAVLink + camera clients, CLI
  devices/         what ducale talks to: the MAVLink link to the drone, the camera API client, finding both
  geo/             pure maths: flat-earth geometry, pixel to ground position (with the camera model), the zoom/view rule
  qwen/            the command model: where it runs (backends), the model, its CUDA graph, the model service
  onboard/         what the video service runs on the Jetson: the tracker that moves the crop, the recording
  tui/             the terminal UI (the app, one turn widget, the wording of steps) and its status bar and typing hints
models/            the drone-command model: dataset generator, LoRA training, evaluation, frozen test set
platform/jetson/   what is deployed on the Jetson: camera/RTSP, VLM + LLM server, vision API, mavlink-router, network
scripts/           deploy.sh + manifest.sh (laptop to Jetson), thor.sh (laptop to the training box)
tools/calibration/ camera calibration: the checkerboard, the estimation, the result (intrinsics_3840x2160.json)
tools/geolocate/   check_live.py: the geolocation against the live link (read-only)
tools/mavlink/     peek.py: look at the MAVLink traffic without sending anything
tools/tracker_replay/ replay a recorded flight through the tracker (offline)
tests/             offline tests, no hardware needed
docs/              architecture, api, ducale, testing, drone-ai, llm-training, zoom-api, vision-api, vlm-speed, network, calibration
```

## Camera calibration

Intrinsics of the Jetson's camera at **3840 x 2160, no zoom, no crop** (measured 2026-11-18 with a checkerboard on a screen,
35 frames). Model: OpenCV **fisheye k1,k2** (6 parameters). Details, how the model was chosen and the limits: `docs/calibration.md`;
machine-readable: `tools/calibration/intrinsics_3840x2160.json`.

| | |
|---|---|
| fx, fy | 1431.4, 1432.2 px (the pixels are square) |
| cx, cy | 1844.7, 1031.1 px (the image centre is 1919.5, 1079.5) |
| k1, k2 | 0.3447, 0.0433 (the OpenCV fisheye k3 and k4 are zero) |
| error | 0.58 px on the frames used, 0.62 px on frames left out |
| field of view | about 112 degrees horizontal, 75 degrees vertical |

`K = [[1431.39, 0, 1844.65], [0, 1432.23, 1031.09], [0, 0, 1]]`, `D = [0.3447, 0.0433, 0, 0]` (use `cv2.fisheye.*`). For the
1280 x 720 stream, `K = [[477.13, 0, 614.55], [0, 477.41, 343.36], [0, 0, 1]]`. Valid at the camera's current focus. The distortion in the
top quarter and at the left and right edges of the image is extrapolated (no corner was seen there); a second recording is in the backlog.

## Common tasks

```
python3 -m unittest discover -s tests     # offline tests (a few skip without torch)
python3 scripts/gen_docs.py               # regenerate the command table in docs/ducale.md from the tool registry
scripts/deploy.sh -d                      # what differs between this repo and the Jetson (changes nothing)
scripts/deploy.sh                         # install the differences, restart affected services (one sudo prompt)
scripts/thor.sh sync [-n]                 # copy the training code and frozen test set to thor (-n: dry run)
scripts/thor.sh train NAME                # generate data and train on thor
scripts/thor.sh eval NAME                 # score a model on the frozen test set
```

The laptop environment is `requirements-dev.txt`.

On the Jetson, run the `25W` power mode (`sudo nvpmodel -m 1`, persistent across reboots): the VLM is about 1.4x faster than in `15W`
(`docs/vlm-speed.md`, "Power mode").

## Where to read next

| | |
|---|---|
| `docs/architecture.md` | machines, layout, rules, the plan and the decisions taken |
| `docs/testing.md` | the three ways to test: offline, PX4 SITL on the laptop, the Jetson's camera and VLM |
| `docs/api.md` | one page: what you type, what Qwen writes, what ducale then does (MAVLink / camera API) |
| `docs/ducale.md` | the commands, the safety gate, running it on the Jetson, cautions for the real vehicle |
| `docs/drone-ai.md` | the model server (int8 moondream2; Qwen is served by ducale.service), memory on the Jetson |
| `docs/llm-training.md` | data, training, results, the frozen test set |
| `docs/vlm-speed.md` | what was measured to make the VLM fast on the Jetson (int8 kernels, CUDA graph) and the TensorRT port that was tried and removed |
| `docs/calibration.md` | the camera's intrinsics: result, the models compared, what limits it |
| `docs/flight-2026-11-28/report.md` | the 2026-11-28 flight logs analysed: weak GPS, hover thrust, vibration and yaw imbalance (figures and the script that makes them) |
| `docs/flight-2026-12-05/report.md` | the 2026-12-05 flight: the GPS fixed (SBAS), the compass rotation verified, position hold, battery sag, and the Wi-Fi trouble (7W power mode, lost journal, what the monitor adds) |
| `docs/flight-2026-12-06/report.md` | the 2026-12-06 test field: the accelerometer that would not pass (stale calibration, EKF bias, handling), the 2.5 m/s landing, the 16:17 Wi-Fi blackout (USB failure, hotspot never restarted), the battery % collapsing under load |
| `platform/jetson/README.md` | deploying to the Jetson, video streaming, vision API, network, secrets |

The Jetson is a deployment target, not the source of truth: edit here, then deploy.
