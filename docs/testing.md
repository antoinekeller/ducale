# Testing

Three ways, from cheap to real. You start PX4 and Gazebo yourself; nothing here launches or fakes anything.

| | needs | what it proves | what it does not |
|---|---|---|---|
| **offline** | nothing | the command language, the safety gate, the executor on a simulated vehicle, the event stream, what the user sees (golden transcripts) | any real autopilot or camera |
| **laptop, PX4 SITL + Gazebo** | the simulator you started; no VLM, no camera | the MAVLink commands: takeoff, moves in the body frame, rotation, altitude, landing, telemetry answers | the camera and VLM; the real Pixhawk |
| **drone / Jetson** | the Jetson connected (USB `192.168.55.1`, or run on the Jetson itself) | the camera and VLM interaction: zoom levels, "find it and zoom on it", "not there: nothing moves" | flight; no MAVLink at all |

Both at once (a real flight, or the Pixhawk on the bench with propellers off) is the last step and is not covered yet.

```
make test                                         # offline, always
make test-sim                                     # scripted mission on your SITL (flies the simulated drone)
make test-jetson URL=http://192.168.55.1:8080     # camera + VLM on the connected Jetson (moves the view, restores it)
```

## Laptop: PX4 SITL + Gazebo, MAVLink only

Start the simulator in its own terminal as you do today (for example `PX4_GZ_WORLD=baylands make px4_sitl gz_x500` in
`PX4-Autopilot`), wait until it has a GPS fix, then:

```
export DRONE_MODEL=~/Documents/llm/runs/qwen05_v9/merged     # the merged Qwen on this laptop; once per shell
ducale --no-camera                                           # python3 -m ducale --no-camera from the repo root
```

`--no-camera` refuses any plan with a camera call before anything moves, so a "zoom" cannot half-run. The model runs on
the laptop GPU (`--llm local`, about 80 ms a command); `--llm none` types JSON by hand instead.

`make test-sim` runs a fixed mission through the whole pipeline and checks the vehicle's state after each step:

take off to 10 m; forward 10 m; turn right 90; forward 5 m (now east); 3 m right and 2 m up; climb to 15 m; face
north; read altitude, GPS and battery; land. Tolerances: 1.5 m horizontally, 0.7 m in altitude, 5 degrees in heading.

- **Opt-in, because it flies the simulated drone**: nothing runs without `DUCALE_SIM=1` (`make test-sim` sets it). The
  connection is `udpin:0.0.0.0:14540`; override with `DUCALE_SIM_CONN`.
- **It refuses to start if the vehicle is already armed or flying**, and skips if there is no GPS fix yet. An early test
  attached to a different, already flying sim vehicle and sent it commands; this is the guard against a repeat. Check
  that nothing else listens on UDP 14540 that you did not mean to command (`ss -lun | grep 14540`).
- A failed mission lands the vehicle in `tearDown` rather than leaving it hovering.
- Without a simulator it skips ("no PX4 on ..."); with `make test` the same mission always runs on the simulated link,
  which tests the script itself.

## Drone / Jetson: camera and VLM, no MAVLink

Connect the Jetson (USB gives `192.168.55.1`), power it, and wait for the VLM to finish loading (about 90 s; the camera
API answers `503 vlm_loading` until then). From the laptop:

```
export DRONE_CAMERA_URL=http://192.168.55.1:8080
ducale --no-drone --llm local --model ~/Documents/llm/runs/qwen05_v9/merged
```

or on the Jetson itself, with the Qwen that runs there: `ssh nano-usb`, then `ducale --no-drone`. Try "zoom x2", "zoom out",
"zoom sur les fleurs", "find a person and zoom on it" (`zoomon the person`): when nothing is found the camera view is not
moved, and the step ends with `FAILED: HTTP 404 ... no 'person' found`.

`make test-jetson URL=http://192.168.55.1:8080` checks, without any flight command:

- `zoom 4` then `zoom out` end at zoom 4 and zoom 1;
- a target that is **not** in view (`DUCALE_ABSENT_TARGET`, default `the zebra`) ends in a 404 and leaves the view exactly
  where it was;
- a target that **is** in view (`DUCALE_PRESENT_TARGET`, for example `"the chair"`; skipped when not set) moves and zooms the
  view.

It saves the camera view first and puts it back in `tearDown`, also when a check fails. It skips when the camera API is
unreachable, and the VLM checks skip while the model is not ready. If the VLM does see a zebra the absent-target check
fails for that reason: pick something that cannot be there.

## Verification status

- The mission script passes on the simulated link, and a deliberate forward/right swap in the move code makes it fail.
- **The SITL leg has not been run by me**: no simulator was running here. It skips cleanly without one.
- The Jetson tests were checked against a throw-away stand-in for the camera API (they pass on a correct one and fail on
  one that moves the view when nothing is found), **never against the real Jetson**, which was off.
