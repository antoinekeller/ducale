# Testing

Three ways, from cheap to real. You start PX4 and Gazebo yourself and run `ducale` by hand; nothing here launches or
fakes anything.

| | needs | what it proves | what it does not |
|---|---|---|---|
| **offline** | nothing | the command language, the safety gate, the executor on a simulated vehicle, the event stream, what the user sees (golden transcripts) | any real autopilot or camera |
| **laptop, PX4 SITL + Gazebo** | the simulator you started; no VLM, no camera | the MAVLink commands: takeoff, moves in the body frame, rotation, altitude, landing, telemetry answers | the camera and VLM; the real Pixhawk |
| **drone / Jetson** | the Jetson connected (USB `192.168.55.1`, or run on the Jetson itself) | the camera and VLM interaction: zoom levels, "find it and zoom on it", "not there: nothing moves" | flight; no MAVLink at all |

Both at once (a real flight, or the Pixhawk on the bench with propellers off) is the last step.

```
.venv/bin/python -m unittest discover -s tests    # offline, from the repo root (includes the terminal UI tests)
```

Interactive runs below open the terminal UI; add `--plain` for the line-by-line prompt (for example to paste the output).

## Laptop: PX4 SITL + Gazebo, MAVLink only

Start the simulator in its own terminal as you do today (for example `PX4_GZ_WORLD=baylands make px4_sitl gz_x500` in
`PX4-Autopilot`), wait until it has a GPS fix, then:

```
export DRONE_MODEL=~/Documents/llm/runs/qwen05_v9/merged     # the merged Qwen on this laptop; once per shell
ducale --no-camera
```

`--no-camera` refuses any plan with a camera call before anything moves, so a "zoom" cannot half-run. The model runs on
the laptop GPU (`--llm local`, about 80 ms a command); `--llm none` types JSON by hand instead.

Before connecting, make sure nothing else listens on UDP 14540 that you did not mean to command (`ss -lun | grep 14540`):
an early test attached to a different, already flying sim vehicle and sent it commands.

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

## Status

Neither interactive mode has been exercised by me: no simulator was running and the Jetson was off. What is verified is the
offline part: the same pipeline on the simulated vehicle (a mission of takeoff, body-frame moves, rotation, altitude and
landing was checked there, and it caught a deliberately swapped forward/right), and the camera client's 404 handling
against a throw-away stand-in. Scripted flight tests against SITL and live camera tests were written and then removed,
by decision: you test by running `ducale`.
