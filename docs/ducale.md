# ducale: talk to the drone and its camera

`ducale` takes a sentence in English and runs it (the model is trained on English only; French is a guess for it):

```
> zoom on the car
  model: zoomon the car
  plan: grab and encode the current view -> detect 'the car' in it -> zoom the camera on 'the car'
  [1/3] grab and encode the current view ... encoded in 1.8 s
  [2/3] detect 'the car' in it ... found 1 'car'
  [3/3] zoom the camera on 'the car' ... zoomed on 'car' (zoom x4.075)
```

The pipeline: **Qwen** (`docs/drone-ai.md`) turns the sentence into a compact command list; the list is decoded and
checked against a schema; a **safety gate** replays it on a predicted vehicle state and rejects the whole plan if
any step breaks a limit; the **executor** then sends MAVLink to the autopilot and HTTP to the camera API, waiting
for each step to really finish. The model never talks to the vehicle: everything it says goes through the gate.

```
sentence -> model -> command list -> validate -> safety gate -> executor -> MAVLink / camera API
              (qwen/)  (commands.py)       (safety.py)   (executor.py)
                                  \_____ every call is defined once, in the tool registry (ducale/tools/) _____/
agent.py yields an event for every step; __main__.py renders them, --log writes them, the terminal UI will draw them
```

## Run it on the Jetson

```
ssh nano-usb
ducale                           # finds the drone and camera by itself; the terminal UI; ~/drone-ai/bin/ducale, linked into ~/.local/bin
ducale --plain                   # the line-by-line prompt instead (also used when input is piped)
ducale --no-drone                # do not look for a drone (camera commands only)
ducale --dry-run                 # simulated vehicle and camera: prints the MAVLink and curl it would send
ducale --no-camera               # do not look for a camera: a plan with a camera call is refused
ducale --log session.jsonl       # also write every event as one JSON line (see "Events and the session log")
```

Use the launcher, not `python3 -m ducale` directly. On the Jetson it sets what is right there (on the laptop it adds no
defaults: the local Qwen and the PX4 SITL port):

| | launcher sets | plain `python3 -m ducale` would use |
|---|---|---|
| LLM | `http://127.0.0.1:8091` when **ducale.service** is running (the model was loaded at boot: `ducale` starts at once); otherwise nothing: `local`, with `DRONE_MODEL` = the folder named in `~/drone-ai/models/current` and `DUCALE_MODEL_PYTHON` = the VLM's python (it has torch; the helper process lives as long as ducale, and loading takes about 30 s) | `local`, in this python (needs torch) |
| vehicle (`DRONE_MAVLINK`) | `tcp:127.0.0.1:5760`, mavlink-router, **the real Pixhawk** | `udpin:0.0.0.0:14540`, PX4 SITL |
| camera (`DRONE_CAMERA_URL`) | not set: `http://127.0.0.1:8080` | same |

### ducale.service: the model is ready when you type `ducale`

Loading the Qwen model takes about 30 s on the Jetson (the board is short of memory), too long to wait at every start. `ducale.service`
(`platform/jetson/services/ducale/ducale.service`, `ducale/qwen/server.py`) loads it **once, at boot**, and serves it on
`http://127.0.0.1:8091` (`POST /llm`, `GET /llm/health`, local only). The launcher uses it whenever the service is active or still loading, so
the terminal opens with the model already there; if you type `ducale` in the first minutes after boot, the first prompt waits for it. In the one-process layout (`platform/jetson/boot/one-process.sh on`, docs/drone-ai.md) `ducale.service` is disabled and `drone-ai` serves the same endpoint: the launcher recognises it by `--qwen-models` in the drone-ai unit, and a `ducale` typed before the port is open waits for it (`DUCALE_LLM_WAIT`).

- **Boot order:** it starts after `drone-ai` and waits (at most 5 minutes) until the VLM has finished loading (`wait-for-vlm`), so the two
  big loads never overlap on this 7.6 GB board.
- **Memory:** about 1 GB is now taken all the time, not only while `ducale` runs (a second process, with its own CUDA context). Check
  `free -m` after boot; if the board swaps too much, the lean alternative is the one-process layout (`drone-ai --qwen-models`, one process, one CUDA
  context for both models, `docs/drone-ai.md`).
- **Install / update:** `scripts/deploy.sh qwen` (installs the unit and the server, restarts it: the model reloads, 30 s). It is part of the default
  `deploy.sh`. A new model run (`deploy.sh model`) copies the folder and writes `current` but restarts nothing: `sudo systemctl restart ducale`
  (or `deploy.sh qwen`) makes the service load it.
- **Look at it:** `systemctl status ducale`, `journalctl -u ducale -f` (it prints the load time and a warm-up), `curl -s 127.0.0.1:8091/llm/health`
  (`state` is `loading`, `ready` or `failed`). If it is down, `ducale` falls back to loading the model itself. Stop it with `sudo systemctl stop ducale`
  to free the memory; `disable` to not start it at boot.

### The real drone: which MAVLink address, and "drone connected but ducale says no drone"

The Pixhawk is wired to the Jetson (`/dev/ttyTHS1`, 921600 baud). `mavlink-router` (a service on the Jetson) reads it and offers it as a **TCP server on :5760** (any number of clients) and as UDP broadcast to the hotspot (QGC, port 14550). So:

| where `ducale` runs | address | how |
|---|---|---|
| on the Jetson | `tcp:127.0.0.1:5760` | the launcher sets it: just type `ducale` |
| on the laptop, USB link to the Jetson | `tcp:192.168.55.1:5760` | `ducale --connect tcp:192.168.55.1:5760` (or `DRONE_MAVLINK=...`) |
| on the laptop, PX4 SITL | `udpin:0.0.0.0:14540` | the default of a bare `ducale` on the laptop |

A bare `ducale` on the laptop only looks for the simulator, on purpose: it must never connect to the real vehicle by itself while you think you are in simulation.
Only one program should use the SITL's 14540; the Jetson's 5760 takes many clients.

`ducale` connects when it hears a **PX4 heartbeat** (autopilot 12; an ArduPilot or another GCS does not count), then asks for the position and attitude messages. **A vehicle with no GPS fix (indoors, on a desk) has no global position estimate, so it
streams no `GLOBAL_POSITION_INT`**: before 2026-11-22 `ducale` called that "no drone (looking)" and retried every few seconds. Now it connects (the position is unknown, not zero) and says "drone connected ... no GPS position yet: flight commands wait for a 3D fix": telemetry
questions work (battery, mode, attitude), and every flight command is refused with "no 3D GPS fix (fix type 0)" until the vehicle has a 3D fix. `GPS no GPS, 0 sats` in the status bar means the Pixhawk reports no GPS receiver at all (fix type 0), `no fix` that it has one and no satellites yet.

**Connect time**: about 1 s. `ducale` waits for the battery and the GPS state, and for the position only when the GPS reports a 3D fix (a vehicle without a fix will not send one); the wait is capped at 2 s (`settle`). It used to wait 10 s for a position that never came, then up to 3 s for `MIS_TAKEOFF_ALT`, which is now requested without waiting and picked up by `state()` when it arrives (2.5 m until then).
A failed connection attempt also used to leave its TCP connection and its GCS heartbeat thread behind, one more at every retry (53 clients and 50 heartbeats a second after 20 minutes): fixed, each failed attempt now closes what it opened.

To look at what an endpoint says, **sending nothing**: `.venv/bin/python tools/mavlink/peek.py [ADDRESS]` (default the Jetson over USB): who is on it (PX4? how many GCS clients?), armed, mode, GPS fix and satellites, attitude, battery, which streams, and whether a global position is there.
On the Jetson: `systemctl status mavlink-router`, `journalctl -u mavlink-router -n 20` (a line "Connection accepted" every few seconds with no "closed" is a client that keeps reconnecting), `ss -ltn | grep 5760`.

Install it with `scripts/deploy.sh ducale` (the package goes to `~/drone-ai/ducale/`, the launcher to
`~/drone-ai/bin/ducale`), then once on the Jetson `ln -s ~/drone-ai/bin/ducale ~/.local/bin/ducale`.

Deploy never deletes, so the first install of this layout leaves the earlier files behind; nothing uses them. Remove them
once, on the Jetson:

```
rm -f ~/.local/bin/drone_chat ~/drone-ai/drone_chat ~/drone-ai/{drone_chat,drone_exec,drone_link,drone_safety,drone_camera,schema}.py
```

In the terminal UI the window opens at once (about 0.3 s): the model loads in the background (a few seconds for the local Qwen: importing torch, then the weights), and a prompt typed before it is ready is told to wait. The plain prompt waits for everything before it starts.

A bare `ducale` looks for the PX4 (`--connect`, else `$DRONE_MAVLINK`, else UDP 14540) and for the camera API (`--camera`, else
`$DRONE_CAMERA_URL`, else localhost, the Jetson over USB and its hotspot), in parallel while the model loads. A PX4 heartbeat is
awaited for 2 s (`--connect-timeout`). Whatever is missing is shown in the header and looked for again every 3 s in the terminal UI,
so the simulator or the Jetson can be started after ducale; a drone silent for 5 s is given up and flight commands are refused
until it is back. Nothing is ever sent to what is found except the connection setup. The flags only override this.

**Auto and manual mode** (like Claude Code): the line under the prompt says which one is on, **Shift+Tab** switches. In *auto*
(the default) a plan that passes the safety gate runs at once. In *manual* every plan with a flight action (disarm, takeoff,
land, rtl, move, goto, altitude, turn; not hover or speed) stops after the plan is shown and asks `Run this plan?`: Enter or `y`
runs it, `n` or Esc cancels and nothing is sent. Camera and telemetry commands never ask. `ducale --manual` starts in manual
mode (on the plain prompt it asks `run it? [y/N]`).

In the prompt: `/quit` leaves. For telemetry ask ("what is the battery"), to hold say "hold". **Ctrl-C** during a flight step stops waiting and
puts the vehicle in hold. Up/down arrows recall earlier commands (`~/.ducale_history`).

From a laptop: `DRONE_CAMERA_URL=http://192.168.55.1:8080` for the camera, and for the model either
`--llm http://127.0.0.1:18091` through `ssh -L 18091:127.0.0.1:8091 nano-usb`, or `--llm local` (needs a GPU and
`--model`, or `DRONE_MODEL`, pointing at the merged model), or `--llm none` to type JSON by hand. `docs/testing.md` has
the two test setups (PX4 SITL without camera, the Jetson's camera and VLM without MAVLink).

## The terminal UI

`ducale` on a terminal opens a full-screen UI (`ducale/tui/app.py` for the app, `tui/turn.py` for one turn of the conversation, `tui/narration.py` for the sentences; built with the `textual` package). From the top:

```
 ducale  ·  udpin:0.0.0.0:14540, no camera
 you  take off then go forward 10 m
 ◇ understood · 523 ms  takeoff;mv 10 0 0
 ◇ plan  ✓ safety ok
     ✓ 1  take off (default altitude)   at 2.5 m
     ▸ 2  move forward 10 m
 ❯ tell the drone what to do
 battery 78% 15.8 V │ Hold · Flying │ GPS 3D, 14 sats │ alt 2.5 m │ zoom x3
```

- Every prompt is a turn: how it was understood (the model's command and its latency: a grey line while it runs, kept when the prompt is refused before a plan is made), the plan with each step's status
  (`○` waiting, `▸` running, `✓` done, `✗` failed) and its result, or the safety gate's reasons for rejecting it.
- The status bar shows the battery, then the flight mode and the status in words (`Position · Ready to fly`, `Hold · Flying`, `Orbit · Flying`, `Stabilized · Not ready`; `ducale/tui/status.py`), the GPS fix, the altitude, and with a camera the zoom
  (and `tracking ...` while it follows something). The heading and a working VLM are not shown; the VLM appears only when it is not working (`VLM loading`, `VLM failed`, ...). It updates while a step is running (every poll of the executor), and once a second when idle.
- **Esc or Ctrl-C holds the vehicle**: the running step stops waiting and the vehicle is put in hold, also when nothing
  is running. Ctrl-D on an empty line, or `/quit`, leaves; with text
  typed Ctrl-D deletes to the right as in a shell, and with a command running it does not leave (Esc holds first). Up and down walk through the history (`~/.ducale_history`). `/help` shows the hints of the header
  and **`/examples`** lists sentences to try, English only, by what they do (fly, telemetry, camera, ask, find, circle, chains: `take off to 15 meters`, `zoom on the car`, `describe the scene`, `look for the person`, `localize the car`, `orbit around the table`, `look for the person then orbit around it`...); all were checked against the current model.
- **The input stays open while a command runs** (like in Claude Code): what you type and submit is queued (`⏳ queued (1) land`) and runs, in order, as soon as the current command is done. `/help` and `/examples` answer at once. **Esc or Ctrl-C holds the vehicle and drops the queue** (a hold means stop: nothing typed ahead starts after it). While a plan waits for your OK in manual mode the box is locked so that `y`, `n` and Enter answer the question. A camera call (an HTTP request, up to
  tens of seconds for `zoomon`) cannot be interrupted midway; the stop applies to the next step that waits.
- The simulated link (`--dry-run`) does not print over the screen: its MAVLink messages appear under the step that sent
  them (`↳`).
- The agent runs in a worker thread, so the screen stays alive while the vehicle moves; the link is never read from two
  threads at once.

It needs the `textual` package: `requirements-dev.txt` on the laptop, `pip install --user textual` on the Jetson (Python
3.10). Without it, or when input is not a terminal, or with `--plain`, you get the plain prompt, and a missing package is
said once with the install hint. The plain prompt prints exactly what the UI shows, from the same events
(`tests/test_chat_golden.py` pins it); `--log FILE` works in both.

## Real vehicle: read this first

- **The MAVLink side was only ever run against PX4 SITL** (Gazebo, Baylands) and the offline simulator. It has
  never been connected to the real Pixhawk. The real controller may stream different messages than SITL's
  onboard port, and `ducale.devices.link.MavLink` waits for `GLOBAL_POSITION_INT`, `GPS_RAW_INT`, `SYS_STATUS`,
  `EXTENDED_SYS_STATE` and `HOME_POSITION` when it connects.
- First time: `--no-drone` to check the camera and model, then connect with **propellers off**, ask for
  the state (position, GPS fix, mode, battery) and only then send anything.
- **There is no confirmation step, by design.** "take off" takes off as soon as the plan passes the gate. The gate
  is software only: it does not see trees or buildings, and it does not replace the autopilot's failsafes or a pilot
  with the transmitter in hand.
- The link sends a GCS heartbeat (system id 255, like QGroundControl) because PX4 refuses to arm without one.
  Running it beside QGC on the same system id has not been tried.
- Do not start it against a simulator and a real link at once; and before connecting to SITL check that nothing
  else already listens on UDP 14540 (an early test attached to another running sim drone this way).

## Commands

The model writes one line, calls separated by `;`. Every call is one `Tool` in `ducale/tools/`; this table is generated
from them (`python3 scripts/gen_docs.py`) and a test fails if it is stale. Numbers in the compact text have up to 5 decimals, which for a
GPS coordinate is about 1 m.

<!-- tools:begin -->
| compact | call | effect |
|---|---|---|
| `disarm` | `disarm` | disarm the motors; refused in flight |
| `takeoff [A]` | `takeoff` | take off; no number: PX4's own `MIS_TAKEOFF_ALT`, read at connect (2.5 m by default) |
| `land` | `land` | land here |
| `rtl` | `rtl` | return to launch |
| `hover` | `hover` | hold position |
| `mv F R U` | `move_relative` | move relative to the vehicle, metres; forward, right and up in the body frame, e.g. `mv 10 0 0` |
| `goto LAT LON ALT` | `goto_gps` | go to a GPS position; `-` as the altitude keeps the current one |
| `orbit LAT LON` | `orbit` | circle around a GPS position, at the current altitude, starting from where the drone is; MAV_CMD_DO_ORBIT: the radius is the drone's distance from the centre (at least 3 m), so it is on the circle at once; same altitude; clockwise; nose to the centre. The step lasts for ONE full lap (the drone's positions are followed), then the drone holds its position; Esc during the lap stops it at once (holding) |
| `alt A` | `set_altitude` | go to altitude A, metres above home |
| `rot DEG / face DEG` | `rotate` | turn, relative or to an absolute heading; `rot`: positive is clockwise; `face`: 0 = north, 90 = east |
| `speed S` | `set_speed` | set the speed, m/s |
| `zoom N` | `zoom` | camera zoom level; 1 = the whole sensor; "zoom out" is `zoom 1`; the range is the camera API's, x1 to x6 |
| `look up / center / down` | `look` | move the camera crop to the top, the middle or the bottom of the frame, same zoom; Only the video crop moves (the drone does not): `up` puts it at the top edge of the sensor, `down` at the bottom edge, `center` in the middle, keeping the zoom and the horizontal position. At x1 the crop is the whole frame, so there is nothing to move. `look left` / `look right` are a turn of the drone (`rot`), not this |
| `zoomon TARGET` | `zoom_on` | find TARGET with the VLM and zoom on it; TARGET is an **English** noun phrase, always `the ...`; French prompts are no longer trained (v22 is English only). Nothing found: the camera view is not moved |
| `track TARGET` | `track` | find TARGET with the VLM, zoom on it, and keep the camera crop on it as it moves; TARGET is an **English** noun phrase, always `the ...` (French prompts are no longer trained). Follows the largest match with an OpenCV tracker until `untrack`, another camera command, or the object is lost. It moves the camera crop only, never the drone |
| `localize TARGET` | `localize` | find TARGET with the VLM and compute its GPS position (flat ground, camera tilted 20 degrees down); TARGET is an **English** noun phrase, always `the ...`. The position comes from the pixel where the object touches the ground (the middle of the bottom edge of its box), the camera's intrinsics and mount (`ducale/geo/camera_model.json`), the drone's GNSS position, height above home and attitude, assuming a flat ground at home's height. The camera does not move. Several matches: the nearest and up to four more, each with its distance, bearing and an uncertainty (about a metre or two close to the drone, more toward the horizon) |
| `circle TARGET` | `orbit_object` | find TARGET with the VLM, compute its GPS position, and orbit it for one lap; TARGET is an **English** noun phrase, always `the ...`. Encodes the current view (the whole field of view if it is not there), finds the object, computes its position on a flat ground like `localize` (camera 20 degrees down, drone height above home), then orbits around the nearest match: the radius is the drone's distance from it, same altitude, one lap, then it holds. Not found, or not placeable: nothing flies. `orbit LAT LON` is the same orbit around coordinates you give |
| `closer TARGET` | `closer` | find TARGET with the VLM, compute its GPS position, and fly half the way to it (half the distance, half the height); TARGET is an **English** noun phrase, always `the ...`. Finds the object and computes its position like `localize`, then flies to the point half way (half the horizontal distance), at half the height, turning to face the object. Limits: never lower than 5 m above home (a drone that is already lower keeps its height, it never climbs) and never nearer than 3 m to the object. Not found, not placeable, or already as close as allowed: nothing flies. The distance depends on the position estimate (flat ground, a metre or two of error) |
| `search TARGET` | `search` | look for TARGET in the whole field of view, turning right 90 degrees up to three times; turn the nose onto it, or turn back; TARGET is an **English** noun phrase, always `the ...`. Looks in the whole field of view (about 112 degrees wide); if the object is not there, turns right 90 degrees in place and looks again, four views in all (the whole circle). Stops as soon as it finds the object, then turns the nose onto it (a last step). Never found: turns back to the starting heading and the plan stops. The drone only turns, it never moves from its place. For a question ("is there a person?") use `vlm`; for a position, `localize` |
| `untrack` | `stop_track` | stop following the tracked object; Does nothing if nothing is being tracked. The camera stays where it is |
| `vlm QUESTION` | `ask_vlm` | ask the VLM a question about what the camera sees; QUESTION is **English** (the VLM is English only; French prompts are no longer trained); the answer is one short sentence about what the video stream shows right now (the current crop). Not for the drone's own state: that is `q` |
| `q WHAT` | `query` | ask the autopilot; WHAT is one of `gps`, `altitude`, `battery`, `speed`, `heading`, `flight_mode`, `home_distance`, `armed`, `time`; answered from telemetry (`time` is the clock of the machine ducale runs on, with the date and the day, and needs no vehicle) |
| `ask WHAT` | `clarify` | the model needs more: nothing is executed; WHAT is one of `distance`, `angle`, `altitude`, `speed`, `target`, `zoom`, `ambiguous` |
| `no scope / no safety` | `refuse` | refusal: out of scope, or asks to override a safety limit; nothing is executed |
<!-- tools:end -->

A `ask` or `no` anywhere in a list cancels the whole list: nothing runs.

Examples the model was checked on: `Go forward by 10m`, `avance de 5 metres`, `décolle`, `turn right 90 degrees`,
`zoom x2`, `zoom out`, `zoom sur les fleurs`, `take off then go forward 10m`, `hello 100m` (`no scope`),
`zoom in` (`ask zoom`, no level given).

## Safety gate (`ducale/safety.py`, rules in `ducale/tools/`)

All-or-nothing: the plan is replayed step by step on a predicted state (position, altitude, heading, armed, flying),
so "take off to 10 m then go forward 100 m" is judged on where each step would actually start. One violation
rejects everything and says which step. Each tool brings its own rule (its `check()`), the gate supplies the loop,
the limits and the predicted state; an unknown function is refused, not ignored.

| rule | default | flag |
|---|---|---|
| steps per plan | 5 | |
| speed | 0.5 to 12 m/s | |
| zoom | x1 to x6 (the camera API's range) | |
| zoom target | 1 to 100 characters, starting with a letter or digit, any case or accents (`USB`, `the Eiffel tower`); not `;`, `"`, `\` or control characters | |
| flight commands | need a 3D GPS fix and the right state (no move while landed, no takeoff while flying, no disarm in flight) | |
| camera commands | no GPS and no vehicle needed | |

Not covered: distance from home, altitude, size of a move, obstacles, terrain, no-fly zones, wind, battery margin.

## Executor (`ducale/executor.py`, `run()` of each tool)

Motion is a MAVLink `DO_REPOSITION` (lat/lon as int x 1e7, altitude AMSL, so every user altitude is converted from
"above home" with `home_amsl = alt_amsl - rel_alt`), then the executor waits until the vehicle is there and settled
(horizontal < 0.8 m, vertical < 0.5 m, ground speed and vertical speed < 0.4 m/s) or times out and stops the plan.
**Moves are translations: the heading is held.** `go right 20 m`, `go backward 20 m` and every other relative move (and an altitude change) send the drone's *current heading* as the yaw of the reposition command (`hold_yaw` in `ducale/tools/flight.py`, DO_REPOSITION param4, in radians from north, -pi to pi). Without it (yaw NaN) PX4 points the nose along the way it goes, so a move to the right turned the drone to face right. `goto` (a GPS position) still leaves the yaw to the autopilot. A turn is its own command (`rotate`).

Rotation waits for a heading within 5 degrees. Takeoff arms first when needed and waits for the altitude minus 0.5 m.
`land` and `hover` use PX4 modes; speed is `DO_CHANGE_SPEED`. A failed step stops the plan; later steps are skipped.

The camera steps call `ducale/devices/camera.py`: `POST /view {"zoom": 2}` (then wait for the 2 s animation). A real run shows what happened under each step, not the request; `--dry-run` prints the curl line (it is all a dry run has to show).

**`zoom on X` is a plan of three steps**, not one call, so every stage shows its own status, time and request:

```
✓ 1  grab and encode the current view   encoded in 1.8 s
✓ 2  detect 'the girl' in it            found 1 'girl'
✓ 3  zoom the camera on 'the girl'      zoomed on 'girl' (zoom x4.602)
```

`ducale` uses the camera API's parts: `/vlm/encode` of **what the video stream shows now** (`"source": "view"`: the streamed crop, scaled to 1280x720; a zoomed view gives the
VLM more detail), `/vlm/detect` on the encoded `image_id` (the boxes come back in 4K source pixels whatever was encoded), and `POST /view` on the first detection;
the box and view rule is in `ducale/geo/zoom.py` (a test keeps it equal to the vision API's). **If the target is not in the current view, the plan grows by two steps**
and looks in the whole field of view, without zooming out first (the camera moves once, straight to the object):

```
✓ 1  grab and encode the current view          encoded in 2.1 s
✓ 2  detect 'the beer' in it                   no 'beer' in the current view: looking in the whole field of view
✓ 3  look in the whole field of view           encoded in 1.9 s          (added)
✓ 4  detect 'the beer' in the whole view       found 1 'beer'            (added)
✓ 5  zoom the camera on 'the beer'             zoomed on 'beer' (zoom x6.000)
```

Not found in either: the plan stops at step 4 and the view is not moved. The `PlanChanged` event carries the added steps (`--log` records it).
It does **not** refine the position with a second
detection on a closer view (the API's one-call `POST /zoom_on`, removed on 2026-12-15, did so only with `"refine": true`): the first detection is used. `pick` is always `all` (the box
that encloses every match). Nothing found stops the plan at step 2 and the view is not moved. A tool declares such a split with
`Tool.stages` (`ducale/registry.py`): `zoom_on` is the only one.

### Orbit: `orbit around 37.411670, -121.998513`

`orbit LAT LON` circles a GPS position with the MAVLink command that was tried on PX4 SITL (`MAV_CMD_DO_ORBIT`, `COMMAND_INT`, frame global). Nothing to choose: **the radius is the drone's own distance from the centre** (at
least 3 m), so it is on the circle at once and starts turning without a detour; **same altitude** (the current one); **clockwise**; tangential speed **5 m/s** (lower only when the circle is too small for it: below a radius of 8.3 m it is `sqrt(3 x radius)`, 3 m/s at the 3 m minimum, so that the sideways acceleration stays within 3 m/s2); the **nose toward the centre**,
so the camera (20° down) looks at it all the way round.

```
> orbit around 37.411670, -121.998513
  model: orbit 37.411670 -121.998513
  plan: orbit around 37.411670, -121.998513
  [1/1] orbit around 37.411670, -121.998513 ... (running: the drone is circling)
        orbited 37.411670, -121.998513: 1 lap in 82 s (radius 65 m, 5.0 m/s clockwise, 11 m up, nose to the centre); holding position
```

**The step lasts for one full lap.** After sending the command it waits until the vehicle reports the orbit mode (position control, orbit sub-mode) and is within 3 m (or 30 %) of the radius, then follows the drone's positions
around the centre (`LapCounter` in `ducale/tools/flight.py`: the angle travelled, summed step by step, so north does not break it and a jitter backwards does not count twice) until the angle reaches a full turn (3° early: the poll can be a
step late). The step shows as running (spinner, time) all that while and is done only then; **the orbit is then ended by holding position** (`DO_SET_MODE` LOITER, the same as `hover`). So a lap of 65 m at 5 m/s is a step of about 80 s.
**Esc during the lap stops it at once** and holds the vehicle, like any step. If the drone does not circle (the lap is not done in 1.5 times its time plus 20 s) the step fails with "did not complete the lap" and the drone is held, not left orbiting.
`ORBIT_LAPS` (1) in the same file sets the number of laps; 0 would mean "go on until `hover` or Esc" (not reachable from a sentence yet). The gate wants the drone flying with a GPS fix, refuses invalid coordinates, and refuses a centre more than 1000 m away
(`MAX_ORBIT_RADIUS`: the radius is the distance, so a typo in the coordinates would be a circle of kilometres); the distance is measured from where the plan leaves the drone, so `forward 500 m` then `orbit ...` is judged from there. If the drone is over the centre it flies out to 3 m first. In a `--dry-run` nothing flies, so the lap is not waited for ("dry run: the 1 lap not flown, then hold").
In manual mode it asks before starting, like the other flight actions. Not set from the sentence for now: radius, speed, direction, number of laps (see the backlog).

### Orbit around an object: `orbit around the table`, `circle the person`, `fais le tour de la voiture`

The two tools that exist already, chained: `ducale` encodes the current view, finds the object (the whole field of view if it is not in the current one), **computes its GPS position** like `localize`, and **orbits around that position** like
`orbit LAT LON` (`orbit_object`, compact `circle the table`; the numbers form keeps `orbit`):

```
✓ 1  grab and encode the current view                 encoded in 1.9 s
✓ 2  detect 'the table' in it                         found 1 'table'
✓ 3  compute where 'the table' is on the ground       'table': 47.000163, 8.000084  (18.2 m away, bearing 011° N, ±2.1 m)
✓ 4  orbit around 'the table'                         orbited 47.000163, 8.000084: 1 lap in 23 s (radius 18 m, 5.0 m/s clockwise, 10 m up, nose to the centre); holding position
```

The radius is the drone's distance from the position found (at least 3 m), the altitude is kept, one lap at 5 m/s, then it holds (all as in the orbit section above). Several matches: the **nearest** is orbited (the third step says "nearest 'table'"). **Nothing flies until
the position is known**: not found, above the horizon, no GPS, a position more than 1000 m away (`MAX_ORBIT_RADIUS`, "the position is probably wrong"): the plan stops before step 4. The centre carries the uncertainty of `localize` (a metre or two near the drone,
more toward the horizon: the printed ±), so the circle is around where the object is *estimated* to be; the flat-ground assumptions of `localize` apply (the object stands on the ground at home's height). The pose is read when the picture is taken and the position is absolute, so
the drone moving during the VLM's seconds does not matter. In manual mode it asks before it starts (it flies). A tracking in progress goes on.

### Get closer: `get closer to the man`, `rapproche-toi de la voiture`, `approach the tree`

Fly **half the way** to an object (`closer`, compact `closer the man`). Like `circle the table`, `ducale` encodes the current view, finds the object (the whole field of view if it is not in the current one) and **computes its GPS position** like `localize`; the drone then **turns on the spot to face the object** (so that it is in front of the camera before anything moves), and the last step flies to the point
**half way** (half the horizontal distance), at **half the height**, keeping that heading:

```
✓ 1  grab and encode the current view                 encoded in 1.9 s
✓ 2  detect 'the man' in it                           found 1 'man'
✓ 3  compute where 'the man' is on the ground         'man': 47.000163, 8.000084  (30.2 m away, bearing 011° N, ±2.1 m)
✓ 4  turn to face 'the man'                           heading 011 deg (N), facing 'man'
✓ 5  get closer to 'the man'                          closer to 'the man': 30 m -> 15 m away, 20 m -> 10 m up, facing it
```

Limits, constants in `ducale/tools/flight.py` (`closer_target`): the drone **never goes lower than 5 m** above home (`CLOSER_MIN_HEIGHT`; a drone already lower keeps its height, it never climbs to get closer) and **never comes nearer than 3 m** to the object
(`CLOSER_MIN_STANDOFF`; one that is already nearer does not move sideways at all). When neither the distance nor the height can change by half a metre the step says "already as close as allowed" and nothing flies. Not found, above the horizon, no GPS, a position more than 100 m away
(`CLOSER_MAX_DISTANCE`, "probably wrong"; the orbit keeps its own 1000 m limit): nothing flies (and nothing turns: the checks come before the turn). An object within 3 m is not turned toward (a bearing from underneath it means nothing). The distance rests on the position estimate of `localize` (flat ground, a metre or two of error close to the drone, more toward the horizon): at 5 m from a person the error is a large part of the distance, which is why there is a stand-off.
It can be said again ("get closer" twice goes to a quarter). A bare "get closer" has no object: `ducale` asks for the target. It combines with the other commands: `get closer to the man then zoom on him`, `... then orbit around it`, `... then give me its GPS position`.
It needs the drone flying and asks first in manual mode (it flies). A tracking in progress goes on.

### Search: `look for the person`, `search for the car`, `cherche la voiture`

Look for an object **by turning**, not only in the picture (`search`, compact `search the person`). It looks in the **whole field of view** (about 112° wide, whatever the zoom); if the object is not there, the drone **turns right 90° in place** and looks
again; four views in all (0°, 90°, 180°, 270°: the whole circle, with about 20° of overlap). It **stops as soon as the object is found and then turns the nose onto it** (always: a last step, `turn right 20° to face 'person'`, by the angle the detection gave); if it never is, it **turns back to the starting heading** and the plan stops.
The drone never moves from its place, it only yaws (the same rotation as `rot 90`). The plan grows as it goes, like the whole-view fallback:

```
✓ 1  grab and encode the whole field of view    encoded in 1.9 s
✓ 2  detect 'the person' in it                  no 'person' in view 1 of 4: turning right 90° to look again
✓ 3  turn right 90°                             heading 90 deg
✓ 4  grab and encode the whole field of view    encoded in 1.9 s
✓ 5  detect 'the person' in it                  found 1 'person' 20° to the right of the nose, heading 90° (view 2 of 4): turning to face it
✓ 6  turn right 20° to face 'person'            heading 110 deg (E), facing 'person'
```

Never found: after the fourth view the plan adds "turn back to the starting heading", which fails with "'the person' was not found in the whole circle (4 views, 90 degrees apart): turned back to the starting heading, 0 degrees", and the steps after it in a chain are skipped.
A found object is reported with its direction relative to the nose (the box's centre, through the camera model) and the heading. A full miss takes about 30 s (four looks of about 2.5 s and three turns plus the one back). It needs the drone flying, asks first in manual mode (it turns the drone), and stops a tracking in progress.
It combines with the other commands: `look for the person then orbit around it` (`search the person;circle the person`: the orbit finds the person in the current view at once), `... then track it`, `... then zoom on it`, `... then give me its GPS position`. A question stays a question (`is there a person?` is `vlm`), and `find X and zoom on it` stays `zoomon`.
Not set from the sentence for now: the direction (always right), the angle (90°), the number of views (4): `SEARCH_TURN_DEG`, `SEARCH_VIEWS` in `ducale/tools/vision.py`.

### Tracking: `track the person`, `suis la voiture`, `untrack`

`track X` is two steps of the zoom plan (encode, detect), then a third that starts the tracker **and zooms on the object as its first move** (`ducale/onboard/tracker.py`; changed 2026-12-15, on the Jetson the old order took 6.6 s in "start tracking" with MIL, replaying the 4 s of frames recorded during the zoom):

```
✓ 1  grab and encode the current view    encoded in 1.9 s
✓ 2  detect 'the car' in it              found 2 'car', following the largest
✓ 3  start tracking 'the car' and zoom on it   following 'car' with mil on the camera's own frames (caught up on N pictures); zooming on it, and the camera crop now moves with it
```

**Where it runs (2026-12-14).** The tracker runs **inside the video service** (`video-rtsp.py`, class `OnboardTracker` in `ducale/onboard/tracker.py`), on the
pipeline's own frames: a third branch of the pipeline (valve closed, so no cost, until a `track` plan opens it) gives the whole field of view reduced to
960 x 540 (`TRACK_W`, `TRACK_H`), every frame the camera produces (20 a second), without a JPEG or an HTTP call, and the tracker moves the crop itself.
`ducale` only starts and stops it and hears what it says: `POST /track/prepare` (before the VLM looks: starts collecting the last 5 s of frames),
`POST /track/start {target, box, age_s, zoom, view, zoom_s}` (`zoom_s`: also zoom on it, as the first move, over that many seconds; the box is where the VLM saw the object `age_s` seconds ago; the tracker starts on the frame of
that moment and catches up), `POST /track/stop`, `GET /track?since=N` (state and events: `lost`, `error`). The video service finds ducale's code in
`$DUCALE_HOME` (default `/home/nano/drone-ai`) and OpenCV the way ducale does (`pylib`); without them `/track` answers 503 and the video is not
affected. A video service without `/track` (404) fails the `track` plan at step 1 with "redeploy it" (the older tracker that ran in ducale on `/snapshot` was removed).
Deploy: `./scripts/deploy.sh video ducale`. Not measured on the Jetson yet: the tracker's real frame rate (`GET /track` shows `fps`) and CPU.

How it works. The camera shows a window of the 3840 x 2160 frame; the tracker's frames are the **whole** field of view (960 x 540)
whatever the window is, so the object is always in that picture and the crop can chase it. An OpenCV tracker (CSRT; KCF or MIL when CSRT is
not in the build; `DUCALE_TRACKER=kcf` picks one) is initialised on the box the VLM found (the largest match) and runs on those frames; the crop
is sent after the object with `POST /view` (smoothed, with a dead zone of 4 % of the crop so it does not jitter, 0.4 s animations; the zoom
stays what step 3 chose). Three details:

- **The VLM is slow, the object moves.** Encode and detect take 2 to 3 s; by then the box is where the object *was*. A ring of frames is kept from
  before the encode request; the tracker starts on the one that matches the picture the VLM saw and runs through the later ones to catch up
  with now ("caught up on 14 pictures"). Step 4 therefore takes a moment.
- **Lost.** OpenCV trackers keep answering "found" when they drift onto the background, so the picture inside the box is also compared with
  the object's own (correlation); 12 misses in a row (about 1.5 s) ends the tracking with a note, and the camera stays where it is.
- **It moves the camera crop only, never the drone.**

It ends with `untrack` ("stop tracking", "arrête le suivi"), with any other camera command that moves the view (`zoom`, `zoom_on`, a new `track`),
when the object is lost, and when `ducale` closes. `ask_vlm` and the flight commands do not stop it. The status bar shows `tracking the car`,
and the terminal (or the plain prompt) says when it starts, stops or loses the object. Needs OpenCV for the Jetson's python3: `ducale` checks
before the VLM's seconds and says so. JetPack's OpenCV (4.8.0) has no CSRT or KCF, so tracking falls back to MIL (works, weaker). For CSRT put a contrib build next
to the install, where only `ducale` sees it (the drone-ai server and other programs keep the system OpenCV):
`pip3 install --target ~/drone-ai/pylib --no-deps opencv-contrib-python-headless` (`--no-deps`: use the system numpy). `ducale/onboard/tracker.py` imports from
`~/drone-ai/pylib` first when it holds `cv2` (or the folder named in `DUCALE_OPENCV`).

### Localize: `localize the person`, `what is the person GPS`, `donne la position GPS de la voiture`

Where is it, on the map? `ducale` finds the object like `zoom on` does (the current view first, then the whole field of view) and, instead of zooming, **computes its GPS position**
(`ducale/geo/geolocate.py`); the camera does not move, and a tracking in progress goes on:

```
✓ 1  grab and encode the current view                 encoded in 2.0 s
✓ 2  detect 'the person' in it                        found 1 'person'
✓ 3  compute where 'the person' is on the ground      'person': 47.000163, 8.000084  (18.2 m away, bearing 011° N, ±2.1 m)
        (pixel 1845,1259 looks 4° to the right of the nose and 29° below the horizon; drone heading 30°, roll +0.0°, pitch +0.0°)
        (flat ground at the height of home, drone 10.0 m up, camera tilted down 20°)
```

The line with the pixel is there to check an answer by eye: **which way the pixel looks relative to the nose** (right or left, how many degrees) and how far below the horizon, with the heading and attitude that were used. The bearing of the answer is the heading plus that
angle to the right; if it is not what you see in the image, one of them is wrong (the pose, or the camera model).

The chain: the pixel where the object touches the ground (the middle of the bottom edge of its box) -> a ray through the lens (the fisheye intrinsics of
`docs/calibration.md`, undone by Newton's method) -> the drone's frame (the camera looks **20° below the nose**: `mount` in `ducale/geo/camera_model.json`) -> north / east / down with the
autopilot's roll, pitch and heading (`ATTITUDE`) -> the intersection of the ray with the ground, `height / (down part of the ray)` along it, where the height is the height above home -> latitude and
longitude from the drone's GNSS position. The pose is read when the picture is taken, not when the VLM answers. Several matches: the nearest first, up to four more.

Which pixel: the object's **feet** (`"object_point": "bottom"` in `camera_model.json`), not the middle of its box: a ray through the middle of a 1.7 m person meets the ground plane about 1.7 m too
far (18 m away, 10 m up); `"center"` switches to the middle. To check the chain against the simulator or the vehicle without sending anything: `.venv/bin/python tools/geolocate/check_live.py` (reads the position and
attitude on UDP 14550, prints where the image centre and a few pixels meet the ground; tilt or turn the vehicle and watch).

Assumptions, which you should know when you read a number: **the ground is flat and at the height of the home point; the object stands on it** (a roof, a hill or a slope gives a wrong answer);
the camera is 20° down, as measured by hand (change `mount` in `camera_model.json` if it moves; yaw and roll offsets are there too); the camera's offset from the GNSS antenna is ignored. The uncertainty printed
is a rough estimate (1.5° on the camera's direction, 2° on its heading, 1.5 m of GNSS, summed in quadrature): about 1.5 to 3 m near the drone, growing fast toward the horizon, because a small angle
error there is many metres on the ground. A point less than 1.5° below the horizon is refused ("too far to place on a flat ground, or not on it"), and so is a drone lower than 0.5 m. Needs the drone flying with a GPS fix.

Questions about the image go to the VLM (Moondream2) with `POST /vlm/query {"question": "...", "source": "view"}` (the picture is **what the video stream shows right now**, the streamed crop, not the whole field of view: zoom in and the VLM sees more detail of what you see; ``zoom_on` and `track` encode the current view too), which the camera API on port 8080
already forwards to the vision API: "describe the scene", "what is the man doing?", "how many cars are there?" become
`vlm QUESTION` (`ask_vlm`; models up to v11 wrote `see QUESTION`, which is still read), and the step's result is the VLM's answer, one short sentence. The question is always English, like a
`zoomon` target (French prompts are no longer trained). It needs the camera API and the VLM, not the drone. For the
drone's own state ("what is my battery?") the model uses `q` instead. The VLM takes about 2 s to encode the frame, then answers.

## Events and the session log

`Agent.handle(line)` (`ducale/agent.py`) is a generator: it yields an event before and after every step, so a front end
shows progress as it happens. The events (`ducale/events.py`) are plain data: `Prompt`, `ModelOutput`, `Malformed`,
`NotExecuted`, `NoVehicle`, `Unsafe`, `Plan`, `StepStarted`, `StepFinished`, `StepFailed`, `Interrupted`, `Problem`
and `Notice`. `ducale/__main__.py` renders them as text; `--log FILE` appends them as JSON lines:

```
{"kind": "prompt", "text": "zoom sur les fleurs", "t": 1762512345.1}
{"kind": "model_output", "raw": "zoomon the flowers", "t": 1762512345.7}
{"kind": "plan", "steps": ["zoom camera on 'the flowers'"], "t": 1762512345.7}
{"kind": "step_started", "index": 1, "total": 1, "text": "zoom camera on 'the flowers'", "t": 1762512345.7}
{"kind": "step_finished", "index": 1, "total": 1, "result": "found 2 'flowers', zoomed (zoom x4.075)\n      $ curl ...", "t": 1762512352.4}
```

The log is for replaying a session in a test and for collecting the phrasings you really type.

## Adding a tool

1. Write one `Tool(...)` in the right file of `ducale/tools/` and `register` it: its arguments, how the model writes it
   (a builder from `ducale/tools/compact.py`), its `check()` for the safety gate, its plan text, its `run()`, one or two
   examples and a note.
2. `python3 scripts/gen_docs.py` regenerates the table above. `tests/test_registry.py` already checks every tool it finds: complete
   definition, `run()` arguments matching the declared ones, unique verbs, examples that decode, validate and encode
   back unchanged, in-flight tools refused on the ground.
3. The model does not know the new tool until it is trained on it: add templates to `models/generate_dataset.py` and
   retrain (`docs/llm-training.md`). The registry does not yet generate the training data.

## Tests

```
python3 -m unittest tests.test_ducale_core tests.test_registry tests.test_agent tests.test_chat_golden   # no hardware
```

`test_ducale_core` runs the language, the gate and the executor against `DryRunLink` and `DryRunCamera` (a simulated
vehicle that teleports to each target); `test_registry` checks every tool; `test_agent` checks the event stream and the
log; `test_chat_golden` pins what the user sees, line by line, for 15 scenarios (regenerate on purpose with
`UPDATE_GOLDEN=1`). To try the real MAVLink code, run PX4 SITL with Gazebo (`PX4_GZ_WORLD=baylands make px4_sitl
gz_x500` in PX4-Autopilot) and `ducale --connect udpin:0.0.0.0:14540`.

## Limits

- The model is small. On held-out phrasings the whole command is right about 87% of the time (`docs/llm-training.md`);
  the gate stops dangerous values, not a wrong but plausible one such as a different direction.
- French input is a guess for v22 (English only): a French noun can be mistranslated for `zoomon` (it was seen turning "cerf", a deer, into a
  fox). The plan line shows the English target as it runs; there is no confirmation to catch it first.
- Flight commands were not rehearsed with the real vehicle; see above.
