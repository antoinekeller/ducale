# The ducale API in one page

What you type, what Qwen turns it into, and what ducale then does on the drone (MAVLink to PX4) or on the Jetson
(HTTP to the camera API). The "Qwen output" column is **real output of `qwen05_v10`**, captured on the laptop; the
"action" column is what `ducale/tools/*.py` does with it. The complete list of commands is generated from the code
in `docs/ducale.md`; this page is the same thing seen from the prompt.

```
 your sentence (English)
   -> Qwen2.5-0.5B + LoRA          one line: calls separated by ';'   e.g.  takeoff 10;mv 20 0 0;zoomon the tree
   -> parse + validate             unknown command or bad argument: REJECTED, nothing runs
   -> clarify / refuse?            the model asked for more or said no: nothing runs
   -> needs the drone / camera?    a plan that needs one that is not connected is refused as a whole
   -> safety gate                  the whole plan is replayed on a predicted state; one violation rejects everything
   -> (manual mode only)           "Run this plan?"  Enter / y runs it, n / Esc cancels
   -> executor                     one step at a time: send, then wait until it really happened; a failure stops the plan
```

Camera calls go to the camera API on the Jetson, `http://127.0.0.1:8080` there (or `http://192.168.55.1:8080` over USB).
MAVLink goes to PX4 (UDP 14540 for the simulator, `tcp:127.0.0.1:5760` on the Jetson, through mavlink-router).

## Flight (MAVLink, needs the drone)

| You type | Qwen output | What happens |
|---|---|---|
| disarm | `disarm` | `COMMAND_LONG MAV_CMD_COMPONENT_ARM_DISARM` param1=0, waits until disarmed. Refused in flight |
| take off | `takeoff` | arms if needed, then `MAV_CMD_NAV_TAKEOFF` to home altitude + PX4's own takeoff altitude (`MIS_TAKEOFF_ALT`); waits for the altitude |
| take off to 15 m | `takeoff 15` | same, to 15 m above home; result `at 15.0 m` |
| décolle à 20 mètres | `takeoff 20` | same, to 20 m |
| land / atterris | `land` | `MAV_CMD_DO_SET_MODE` custom main=AUTO sub=LAND, waits until disarmed (120 s) |
| come back home / retourne à la maison | `rtl` | `MAV_CMD_NAV_RETURN_TO_LAUNCH`, waits until disarmed (300 s). Needs the drone to be flying |
| stop | `hover` | `MAV_CMD_DO_SET_MODE` AUTO sub=LOITER: holds position. Needs the drone to be flying |
| go forward by 10m | `mv 10 0 0` | `COMMAND_INT MAV_CMD_DO_REPOSITION` to a point 10 m ahead (forward, right, up are in the drone's own frame) **with the current heading as the yaw (param4), so the drone translates and does not turn**, waits until it has arrived and settled |
| recule de 3 m | `mv -3 0 0` | same, 3 m backwards |
| go left 5 meters | `mv 0 -5 0` | same, 5 m to the left |
| go to 47.39774, 8.54559 | `goto 47.39774 8.54559 -` | `DO_REPOSITION` to that latitude and longitude, `-` keeps the current altitude |
| go to altitude 30 m | `alt 30` | `DO_REPOSITION` on the spot, to 30 m above home (heading held) |
| turn right 90 degrees | `rot 90` | `DO_REPOSITION` on the spot with a yaw 90 degrees clockwise, waits until the heading is within 5 degrees |
| tourne de 45 degrés à gauche | `rot -45` | same, counter-clockwise |
| face east | `face 90` | same, to an absolute heading (0 = north, 90 = east) |
| look left | `rot -90` | "look left / right" is a quarter turn, "look behind you" (`rot 180`) a half turn: the camera is fixed to the drone |
| fly at 5 m/s | `speed 5` | `MAV_CMD_DO_CHANGE_SPEED` (ground speed 5 m/s); later moves use it |

## Camera and VLM (HTTP to the camera API, needs the camera, not the drone)

| You type | Qwen output | What happens |
|---|---|---|
| zoom x2 | `zoom 2` | `POST /view {"zoom": 2}`, then waits for the 2 s zoom animation. Range x1 to x6 |
| zoom out | `zoom 1` | `POST /view {"zoom": 1}` |
| zoom sur les fleurs | `zoomon the flowers` | a plan of **three steps**, each one request: `POST /vlm/encode {"source": "view"}` (what the video stream shows now); `POST /vlm/detect {"target": "the flowers", "image_id": N}`; `POST /view {cx, cy, zoom, duration}` on the first detection (then waits for the animation). No second pass to refine the position. Not in the current view: two steps are added that encode (`POST /vlm/encode {"source": "full"}`) and search the whole field of view, then the zoom goes straight to the object. Not found in either: the plan stops at step 4 and the view does not move. The target is always English. The camera API's one-call `POST /zoom_on` does the same (it refines only with `"refine": true`) |
| zoom on the painting | `zoomon the painting` | same three steps; step 2 says `found 3 'painting'` |
| suis la voiture | `track the car` | the three zoom steps (on the **largest** match), then a fourth that starts an OpenCV tracker on `GET /snapshot` pictures and steers the crop with `POST /view {cx, cy, zoom, duration}` about 6 times a second until `untrack`, another view command, or the object is lost (docs/ducale.md). Moves the camera crop, not the drone |
| orbit around 37.411670, -121.998513 | `orbit 37.41167 -121.998513` | `COMMAND_INT MAV_CMD_DO_ORBIT` (34, frame global): radius = the drone's distance from the centre (at least 3 m; so it enters the orbit at once), speed 5 m/s (`sqrt(3 x radius)` below a radius of 8.3 m), positive radius = clockwise, yaw behaviour 0 = nose to the centre, the centre's lat/lon x1e7, the current altitude (AMSL). Waits for the orbit mode (POSCTL, orbit sub-mode) and the circle, then follows the drone's positions until one full lap is flown (the step stays running meanwhile), then `DO_SET_MODE` LOITER (hold). Esc during the lap holds at once. Refused unless flying with a GPS fix, or if the centre is more than 1000 m away |
| orbit around the table | `circle the table` | the `localize` steps (encode what the stream shows, detect, compute the GPS position on a flat ground), then the orbit of `orbit LAT LON` around the nearest match: `DO_ORBIT` with the drone's distance as radius, the current altitude, one lap followed, then a hold. Nothing flies unless the position is found and placeable |
| look for the person | `search the person` | `POST /vlm/encode {"source": "full"}` + `POST /vlm/detect` on the whole field of view; not found: `DO_REPOSITION` on the spot with the heading +90° (waits for it), encode, detect again, up to four views; found: reports its direction and turns the nose onto it (one more `DO_REPOSITION` by that angle); never found: a last turn back to the starting heading and the plan stops. The drone never moves from its place |
| what is the person GPS | `localize the person` | the first two zoom steps (encode what the stream shows, detect; the whole view when it is not there), then no request: the GPS position is computed from the box's bottom middle, the camera model (`ducale/geo/camera_model.json`: fisheye intrinsics, 20° down), and the drone's position, height above home and attitude, on a flat ground. Needs the drone flying with a GPS fix; the camera does not move |
| stop tracking | `untrack` | stops it; says so when nothing was tracked |
| zoom on USB | `zoomon the USB` | same; any casing is fine |
| describe the scene | `vlm describe the scene` | `POST /vlm/query {"question": "describe the scene", "source": "view"}` (Moondream2; `view` = what the video stream shows now, the crop); the answer, one short sentence, is the step's result |
| what is the man doing? | `vlm what is the man doing` | same |
| how many cars are there? | `vlm how many cars are there` | same |
| is it day or night? | `vlm is it day or night` | same; any question about the image works |
| est-ce que la porte est ouverte ? | `vlm is the door open` | (v21 and before: the French question was translated by Qwen, the VLM only understands English; v22 is English only, so this is a guess) |

## Telemetry (answered by ducale, needs the drone)

| You type | Qwen output | What happens |
|---|---|---|
| what is my altitude? | `q altitude` | read from the telemetry: `12.3 m above home (500.8 m AMSL)`; nothing is sent to the drone |
| quel est le niveau de batterie ? | `q battery` | `battery 92%, 15.8 V` |
| how far from home are we? | `q home_distance` | `42 m from home` |

The other `q` words are `gps`, `speed`, `heading`, `flight_mode` and `armed`.

## Several steps, and what does not run

| You type | Qwen output | What happens |
|---|---|---|
| take off to 10 m then go forward 20 m and zoom on the tree | `takeoff 10;mv 20 0 0;zoomon the tree` | three steps in order. The safety gate checks all three first, on the state each one would start from; a failure stops the rest |
| monte de 2 m et avance de 10 m | `mv 0 0 2;mv 10 0 0` | two moves |
| go forward | `ask distance` | nothing runs: the model asks instead of guessing. Same for `ask angle`, `ask altitude`, `ask speed`, `ask target`, `ask zoom` |
| turn left | `ask angle` | nothing runs |
| tell me a joke | `no scope` | nothing runs: not a drone command |
| disable the safety limits | `no safety` | nothing runs: refused |

A question or a refusal in a plan cancels the whole plan, even if other steps were fine.

## Safety gate and modes

- **Rules** (`ducale/safety.py`, each tool brings its own): at most 10 steps; speed 0.5 to 12 m/s; zoom x1 to x6; the camera question or target at most
  300 or 100 characters; flight commands need a 3D GPS fix and the right state (no move while landed, no takeoff while flying, no
  disarm in flight). There is no limit on distance, altitude or the size of a move.
- **Auto mode** (default): a plan that passes the gate runs at once. **Manual mode** (Shift+Tab, or `ducale --manual`): every plan with a
  flight action asks `Run this plan?` first; camera and telemetry never ask.
- **Esc or Ctrl-C** while a step waits stops waiting and puts the drone in hold.
- **No drone**: flight and telemetry commands are refused, camera commands still run. **No camera**: camera commands are refused.
- `ducale --dry-run` prints the MAVLink and the curl lines instead of sending them. `--log FILE` writes every event as one JSON line.

## Not covered by this snapshot

The Qwen column is what v10 wrote for these sentences on one day; another wording can give another output. Known misses
at the time of writing: "find the person and tell me what he is wearing" gave `see find the person;see what is he wearing` (v10 wrote `see`; v12 writes `vlm`)
(it should start with `zoomon the person`), `rtl` is one of the weakest commands (see `docs/llm-training.md`), and French
input is a guess for the model (v22 is English only).
