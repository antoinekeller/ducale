# drone_chat: talk to the drone and its camera

`drone_chat` takes a sentence in English or French and runs it:

```
> zoom sur les fleurs
  model: zoomon the flowers
  plan: zoom camera on 'the flowers'
  [1/1] zoom camera on 'the flowers' ... found 2 'flowers', zoomed (zoom x4.075)
      $ curl -X POST http://127.0.0.1:8080/zoom_on -d '{"target":"the flowers","pick":"all"}'
```

The pipeline: **Qwen** (`docs/drone-ai.md`) turns the sentence into a compact command list; the list is decoded and
checked against a schema; a **safety gate** replays it on a predicted vehicle state and rejects the whole plan if
any step breaks a limit; the **executor** then sends MAVLink to the autopilot and HTTP to the camera API, waiting
for each step to really finish. The model never talks to the vehicle: everything it says goes through the gate.

## Run it on the Jetson

```
ssh nano-usb
drone_chat                       # ~/drone-ai/drone_chat, linked into ~/.local/bin
drone_chat --no-drone            # camera commands only, no flight controller needed
drone_chat --dry-run             # simulated vehicle and camera: prints the MAVLink and curl it would send
```

Use the launcher, not `python3 drone_chat.py`. It sets what is right on the Jetson:

| | launcher sets | plain `python3 drone_chat.py` would use |
|---|---|---|
| LLM (`DRONE_LLM`) | `http://127.0.0.1:8091` (the model server) | `local`: loads a second Qwen into the board's memory |
| vehicle (`DRONE_MAVLINK`) | `tcp:127.0.0.1:5760`, mavlink-router, **the real Pixhawk** | `udpin:0.0.0.0:14540`, PX4 SITL |
| camera (`DRONE_CAMERA_URL`) | not set: `http://127.0.0.1:8080` | same |

Install it with `scripts/deploy.sh chat`, then once on the Jetson `ln -s ~/drone-ai/drone_chat ~/.local/bin/drone_chat`.
If no PX4 heartbeat arrives within 20 s it carries on in camera-only mode instead of failing.

In the prompt: `/state` (telemetry), `/hold` (hold position), `/quit`. **Ctrl-C** during a flight step stops waiting and
puts the vehicle in hold. Up/down arrows recall earlier commands (`~/.drone_exec_history`).

From a laptop: `DRONE_CAMERA_URL=http://192.168.55.1:8080` for the camera, and for the model either
`--llm http://127.0.0.1:18091` through `ssh -L 18091:127.0.0.1:8091 nano-usb`, or `--llm local` (needs a GPU and
`--model` pointing at the merged model), or `--llm none` to type JSON by hand.

## Real vehicle: read this first

- **The MAVLink side was only ever run against PX4 SITL** (Gazebo, Baylands) and the offline simulator. It has
  never been connected to the real Pixhawk. The real controller may stream different messages than SITL's
  onboard port, and `drone_link.MavLink` waits for `GLOBAL_POSITION_INT`, `GPS_RAW_INT`, `SYS_STATUS`,
  `EXTENDED_SYS_STATE` and `HOME_POSITION` when it connects.
- First time: `--no-drone` to check the camera and model, then connect with **propellers off**, look at `/state`
  (position, GPS fix, mode, battery) and only then send anything.
- **There is no confirmation step, by design.** "take off" takes off as soon as the plan passes the gate. The gate
  is software only: it does not see trees or buildings, and it does not replace the autopilot's failsafes or a pilot
  with the transmitter in hand.
- The link sends a GCS heartbeat (system id 255, like QGroundControl) because PX4 refuses to arm without one.
  Running it beside QGC on the same system id has not been tried.
- Do not start it against a simulator and a real link at once; and before connecting to SITL check that nothing
  else already listens on UDP 14540 (an early test attached to another running sim drone this way).

## Commands

The model writes one line, calls separated by `;`. `ducale/language.py` is the single definition (encoder, strict decoder,
validator); the table is what each call does.

| compact | call | effect |
|---|---|---|
| `arm` `disarm` | arm / disarm | `disarm` is refused in flight |
| `takeoff` / `takeoff 15` | take off | no number: PX4's own `MIS_TAKEOFF_ALT` (read at connect; 2.5 m by default) |
| `land` `rtl` `hover` | land, return to launch, hold position | |
| `mv F R U` | move relative, metres | forward / right / up in the body frame, e.g. `mv 10 0 0` |
| `goto LAT LON ALT` | go to GPS position | `-` as altitude keeps the current one |
| `alt A` | go to altitude A | metres above home |
| `rot DEG` / `face DEG` | turn relative / absolute heading | `rot`: positive is clockwise; `face`: 0 = north, 90 = east |
| `speed S` | set speed, m/s | |
| `q WHAT` | ask the autopilot | `gps altitude battery speed heading flight_mode home_distance armed`; answered from telemetry, never by the model |
| `zoom N` | camera zoom level | 1 = whole sensor; "zoom out" is `zoom 1` |
| `zoomon TARGET` | find TARGET with the VLM and zoom on it | target is an **English** noun phrase, always `the ...`; French prompts are translated by the model |
| `ask WHAT` | the model needs more: `distance angle altitude speed target zoom ambiguous` | nothing is executed |
| `no scope` / `no safety` | refusal: out of scope / asks to override a safety limit | nothing is executed |

A `ask` or `no` anywhere in a list cancels the whole list: nothing runs.

Examples the model was checked on: `Go forward by 10m`, `avance de 5 metres`, `décolle`, `turn right 90 degrees`,
`zoom x2`, `zoom out`, `zoom sur les fleurs`, `take off then go forward 10m`, `hello 100m` (`no scope`),
`zoom in` (`ask zoom`, no level given).

## Safety gate (`drone_safety.py`)

All-or-nothing: the plan is replayed step by step on a predicted state (position, altitude, heading, armed, flying),
so "take off to 10 m then go forward 100 m" is judged on where each step would actually start. One violation
rejects everything and says which step.

| rule | default | flag |
|---|---|---|
| steps per plan | 5 | |
| one move, per axis group | 50 m | `--max-move` |
| distance from home | 150 m | `--geofence` |
| altitude for in-flight commands | 2 to 120 m | `--max-alt` |
| speed | 0.5 to 12 m/s | |
| zoom | x1 to x6 (the camera API's range) | |
| zoom target | 1 to 100 characters: lowercase letters, digits, space, `'` and `-` (so no accents: it must be English) | |
| flight commands | need a 3D GPS fix and the right state (no move while landed, no takeoff while flying, no disarm in flight) | |
| camera commands | no GPS and no vehicle needed | |

Not covered: obstacles, terrain, no-fly zones, wind, battery margin.

## Executor (`drone_exec.py`)

Motion is a MAVLink `DO_REPOSITION` (lat/lon as int x 1e7, altitude AMSL, so every user altitude is converted from
"above home" with `home_amsl = alt_amsl - rel_alt`), then the executor waits until the vehicle is there and settled
(horizontal < 0.8 m, vertical < 0.5 m, ground speed and vertical speed < 0.4 m/s) or times out and stops the plan.
Rotation waits for a heading within 5 degrees. Takeoff arms first when needed and waits for the altitude minus 0.5 m.
`land` and `hover` use PX4 modes; speed is `DO_CHANGE_SPEED`. A failed step stops the plan; later steps are skipped.

The camera steps call `drone_camera.py`: `POST /view {"zoom": 2}` (then wait for the 2 s animation) and
`POST /zoom_on {"target": "the shoes", "pick": "all"}`. The curl line is printed under each step. `pick` is always
`all`; the API also takes `largest`, `first` or an index.

## Tests

```
python3 -m unittest tests.test_drone_chat      # 14 tests, no hardware
```

They run the command language, the gate and the executor against `DryRunLink` and `DryRunCamera`, a simulated
vehicle that teleports to each target. To try the real MAVLink code, run PX4 SITL with Gazebo
(`PX4_GZ_WORLD=baylands make px4_sitl gz_x500` in PX4-Autopilot) and `drone_chat --connect udpin:0.0.0.0:14540`.

## Limits

- The model is small. On held-out phrasings the whole command is right about 87% of the time (`docs/llm-training.md`);
  the gate stops dangerous values, not a wrong but plausible one such as a different direction.
- French nouns the model has not been trained on can be mistranslated for `zoomon` (it was seen turning "cerf", a deer, into a
  fox). The plan line shows the English target as it runs; there is no confirmation to catch it first.
- Flight commands were not rehearsed with the real vehicle; see above.
