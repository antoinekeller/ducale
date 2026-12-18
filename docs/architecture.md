# Architecture and plan

## What this project is

**ducale** is a prompt menu for the drone: you type a sentence in English and it asks the autopilot or the
camera. Qwen turns the sentence into a command, a deterministic safety gate checks it, and an executor runs it
(`docs/ducale.md`). The VLM (moondream2, int8) answers questions about the camera view and finds things to zoom on
(`docs/drone-ai.md`). Everything runs on the drone's Jetson in the end.

## Machines

```
laptop  (develop, simulate, git)    thor  (train)              Jetson  (deployment target)
  ducale/  agent, safety, TUI        models/  data, LoRA, eval   model server: Qwen + moondream int8
  PX4 SITL + Gazebo (yours)  runs/    trained models     ducale on the drone, video, vision API
  this repo  ──── scripts/thor.sh ──►  ──── copy model ────────►   mavlink-router ── Pixhawk
                  ─────────────────── scripts/deploy.sh ────────►
```

- The **laptop** holds the only copy of the code that matters. It can run Qwen on its GPU (about 80 ms a command), but
  4 GB is tight for the VLM next to it.
- **thor** trains and can host both models for development.
- The **Jetson** is the deployment target and is never edited by hand: `scripts/deploy.sh` ships files from the
  repo and keeps backups.
- **The agent needs a model and the VLM API.** The model is served by `ducale.service` on the Jetson (loaded once at boot, HTTP on 127.0.0.1:8091), or
  loaded by ducale itself when it starts (in its own process on the Jetson without the service, in-process on the laptop, on thor over ssh); the VLM is the Jetson's service. The same code
  runs against the laptop, thor or the Jetson.

## Repository layout

```
ducale/        the product: tool registry, command language, safety gate, executor, agent and events, CLI.
               Subpackages: `devices/` (the MAVLink link and the camera client), `geo/` (pure maths: geometry, geolocation, zoom), `qwen/` (the command model: backends, local model, CUDA graph, model service),
               `onboard/` (what the video service runs on the Jetson: the tracker, the recording), `tui/` (the terminal UI)
models/        the drone-command model: dataset generator, LoRA training, evaluation, frozen test set (runs on thor)
platform/jetson/   everything deployed on the Jetson: services, network, tools; its own README
scripts/       deploy.sh and manifest.sh (laptop to Jetson), thor.sh (laptop to thor)
tests/  docs/
```

`ducale/language.py` is the command language shared by the trainer and the runtime, so it lives with the product and
is deployed from there. `scripts/manifest.sh` is the single list of repo file to Jetson path;
`tests/test_repo.py` keeps it consistent with the tree.

## Rules that keep development easy

1. **One definition of the tools** (`ducale/tools/`): a call's arguments, how the model writes it, its safety rule, its
   plan text and its handler live in one `Tool`. The validator, the compact format, the safety gate, the executor and the
   command table of `docs/ducale.md` are engines over the registry, and `tests/test_registry.py` checks every tool.
   Still by hand: the training data (`models/generate_dataset.py`), until it is generated from the registry too.
2. **Test modes instead of branches**: the same code runs against PX4 SITL on the laptop (`--no-camera`, no VLM), against
   the connected Jetson's camera and VLM (`--no-drone`, no MAVLink), or against both (flight, or the Pixhawk on the bench).
   Only URLs and the vehicle connection change; `docs/testing.md` has the commands.
3. **Models are versioned artifacts with a gate**: a model is deployed only after it is scored on the frozen test set
   (`models/eval/frozen/`). Trained models are not in git; `scripts/thor.sh` moves them.
4. **Every session can be logged** (`ducale --log FILE`: one JSON line per event). A logged session can be replayed in a
   test (phase 3), and the phrasings you really type feed the next training run.
5. **Safety stays deterministic and outside the model.**

## ducale, the interface

A **TUI** (a full-screen terminal application, like Claude Code; built, see `docs/ducale.md`): a conversation stream, a prompt with history,
and a live status bar (battery, GPS fix, altitude, mode, zoom, VLM state). It runs over `ssh nano-usb` on the drone and
on the laptop against the simulator. Each turn shows how the prompt became a call:

```
 you   zoom on the car
 ◇ understood  zoomon the car                    (qwen 0.5B, 0.5 s)
 ◇ plan        1 camera.zoom_on                  ✓ safety ok
   ▸ 1 zoom_on 'the car' … found 1, zoom x4.1 ✓
 battery 78% │ Hold · Flying │ GPS 3D, 14 sats │ alt 12 m │ zoom x4.1
```

The agent already yields every step as an event (`ducale/events.py`) and the plain CLI only renders them; the TUI is a
second renderer of the same stream. Hold stays on Esc and Ctrl-C at all times. Confirmations are a per-tool policy; the default is none.

Tools: telemetry (battery, GPS, altitude, speed, heading, mode, home distance, armed), flight (takeoff, land, goto,
move, rotate, rtl, hover, speed), camera zoom, and the VLM. To add: camera pan and look, VLM question and detect.

**There is no planner model, by decision.** A request with a condition is a short fixed sequence of tools in which a
step that fails stops the rest. "Find a person and zoom on it" is the reference case:

- one `zoomon the person` call: the vision service looks for the person on the full-field snapshot and, if there is
  none, answers 404 and **the view is not moved**; if there is one, it zooms on it;
- `ducale` stops a plan at the first failing step, so a separate `find` step in front of the zoom would give the
  same behaviour, plus the answer shown.

## Roadmap

| phase | content | done when |
|---|---|---|
| 0 | this layout, thor script, frozen test set | the tests pass; deploy mapping unchanged (**done**) |
| 1 | tool registry and event stream; the chat client becomes the `ducale` core library | all tests still green, behaviour unchanged (**done**) |
| 2 | two test modes, run by hand: PX4 SITL on the laptop without camera (`--no-camera`), the Jetson's camera and VLM without MAVLink (`--no-drone`) | `docs/testing.md` (**done**; not yet exercised against the real simulator or Jetson) |
| 3 | the terminal UI: `ducale` opens it, a conversation of turns, a live status bar, Esc to hold | `tests/test_tui.py` and a run on a real terminal (**v0 built**; not yet used on a real vehicle or the Jetson) |
| 4 | camera pan and look, VLM question and detect tools, natural-language answers | the whole feature list demonstrated |
| 5 | retrain on logged phrasings, fix the `arm` and `rtl` gaps, deploy gate on the frozen set | a measured gain on `test_v1` |
| later | real-Pixhawk bench test with props off (check mavlink-router, key PX4 parameters), endpoint authentication, web view | |

### Phase 1, what was done and how it was checked

The chat client became the `ducale` Python package: a tool registry (17 tools, one definition each), generic engines for the
language, the safety gate and the executor, an event stream with a plain-text renderer and a JSON-lines log, and the
model backends. The behaviour did not change: 15 golden transcripts (including 3 end-to-end REPL runs) pass byte for
byte, and a one-off differential run compared the old hand-written modules with the new ones on 60,000 random inputs per
section (validator, encoder and decoder with their error messages, safety gate with random states and limits, plan
text, executor results and vehicle state) with no mismatch. The only intended difference: `ask` and `no` calls no longer
demand a GPS fix; they never reach the gate. Not yet run on the Jetson: the new package layout needs `scripts/deploy.sh
chat` once the drone is on.

## Decisions so far

- One monorepo named ducale; no remote for now.
- Qwen and the VLM end up on the Jetson; the laptop or thor can serve them during development.
- A TUI first; a web view only if a live video overlay is wanted later.
- No larger planner model.
- The real-vehicle bench test waits until the drone is on; the MAVLink code has only run against SITL.
- Latency is not a priority for now.
- Testing: the user starts PX4 and Gazebo and runs `ducale` by hand; no fake camera API, no scripted flight tests, no Makefile.
  Two modes: laptop SITL without VLM, and the Jetson's camera and VLM without MAVLink.
- The goal: type `ducale` and get the terminal UI.
