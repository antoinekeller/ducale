# Architecture and plan

## What this project is

**ducale** is a prompt menu for the drone: you type a sentence, English or French, and it asks the autopilot or the
camera. Qwen turns the sentence into a command, a deterministic safety gate checks it, and an executor runs it
(`docs/drone-chat.md`). The VLM (moondream2, int8) answers questions about the camera view and finds things to zoom on
(`docs/drone-ai.md`). Everything runs on the drone's Jetson in the end.

## Machines

```
laptop  (develop, simulate, git)    thor  (train)              Jetson  (deployment target)
  ducale/  agent, safety, TUI        models/  data, LoRA, eval   model server: Qwen + moondream int8
  sim/     PX4 SITL + Gazebo         runs/    trained models     ducale on the drone, video, vision API
  this repo  ──── scripts/thor.sh ──►  ──── copy model ────────►   mavlink-router ── Pixhawk
                  ─────────────────── scripts/deploy.sh ────────►
```

- The **laptop** holds the only copy of the code that matters. It can run Qwen on its GPU (about 80 ms a command), but
  4 GB is tight for the VLM next to it.
- **thor** trains and can host both models for development.
- The **Jetson** is the deployment target and is never edited by hand: `scripts/deploy.sh` ships files from the
  repo and keeps backups.
- **The agent only needs two URLs**: the Qwen endpoint (`POST /llm`) and the VLM API. Which machine serves them does
  not matter, so the same code runs against the laptop, thor or the Jetson.

## Repository layout

```
ducale/        the product: command language, safety gate, executor, MAVLink and camera clients, chat CLI
models/        the drone-command model: dataset generator, LoRA training, evaluation, frozen test set (runs on thor)
platform/jetson/   everything deployed on the Jetson: services, network, tools; its own README
sim/           PX4 SITL + Gazebo, fake camera (planned)
scripts/       deploy.sh and manifest.sh (laptop to Jetson), thor.sh (laptop to thor)
tests/  docs/
```

`ducale/language.py` is the command language shared by the trainer and the runtime, so it lives with the product and
is deployed from there. `scripts/manifest.sh` is the single list of repo file to Jetson path;
`tests/test_repo.py` keeps it consistent with the tree.

## Rules that keep development easy

1. **One definition of the tools** (phase 1): name, arguments, units, ranges, risk and executor in a single
   registry from which the schema, validator, safety rules, dataset labels, help text and docs are generated. Today
   `schema.py`, `generate_dataset.py`, `drone_safety.py`, `drone_exec.py` and the docs are kept in step by hand.
2. **Profiles instead of branches**: the same code runs in `sim`, `sim+jetson`, `bench` and `flight`; only URLs and
   the vehicle connection change.
3. **Models are versioned artifacts with a gate**: a model is deployed only after it is scored on the frozen test set
   (`models/eval/frozen/`). Trained models are not in git; `scripts/thor.sh` moves them.
4. **Every session is logged** (prompt, model output, safety verdict, result), can be replayed in tests, and feeds the
   next training run with phrasings you really type.
5. **Safety stays deterministic and outside the model.**

## ducale, the interface

A **TUI** (a full-screen terminal application, like Claude Code): a conversation stream, a prompt with history,
and a live status bar (battery, GPS fix, altitude, mode, zoom, VLM state). It runs over `ssh nano-usb` on the drone and
on the laptop against the simulator. Each turn shows how the prompt became a call:

```
 you   zoom sur les fleurs
 ◇ understood  zoomon the flowers                (qwen 0.5B, 0.5 s)
 ◇ plan        1 camera.zoom_on                  ✓ safety ok
   ▸ 1 zoom_on 'the flowers' … found 2, zoom x4.1 ✓
 battery 78% │ GPS 3D, 14 sats │ alt 12 m │ HOLD │ zoom x4.1 │ VLM ready
```

Hold stays on Esc and Ctrl-C at all times. Confirmations are a per-tool policy; the default is none.

Tools: telemetry (battery, GPS, altitude, speed, heading, mode, home distance, armed), flight (takeoff, land, goto,
move, rotate, rtl, hover, speed), camera zoom, and the VLM. To add: camera pan and look, VLM question and detect.

**There is no planner model, by decision.** A request with a condition is a short fixed sequence of tools in which a
step that fails stops the rest. "Find a person and zoom on it" is the reference case:

- one `zoomon the person` call: the vision service looks for the person on the full-field snapshot and, if there is
  none, answers 404 and **the view is not moved**; if there is one, it zooms on it;
- `drone_chat` stops a plan at the first failing step, so a separate `find` step in front of the zoom would give the
  same behaviour, plus the answer shown.

## Roadmap

| phase | content | done when |
|---|---|---|
| 0 | this layout, Makefile, thor script, frozen test set | `make test` passes; deploy mapping unchanged (**done**) |
| 1 | tool registry and event stream; `drone_chat` becomes the `ducale` core library | all tests still green, behaviour unchanged |
| 2 | sim profile: PX4 + Gazebo launch, fake camera, scripted missions | a headless takeoff, move, zoom, land mission passes in `make test-sim` |
| 3 | ducale TUI v0, session log and replay | works on the Jetson and against the simulator |
| 4 | camera pan and look, VLM question and detect tools, natural-language answers | the whole feature list demonstrated |
| 5 | retrain on logged phrasings, fix the `arm` and `rtl` gaps, deploy gate on the frozen set | a measured gain on `test_v1` |
| later | real-Pixhawk bench test with props off (check mavlink-router, key PX4 parameters), endpoint authentication, web view | |

## Decisions so far

- One monorepo named ducale; no remote for now.
- Qwen and the VLM end up on the Jetson; the laptop or thor can serve them during development.
- A TUI first; a web view only if a live video overlay is wanted later.
- No larger planner model.
- The real-vehicle bench test waits until the drone is on; the MAVLink code has only run against SITL.
- Latency is not a priority for now.
