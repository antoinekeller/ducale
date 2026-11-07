# ducale

A prompt menu for a PX4 drone with a Jetson Orin Nano on board. Type a sentence in English or French:

```
> zoom sur les fleurs            the camera finds the flowers and zooms on them
> go forward by 10 m             the autopilot moves the drone 10 m ahead
> what is my battery level?      answered from the autopilot's telemetry
```

A small fine-tuned LLM (Qwen2.5-0.5B) turns the sentence into a command, a deterministic safety gate checks it, and
only then is it sent to the vehicle (MAVLink) or the camera. The VLM (moondream2, int8) answers questions about the
camera view and finds what to zoom on. Everything is meant to run on the drone.

Status: the command pipeline, the model server and the camera/VLM integration work on the Jetson. The MAVLink side has
only run against the PX4 simulator, never the real Pixhawk. The entry point is `ducale` (a plain terminal prompt
that prints each step); the full-screen terminal UI is planned. See `docs/architecture.md` for the plan.

## Layout

```
ducale/            the product: command language, safety gate, executor, MAVLink + camera clients, CLI
models/            the drone-command model: dataset generator, LoRA training, evaluation, frozen test set
platform/jetson/   what is deployed on the Jetson: camera/RTSP, VLM + LLM server, vision API, mavlink-router, network
scripts/           deploy.sh + manifest.sh (laptop to Jetson), thor.sh (laptop to the training box)
tests/             offline tests, no hardware needed
docs/              architecture, ducale, testing, drone-ai, llm-training, zoom-api, vision-api, network
```

## Common tasks

```
make test                   # offline tests (a few skip without torch)
make test-sim                # scripted mission on the PX4 SITL + Gazebo you started (opt-in, flies the sim drone)
make test-jetson URL=...    # camera + VLM tests on the connected Jetson (opt-in, restores the view)
make docs                   # regenerate the command table in docs/ducale.md from the tool registry
make deploy-diff            # what differs between this repo and the Jetson (changes nothing)
make deploy                 # install the differences, restart affected services (one sudo prompt)
make thor-sync              # copy the training code and frozen test set to thor   (ARGS=-n: dry run)
make thor-train NAME=...    # generate data and train on thor
make thor-eval  NAME=...    # score a model on the frozen test set
```

`make help` lists them. The laptop environment is `requirements-dev.txt`.

## Where to read next

| | |
|---|---|
| `docs/architecture.md` | machines, layout, rules, the plan and the decisions taken |
| `docs/testing.md` | the three ways to test: offline, PX4 SITL on the laptop, the Jetson's camera and VLM |
| `docs/ducale.md` | the commands, the safety gate, running it on the Jetson, cautions for the real vehicle |
| `docs/drone-ai.md` | the combined model server, int8 moondream2, memory on the Jetson |
| `docs/llm-training.md` | data, training, results, the frozen test set |
| `platform/jetson/README.md` | deploying to the Jetson, video streaming, vision API, network, secrets |

The Jetson is a deployment target, not the source of truth: edit here, then deploy.
