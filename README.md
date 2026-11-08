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
only run against the PX4 simulator, never the real Pixhawk. Type `ducale` and the terminal UI opens (`ducale --plain` for
the line-by-line prompt). See `docs/architecture.md` for the plan.

## Run it

```
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt    # once, on the laptop (about 5.6 GB with torch)
ln -s "$PWD/ducale/bin/ducale" ~/.local/bin/ducale                          # once: then just type `ducale`
scripts/thor.sh pull qwen05_v10                                              # once: the Qwen model into models/runs/ (git-ignored)
ducale                      # finds the PX4 (SITL on UDP 14540, or the Jetson's) and the camera API by itself, in about 2 s,
                            # and keeps looking for whatever is missing: start the simulator or the drone before or after
ducale --dry-run            # nothing connected: simulated vehicle and camera
```

On the Jetson the launcher is installed by `scripts/deploy.sh ducale` (`docs/ducale.md`). `docs/testing.md` has the modes.

## Layout

```
ducale/            the product: command language, safety gate, executor, MAVLink + camera clients, CLI
models/            the drone-command model: dataset generator, LoRA training, evaluation, frozen test set
platform/jetson/   what is deployed on the Jetson: camera/RTSP, VLM + LLM server, vision API, mavlink-router, network
scripts/           deploy.sh + manifest.sh (laptop to Jetson), thor.sh (laptop to the training box)
tests/             offline tests, no hardware needed
docs/              architecture, api, ducale, testing, drone-ai, llm-training, zoom-api, vision-api, network
```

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

## Where to read next

| | |
|---|---|
| `docs/architecture.md` | machines, layout, rules, the plan and the decisions taken |
| `docs/testing.md` | the three ways to test: offline, PX4 SITL on the laptop, the Jetson's camera and VLM |
| `docs/api.md` | one page: what you type, what Qwen writes, what ducale then does (MAVLink / camera API) |
| `docs/ducale.md` | the commands, the safety gate, running it on the Jetson, cautions for the real vehicle |
| `docs/drone-ai.md` | the model server (int8 moondream2; Qwen is loaded by ducale), memory on the Jetson |
| `docs/llm-training.md` | data, training, results, the frozen test set |
| `platform/jetson/README.md` | deploying to the Jetson, video streaming, vision API, network, secrets |

The Jetson is a deployment target, not the source of truth: edit here, then deploy.
