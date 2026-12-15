# Drone AI server: moondream2 (int8); the Qwen command model is served by ducale.service

`platform/jetson/services/drone-ai/drone_ai_server.py` replaces the original fp16 `vlm-server.py` as the process behind
`drone-ai.service` (called `vlm-server.service` until 2026-12-08, when it stopped being VLM-only in the one-process layout: `journalctl -u vlm-server` still reads the older boots). The service runs it with `--no-llm`: it holds **only the VLM**, moondream2 with the text and vision
linear layers in int8 (the vision API uses it). The Qwen2.5-0.5B-Instruct command model (fine-tuned in `models/`,
bf16, not quantised) is **not** loaded by this service: **`ducale.service`** (`ducale/qwen_server.py`, docs/ducale.md) loads it once at boot, after
this server is ready, and serves it on 127.0.0.1:8091 so `ducale` starts at once. Without that service `ducale` loads it itself when it
starts, in a helper process run by this environment's python (it has torch). The model's ~1 GB of memory is taken all the time while the
service runs. This server can still serve Qwen if started without `--no-llm` (below), which is how it ran before, with one process and
one CUDA context for both models (less memory than two processes).

It is a drop-in for the old server: same unix socket `/tmp/vlm.sock`, same msgpack protocol (the `VlmApi`
commands from `platform/jetson/services/vlm/vlm_api.py`, imported from `/home/nano/vlm`), same status file
`/tmp/vlm-status.json`. `vision-api` and `video-rtsp` did not change. What it adds:

```
POST http://127.0.0.1:8091/llm   {"text": "zoom sur la porte"}  ->  {"out": "zoomon the door", "ms": 465}
GET  http://127.0.0.1:8091/llm/health                           ->  {"ok": true, "model": "qwen05_v22"}
```

The endpoint is bound to 127.0.0.1 (`--llm-host` to change it); it only translates text, nothing it returns is
executed by the server. `ducale` (`docs/ducale.md`) is its client. A lock serialises GPU use, so an LLM
request waits while a VLM request is running and the other way round. (Only without `--no-llm`.)

## Why one process, and why int8

The Orin Nano has 8 GB shared by CPU and GPU. GPU weights are ordinary RAM, but they do **not** appear in any
process's RSS: `drone-ai` showed 1.2 GB RSS while about 5 GB of system memory was unaccounted for by `ps` and
`/proc/meminfo`'s `AnonPages`. That is the GPU side. With the fp16 VLM running, `MemAvailable` was about 600 MB,
which is not enough for a second model.

Measured on the Jetson with `platform/jetson/tools/mem_probe.py` (gauge: `MemTotal - MemFree - Buffers - Cached - SReclaimable`,
i.e. without the page cache, which `MemAvailable` counts as free):

| | system memory in use |
|---|---|
| OS, desktop, video pipeline, nothing of ours loaded | about 2.3 GB |
| CUDA context in a fresh process | +35 MB |
| first CUDA kernels (matmul, softmax) | +200 MB |
| real model operations (loads cuBLAS etc. lazily) | about +450 MB more |
| Qwen2.5-0.5B bf16 weights | about 0.95 GB (int8 linears would be 0.6 GB; not used) |

So **every extra CUDA process costs about 0.7 GB before its weights**; a second model inside the same
process pays only for its weights. That is why Qwen lives in this process and not in its own service.

| state | in use | `MemAvailable` |
|---|---|---|
| fp16 VLM service alone (estimate from one `/proc/meminfo` snapshot, not a controlled measurement) | about 6.8 GB | about 600 MB |
| this server, after warm-up (measured) | 6.5 to 6.6 GB | 780 to 830 MB |

Qwen therefore fits at no net cost; there is no large saving to spend on anything else. Allocated by torch at
the end of warm-up: 3353 MB (moondream int8 2016 MB, its KV cache about 400 MB, Qwen 944 MB). The same measurement
for the original loader was 3683 MB for the weights alone.

### The int8 scheme

Weight-only, symmetric, one scale per output row, on the 208 `nn.Linear` layers of the moondream text decoder
(97) and vision encoder (111). `Int8Linear.weight` dequantises on access, so moondream's own code, which reads
`.weight` directly, is untouched. Embeddings, norms and the `region` heads that decode boxes and points stay
bf16. Activations are not quantised, so there is no calibration.

Accuracy was checked on **one** frame against the live fp16 server: the same caption, 5 of 5 boxes found, mean
IoU 0.948, largest corner shift 7 px on 1280x720 (the small bottle and cup boxes, about 105x40 px, are the worst
at IoU 0.85 and 0.93), and the same 7 targets absent. That is encouraging, not a benchmark: people, vehicles,
outdoor scenes and tiny objects were not tested.

### The loader (`int8_loader.py`)

Quantising an fp16 model that is already on the GPU frees GPU memory but not system RAM: the original blocks
stay referenced and the int8 copies pile up beside them (an early attempt tripped the memory watchdog because a
list of modules kept every old layer alive). The loader never creates the fp16 weights:

1. build the model on the `meta` device (no memory);
2. swap every eligible `nn.Linear` for an empty `Int8Linear` shell;
3. stream `model.safetensors` tensor by tensor to the GPU; a linear weight is quantised in 512-row chunks the
   moment it arrives and only the int8 tensor and its scale are kept.

Things that went wrong on the way, and why the code looks as it does:

- The config is resolved by repo id and pinned revision (`vikhyatk/moondream2` at `6b714b26`) from the local HF
  cache, as `vlm-server.py` does. Pointing `from_pretrained` at the snapshot folder makes transformers copy only
  part of moondream's helper modules and fail on `layers.py`.
- **The model runs in bf16, not fp16.** moondream's code hard-codes `bfloat16` (`vision.py:36`,
  `moondream.py:851,855`) and the checkpoint is bf16. `vlm-server.py` passes `dtype=torch.float16`, which evidently
  does not change that; a real fp16 skeleton fails with "mat1 and mat2 must have the same dtype".

## Install and roll back

The Qwen weights are not in the git repo (like the VLM weights) but `scripts/deploy.sh` copies them: get the folder once with
`scripts/thor.sh pull qwen05_v22` (it lands in `models/runs/qwen05_v22/merged`), and the `model` target rsyncs it to
`/home/nano/drone-ai/models/qwen05_v22` on the Jetson (about 1 GB, as `nano`, no sudo, only the files that differ, compared by
checksum). On the way it fixes the tokenizer config for the Jetson's transformers 4.57, which reads `extra_special_tokens` as a dict
while the transformers 5 that trained the model wrote a list. The run name is `QWEN_RUN` in `scripts/manifest.sh`; the unit's
`--llm-path` and the server's default must agree with it (a test checks). Older runs stay on the Jetson: deploy never deletes.

`scripts/deploy.sh -d ducale ai` shows what would change (the model files too) and `scripts/deploy.sh ducale ai` installs. A changed `ai`
restarts `drone-ai` (one sudo prompt; the VLM takes about 90 s to load, the VLM calls answer 503 `vlm_loading` meanwhile). Deploying
`ducale` always includes `model`; a changed model alone restarts nothing and needs no sudo, since `ducale` loads it when it starts.
Stop the old fp16 server first if it is still running (its unit was called `vlm-server`): both together need more memory than the board has.

The unit allows 3 failed starts per 15 minutes (`StartLimitBurst`): a start that gets past the imports costs a
full load, and an endless restart loop would keep the board busy and short of memory. Watch with
`journalctl -u drone-ai -f`.

To go back to the original server, check out the commit before this one and `scripts/deploy.sh vlm ai`; on the
Jetson the replaced unit was also saved as `/etc/systemd/system/vlm-server.service.fp16.bak`.

## Options

| flag | default | |
|---|---|---|
| `--vlm-snapshot` | HF cache snapshot `6b714b26...` | folder with `model.safetensors` |
| `--llm-path` | `/home/nano/drone-ai/models/qwen05_v22` | Qwen model folder |
| `--no-int8` | off | load moondream the original way, for an A/B comparison (needs about 1.3 GB more) |
| `--no-llm` | off (**on in the service**) | VLM only: the Qwen model is left to `ducale` |
| `--compile` | off | `torch.compile` the VLM like `vlm-server.py` did |
| `--llm-host`, `--llm-port` | 127.0.0.1, 8091 | where the endpoint listens |
| `--socket`, `--status` | `/tmp/vlm.sock`, `/tmp/vlm-status.json` | use other paths to test beside the running service |
| `--watchdog-mb` | 0 (off) | abort when `MemAvailable` drops below this |
| `--protect` | off | make this process the first OOM-kill victim (tests only) |

`--socket`, `--status`, `--watchdog-mb 600` and `--protect` are how it was developed on a live board: another
instance on its own socket, with a thread that exits the process before the system starts swapping.

## Measured

On the Jetson, from the laptop, with the service installed:

- Qwen endpoint: 290 to 860 ms per command (median 474 ms over the 10 cases in `platform/jetson/tools/check_drone_ai.py`).
  On a laptop RTX 500 Ada the same model takes about 80 ms; the Jetson runs it eager, no CUDA graphs.
- `/zoom_on "the door"` (measured then; the endpoint was removed on 2026-12-15): found 1, 10.1 s in total (each of the two passes: encode 2.3 s, detect 1.9 s).
- While a VLM job runs, an LLM request waits for the lock between the VLM calls: median 850 ms, worst 4.3 s (measured with `/zoom_on`).
- Warm-up: about 90 s from start to ready, of which 49 s is streaming the int8 weights.

## Known limits

- `torch.compile` is off. I did not time the original compiled fp16 server on the same calls, so how much slower
  `/zoom_on` was than before is not known.
- The old socket commands (`encode`, `query`, `detect`, `points`, with OpenCV overlay drawing) were removed on 2026-12-15: only the `VlmApi`
  commands (`encode_image`, `query_image`, `detect_image`) are left, which is all `vision-api` sends.
- One GPU lock, no queue priorities: a typed command can wait several seconds behind a zoom.
- Only the Qwen answer is returned; validating and executing it is `ducale`'s job, not the server's.
- A first memory test that loaded the full fp16 model next to the desktop made the board unresponsive and it
  rebooted. Do not load a second copy of a model on this board without a memory watchdog (`--watchdog-mb`) and a
  log you can read after an SSH drop.

## One process (experimental): the VLM and Qwen in `drone-ai`

Default: `drone-ai` holds the VLM, `ducale.service` loads Qwen in a second process (two Pythons, two torch imports, two CUDA contexts: about 0.8 GB more, on a board that ends its boot with ~850 MB available).
`platform/jetson/boot/one-process.sh on` turns the second one into a thread of the first: a systemd drop-in adds `--qwen-models /home/nano/drone-ai/models` to `drone_ai_server.py` and `ducale.service` is disabled.
`off` puts everything back (`status` says which; `--now` restarts the services instead of waiting for the next boot).

- It is the same service as before, `ducale.qwen_server.QwenServer` (`ducale.backends.LocalModel.translate`, the same HTTP protocol on 127.0.0.1:8091, its own lock), so `ducale` and the model files do not change. It is not the older `--llm-path` path of this file, which has its own prompt code and shares the VLM's lock.
- Order: `transformers` is imported once by the main thread; the Qwen thread loads and warms up while the VLM weights stream in; **the VLM waits for Qwen's warm-up before its own** (the VLM captures a CUDA graph there, and no other thread may use the GPU meanwhile);
  `/llm` answers 503 `loading` until the VLM is ready (`QwenServer(gate=...)`), then serves.
- A Qwen that fails to load does not stop the VLM (`/llm/health` says `failed`). A new Qwen model (`deploy.sh qwen`) now needs the whole server to restart, which `deploy.sh qwen` does not do: use `systemctl restart drone-ai`.
- Measured on 2026-12-08: everything ready at 54.3 s instead of 59.4 s, and 1585 MB available at the end instead of 858 MB (`platform/jetson/README.md`, "Boot time"). Kept.

## Qwen decoding in a CUDA graph (`ducale/qwen_graph.py`)

A command took 0.3 to 1.4 s to parse: about 108 ms per output token (`go forward 10 m` is 9 tokens), for a 0.5B model that needs 15 to 30. Pinning the GPU clock at 918 MHz instead of 306 gained only 10 to 15 %: the time is the CPU launching about 600 small kernels per token from Python, not the GPU computing.
`platform/jetson/services/drone-ai/bench_qwen.py` (run by hand with drone-ai stopped) measured three decoders on the Jetson on 2026-12-09, same 8 prompts, greedy: `generate()` 108 ms a token, our own loop 105 ms (so `generate()` itself costs nothing), **a static KV cache with the one-token step replayed from a CUDA graph 37 ms a token, output identical on every prompt**. `go forward 10 m` 962 -> 285 ms, `take off` 327 -> 169 ms, `go up 5 m and turn right 90 degrees` 1390 -> 345 ms. Kept.

- `LocalModel` uses it on CUDA (`DUCALE_QWEN_GRAPH=0` turns it off). The first call captures the graph (about 1 s, taken by the service's warm-up); a prompt too long for the 384-token cache, or any failure of the capture, falls back to `generate()` (logged once on stderr: `qwen CUDA graph failed ...`).
- What is left for a short command is the prompt (prefill), run eagerly: about 110 ms of the 146 ms of `land`. Not done: the system prompt and chat template are the same for every command, so their KV could be computed once and reused (prefix cache), or the prefill could be graphed at a padded length. To measure first.
- To deploy in the one-process layout: `scripts/deploy.sh ducale qwen ai`. `qwen` (the file `qwen_server.py`) now restarts `drone-ai` instead of enabling `ducale.service` there (deploy.sh checks for `--qwen-models` in the unit). Forgetting `qwen` leaves the old `qwen_server.py` and drone-ai starts without Qwen (2026-12-09).
- The graph capture must not overlap another thread's GPU work: the VLM loader's `torch.cuda.synchronize()` fails during a capture (it killed drone-ai on 2026-12-09, `thread_local` capture did not help). So Qwen loads in parallel as before, but its first generation (the capture) waits for the VLM thread to finish loading (`QwenServer(warm_after=...)`).
