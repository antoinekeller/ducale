# VLM speed on the Jetson: what was measured

moondream2 (`vikhyatk/moondream2` revision `6b714b26`) runs on the Jetson Orin Nano (8 GB, 15 W mode) as int8 PyTorch/CUDA (`drone_ai_server.py`, `int8_loader.py`,
`int8_kernels.py`, `decode_graph.py`). This page keeps what was measured while making it faster, including **a TensorRT port that was built, measured and then removed**.
The benchmark that produced the numbers is `platform/jetson/services/drone-ai/bench.py` (deployed to `/home/nano/drone-ai/bench.py` by `scripts/deploy.sh bench`).

**The TensorRT code is gone from the repo** (it gave no gain, see below). Everything is in git history: the last commit that has it is `a037d18`, e.g.
`git show a037d18:platform/jetson/services/drone-ai/trt/build_engines.py`, or `git checkout a037d18 -- platform/jetson/services/drone-ai/trt` to bring the whole folder back
(it also had the ONNX export, the runtime hooks, the PyTorch-vs-TensorRT comparison tools and the W8A8 calibration). What it was, in four lines: the vision encoder and the text decoder (12 groups of 2 layers) exported to ONNX in bf16,
built into 13 strongly typed TensorRT 10.3 engines on the Jetson itself (plans are specific to the GPU), and swapped into the model's three `torch.compile` hooks (`_vis_enc`, `_prefill`, `_decode_one_tok`) so that
the rest of the model worked unchanged. Building needed about 4 GB of RAM per engine, and an exhausted Jetson hangs and reboots (it did once, with no log: the journal is not persistent), hence one engine per process,
2-layer groups and a memory guard.

## Result on the Jetson Orin Nano (8 GB, 15 W mode, default clocks, vlm-server stopped)

`bench.py` (a script then ran each mode in its own process): three images (lena, parking, f450), greedy decoding, 3 repetitions, each backend in its own process.
Memory is the system-wide increase (CPU and GPU share one pool).

| | int8 PyTorch (vlm-server today) | bf16 PyTorch | bf16 TensorRT |
|---|---|---|---|
| memory in use | **2.95 GB** | 4.20 GB | 5.1 GB |
| image encoding, median | 2.2 s | **1.7 s** | 1.9 s |
| vision stage (9 crops) | 1.17 s | **1.06 s** | 1.18 s |
| image prefill (730 tokens) | 0.96 s | **0.60 s** | 0.64 s |
| each generated token | **446 ms** | **71 ms** | 81 ms |
| short question on an encoded image | 5.9 s | **1.0 s** | 1.1 s |
| tokens per second | 2.2 | **13.3** | 11.9 |

A bare PyTorch CUDA context (with cuBLAS) costs only 221 MB.

- **The int8 path is the slow one**: `int8_loader.Int8Linear.weight` dequantises every weight on every forward pass, so a token
  costs 446 ms against 71 ms in plain bf16. This, not the image encoding, is why a VLM question takes 6 s or more.
- **TensorRT bf16 is not faster than PyTorch bf16 here, and uses more memory.** Vision is compute-bound: about 3.9 TFLOP per
  4 crops in 517 ms is 7.5 TFLOPS, near the Orin Nano's bf16 limit at these clocks, so both frameworks land within 15 %.
  Decode is bandwidth-bound (2.4 GB of weights per token, about 38 ms at 68 GB/s): both read the same bytes.
- **What forcing fp32 attention cost** (`trtexec --dumpProfile`, vision, 4 crops): with fp32 scores the engine took 905 ms,
  58 % of it in the attention matmuls (358 ms) and the fp32 softmax (105 ms); with the plain SDPA op TensorRT uses its fused
  `gemm_mha` kernel (125 ms) and the engine takes 519 ms.
- The bf16 weights (about 3.9 GB with the embeddings and `lm_head`) are the memory problem, not the CUDA runtime. Less memory
  needs fewer bytes per weight (weight-only int8/fp8 or int4), i.e. quantisation, with a fast kernel instead of today's.
- Not measured: the TensorRT engines against PyTorch on the Jetson side by side (too much memory for both in one
  process); the 9 saved greedy answers per backend agree in 7 of 9 cases (TensorRT vs bf16) and 5 of 9 (int8 vs bf16).

## Is the output the same?

Not bit for bit, and it cannot be: a different kernel changes the last bit of some bf16 values, which flips a token when two
candidates are almost tied. Measured on thor (RTX 4090), greedy decoding (`temperature=0`; the server's default is
`temperature=0.5, top_p=0.3`, so the server's own output is not reproducible), 5 images x (5 questions + caption), with the
decoder following the PyTorch token path (teacher forcing) so one flip does not hide the rest:

| candidate vs torch default | identical strings | top-1 flips | largest top-5 logit gap |
|---|---|---|---|
| torch with another SDPA kernel (control) | 23/30 | 13/787 tokens (1.65 %) | 1.00 |
| TensorRT (bf16) | 21/30 | 13/787 tokens (1.65 %) | 0.88 |

TensorRT disagrees with PyTorch exactly as much as PyTorch disagrees with itself when only its attention kernel changes.
Short answers ("is it day or night?", counts, colours, boxes) are identical; long free-form answers (captions) diverge at a
near-tie and then take another, equally valid path.

## After this: the int8 path was the problem, and it is fixed without TensorRT

`int8_kernels.py` (used by `int8_loader.Int8Linear`): a fused int8 GEMV for 1 to 8 tokens (one pass over the int8 weights, fp32
accumulation, the scale applied to the sum) and a vectorised dequantise (bit-identical to `q.to(bf16) * scale`) followed by
cuBLAS above that. Measured per layer on the Jetson (text fc1, 8192x2048): M=1 0.52 ms (was 5.56 ms; bf16 matmul 0.60 ms),
M=20 1.5 ms (was 5.4 ms). End to end (`bench.py int8`, same three images):

| | int8 before | int8 now | bf16 PyTorch |
|---|---|---|---|
| memory in use | 2.95 GB | **2.72 GB** | 4.20 GB |
| each generated token | 446 ms | **72 ms** | 71 ms |
| short question | 5.9 s | **1.1 s** | 1.0 s |
| prompt prefill | 506 ms | 190 ms | 109 ms |
| image prefill | 962 ms | 673 ms | 604 ms |
| encoding, median | 2.2 s | **1.83 s** | 1.74 s |

Greedy answers on the 9 test prompts: 5/9 identical to bf16 (the same as before), 7/9 identical to the previous int8 path;
the differences are paraphrases at near-ties. Decode is now bound by PyTorch's kernel launches, not by memory.

## INT8 TensorRT for the vision encoder (W8A8): tried, not viable with plain post-training quantisation

The idea: Orin's tensor cores run int8 at twice the bf16 rate, and the vision encoder (1.1 s of the 1.8 s encoding) is
compute-bound. A tool (`quant_vision.py`, removed with the rest, see above) built the encoder with explicit Q/DQ nodes (per-channel int8 weights, per-tensor int8
activations at the input of every block's qkv, proj, fc1 and fc2; attention, norms, gelu and softmax unchanged), calibrated on
6 images, evaluated on 4 held-out ones against an fp32 run (relative error of the features: bf16 0.021 to 0.054):

| calibration (percentile of abs x) | W8A8 error, held-out images |
|---|---|
| 99.9 | 1.15 to 1.20 |
| 99.99 | 0.80 to 0.84 |
| max | 0.71 to 0.92 |

The features are destroyed. Cause (one linear quantised at a time): a few layers have huge activation outliers (`b9.fc2` alone
0.51, `b0.fc1` 0.18, `b26.qkv` 0.15, `b0.fc2` 0.14) and the others each add a little (median 0.037 against 0.024 unquantised)
which compounds over 108 linears. Quantising the least harmful linears first: 13 % of the GEMM work keeps the error under 0.043,
22 % gives 0.067, 47 % gives 0.16, all of it 0.83. So the gain is at most a few percent of the vision time. Making it work needs
more than calibration (SmoothQuant-style rescaling of the outlier channels, or quantisation-aware training), a research task.
The quoted 3x to 10x from INT8 is for convolutional networks, whose activations have no such outliers.

Decode does not need it: it is bound by kernel launches and weight bytes, and the weight-only int8 GEMV already halves the bytes.

## CUDA graph on the decode step (int8 path, Jetson, 3 images, greedy)

`decode_graph.py` captures `_decode_one_tok` once and replays it: same kernels, one launch per token instead of about 700.

| | without graph | with graph |
|---|---|---|
| decode token (median) | 72 ms | 45 ms |
| short question (median) | 1.1 s | 0.79 s |
| memory steady | 2.72 GB | 2.74 GB |
| greedy answers | | identical to the run without the graph |

Capture happens at the first decode (the server's warm-up query). Anything not matching the static shapes, or a capture
failure, decodes eagerly as before.

## Power mode: 25W instead of 15W (the biggest cheap gain)

The board is an Orin Nano **Super** dev kit; every table above was measured in the `15W` mode (GPU capped at 612 MHz, CPU 1.5 GHz).
`/etc/nvpmodel.conf` has `0 = 15W`, `1 = 25W`, `2 = MAXN_SUPER`, `3 = 7W`. Same benchmark as above (`bench.py int8 --graph`, vlm-server stopped, medians,
`sudo nvpmodel -m N` before each run):

| | 15W | 25W | MAXN_SUPER |
|---|---|---|---|
| image encoding | 1897 ms | 1425 ms (x1.33) | 1344 ms (x1.41) |
| vision stage | 1093 ms | 847 ms | 803 ms |
| image prefill | 681 ms | 506 ms | 471 ms |
| each generated token | 45.1 ms | 30.7 ms | 28.1 ms |
| short question on an encoded image | 793 ms | 558 ms | 518 ms |
| tokens per second | 18.7 | 26.2 | 29.4 |
| steady memory | 2554 MiB | 2704 MiB | 2781 MiB |

- 25W gives about 85 % of the gain; MAXN_SUPER (no power cap) adds only 4 to 8 % more for a higher draw and more heat. **25W is the chosen mode.**
- Decode gained as much as the compute-bound stages (x1.47): the CPU clock rises too, and it still launches the graph.
- Not measured: board power (`tegrastats` VDD_IN) and temperature under a sustained load, and the other services running at the same time.
- Set with `sudo nvpmodel -m 1`; the mode is stored by `nvpmodel` and re-applied at boot (check with `sudo nvpmodel -q` after a reboot).
