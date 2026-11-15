# Backlog

Things noticed while using ducale, to fix later. Newest first within each section. "Cause" is only written when it was
checked in the code; otherwise it is a guess and says so.

## Bugs

- **"look left" is understood as `ask distance`** (clarify, missing_distance), so nothing happens. Done in the dataset
  generator (`gen_look`: "look left/right", "look 30 degrees to the left", "look behind you", and the French ones become a
  `rotate`; a plain "look left" is a quarter turn, unlike "turn left", which still asks for an angle). **Still to do: retrain
  on thor (`scripts/thor.sh sync`, then `train qwen05_v10`, `eval`, `pull`) and deploy the new model to the Jetson**; thor was
  unreachable ("No route to host") when this was written, so v9 still has the bug. After the retrain, check the exact-match
  score did not drop and that "look left" gives `rot -90`. Not covered: "look up/down" (there is no gimbal tool).

## Improvements

- **A more detailed plan for a VLM step.** `zoomon the painting` shows one line and one result. Wanted, as steps shown live:
  "Looking for the paintings", "VLM found 3 objects", "Zooming to the paintings". Needs the executor to report sub-steps
  (a progress event from `zoom_on`, and the camera API's answer split into found / zoomed), then the plan view and the spinner
  line in `ducale/tui.py` to show them, and the plain prompt to print them.
- **Questions to the VLM** ("describe the scene", "what is the man doing?", "how many cushions are there?"). Done in the code:
  the vision API already had `POST /vlm/query`, so the Jetson needs no change; `ducale` has a new tool `ask_vlm` (`see QUESTION`)
  and the dataset generator makes the questions (`gen_see`, EN and FR, always an English question). **Still to do: retrain on thor
  (this comes with the "look left" data, so one run, e.g. `qwen05_v10`), check the exact-match score and the new `ask_vlm` rows
  separately, then deploy the model and `scripts/deploy.sh ducale`.** Later: a longer answer for "describe the scene" (the API takes
  `brief: false`), an answer shown more prominently than a step result, and asking about a window of the view instead of the whole field.

- **A VLM question was far too slow on the Jetson (>11 s): found and fixed in the code, needs `scripts/deploy.sh ai`.** Cause: the
  int8 weights were dequantised on every call (`q.to(bf16) * scale`, two elementwise passes over every matrix), so a token cost
  446 ms instead of 71 ms. New `int8_kernels.py` (fused int8 GEMV for 1 to 8 tokens, vectorised dequantise for more, compiled with
  nvcc on first use) measured on the Jetson: token 446 -> 72 ms, short question 5.9 -> 1.1 s, prompt prefill 506 -> 190 ms, memory
  2.95 -> 2.72 GB. After deploying, check `describe the scene` in `ducale` (expect about 3 s: 1.8 s encoding + 1.1 s question).
  Done in the code, needs `scripts/deploy.sh ai vision ducale`: **the time split** (`ducale` shows `snapshot · encode · query · total`
  under the answer) and **a CUDA graph on the decode step** (`decode_graph.py`, on by default, `--no-cuda-graph` to turn off).
  Measured on the Jetson: token 72 -> 45 ms, short question 1.1 -> 0.79 s, answers identical to the version without the graph.
- **moondream2 on TensorRT: done as an experiment, no gain (docs/tensorrt.md).** bf16 TensorRT engines (validated: same outputs as
  PyTorch within bf16 noise) are not faster than PyTorch bf16 on the Orin Nano and use more memory (5.1 vs 4.2 GB): vision is
  compute-bound, decode is bandwidth-bound. Left to try: TensorRT with weight-only int8 (only if it runs a fused dequantise
  kernel; test on one text group first), which is the only way TensorRT could beat the fixed PyTorch int8 path on memory.
  W8A8 INT8 for the vision encoder was tried and does not work with plain calibration (activation outliers; see docs/tensorrt.md).

## Known limitations (from the build, not new)

- The terminal UI has never run on a real PX4 or on the Jetson. `textual` is not installed on the Jetson yet
  (`pip install --user textual`; the plain prompt works meanwhile). Its memory use there is unmeasured (about 0.8 GB free).
- A bare `ducale` on the Jetson looking for the Pixhawk through mavlink-router (`tcp:127.0.0.1:5760`) has not been tried.
- No limit on distance, altitude or move size any more (by choice): a negative altitude or a move below ground goes to PX4.
- A camera HTTP call cannot be interrupted midway by Esc.
- `scripts/thor.sh` has never been run against thor.
- `tests/test_vision_api.py::test_working_socket_still_works` fails when the real `msgpack` is installed (a stand-in in the test).
- The old `drone_chat` link and flat files may still be on the Jetson (`rm` line in `docs/ducale.md`).
