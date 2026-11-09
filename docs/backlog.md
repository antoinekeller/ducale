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

- **A VLM question is far too slow on the Jetson (something is wrong).** Seen on the Jetson: `describe the scene` took more than
  11 s from Enter to the answer (Qwen was 679 ms). Expected: image encoding about 2 s, the query about 1 s. Not investigated yet.
  To do: (1) time each stage on the Jetson (snapshot grab from the video pipeline, image encoding, the query itself, the HTTP hops
  `ducale` -> 8080 -> vision API 8090 -> model server) to find where the ~8 s go; (2) check whether the image is re-encoded for
  every question (the `image_id` cache of `/vlm/encode` should avoid it) and whether the VLM is competing for memory or the GPU
  (Qwen now runs in a helper process on the same Jetson, 8 GB shared); (3) **show how the time splits**: the API answer should
  return `encode_ms` and `query_ms` (and snapshot time), `ducale` shows them under the answer (e.g. `encode 2.1 s · query 0.9 s`)
  and in the `--log` event.

- **Convert moondream2 from PyTorch to TensorRT, and measure both.** The VLM runs as a PyTorch model (int8, CUDA) in
  `vlm-server`. To do: (1) measure the current state on the Jetson with CUDA: VRAM used (the memory is unified, so
  compare `tegrastats` / `free -m` before and after loading, and `torch.cuda.max_memory_allocated`) and the duration of each
  stage (image encoding, the query, tokens per second for a short and a long answer), several runs after a warm-up;
  (2) convert (vision encoder and text decoder separately, e.g. through ONNX then `trtexec`, fp16 and int8; the decoder with its
  KV cache is the hard part) and run the same measures with TensorRT; (3) write the two side by side in `docs/drone-ai.md`
  (VRAM, encode ms, query ms, answer quality on a few fixed images and questions). Keep the measurement script in
  `platform/jetson/tools/` so it can be rerun. Link: the slow VLM question above.

## Known limitations (from the build, not new)

- The terminal UI has never run on a real PX4 or on the Jetson. `textual` is not installed on the Jetson yet
  (`pip install --user textual`; the plain prompt works meanwhile). Its memory use there is unmeasured (about 0.8 GB free).
- A bare `ducale` on the Jetson looking for the Pixhawk through mavlink-router (`tcp:127.0.0.1:5760`) has not been tried.
- No limit on distance, altitude or move size any more (by choice): a negative altitude or a move below ground goes to PX4.
- A camera HTTP call cannot be interrupted midway by Esc.
- `scripts/thor.sh` has never been run against thor.
- `tests/test_vision_api.py::test_working_socket_still_works` fails when the real `msgpack` is installed (a stand-in in the test).
- The old `drone_chat` link and flat files may still be on the Jetson (`rm` line in `docs/ducale.md`).
