# Backlog

Things noticed while using ducale, to fix later. Newest first within each section. "Cause" is only written when it was
checked in the code; otherwise it is a guess and says so.

## Bugs

- **"look left" is understood as `ask distance`** (clarify, missing_distance), so nothing happens. It should be a turn
  (`rotate`) or a camera pan, not a question about a distance. Guess: the training data has no "look <direction>" sentences
  (the only "look" phrases in `models/generate_dataset.py` are "look closely at {t}"), so the model falls back to the nearest
  "go <direction>" pattern, which needs a distance. To decide first: does "look left" mean turn the drone or move the camera
  view? Then add the sentences (EN and FR) to the dataset, retrain on thor, and add them to the frozen eval set.
- **"zoom on USB" is rejected** by the safety gate: `zoom target 'the USB' is not a plain English noun phrase`.
  Cause (checked): `TARGET_RE` in `ducale/tools/camera.py` only accepts lowercase letters, digits, space, `'` and `-`, so any
  capital letter (USB, "the Eiffel tower") is refused. The VLM should be allowed to look for anything: relax the rule
  (allow capitals, keep a length limit and no control characters or quotes) and check the dataset teaches the model to keep the
  user's casing or to lowercase it.

## Improvements

- **A more detailed plan for a VLM step.** `zoomon the painting` shows one line and one result. Wanted, as steps shown live:
  "Looking for the paintings", "VLM found 3 objects", "Zooming to the paintings". Needs the executor to report sub-steps
  (a progress event from `zoom_on`, and the camera API's answer split into found / zoomed), then the plan view and the spinner
  line in `ducale/tui.py` to show them, and the plain prompt to print them.
- **Questions to the VLM, not only zoom.** Later Qwen should also accept "describe the scene", "what is the man doing?",
  "how many cushions are there?", answered like a plain moondream2 query, with the answer shown in the UI. Needs a new tool
  (e.g. `ask_vlm TEXT`) in the registry, a query endpoint on the camera/vision API, dataset examples, and a way to show a text
  answer instead of a step result. Free-text questions must be allowed through the language rules (see the USB bug).

## Known limitations (from the build, not new)

- The terminal UI has never run on a real PX4 or on the Jetson. `textual` is not installed on the Jetson yet
  (`pip install --user textual`; the plain prompt works meanwhile). Its memory use there is unmeasured (about 0.8 GB free).
- A bare `ducale` on the Jetson looking for the Pixhawk through mavlink-router (`tcp:127.0.0.1:5760`) has not been tried.
- No limit on distance, altitude or move size any more (by choice): a negative altitude or a move below ground goes to PX4.
- A camera HTTP call cannot be interrupted midway by Esc.
- `scripts/thor.sh` has never been run against thor.
- `tests/test_vision_api.py::test_working_socket_still_works` fails when the real `msgpack` is installed (a stand-in in the test).
- The old `drone_chat` link and flat files may still be on the Jetson (`rm` line in `docs/ducale.md`).
