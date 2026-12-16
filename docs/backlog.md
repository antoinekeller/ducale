# Backlog

Things noticed while using ducale, to fix later. Newest first within each section. "Cause" is only written when it was
checked in the code; otherwise it is a guess and says so.

## Bugs

- **[SOLVED, user 2026-12-10] Understand the accelerometer calibration bug of 2026-12-06 (it cost an hour; the symptom is fixed, the cause is not known).** What is known: the stored `CAL_ACC0_*` no longer matched the sensor on the morning of 12-06 (gravity at rest 10.15 instead of 9.81 m/s2, EKF Z bias 0.36 to 0.40, pre-flight check "High accelerometer bias"
  above 0.32); the sensor's Z response had shifted by about +0.4 m/s2 since 12-05 (9.74 then); two QGC recalibrations came out worse (gravity 10.48, scales 1.05 to 1.08); a fit on bias-free data (`sensor_combined`, `scripts/imu_check.py --fit`) fixed it (9.80 and 9.79 on two boots).
  **2026-12-10 finding (10 ULogs, `imu_check.py` on each): the stored `CAL_ACC0_*` (XOFF 0.206, YOFF -0.189, ZOFF -0.557, scales 1.000 / 1.004 / 0.978) is identical in every log from 12-06 14:21 to now, and gravity at rest with it is 9.34-9.52 m/s2 in all of them (-0.29 to -0.46), EKF Z bias 0.28-0.40, X/Y pinned at the 0.40 limit on two boots.** So it is not a new shift each time: the calibration has been about 0.3 low since it was applied, and the pre-flight check (0.32) passes or fails with the boot (cold boots, 34-37 C, read lowest: 9.34 at 37 C). The raw Z at rest is |a| 10.05-10.10 at 34-40 C and 10.2-10.3 at 44-47 C (about +0.0075 m/s2 per C, scatter +-0.13 between windows; it also sags about 0.06 over an hour at a constant 46 C); the stored offsets would give 9.80 only for a raw 10.58, which no log since 12-06 14:21 shows, so the fit's 9.80 on two boots is not reproduced by these logs (the fit boot's own log is not among those I have). **Next: re-fit with the drone warm** (powered 20+ min, so the IMU is at its 45-47 C plateau; `imu_check.py --fit`), then check cold and warm boots; consider PX4's thermal compensation (`TC_A_ENABLE`, off now) if cold-warm still differs by more than about 0.1. The IMU runs at 34 C at boot and 46 C after 20 min: the Jetson and the enclosure heat it.
  **2026-12-10, why the QGC calibration comes out wrong (from the Jetson's tlog of a run through the Jetson): PX4's computation, not the sensor and not the tilt as such.** PX4's messages for the six sides (raw): `down [0.237 0.218 -10.245]`, `front [-9.275 0.569 -3.199]`, `right [-0.664 -9.426 -3.365]`, `back [9.443 -1.198 -3.077]`, `left [0.594 9.304 -2.791]`, `up [0.132 1.251 9.574]`: the four lateral sides were held 17-20 degrees tilted (2.8-3.4 m/s2 on the vertical axis), and PX4 turned them into XOFF 0.084 / YOFF -0.061 / ZOFF -0.335, XSCALE 1.0417 / YSCALE 1.0075 / ZSCALE 0.957 (its offsets are exactly the midpoints of each axis' two sides, and its scales are exactly the diagonal of inv(A)*g, A = the three +sides minus the offsets (reproduced to 4 digits, 1.0418 / 1.0075 / 0.9572); that matrix has off-diagonal terms up to 0.31 from the tilt, which PX4 throws away because CAL_ACC0 stores only the diagonal; the 12-06 attempts, 1.05-1.08, are the same). **A proper fit (|s(p-b)| = g, `fit_poses`) on those same tilted poses gives offsets 0.082 -0.151 -0.288, scales 0.999 1.002 0.984, and the clean poses recorded earlier read 9.79-9.82 with it (worst error 0.02): two independent sets of poses, held differently, agree within 0.02 / 0.002.** With QGC's values the clean poses read 9.50-10.23 (worst 0.43, worse than the values before, 0.31). So the sensor is fine, tilt is no problem for a correct fit, and the QGC button cannot be trusted with a tilted side. Values to set (average of the two fits): CAL_ACC0 XOFF 0.07, YOFF -0.154, ZOFF -0.292, XSCALE 1.000, YSCALE 1.002, ZSCALE 0.984; check with `imu_check.py` on a cold and a warm boot. Old values before today: XOFF 0.206, YOFF -0.189, ZOFF -0.557, scales 1.000 / 1.004 / 0.978. To do: a script that reads PX4's `[cal] ... side result` lines from the tlog and prints the fitted parameters (so the QGC button can stay the way to take the poses); `scripts/imu_pose_guide.py` shows the tilt of each side live; cold-boot gravity reads about 0.2 lower than warm (0.018 m/s2 per C): thermal compensation `TC_A_ENABLE` if that still trips the 0.32 pre-flight limit; whether newer PX4 computes this properly (the firmware version is in the logs).
  **Not known: why the sensor shifted** (temperature, mechanical change, a loose or moved board, the sensor itself) and **why QGC's recalibration came out wrong** (a badly placed side?). To do: re-run `scripts/imu_check.py` at the start of each flight day and log the gravity at rest and the bias next to the temperature
  (`sensor_combined` / `vehicle_imu` have it), to see whether the shift follows temperature or happened once; compare cold and warm readings; check how the FC is mounted (vibration foam, screws); see whether `SENS_IMU_AUTOCAL` moved the offsets between boots. Details and figures: `docs/flight-2026-12-06/report.md`, section 1.
- **[SOLVED, user 2026-12-10] BIG: typing `rtl` or `rth` is understood as `rotate 180`, not return to launch.** Seen with Qwen v10 (the Jetson's model); both are the
  standard abbreviations and must give `rtl`. Cause (checked in the generator): every prompt is unique inside a split, so a bare word can
  only appear once plus its noise variants, and `rth` was not in the data at all; docs/llm-training.md already had `rtl` at 30 % (3 of 10).
  **Data fixed in the generator** (`RTL_ABBREV`: about 40 contexts per language for rtl / rth, e.g. "rtl now", "do a rth", "passe en rtl", "RTH!",
  and `gen_rtl_abbrev` in the mix; tests check they all give `rtl` and none is a frozen prompt). **Retrained as v11 (docs/llm-training.md): `rtl` 100 % on the frozen set, and by hand `rtl`, `rth`, `RTL`, `RTH`, "rtl please" give `rtl` while "turn around" and
  "rotate 180" still give `rot 180`. Still to do: deploy v11 to the Jetson (set `QWEN_RUN=qwen05_v11` in scripts/manifest.sh, `scripts/deploy.sh model`, then restart
  `ducale.service`) and check there**; add the bare words to the frozen set only after that (it is frozen on purpose). Until then v10 still has the bug. A fixed alias in
  `ducale` for exactly `rtl`/`rth` that skips the model is still possible (a decision for the user: it bypasses the model for those two words).
- **[SOLVED, user 2026-12-10] To analyze: `localize the beer` says 31.1 m away, the orbit centre typed for the same beer is 65 m away (35 m apart).** Seen on 2026-11-19 with the Jetson's real camera and the PX4 SITL
  vehicle. `localize the beer` gave `37.411966, -121.998638 (31.1 m away, bearing 138° SE, ±3.2 m)`, drone 11.0 m up, camera 20° down; then `orbit around 37.411670, -121.998513` gave `radius 65 m`.
  Checked by computation: both numbers are consistent with the same drone position (the SITL home, 37.412173, -121.998879: 31.1 m at 138° to the localized beer, 64.7 m at 150° to the typed centre), and the localized beer
  is 34.8 m from the typed centre (33.0 m north, 11.1 m west of it). So the radius is right (it is the distance to the typed point) and the geometry is self-consistent; **what is not known is whether the beer really is at the
  typed point** (if it is, `localize` is 35 m off, far outside its ±3.2 m). **Probable cause, not verified:** the picture is from the real camera (a room) while the pose (height 11 m, heading, flat ground at home's height) is the
  simulator's, so the pixel is intersected with a ground that the real scene does not have; the result then says nothing about where the beer is. To analyze: (1) log, for each `localize`, the pose used (lat, lon, height, roll, pitch,
  heading) and the pixel (box and bottom-middle point) in the `--log` event, so a result can be redone by hand; (2) redo it with a pose and a picture that belong together: the real drone over an object at a measured place, or a
  simulated camera (Gazebo camera + its intrinsics) so that SITL gives both; (3) with the real drone, check the heading source (`ATTITUDE` yaw, magnetometer or GPS-based) and the 20° tilt on a known target, one thing at a time
  (tilt: object straight ahead; heading: object to the side; height: two altitudes); (4) decide what `localize` should do when the picture and the pose cannot belong together (a `--dry-run` or SITL vehicle with the real camera): at
  least say so in the answer. See also the Localization entry under Ideas.
- **`refuse`: fixed in v16 (84.1 % on the frozen set, 90.5 % on its test set)** by about 50 out-of-scope questions per language and 8 safety-override phrasings in the refusal rows (docs/llm-training.md). It was unstable before (77 %, 84 %, 61 % in v13 to v15); watch it on the next retrains. "where is the person?" gave `q gps` in v16 and is `localize the person` again in v17.
- **v13 confusions and "follow me": fixed in v14** (docs/llm-training.md): the drone's own position, `zoom_on` vs `localize` / `vlm`, "follow me" as a refusal. To check on the Jetson once deployed. Left from the same work: "where is the person?" gives `localize` (decide whether that is what you want), rare French nouns are sometimes translated wrongly, `ask_vlm` exact match is 64 % because of paraphrases.
- **[SOLVED, user 2026-12-10] Weak command kinds in Qwen v10 to v14** (frozen set, docs/llm-training.md): `arm` 0 % ("get ready to fly" is read as `takeoff`; the rows say arm), `takeoff` 67 % to 90 % depending on the run (rtl is fixed). Cause not checked in
  the data generator (to look at: how those prompts are phrased in the data versus the frozen set, and whether they collide with
  another tool). Candidate for a v11. "Look up/down/center" is covered since v18 (`look`: it moves the camera crop, same zoom).

## Improvements

- **[DONE, user 2026-12-10: the open items listed that day are all closed] Idea, to evaluate: put the ducale events (the prompt, what Qwen translated it to, the VLM answers) next to the flight data, ideally in the `.ulg` that `mavlink-logger` writes (user's idea, 2026-12-07; not known whether it is possible, nor whether it is a good idea).**
  What is known: the `.ulg` is **PX4's own log, streamed over MAVLink** and written to disk by `mavlink-logger` (a second `mavlink-routerd`, `platform/jetson/README.md`), so the Jetson does not author its content; the telemetry log (`.tlog`) next to it is written by the same service
  with the Jetson's wall clock, and **it does not contain what QGC or ducale send to the FC** (seen on 2026-12-06: only the FC's stream; the README already notes `SnifferSysid=` in `main.conf` as the thing to try).
  **Questions, none checked:** (1) can text get into a ULog at all from the Jetson? ULog has "logged message" records, but PX4 writes them; whether PX4 turns an incoming MAVLink message (STATUSTEXT, NAMED_VALUE_*, DEBUG_*) into something that ends up in the log is to be looked up in the PX4 source and tried in SITL;
  (2) appending records to the file ourselves would have to use the FC's clock (ULog timestamps are µs since FC boot; the tlog has `SYSTEM_TIME`/`TIMESYNC` to convert), would race with the stream writer, and **could corrupt a flight log that is also the safety record**, so I would not do it without a strong reason.
  **Tentative view (not verified): do not touch the `.ulg`.** The aim is to see "what was asked, what was understood, what the VLM said" on the same time axis as altitude, mode and battery. That is possible without it: log the ducale events in their own JSON-lines file, always on (see "ducale logs: always on"),
  with the same wall clock as the `.tlog` (the Jetson's, set by `clock-sync`), and add a small script (like `scripts/imu_check.py`, which already reads `.ulg`) that draws the events as markers over the `.ulg` plots; log the commands that ducale sends to the FC in the same file (the FC side of the story).
  Worth doing first: the always-on log; then decide if the markers are enough. Also useful: `SnifferSysid=` so that the `.tlog` holds the commands too.
- **[SOLVED, user 2026-12-10] The VLM warm-up probably does not do its job: the first prompt after boot is slow (user's observation, 2026-12-07).** Evidence in the logs: after the warm-up (`warm-up encode #1/#2`, query, detect, point) the first real `describe the scene` took 3.78 s and the next ones 2.26 s and 2.28 s
  (journal of 2026-12-06, 14:18), and `docs/backlog.md` already noted a cold first call (2.7 s of encoding against 1.4 s). **Update 2026-12-09: the warm-up now uses a fixed picture, `drone-ai/warmup.jpg` (a real 1280x720 camera snapshot, shipped with the server; `/tmp/latest.jpg` and the 1 fps video branch that wrote it are gone), so the "warm-up runs on noise" guess below no longer applies; the first-prompt slowness itself was reported gone the same day, not measured.** Facts from the code (`drone_ai_server.py`) at the time: the warm-up image was `/tmp/latest.jpg` if it existed, **else random noise of 1280x720**; at boot the file was probably not there yet
  (the video service writes it later), so the warm-up runs on noise; its question is one fixed sentence. **Guesses, none checked:** a different crop grid or image size from the real snapshot, a prompt length or an answer length that was not seen in the warm-up (new kernel shapes, lazily compiled int8 kernels), the first
  HTTP/JPEG/`cv2` path of the vision API, or the first `detect`/`point` at another shape. To do: after a fresh boot, time the first and second call of each endpoint (`/vlm/encode`, `query`, `detect`) from `ducale` and with `curl`, then change the warm-up (a real snapshot or a picture of the camera's size, the same
  questions as the real ones, a longer answer) until the first call is as fast as the second. Also a good use of the boot-time stage logs above: warm-up time counts as boot time, so it must pay off.
- **[SOLVED, user 2026-12-10] TUI: keep the cursor blinking (user's request).** The prompt is a Textual `Input` (`ducale/tui.py`, `id="prompt"`). Not checked why it stops: possible leads are the widget's own `cursor_blink` behaviour (it pauses while typing and may stop when focus moves or while the agent runs), or focus leaving the prompt;
  to do: find when it stops, keep the prompt focused and the cursor blinking at all times (idle, while a plan runs, after a result), and test it with the `run_test` pilot like the other TUI tests.
- **[DONE, user 2026-12-10: the open items listed that day are all closed] [DONE 2026-12-10, needs `scripts/deploy.sh ducale`] ducale logs: always on.** Now: every session writes `~/logs/ducale/YYYY-MM-DD_HH-MM-SS.jsonl` (`$DUCALE_LOG_DIR`, `--log FILE` to choose, `--no-log` to disable), every line has the wall-clock `t`, files older than 30 days are deleted at start-up, the path is printed at start-up. Still open from the text below: the MAVLink commands themselves (the steps are logged, not the raw messages). Original entry: The session log (one JSON line per event) is only written with `ducale --log FILE`, so when something happens in flight there is usually nothing to read: on 2026-12-06 the command behind the 16:04:48 descent could not be found for that reason, and the Qwen latencies per command could not be listed.
  To do: log by default to a dated file (for example `~/logs/ducale/YYYY-MM-DD_HH-MM-SS.jsonl`), with the Qwen text and its `ms`, the plan, each MAVLink command sent and the answers, and the same wall clock as the tlog; keep the last N days (rotate); `--no-log` or `--log FILE` to override; check that the files
  are written with a flush after each event (a power loss must not lose the last minute); mention the path at start-up and in the `--help`.
- **[SOLVED, user 2026-12-10] Keep exploring the boot / availability time (Jetson: from power-on to VLM + Qwen ready).** On 2026-12-06 it went from 146 s to 59 s after the kernel starts (NVMe for the model files, console boot, Qwen starting
  when the VLM weights are in, no `gc.collect()` in the loader, `drone-ai` after `basic.target`; numbers and what each step gave in `platform/jetson/README.md`, "Boot time"). **Open, in this order:**
  (1) **One process for both models: done and kept** (2026-12-08: everything ready at 54.3 s instead of 59.4 s, 1585 MB available at the end instead of 858 MB; the Jetson runs in that mode, `one-process.sh off` goes back; `platform/jetson/README.md`, docs/drone-ai.md "One process"). To remember: a new Qwen model needs `systemctl restart drone-ai`, and `deploy.sh qwen` must not be used in this mode;
  (2) the part before the kernel (firmware, boot menu, `TIMEOUT 30` in extlinux) was never measured; (3) the VLM's own floor: imports 11 s, quantising 4.3 s per boot (a pre-quantised int8 copy would save about 6 s: dropped for now, the gain is small for the extra file to keep in sync);
  (4) the 5.6 s `nv.service` NVIDIA script and `nvpmodel` at 21.5 s; (5) what else the desktop-less Ubuntu still starts (`systemd-analyze blame`).
- **[SOLVED, user 2026-12-10] Done 2026-12-08 (needs `scp` of the four files, or `deploy.sh ai vision qwen`, and a reboot): every duration in `drone_ai_server.py`, `int8_loader.py`, `ducale/qwen_server.py` and `vision-api.py` now uses `time.monotonic()`.** The Jetson's wall clock is set by `clock-sync` a minute into the boot (it jumped 113 min on 12-06 and 44 h on 12-08), which gave
  "model skeleton built on meta in 159358.5s" and `/vlm/health` `elapsed_s: 159442`. The status file now also carries `started_mono` / `since_mono` (the same clock in every process of a boot; the vision API falls back to the wall time for an older server); a test refuses a new `time.time() - ...` in those files.
  The rest of the entry below (log what a person waits for: seconds since the service started at each stage, one boot total) is still to do.
- **[SOLVED, user 2026-12-10] The timing lines in the Jetson logs say nothing useful ("model skeleton built on meta in 0.9s", "model ... loaded in 13.2 s").** The user's remark (2026-12-07): on the nano a "loaded in 0.1 s" is meaningless, the model is either ready or not.
  They are timers around one step: the skeleton line starts after the imports (about 6 s of `transformers` imports come before it and are in no line), and Qwen's "loaded in" leaves out its imports and its warm-up. They misled us today (the 21 s skeleton showed up only
  because the lines were read as a sequence). To do: log what a person waits for, **seconds since the service started, at each stage** (imports, weights in, warm-up done, ready), plus the wall-clock of the whole boot in one line, in `drone_ai_server.py`, `ducale/qwen_server.py` and `wait-for-vlm`;
  drop the per-step "in X s" lines or keep them only as detail under `--verbose`.
- **A more detailed plan for a VLM step: done for `zoom_on`, needs `scripts/deploy.sh ducale` only (no Jetson service change).** `zoom on X`
  is now a plan of three steps (encode, detect, zoom on the first detection; the refinement pass was dropped by choice), each a request to the camera API's existing
  endpoints (docs/ducale.md). Not run against the real Jetson yet. Left: the same kind of split for `ask_vlm` (snapshot + encode,
  question), and a "found N" result that names every object when there are several.
- **Questions to the VLM** ("describe the scene", "what is the man doing?", "how many cushions are there?"). Done in the code:
  the vision API already had `POST /vlm/query`, so the Jetson needs no change; `ducale` has a new tool `ask_vlm` (`vlm QUESTION`)
  and the dataset generator makes the questions (`gen_see`, EN and FR, always an English question). Done: trained as Qwen v10 (88.3 % frozen set) and deployed; question rows are 64 % exact match, but most failures are a good
  paraphrase or a French question turned into another question. Later: a longer answer for "describe the scene" (the API takes
  `brief: false`), an answer shown more prominently than a step result, and asking about a window of the view instead of the whole field.

- **[SOLVED, user 2026-12-10] A VLM question was far too slow on the Jetson (>11 s): found and fixed in the code, needs `scripts/deploy.sh ai`.** Cause: the
  int8 weights were dequantised on every call (`q.to(bf16) * scale`, two elementwise passes over every matrix), so a token cost
  446 ms instead of 71 ms. New `int8_kernels.py` (fused int8 GEMV for 1 to 8 tokens, vectorised dequantise for more, compiled with
  nvcc on first use) measured on the Jetson: token 446 -> 72 ms, short question 5.9 -> 1.1 s, prompt prefill 506 -> 190 ms, memory
  2.95 -> 2.72 GB. After deploying, check `describe the scene` in `ducale` (expect about 3 s: 1.8 s encoding + 1.1 s question).
  Done in the code, needs `scripts/deploy.sh ai vision ducale`: **the time split** (`ducale` shows `snapshot · encode · query · total`
  under the answer) and **a CUDA graph on the decode step** (`decode_graph.py`, on by default, `--no-cuda-graph` to turn off).
  Measured on the Jetson: token 72 -> 45 ms, short question 1.1 -> 0.79 s, answers identical to the version without the graph.
- **[SOLVED, user 2026-12-10] Faster VLM encoding with fewer image crops (to explore).** Encoding (about 1.9 s) is the largest part of a question and is
  compute-bound, so only fewer operations help. The model tiles the image into a grid of 378x378 crops plus a global one, and
  resizes the picture to the grid, so the camera resolution does not matter (any size from about 960x540 up gives the same grid);
  `max_crops` does. Computed from `image_crops.py` for a 16:9 frame: `max_crops=12` (default) 9 crops, seen at 1176x644;
  `8` 7 crops, 910x644; `6` 4 crops, 910x378 (half the vertical resolution); `4` 3 crops, 644x378; a snapshot of 640x360 or
  less 2 crops, 378x378. Expected encode time scales with the crop count (about 1.5, 0.85, 0.65, 0.45 s): an estimate, not measured.
  To do: add a `max_crops` option to the VLM server (default unchanged), run 12/8/6 on real camera frames and typical questions
  with greedy decoding on the Jetson (`drone-ai` stopped), compare the answers and the timings. `8` is the likely candidate (keeps
  the vertical resolution); `6` only for coarse questions such as "describe the scene". Not for `zoom_on`/detect without checking it.
  Also tried and rejected as a speed-up (no gain, see docs/vlm-speed.md): the HF quantised variants (GGUF, ONNX); llama.cpp has no
  detect/point and would mean a second runtime in an already swapping Jetson.
- **[SOLVED, user 2026-12-10] Qwen takes about 30 s to load on the Jetson (was about 7 s).** The model file reads in about 4 s but does not stay in the page
  cache; the Jetson has under 1.2 GB available with the VLM server running and uses swap. Not yet known where the rest goes
  (imports, CUDA setup, memory pressure): time the phases in `qwen_worker`. The first VLM encode after a quiet spell is also
  slower (3.4 s vs 2 s), probably the GPU clock idling at 306 MHz; `sudo jetson_clocks` would pin it (untested).
  At 25W (the chosen power mode) the first `describe the scene` after boot took 2.7 s of encoding against 1.4 s for the next ones: still a cold first call.
- **moondream2 on TensorRT: tried, measured, no gain, and the code is removed (docs/vlm-speed.md; last commit that had it: `a037d18`).** bf16 TensorRT engines (same outputs as PyTorch within bf16 noise) were not faster than PyTorch bf16 on the Orin Nano and used more memory (5.1 vs 4.2 GB): vision is
  compute-bound, decode is bandwidth-bound. W8A8 INT8 for the vision encoder does not work with plain calibration (activation outliers). The only thing left that could beat the PyTorch int8 path on memory is weight-only int8 under TensorRT with a fused dequantise
  kernel, which was not tried: reconsider only if memory becomes the problem.
- **[DONE, user 2026-12-10: the open items listed that day are all closed] An `openapi.yaml` for the HTTP APIs, served as a Swagger page (user's idea, 2026-12-09).** Today the endpoints are only described in prose (`docs/ducale.md`, `docs/drone-ai.md`) and in the code: the camera API (vision-api, port 8080: `/view`, `/snapshot`, `/vlm/query`, `/vlm/health`, detect, point, ...),
  the VLM server (8090) and the Qwen service (8091: `POST /llm`, `GET /llm/health`). To do: write one `openapi.yaml` that lists every GET and POST with its body, answer and error codes, and serve it with Swagger UI (a static page on the vision API, e.g. `/docs`, with the Swagger UI files vendored so that it works without internet in the field). Questions to settle: one file for the three services or one each; a test that fails when a route exists in the code and not in the yaml (or the other way round), so that the file cannot rot; whether to keep the hand-written style of the services (no framework) and only add the yaml, which is the cheap way.
- **Video: hardware decode and crop (done 2026-12-09, after a failed first attempt).** The 1 fps `/tmp/latest.jpg` branch was removed the same day (it only fed the VLM warm-up, which now has a fixed picture). The Orin Nano has no hardware H.264 encoder (no encoder device node; `x264enc` stays), but the MJPEG decode and the crop/scale now run on the Jetson's JPEG engine and VIC: `nvv4l2decoder mjpeg=1` then `nvvidconv` (crop as properties, fixed 1280x720 I420 output) for the stream and for `/snapshot`. Measured in the real service with the real camera, service stopped, `video-rtsp.py` started by hand and an RTSP client: correct picture, zoom animation to x3 and snapshots at three positions correct (X-Rect as asked), no copy errors, the process at about 73 % of one core where it was 178 % with `jpegdec` (decode alone: 36-45 ms of CPU a frame -> 6-9 ms). **The first attempt broke the stream** (split garbage picture, then solid green): it kept the software `videocrop` and copied each 4K frame out of NVMM with `nvvidconv`; with the crop changing, the copy failed (`NvBufSurfaceCopy: failed to copy / buffer size mismatch`). My tests missed it because they only checked that the pipeline ran, the grep looked for "error" and not "failed", and one test used `/tmp/latest.jpg` (written by the live service) as input. Rule now: no software element on a 4K frame out of NVMM (`tests/test_video_pipeline.py`). **Known small difference:** `nvvidconv` output is slightly flatter than `jpegdec`'s (blacks about 13 levels higher, whites a bit lower): a range conversion; not looked into, matters only if the VLM answers change (it takes the snapshots). **Left:** a flight-length run (heat, fps over minutes, several RTSP clients, `/snapshot` during a zoom animation); the contrast difference; the sw `VIEW_SCALER` switch is gone (the software crop cannot work with the NVMM frames).
- **[DONE, user 2026-12-10: the open items listed that day are all closed] Rethink the Wi-Fi management (user, 2026-12-10; started 2026-12-09: `scripts/link-test.py`, desk baseline in `~/ducale-link-tests.csv`).** Field report: a very long lag, then the frame arrived 10-15 s later, i.e. something buffered; `ffplay rtsp://...` was run with no options (the default demuxer/decoder buffering; try `-fflags nobuffer -flags low_delay`, and compare with a TCP vs UDP RTSP transport, which changes what a loss looks like). Wi-Fi drops seen on 12-05/12-06 (signal was fine on 12-06; USB -71 errors on the dongle). Questions to answer **by measuring, not by guessing**:
  - **5 GHz or 2.4 GHz?** 5 GHz: more channels and bandwidth, less crowded, but shorter range and walls hurt more; ch 36 is indoor-only in France and 80 MHz costs range. 2.4 GHz: longer range, but crowded, 20 MHz only, ~half the usable rate. Measure both (same place, same distances, 1/10/30/50 m, line of sight and an obstacle) with `link-test.py`, and the video itself (frames received, freezes) on each; also 5 GHz at 20/40 MHz on a non-indoor channel. The reliable link at 30-50 m is the requirement.
  - **Decision (user, 2026-12-10): missing frames are fine, so the video goes over UDP (RTP), not TCP.** A lost packet then costs a glitch until the next keyframe instead of a stall that grows into seconds of lag (TCP retransmits in order, which is a likely cause of the 10-15 s delay). Check what `ffplay rtsp://` really uses today (it tries UDP first, but the transport must be forced and confirmed: `-rtsp_transport udp`), and make sure the server offers UDP. Pair it with frequent keyframes or intra-refresh (x264 `key-int-max`/`intra-refresh`) so a glitch heals in well under a second, and low-latency player flags.
  - **What the video needs.** The stream is x264 at 10 Mbit/s (`video-rtsp.py`), so the link needs about 10 Mbit/s of steady throughput plus headroom for retries (say 20-30 Mbit/s of real UDP rate at the edge of range, and short gaps below ~100-200 ms). Measure the minimum bitrate that still gives a usable picture (e.g. 3, 5, 8 Mbit/s) at 1280x720: a lower rate at 50 m may beat a high rate that stalls. Possible follow-ups: adaptive bitrate from the link rate, intra-refresh/frequent keyframes so a loss heals fast, FEC.
  - **Measured so far (2026-12-10, `~/ducale-link-tests.csv`):** 5 GHz ch 36/40 80 MHz at the Jetson: -42 dBm at 1 m, -63 at 5 m, -70 dBm behind a wall at 10 m, 0-0.01 % UDP loss at 12 Mbit/s, rates 390 down to 117 Mbit/s; recurring ~120 ms silences. **2.4 GHz ch 13 20 MHz was worse in this building** (more signal, +6 dB at 5 m, but multi-second ping behind the wall, p99 gap 15 ms vs 2 ms, 26 Mbit/s tx at -63 dBm; 5 networks on each of ch 1/6/11, Bluetooth on the same hub); repeat on the field before deciding. hostapd moves its primary channel 36 -> 40 by itself (neighbour beacons). Switching by hand needs `hotspot-dhcp` started too (it is not part of `hotspot`).
  - **Channel/width test at a fixed spot, 2 m cable (2026-12-10, `scripts/wifi-switch.sh`).** Laptop hears the Jetson at -45 dBm on both ch 36 (80 MHz) and ch 149 (40 MHz): the Jetson's transmit power does **not** follow the regulatory cap (23 vs 13 dBm); my earlier 'ch 149 is 10-15 dB worse at 5/10 m' was mostly the walking position. The **uplink is 12 dB worse on ch 149** (the Jetson hears the laptop at -54 vs -42 dBm; cause open: the laptop's own cap on that band or the dongle's receive at 5.7 GHz); the Tx rate is 150 vs 292 Mbit/s (40 vs 80 MHz), still >10x the video. **DFS channels (100...) do not work as an AP on this dongle:** hostapd `DFS start_dfs_cac() failed, -1` (the mt7921u cannot be a DFS master), so the outdoor-legal 5 GHz choice is ch 149-165 only (13 dBm cap, not enforced on the Jetson's downlink as measured). Left: the 10 m line-of-sight run per width, a 149-80 vs 149-20 comparison, the uplink question.
  - **Decision (user, 2026-12-10): stop the radio investigation, keep 5 GHz channel 36 (hostapd's own choice of 36/40, 80 MHz).** Nothing we tried improved the video: 2.4 GHz was worse in this building, 40/20 MHz and ch 149 gave no gain at the fixed spot, DFS cannot run, txpower cannot be set. **Note: ch 36-48 is indoor-only in France (NO-OUTDOOR); flying on it outdoors is the operator's call.** **The hotspot-watchdog was ground-tested the same day and works** (unbind/bind of USB 1-2.1: wlan1 gone 20:18:31, hotspot and DHCP restarted 10 s later, SSID/channel/IP right); the USB error-storm reset path was not exercised. Still open and not radio: the **10-15 s lag was never reproduced** (desk: 20 fps, no loss on UDP or TCP) - use `ffplay -fflags nobuffer -flags low_delay -rtsp_transport udp`; laptop side, give `JetsonNano5GHz` a higher autoconnect priority so the laptop comes back to it after a dropout (it fell back to the home Wi-Fi in the test); the link speed in the TUI; the uplink question on ch 149; the 10 m line of sight and a 30-50 m range test on the field.
  - **Dongle and radio.** Where the MT7921U dongle is plugged (USB 2 hub shared with the camera, cable, distance to the ESC); the PCIe RTL8822CE as the AP instead (A/B); txpower (iw says 3 dBm: **measured 2026-12-10, `iw dev wlan1 set txpower fixed 2000` and `fixed 0` are accepted (exit 0) but change nothing: readback stays 3.00 dBm and the laptop's reading of the AP stayed at -39 dBm in both cases, so the mt7921u driver ignores it; dropped**; the real power is the firmware's, unknown); the hotspot-watchdog was never exercised on the ground (unbind/bind the USB port); channel and width choice for outdoors in France.
  - **Link quality in the TUI.** The `/health` round-trip in ms is black or white (it answers or it does not) and says nothing about the quality of the link. Better: show the **link speed in Mbit/s** (the Jetson's `iw dev wlan1 station dump`: tx/rx bitrate, signal, tx retries/failed; or the laptop's own), plus the signal in dBm and maybe the retry rate, with the ping loss over the last seconds. Needs a small endpoint on the Jetson (or the wifi-monitor data) that the TUI polls; decide whether the number is the PHY rate (what the radios negotiated, optimistic) or a measured throughput (honest but costs traffic).

## Ideas (not started; written down from a brainstorm, nothing here is checked against the code)

Interface
- **Show the token counts of Qwen and moondream2, like Claude Code does (asked 2026-12-15; not started, nothing counts tokens today).** The models are
  local so there is no bill; the point is a load and speed gauge, since latency follows the counts (Qwen: about 37 ms a generated token on the
  Jetson, so a 10-step plan of up to ~150 tokens is slow and "go forward 10 m" at ~9 tokens is not). Per turn and per session: **Qwen** input tokens
  (~30), output tokens, ms per token; **moondream2** the image encode (the biggest part of a question, about 1.9 s; the image-token count per crop is
  not known here, read it from the model rather than quote a number), prompt tokens, answer tokens. Shown as one grey line under the result
  (e.g. `qwen 31->9 tok, 0.4 s   vlm 1 crop, 12->40 tok, 2.3 s`) with a session total in the status bar, hideable; and written into the
  `~/logs/ducale/*.jsonl` events so sessions can be compared and the video timings come from data. Where: the `/llm` and VLM responses return a
  `usage` block (the counts already exist inside the generation loops, so it is cheap), the client and the TUI read it; an old server without `usage`
  just shows nothing. Needs `./scripts/deploy.sh ai qwen ducale`. Counts and ms per token only, no invented cost figure.
- **Take a quick look at the ducale TUI from a Mac (a design check; asked 2026-12-14).** Short, no work planned until it is seen. Things likely to differ
  there, from what the TUI uses: the colours are 24-bit hex (Claude orange `#d77757`, its shimmer `#eb9f7f`, auto-mode gold `#ffc107`, grey `#999999`), and macOS's
  Terminal.app has 256 colours only (iTerm2, Ghostty, Kitty and WezTerm have true colour), so the orange may come out as a different tone and the shimmer may
  not show; the symbols (`●` blinking disk, `○`, `⎿`, `❯`, `✻`, `⏵⏵`, `⏸`) depend on the terminal's font and may be wide or missing; the keys (Shift+Tab to
  cycle the mode, Esc to hold, Tab for the suggestion, Ctrl-D, Ctrl-C) and what the Option and Command keys do in each terminal; mouse clicks and the
  focus rule; a narrow or small window; light and dark themes (the prompt chevron is forced white: unreadable on a light background?). To do: run
  `ssh nano ducale` (or `ducale` with `--dry-run` locally) from the Mac in Terminal.app and in iTerm2, look at the TUI with a few turns (a plan,
  a failure, the "Next steps" lines), and note what to adapt (a 256-colour fallback, safer symbols, a light-background palette).
- **Multi-step missions from one sentence** ("fly to the red car, circle it twice, then come back"; "if the battery is under 30 %,
  return"). Qwen already emits a command list, so this is mostly dataset work: sequences and conditions in the generator.
- **Follow-up context** ("go a bit further", "do that again", "now the other side"): a short history in the prompt and training data for it.
- **Pronouns inside one sentence (asked 2026-12-15; nothing measured).** "zoom on the man, describe him, and get closer to him" instead of
  "zoom on the man, describe the man, get closer to the man". Qwen already plans several steps from one sentence; the open point is only whether
  "him / her / it / them / its" ends up as the same object in each step (and "its license plate" in the car mission of the video). Not known whether
  the training rows contain such sentences. **First step: measure** v22 on 20-30 such sentences on the laptop (no retrain, no Jetson). If it
  fails there are two ways: pronoun rows in the generator and a retrain (the proper fix), or a small text rule before Qwen that puts the noun of
  the first step back in place of the pronoun (no retrain, but it breaks on odd sentences). Drop it if v22 already gets it right.
- **Confirmation before irreversible actions**, built on the existing clarification step.
- **Voice input**: a local speech-to-text model (e.g. Whisper small) in front of the same pipeline.

Flight
- **Orbit around a GPS position: first version done (`orbit LAT LON`; docs/ducale.md), needs the v15 retrain to be typed in natural language, deploying, and a flight in SITL.** The radius is the drone's
  distance from the centre (at least 3 m) so that it enters the orbit at once; same altitude; clockwise; nose to the centre; speed 5 m/s (`sqrt(3 x radius)` for small circles). Tested with the dry-run link and a mocked MAVLink (the message
  is the one tried on SITL on 2026-11-18: accepted, POSCTL / orbit sub-mode, held the radius within 0.3 m, `DO_SET_MODE` LOITER stopped it). **Not yet run through ducale on SITL**: take off, `orbit` around a point 30 m
  away, watch the mode and the distance, `hover`. PX4's own limits on the radius and speed are not measured (a huge radius may be clamped or refused; the gate caps the distance at 1000 m). **One lap by default, the step stays running until it is flown, then it holds (2026-11-19; `ORBIT_LAPS`).** Left: radius, speed,
  direction and laps from the sentence ("orbit 20 m around ...", "counter-clockwise", "two laps"; a lap is `2*pi*radius/speed`, then hover); "orbit around the person" is DONE in the code (`circle the person`, `orbit_object`: localize, then orbit; docs/ducale.md), **needs the v16 retrain** (the data is in the generator) and a try on the real drone; a negative radius (counter-clockwise), a far centre and the yaw behaviours were never tried; the real drone.

Calibration
- **Camera intrinsics: first result in, a second recording would improve it** (docs/calibration.md, `tools/calibration/`). Done: fisheye
  k1,k2 model at 3840x2160 from 35 slow frames, 0.58 px reprojection error (0.62 held out). Limits found: the board moved all the time (error
  0.5 px below 6 px/frame, 3 px above 13), and nothing was seen in the top quarter of the image nor much at the left and right edges, so
  the distortion there is extrapolated (the polynomial models disagree by up to 300 px in the unseen corners). To do: record again
  stopping about 1 s on each pose, with the board in the top, the corners and the edges, near and far, tilted; focus fixed; then run
  `calibrate.py` again and compare (expect about 0.3 px). Also: use the intrinsics for something (undistort the stream, pixel to
  bearing for "go to what you see" and the orbit around a detected person), and a check that the focus does not drift between flights.

Localization
- **Localize an object on the map: first version done (`localize X`; docs/ducale.md), needs deploying, a v13 retrain to be typed in natural language, and a check
  against the real drone.** The geometry is tested (hand-computed cases for the signs, a round trip through OpenCV's own fisheye projection, the whole tool with a
  fake camera). Not checked on hardware: put an object at a measured place (tape measure and the drone's own GPS reading), fly at 5 and 10 m, and compare; expect a
  metre or two near the drone. Things that will limit it: the camera tilt is 20° as said by hand, not calibrated (a 2° error is 0.4 m per 10 m of distance at that
  height... more near the horizon); the flat-ground assumption; the GNSS error (1.5 m is assumed); the delay between the picture and the attitude. Ideas:
  calibrate the mount (roll, pitch, yaw offsets) by placing the drone over a marker at a known place; use the optical axis as the check; "fly to the person" built
  on the position (goto_gps a few metres short of it, a different tool and a safety question); a rangefinder or the terrain height instead of "flat at home's height";
  localize while tracking (use the tracker's box instead of asking the VLM again).

- **Search by turning: first version done (`search the person`; docs/ducale.md), understood by Qwen v17 (89.7 % on its test rows); needs deploying and a try on the real drone.** Whole field of view, 90° steps to the right,
  four views, stops facing the object, turns back if it never finds it. Tested with a fake camera that sees the object only within 50° of its bearing (found at once, behind, to the left, at the last view, never found from three start headings: back
  at the start heading, never moves from its place). Not checked on hardware: the real yaw rate and the 5° tolerance of the turn, whether the whole 360° is covered in practice (112° field of view, camera 20° down: objects high up or near the horizon may be missed), the time of a full miss (about 30 s).
  Ideas: the direction and the angle in the sentence ("search to the left", "look behind you for ..."), a vertical search (the camera has no tilt), more views when the field of view is narrower, search while holding a larger area (move, then turn), and "search then" shortcuts ("look for the person and orbit it" is already two tools chained).

Perception
- **Is there room for the original bf16 moondream2 now that VLM + Qwen + CUDA are one process? (asked 2026-12-14; from the numbers in docs/drone-ai.md and
  docs/vlm-speed.md, not re-measured).** The case for it: the int8 path dequantises every weight on every forward pass, so a token costs 446 ms against 71 ms in
  bf16 and a short question on an encoded image 5.9 s against 1.0 s (image encoding 2.2 s against 1.7 s): VLM answers, `detect` and `track` all get faster.
  The cost: bf16 uses 4.20 GB against 2.95 GB (about **1.25 GB more**; `--no-int8` says about 1.3 GB). Today the server uses 6.5 to 6.6 GB with
  `MemAvailable` at 780 to 830 MB, so as it stands **it does not fit** (about 0.5 GB short), and the first test that loaded a full second fp16 copy made the
  board unresponsive and reboot. Where 0.5 GB or more could come from, to measure one by one: stopping the desktop session on the Jetson (the 2.3 GB baseline
  includes it; the board is headless in flight), Qwen with int8 linears (-0.35 GB, but it costs speed and was left off), the KV cache (about 400 MB, sized for
  what length?), the video pipeline's buffers and the tracker's 50 MB ring, swap/zram as a safety net (not a plan: it would stall the model), and the middle
  road in docs/vlm-speed.md: weight-only int8 or fp8 with a **fast kernel** instead of today's dequantise-on-access, which would keep the memory and get most of
  the speed. Run it only with the memory watchdog (`--watchdog-mb`) on, and check the 12-13 freezes first (memory pressure was one hypothesis).
- **Undistort the video with the intrinsics? And the video recording: both to investigate with care (asked 2026-12-14; nothing measured).** The
  intrinsics exist (docs/calibration.md, a fisheye model). Question: should the stream (and the tracker's frames) be undistorted, at what CPU/RAM cost on the
  Orin Nano, which is already at its limit (x264 ultrafast on the CPU, Qwen + VLM in 7.6 GB, a freeze under memory pressure is one hypothesis for the 12-13 link
  losses). Notes from what I know, to be checked on the board: the ISP of the Orin Nano is for **CSI** cameras (Argus); a **USB** camera does not go through
  it, its image processing (exposure, white balance, sharpness) is done inside the camera and is only reachable through the UVC controls (`v4l2-ctl`,
  as `video-streaming.service` already does for contrast and sharpness), so there is probably nothing of the Jetson's ISP to use. What the Jetson has is the
  JPEG engine (decode, used now) and the VIC (crop and scale, used now); the VIC does no lens undistortion as far as I know. Candidates for the undistortion:
  a precomputed remap on the GPU (OpenCV CUDA `remap`, or DeepStream's `nvdewarper`), or doing it only where it matters (undistort the few points the
  localization uses instead of the picture: nearly free, and the geometry already accounts for it) and the tracker's 960 x 540 grey frames only. To measure
  first: the CPU/GPU/RAM cost of each, and whether the distortion changes anything we use (localization error, tracking) before paying for it.
  **Video recording** (dropped from the tracker work on purpose): useful to replay and tune trackers and to debug flights, but it costs CPU (an encode),
  RAM (buffers) and disk. To investigate: record the camera's MJPEG as it comes (no decode or encode, so almost no CPU, but ~10-20 MB/s of disk) or the
  1280 x 720 stream's H.264 (free: already encoded, ~4-5 GB an hour), segmented files so that a power cut loses little, a free-space guard that stops the
  recording, only while armed or on request, and a measurement of the video frame rate and the free memory with it on, before deciding.
  **2026-12-15, first version written (not deployed, not measured on the Jetson):** a Camera tab on the web page (Start / Stop), `POST /record/start|stop` and
  `GET /record` on the video service, an H.264 MP4 of the whole field of view **in colour at 1280x720** (a branch of its own in the pipeline, copied only
  while recording; refused while a tracking runs) with the real time of each picture, named after the date and time, in `/data/video` (the NVMe), `DATE.events.jsonl` next
  to it, and `tools/tracker_replay/replay.py` to compare MIL, KCF and CSRT on it (it turns the pictures into the tracker's 960x540 grey; the start is a
  `--box` and `--at`, since nothing is tracked while recording). Not what was first listed above: not the camera's MJPEG, not the crop's stream (that one
  would be free, already encoded, but it moves with the zoom). To do: **measure the CPU of the x264 encode at 1280x720 on the Jetson** (6 cores shared with the
  stream's own encode; `DUCALE_RECORD_W/H` = 960/540 is the fallback), the MP4's size an hour (`DUCALE_RECORD_QP`, 23 now), the "record video" typed in
  ducale entry below. Then the first real comparison of MIL and CSRT (CSRT needs the contrib OpenCV in `~/drone-ai/pylib`, see the tracking entry).
- **The VLM's KV cache: memory and speed (asked 2026-12-14; nothing measured).** It is created at the first encode and takes about 400 MB
  (docs/drone-ai.md), so it is part of the memory question just above. To look at: how long a context it is sized for against what we really use (an image
  is about 730 tokens, a question and an answer a few dozen; a smaller allocation frees memory at once); a KV cache in fp8 or int8 (half the memory, a little
  accuracy to check); and the speed side, where the cache can save work: (1) the image prefill (730 tokens, 0.6 s in bf16, 0.96 s in int8) is paid for every
  question, so several questions on the same encoded image (`describe`, then `how many`, then `detect`) could reuse the cached image prefix instead of
  recomputing it (to check what moondream's `encode_image` and `query` already keep); (2) the same idea for Qwen, whose system prompt and chat template are
  identical for every command, so their KV could be computed once at start-up (docs/drone-ai.md notes it, not done; the prefill is about 110 ms of the 146 ms
  of a `land`); (3) the 446 ms a token of the int8 path is not a cache problem (it is the dequantisation), so the cache will not fix that one. Measure how
  much each of these saves on a real session before building any.
- **"record video" / "stop video recording" typed in ducale (asked 2026-12-14; not started).** An on-demand recording instead of an always-on one, which
  answers most of the CPU, RAM and disk worry of the recording entry above: nothing runs until the pilot asks. What it would take: two new tools
  (`record` and `stop_record`, with the verbs in `ducale/language.py`), the sentences in the command model's data (then a retrain and the acceptance and
  safety gates: "record video", "start recording", "stop the recording", "stop recording" must not collide with `untrack`, `hover` or a hold), a
  `POST /record` and `/record/stop` on the video service (a recording branch with a valve, closed until asked, like the tracker's), the status bar line
  ("recording 02:13") and a result sentence ("I started recording" / "I stopped recording, 412 MB"). Questions: what to record (the camera's MJPEG
  as it comes, or the 1280 x 720 stream's H.264; whole view or the current crop), where (the Jetson's disk, segmented files named by the session time so
  they line up with the ducale log and the tlog), a free-space guard that stops it by itself (and says so), a maximum length, and what happens when
  ducale closes or the drone lands (keep recording, or stop?). Both commands are not flight commands, so they are safe to chain ("take off then record
  video"). Measure the frame rate and the free memory with it running before deciding the format.
- **Rethink the radio link (asked 2026-12-14; nothing decided, nothing tested).** What is liked: Wi-Fi is convenient, the laptop is the ground unit, no extra
  box on the ground. What is not: (1) the **range** (a 5 GHz access point, channel 36, on a USB dongle: `wlan1`, a BrosTrend AXE3000 (WiFi 6E, tri-band, USB 3.0, MediaTek MT7921AU, external antenna, about 91 x 58 x 93 mm; the weight
  found online, 30 g, is unverified: weigh it); 5 GHz carries less far than 2.4 GHz and
  does not like obstacles; the field tests stopped at 10 to 50 m: docs/network.md), (2) the **big USB dongle** hanging on the drone, which unbalances it (the
  Jetson's own M.2 Wi-Fi card, `wlP1p1s0`, is the client of the home network; to check why the access point is not on it: AP mode, 5 GHz or antenna limits).
  What the link has to carry: MAVLink (a few tens of kbit/s, the critical part: the pilot must never lose it), the 10 Mbit/s H.264 view, the ssh session of
  ducale, QGC. Options to compare, each with what it keeps and what it loses:
  (a) **keep Wi-Fi, fix the antennas**: a directional or higher-gain antenna on the laptop side (a USB Wi-Fi adapter with a panel or Yagi antenna), a real
  antenna on the drone instead of the dongle's, 2.4 GHz for range (slower, more crowded) or a lower video bitrate with distance; cheapest, still limited to a few hundred metres at best;
  (b) **[TESTED 2026-12-14, FAILS: dropped, see the result below]** move the access point onto the Jetson's own M.2 card with an external antenna on a short cable (no dongle at all), if the card and driver can do AP mode at the
  power and band wanted. A candidate found online (2026-12-14): Yahboom's "8822CE NGW" M.2 card for the Jetson (Realtek RTL8822CE, 2x2 802.11ac, 2.4 and 5 GHz,
  Bluetooth, two 3 dBi rotating antennas on short pigtails, about 10 USD; the seller says plug and play on JetPack 6, the reviews are Nano B01 ones from 2021).
  Notes: the Orin Nano dev kit already comes with an M.2 Wi-Fi card that is, I believe, this same chip (an AzureWave module, RTL8822CE; to confirm with
  `lspci` and `iw dev` on the Jetson), so this is probably **the same radio as the one already on the board with better antennas, not a better radio**; 802.11ac
  is slower than the dongle's WiFi 6E, but range is mostly transmit power (set by the regulations, about the same for both), antenna gain and where the
  antennas sit, not the standard; the gain would come from getting the antennas out to the airframe (away from the heatsink and carbon) and from the ground antenna.
  To check on the Jetson, read-only: `iw list` ("valid interface combinations" shows whether AP mode works on that card and with what), `iw reg get`, the driver
  in use (`lsmod`, `dmesg`), and an AP test on it on the bench before a flight. The weight gain is real: the card and two antennas weigh a few grams and sit on the
  carrier, against a dongle of about 30 g hanging off a USB port;
  (c) **split the link**: MAVLink on a long-range telemetry radio (868 or 915 MHz, SiK or ELRS-style, a few grams, kilometres) so control never depends on
  Wi-Fi, and Wi-Fi only for video and the ducale session at short range; the cost is a ground radio on a USB port of the laptop (a small module, not a ground unit)
  and the TUI/QGC pointing at it; the best answer to "I must always have control";
  (d) **a long-range IP radio** (a Wi-Fi-like or mesh module made for drones: more power, better antennas, kilometres; light ones exist, they are expensive and
  have a ground side);
  (e) **cellular (4G/5G)** modem on the drone: no range limit where there is coverage, but latency and drop-outs, an operator subscription, a relay or VPN to
  reach the drone from the laptop, and rules of use; to think about for beyond-line-of-sight only;
  (f) **Wi-Fi HaLow (802.11ah, 900 MHz)**: long range and one radio, but a few Mbit/s, so no 10 Mbit/s video (lower bitrate or a smaller picture).
  **Result of the M.2 test (2026-12-14, `scripts/wifi-switch.sh m2-36`, the RTL8822CE as the AP on channel 36, 1 m from the laptop): it does not work.** Signal was good
  (-33 dBm at the laptop, -38 [-38, -41] at the Jetson: both antenna chains are connected, no retries, no failures) but the data path was not: ping loss 17 %,
  round trips up to 15 s (average 6.6 s), and ssh to the Jetson timed out. The card's transmit queue was stuck: in 173 s it sent 183 packets (23 KB), dropped
  286 and held 29 more, against 152,000 packets sent by the dongle earlier. So it is a driver problem (the in-kernel `rtw88_8822ce` in AP mode), not range. Not
  looked into (dmesg and the hostapd log need sudo): a retry with `rtw88_pci disable_aspm=1` and the Realtek power-save modes off was judged a rabbit hole. **Consequences:**
  the Yahboom "8822CE NGW" M.2 card is the same chip and driver, so it would very likely fail the same way as an AP: **do not buy it for that**; the Waveshare
  AC8265 (Intel, `iwlwifi`) is a different driver but Intel cards are reported to be poor access points, especially on 5 GHz (not verified): not worth a try
  either; the dongle (mt7921u) stays the AP. What is left, all cheap: its antenna (is it detachable? RP-SMA?), 2.4 GHz for range (`wifi-switch.sh 24-1`), where it is
  plugged in on the airframe, and the **outdoor range test beyond 10 m, never done**. Also measured that day: the dongle's `txpower 3 dBm` is a reporting quirk
  (the link is symmetric: the Jetson hears the laptop, 22 dBm, at -36 dBm and the laptop hears the Jetson at -39 dBm; already noted on 2026-12-10), and its downlink
  runs at one spatial stream, which is the laptop's receiver limit (the M.2 card showed the same), not a dongle weakness. The new modes of `wifi-switch.sh`
  (`m2-36`, `m2-24-1`, `24-1`, `24-6`) are kept for tests.
  Things to measure before choosing: the real range and throughput of today's link (iperf and the RSSI against distance, on the ground and in flight, and the
  12-13 stalls, which a radio problem could also explain), the dongle's weight and where the balance moves, and how much of the link the video really needs
  (10 Mbit/s today, lower with a smaller picture or the tracking done on board, as it now is). Check the legal side of any transmitter (power and band) for where it flies.
- **A virtual gimbal: compensate the drone's pitch and roll in the view (asked 2026-12-14; not started).** The camera is fixed to the airframe (about 20° down),
  so the picture tilts and nods with the drone; the idea is to use the attitude (`ATTITUDE` roll and pitch, already in `State`) to move and rotate the crop
  window so that the view stays level, like a gimbal, at the cost of cropping in. What it involves, from the code (nothing tested): **pitch** is a vertical
  shift of the crop window, which the per-frame crop in `video-rtsp.py` already does for every frame (`crop_probe`, no extra cost); **roll** is a rotation
  of the picture, and the VIC's crop (`nvvidconv`) cannot rotate by an arbitrary angle (only 90° steps and flips), so it needs a warp on the GPU
  (OpenCV CUDA `warpAffine`, or `nvdewarper`) or in the encoder's input, a real CPU/GPU/RAM cost on this board to measure first. Things to settle:
  (1) the crop needs margin: at x1 the view is the whole sensor, so nothing is left to shift, it only works from about x1.3 up (the amount of roll and pitch that
  can be absorbed depends on the zoom); (2) **time alignment**: the attitude arrives by MAVLink (`ATTITUDE`, 10 to 50 Hz, with its own latency) and must be matched
  to the frame it belongs to, and a rolling shutter adds a skew inside the frame, so a poor alignment would make the picture shake instead of calming it;
  (3) **every consumer of the picture must agree with it**: the lesson of the removed RC wheel (the stream view had a vertical offset the detection snapshot did
  not, so "zoom on the soccer goal" showed the sky: `NoRcWheel` in tests/test_video_pipeline.py): the snapshots for the VLM, the tracker's frames, the `view_x,
  view_y` pixel API and `zoom_on` must all be in the same frame, stabilised or not, with one clear rule; (4) **localization** assumes the real camera pose
  (the drone's attitude and the 20° mount): if the pictures are stabilised, either the localization uses the virtual camera's attitude (level, 20° down) or it
  keeps unstabilised snapshots; (5) the tracker would see a calmer picture, which may help the in-flight tracking problem (vibration is another matter: it is
  fast and small, above what a 10 to 50 Hz attitude can follow, so this would help with the slow motion of banking and pitching, not with vibration: for that
  a frame-to-frame motion estimate on the picture itself is the tool, see the tracking entry). Measure before building: how much the picture really
  rolls and pitches in the flights we have (tlog `ATTITUDE` against the video), to see if it is a few degrees (worth a crop) or often more (the crop would eat the view).
- **Buy a CSI camera with a smaller field of view? (asked 2026-12-14; a purchase to think about, nothing tested).** Why it could pay: with a narrower lens
  the same pixels cover fewer degrees, so a person or a car far away is bigger in the picture (the VLM's `detect`, the tracker and the localization all work
  better on more pixels), where today the "zoom" is a crop of a wide 4K picture. A CSI sensor also goes through the Jetson's ISP (Argus: debayer, denoise,
  auto-exposure in hardware), gives raw frames with a lower latency and no MJPEG (no JPEG decode, which frees the JPEG engine and some memory bandwidth),
  and it answers the earlier "is there an ISP" question: yes, for CSI only. What it costs and what to check first: (1) a narrower view means the object
  leaves the picture faster and the vibration is magnified, so tracking gets harder, not easier, unless the stabilisation is solved (the whole-view
  fallback of `zoom_on` / `search` would find less); (2) **everything calibrated for this camera is redone**: the intrinsics (docs/calibration.md),
  `camera_model.json` (mount tilt, offsets), and the geometry that assumes a field of view; (3) the video pipeline is written for a 3840 x 2160 MJPEG USB source
  (`v4l2src` + `nvv4l2decoder mjpeg=1`): a CSI source is `nvarguscamerasrc` (NVMM, no decode), a different front end and probably simpler, but the crop and
  snapshot branches and the 4K assumptions (`SRC_W`, `SRC_H`) have to follow; (4) the Orin Nano carrier board's CSI connector (which one, how many lanes) and
  the **flat cable length** (CSI cables are short, around 15 to 30 cm, against a USB cable): where the camera sits on the airframe; (5) driver support in the
  installed JetPack: a sensor with a driver in JetPack or from the vendor for this L4T release (the IMX477 with a swappable M12 or CS lens is the usual
  choice; to confirm before buying), and rolling shutter under vibration; (6) the cheaper first experiment: if the current USB camera has a **swappable lens**
  (M12), a narrower lens is a few euros and keeps the whole pipeline; also keep in mind what the digital zoom already gives: the x3 view is a 1:1 crop of the
  sensor, 1280 pixels across the view, whereas a lens 3 times narrower would put 3840 pixels across that same angle (3 times the detail on the target, if the
  lens is sharp enough: the present lens's real resolution at the edge is not known). Decide with a measurement: at the
  distances flown, how many pixels is the target at x1, x3 and with a narrower lens, and where do `detect` and the tracker stop working.
- **Try CSRT for the tracker (asked 2026-12-14).** The Jetson's OpenCV (JetPack, 4.8.0) has no CSRT or KCF, so `track` has been running on MIL, the weakest of
  the three; every flight so far, including the one where tracking failed, used it (to confirm: `track` says which tracker it started, and `GET /track` shows it).
  The code already prefers a contrib build put in `~/drone-ai/pylib` (`opencv_dir()` in `ducale/tracking.py`; the video service imports the same code from
  `$DUCALE_HOME`, so it sees it too), nothing else to change. How to get it there, in order of preference (nothing of this was run, the Jetson was off):
  (1) **download on the laptop, copy to the board** (the Jetson may have no internet on the hotspot):
  `pip download --no-deps --only-binary=:all: --platform manylinux2014_aarch64 --python-version 3.10 --implementation cp --abi cp310 opencv-contrib-python-headless==4.8.1.78 -d /tmp/wheels`,
  then `scp` the wheel and, on the Jetson, `pip3 install --target ~/drone-ai/pylib --no-deps /path/to/the.whl`; (2) the same `pip3 install` directly if the
  Jetson has internet over USB. Notes: pin a version close to JetPack's 4.8.0 and **numpy 1.x** (a wheel built for numpy 2 breaks on the system numpy: `--no-deps`
  keeps the system one, so check `import cv2` works); the board's python is 3.10 on L4T R36 (to confirm with `python3 --version`); use the **headless** wheel (no GUI
  libraries); it is CPU-only OpenCV, which is all the tracker needs (the system OpenCV stays for everything else, as it is not replaced); the folder is
  isolated, so removing `pylib` undoes it. Then compare MIL, KCF and CSRT on the same recorded clips (this is where a recording helps), CSRT being
  slower per frame (check the frame rate on the board: the tracker now sees 20 frames a second).
  Alternative if the wheel does not work: build OpenCV with the contrib modules on the Jetson (hours, and memory-hungry on this board: avoid).
- **Tracking: first version done (`track X`, `untrack`; docs/ducale.md); v11 understands it (92.8 % on its test rows); needs deploying and a try on the real
  Jetson.** The data is in the generator (`gen_track`: EN and FR, "track the person", "suis la voiture", "start the tracking on the bike",
  "follow the car", about 60 % things that move; `gen_untrack`; chains such as "take off then track the person"). Not run on the Jetson yet: to
  measure there are the snapshot rate (a recorder polls `/snapshot`, up to 12 a second; it may cost video frame rate), the tracker's speed (CSRT on
  1280x720 on that CPU; KCF or MIL are the fallbacks, `DUCALE_TRACKER`), the OpenCV build (`python3 -c "import cv2; print(cv2.__version__)"`, contrib
  for CSRT/KCF) and how well the crop keeps up with a walking person. Possible next steps: re-detect with the VLM to reacquire a lost object; change the
  zoom as the object gets bigger or smaller; choose which match to follow ("the one on the left"); follow with the drone itself (a different tool:
  it moves the vehicle); track several objects.
- **Scene memory**: log a short VLM description plus position every few seconds, to answer "where did I see the painting?" or
  "what changed since last time?".
- **Cheaper VLM use**: fewer crops (see Improvements), cache answers while the view is unchanged, a tiny detector running all the
  time and the VLM only on demand.

Architecture
- **An MCP server for the drone (idea, not started).** Expose ducale's tools (`ducale/registry.py`: name, summary, typed args) as a
  Model Context Protocol server (official Python SDK, `ducale/mcp_server.py`, stdio or local HTTP), so any model can drive the drone
  through the same safety gate and executor. Mapping: `tools/list` from `TOOLS`; `tools/call` through validation, gate and executor;
  telemetry (`q`) and the camera as resources; `Tool.stages` as progress notifications; Esc/hold as cancellation; manual-mode
  confirmation as an elicitation. Estimated at 150-250 lines, the registry does most of the work.
  Order: (1) the server, tested with a fake link; (2) an adapter so the current Qwen keeps working as the front end (sentence ->
  compact commands -> MCP calls), nothing retrained; (3) later a large-model client (e.g. Claude, on the laptop or the ground side, needs a
  link) for open-ended requests ("inspect the room and tell me what is on the table"); (4) only if wanted, Qwen as a real tool-calling
  client, which needs a retrain on the dataset re-rendered as JSON tool calls (a 0.5B model will not read a long tool list reliably in
  the prompt).
  Rules to keep: the safety gate lives in the server and never trusts the client; the gate checks plans on a predicted state, so the
  server must keep that state per session and check each call against it and against the real vehicle; flight actions need confirmation
  in manual mode; local or USB link only (no open network port); `hold` and `rtl` always available and offline, whatever model is
  connected. Fix the `rtl`/`rth` bug (see Bugs) first: that path must be reliable under any brain.

Reliability and safety (before real flights)
- **Opt-in SITL rehearsal**: replay a list of sentences and record what the vehicle did, to catch regressions earlier (the scripted
  tests were removed by choice, so it must stay optional and never command an armed or flying vehicle).
- **Clear failsafe rule for each lost link**: camera API, model, MAVLink. Today flight commands are refused when the drone goes quiet.
- **Replayable flight log**: prompt, parsed commands, safety decision and telemetry on one timeline.

Models
- **A harder eval set for Qwen**: typos, mixed English/French, indirect phrasing ("it's cold, get me closer to the window"), and
  negative cases that must be refused. Retrain v10 first (see Bugs), then measure against this set.
- **Compare a larger text model (about 1.5B)** with the 0.5B on the same frozen set. The Jetson's memory is the limit: measure first.

Communication
- **A YouTube video of the project (some day).** Idea: show how simple bricks ("describe the scene", "go forward 10 m", "zoom on the
  laptop") compose into a real mission ("take off, find a person in the scene, then orbit around them"). Suggestions so far:
  - *Shape:* hook with the final mission running (30 s), then rebuild it brick by brick: one sentence, one tool, one visible
    effect each, in the order ask_vlm -> zoom_on -> move -> turn -> orbit; then chain them in one sentence; end on the full
    mission on the real drone. A last act on what makes it possible: the registry, the small fine-tuned Qwen (0.5B, on the
    Jetson, offline), the safety gate.
  - *The plan view is the star:* the three-step zoom, the "safety ok" line, the curl under each step show the machinery without
    talking about it. Show the gate refusing something ("go forward 100 m", "take off" while flying) and the hold on Esc.
  - *Be honest on camera:* a failure left in (the `rtl` mis-read once it is fixed, a missed detection, "A completely black image")
    makes the video more believable than a clean run.
  - *Picture:* split screen of the terminal UI, the drone camera and Gazebo (or the real drone from outside); timings on screen
    (encode 1.9 s, question 0.8 s, token 45 ms) for the Jetson-offline point; subtitles in English and French since the prompts are both.
  - *First do it all in SITL*, then the real drone once the mission is reliable; keep the SITL take as a fallback.
  - *Technical gap for the headline mission:* "find a person then orbit around them" needs a position for the person, and the
    camera only gives pixels. Options to decide: yaw until the person is centred then orbit a point a fixed distance ahead; or
    estimate the ground position from the box, the camera field of view, the altitude and the heading (flat ground assumed,
    unchecked here); or move above the person first and orbit "here". Needs the `orbit` tool (Flight, above) and a new brick
    ("go to what you see" / "face the person").
  - *Before publishing:* check with the company what may be shown (project name, code, models, location, people in frame), and
    the local rules for filming a drone flight; keep faces and plates out of the real-drone footage.
  - *Possible titles:* "Talking to a drone: from one sentence to a mission", "A 0.5B model flying a drone, offline".
  - *The user's plan in parts (2026-12-15):* **A) MAVLink**: "takeoff", "land", "go forward 5m", "turn right", "what is my battery level".
    **B) Camera API**: "zoom x3", "look up". **C) VLM API**: "describe the scene", "zoom on the object". **D) Mission 1**: take off, look for a
    car, get closer to it, zoom on it, read its license plate, then give the model of the car. **E) Mission 2**: orbit around the man, track the
    man, return to home at the end. Added the same day: a short part 0 on the architecture (0.5B model trained on a 4090, VLM on the Jetson,
    all on board; the eval numbers; the plan preview as the safeguard) and a part on the limits and safety (Esc, manual takeover, one honest
    failure left in); the hook is a 15 s clip of mission 2 finished. Risks to test on the ground first: **D** depends on the pixels on the
    plate (try the x3 zoom at several distances before promising it; the car model is the easier question for moondream2) and on pronouns
    ("its", see Interface ideas); **E** depends on `track`, which has never flown with the on-board tracker (camera exposure and focus are
    still suspects), so film it last. Rehearse both missions in SITL first (B-roll and plan errors). The person in the shots should consent,
    and the flight stays inside the local drone rules.

Tooling
- **A web page on the Jetson with the nano's own information (asked 2026-12-15; not started).** Read-only first: CPU, GPU and RAM from
  `tegrastats` (the Orin has unified memory, so there is no separate VRAM figure), the systemd units of the project with their status, the Wi-Fi
  link (signal and bitrate from `iw station dump`, which also feeds the radio-link work), and the tracker numbers from `GET /track` (fps, lost,
  tracker name). Later: a camera tab with start / stop recording (depends on the "record video" entry; anyone on the hotspot could press it, so
  decide on access first) and **the API documentation**: an OpenAPI page ("Try it out" works from the laptop, so it is also a way to poke at
  `/track` or the zoom without the TUI). Points to settle: where it lives (a `/status` route next to the video service on :8080, stdlib only and a page
  that polls a JSON endpoint, is the cheap way); Swagger UI is normally loaded from a CDN and the Jetson is often offline on its hotspot, so
  the files must be vendored (`swagger-ui-dist`, about 1.5 MB, static, no CPU when nobody looks); the spec is written by hand because the services use
  a plain Python handler, with a test that fails when a route is missing from it (same question as the older `openapi.yaml` entry in Improvements,
  marked DONE on 2026-12-10 although no `openapi.yaml` is in the repo as of 2026-12-15: to be checked). Measure CPU and RAM with the page open.
- **A MAVLink API next to the camera API (asked 2026-12-15; not started, design questions open).** For consistency with `openapi.yaml`: the flight side
  as HTTP routes in the API tab. MAVLink itself is binary and OpenAPI cannot describe it, so this would be an HTTP layer over the flight tools. Count, from
  the tools ducale already has: **11 POST** (`disarm`, `takeoff`, `land`, `rtl`, `hover`, `mv`, `goto`, `orbit`, `alt`, `rot`/`face` as one, `speed`), **1 to 8
  GET** (`/state` with everything, or one route per `q` word: altitude, battery, home_distance, gps, speed, heading, flight_mode, armed), plus a
  `/health` and a dry-run `POST` that only asks the safety gate (about 14 routes in the version I would build). Read-only (the 2 GET) is the cheap first step.
  What the POST side needs first: (1) **the safety gate on the Jetson** (`ducale/safety.py` replays a plan on a predicted state; each POST must go
  through it, the same as the TUI), (2) **access**: the web server answers the whole hotspot, so anyone connected could take off: a token, or an HTTP
  "armed" switch that is off by default, (3) **one owner for the vehicle link**, so that ducale and the HTTP routes do not command the drone at the same
  time. Related: the "MCP server for the drone" idea. Until then the API tab can carry a short MAVLink note (TCP 5760, UDP 14550, `docs/api.md`).
- **Questions about how the tracking works** (to answer from the code in `ducale/tracking.py` and the video service, and to write down):
  (1) Does the tracker run on the whole 960x540 picture (no crop), with a box found again on every picture? (2) How do the crop and the zoom
  work from that box (`Follower`: what moves the crop, and by how much per step)? (3) Is there any filtering to smooth the camera flow (a
  low-pass on the box, a speed limit, a dead zone)? (4) A delay was seen on the real stream: when the object moves, it takes 1 to 2 seconds
  for the crop to centre on it again. Find where it comes from: tracker rate, the filter or speed limit of the follower, the stream latency
  (x264 and RTSP buffering), or the time the crop command takes to apply. Measure each before changing anything. The recordings and the
  replay tool can help (events file with the times of the boxes).
- **A Jetson benchmark script** that prints Qwen load time, first-query time and steady-state times, to answer the slow-load and
  first-encode questions with numbers.

## Known limitations (from the build, not new)

- The terminal UI has never run on a real PX4 or on the Jetson. `textual` is not installed on the Jetson yet
  (`pip install --user textual`; the plain prompt works meanwhile). Its memory use there is unmeasured (about 0.8 GB free).
- A bare `ducale` on the Jetson looking for the Pixhawk through mavlink-router (`tcp:127.0.0.1:5760`) was tried on 2026-11-22 with the real Pixhawk on a desk: it connected but called the drone absent because the vehicle had no GPS position (fixed: it now connects without a position), and its retries leaked connections (fixed). Never tried with a GPS fix, and never flown from the Jetson.
- No limit on distance, altitude or move size any more (by choice): a negative altitude or a move below ground goes to PX4.
- A camera HTTP call cannot be interrupted midway by Esc.
- `scripts/thor.sh` has never been run against thor.
- `tests/test_vision_api.py::test_working_socket_still_works` fails when the real `msgpack` is installed (a stand-in in the test).
- The old `drone_chat` link and flat files may still be on the Jetson (`rm` line in `docs/ducale.md`).
