# Vision API: the VLM and "zoom on the shoes"

Everything is on **one port, 8080**, together with the zoom API: the video service forwards
`/zoom_on`, `/find` and `/vlm/*` to the vision service (`platform/jetson/services/vision-api`), which only
listens on 127.0.0.1:8090. Access rule as for the zoom API: localhost, hotspot
(10.42.0.0/24) and USB (192.168.55.0/24) only, no authentication. If the vision service or
the model is down, the zoom API keeps working and these calls answer 502/503.

All coordinates in responses are **source pixels** (3840x2160), like the zoom API.

```
curl -X POST http://192.168.55.1:8080/zoom_on   -d '{"target":"the shoes"}'
curl -X POST http://192.168.55.1:8080/vlm/query -d '{"question":"what is on the table?"}'
curl -X POST http://192.168.55.1:8080/vlm/detect -d '{"target":"shoes"}'
curl -X POST http://192.168.55.1:8080/vlm/points -d '{"target":"shoes"}'
```

## Image source

`query`, `detect`, `points` and `encode` look at one image. Choose it with `source`:

| `source` | image |
|----------|-------|
| `"full"` (default) | the whole field of view, cut from the live 4K frame |
| `"view"` | what the video stream shows right now |
| `{"cx":..,"cy":..,"zoom":..}` | any window of the frame (source pixels, zoom 1..6) |

Every response has `region` (the part of the frame the image shows, source pixels), so
boxes and points are already converted back to the full frame.

### Keeping an image encoded: `image_id`

Encoding an image costs about 1.8 s; a query or detect on top is much cheaper. To ask
several things about the same image, encode it once:

```
curl -X POST .../vlm/encode -d '{"source":"view"}'           -> {"image_id": 7, ...}
curl -X POST .../vlm/query  -d '{"image_id":7,"question":"how many shoes?"}'
curl -X POST .../vlm/detect -d '{"image_id":7,"target":"shoes"}'
```

There is **one** cached image (the embeddings are large and the Jetson is short on RAM). It is
the same slot as the interactive `vlm` console's current image: encoding a new image, through
the API or in the console, expires the previous id. A stale or unknown id returns **410**
(`"code": "image_expired"`); encode again. `image_id` and `source` cannot be combined.
One-shot calls (no `image_id`) encode for that call only and do not touch the cache.

## Endpoints

| | body | returns |
|--|------|---------|
| `POST /vlm/query` | `question` (<=300 chars), `brief` (default true: a single short sentence) | `answer` |
| `POST /vlm/detect` (alias `/find`) | `target` | `found`, `boxes` (`x0,y0,x1,y1`), `overlay` |
| `POST /vlm/points` | `target` | `found`, `points` (`x,y`), `overlay` |
| `POST /vlm/encode` | `source` | `image_id` |
| `POST /zoom_on` | `target`, see below | the chosen box and the final view |
| `GET /vlm/health` | | VLM socket, video API, `cached_image_id` |
| `GET /vlm/last` | | the last request and its result |
| `GET /vlm/progress[?after=N]` | | what a running `/zoom_on` is doing, stage by stage (below) |
| `GET /vlm/overlay/<name>.png` | | annotated image of the last detect/points/zoom_on |

`overlay` values are full URLs on the address you used (e.g.
`http://192.168.55.1:8080/vlm/overlay/detect.png`). Articles are stripped from `target`
("the shoes" -> "shoes"). One job at a time: **429** if busy, **503** while the VLM loads,
**502** on a backend failure, **400** for bad input.

## `/zoom_on`

| field | default | |
|-------|---------|--|
| `target` | required | what to find |
| `padding` | 1.6 | final window = box x padding (1..10) |
| `duration` | 2.0 | zoom animation seconds (0..30) |
| `pick` | `"largest"` | several matches: `"largest"`, `"first"`, `"all"` (box enclosing all), or an index |
| `refine` | true | second pass, below |

1. Snapshot of the whole field of view (1280x720, independent of the current zoom).
2. VLM detect -> boxes -> source pixels.
3. **Refine:** the video starts flying to a wide window around the box, a slow move that
   outlasts the second pass, while a second snapshot of exactly that window is detected
   again. That snapshot is cut from the 4K source, so the object has far more detail and the
   tight box is much better. The final view comes from it, and the video flows on from the
   first move without stopping (the zoom API keeps the current velocity when retargeted).
   No second detection / no overlap with the first box -> the first box is used.
4. `POST /view` with the final centre and zoom (limited to 1..6).

Not found: **404**, the view is not moved. About 5 s end to end, plus the final animation.
`"refine": false` halves the model time.

### Following it while it runs: `GET /vlm/progress`

`/zoom_on` answers only at the end. While it runs, every stage is logged with a growing `seq`, and a client can poll
`GET /vlm/progress` (no `after`: the current position, `{"seq": 41, "events": []}`) and then `GET /vlm/progress?after=41` for the
events newer than that. The video service forwards whole answers, so a streamed reply would not get through; polling needs no
change there. Each event is `{"seq", "step", "text", "state": "running"|"done", "seconds"?}`; a stage is opened with `running` and closed
with `done` (same `step`), `seconds` is how long it took:

```
full.snapshot  Grabbing a frame            -> Frame grabbed                 0.0 s
full.encode    Encoding the image          -> Image encoded                 1.8 s
full.detect    Looking for 'girl'          -> Found 1 'girl'                0.4 s
refine.move    Moving the camera to a wider view
refine.snapshot / refine.encode / refine.detect   the same three stages on the closer view
refine.result  Position refined on the closer view   (or: Kept the first position ...)
zoom           Zooming the camera to x4.6  -> Zooming to x4.6
```

The two VLM calls of a pass are now separate (`encode_image`, then `detect_image` on that `image_id`) so that the encoding and the
detection can be reported on their own; the work and the result are the same. Nothing found ends with `No 'girl' found` and no `zoom`.
`ducale` polls this endpoint every 0.25 s and shows the stages under the plan step; an older server without it just shows no stages.

## Errors, and what happens while the VLM loads

After a restart the model takes ~70 s to load and ~20 s to warm up. During that time every
VLM call fails **fast** (before any snapshot is taken) with a clear, machine-readable error;
the zoom API (`/view`, `/snapshot`, ...) is not affected.

```
$ curl -i -X POST http://192.168.55.1:8080/vlm/query -d '{"question":"what is this?"}'
HTTP/1.0 503 Service Unavailable
Retry-After: 62
{"error": "VLM is loading the model (38 s so far, usually ~100 s in total): retry in about 62 s",
 "code": "vlm_loading", "retry_after_s": 62, "vlm_state": "loading"}
```

| status | `code` | meaning |
|--------|--------|---------|
| 400 | | bad input (checked first, even while the VLM loads) |
| 404 | | `/zoom_on`: nothing found, the view was not moved |
| 410 | `image_expired` | the `image_id` is stale (another image was encoded, or the VLM restarted) |
| 429 | | another VLM job is running |
| 503 | `vlm_loading` | loading or warming up; `retry_after_s` and a `Retry-After` header say how long |
| 503 | `vlm_not_running` | no VLM server process (restarting?); retry in about a minute |
| 503 | `vlm_failed` | it could not start; `error` has the reason |
| 503 | `vlm_restarted` | it went away **during** the request; retry in about two minutes |
| 503 | `vlm_unreachable` | claims to be ready but refuses connections; retry shortly |
| 504 | `vlm_timeout` | no answer within 90 s |
| 503 | `video_no_frame` | the camera pipeline is not running (is `video-keepalive` active?) |
| 502 | `video_unreachable` | the video API did not answer |
| 502 | `vision_unavailable` | the vision service itself is down (answered by the video service) |
| 502 | | the video API or the VLM failed in another way |

`GET /vlm/health` always answers: `{"vlm": {"state": "loading", "elapsed_s": 38}, "video_api": true,
"cached_image_id": null, "ok": false}`. Poll it to wait for `"ok": true` instead of retrying calls.
The state comes from `/tmp/vlm-status.json`, written by the model server (`drone_ai_server.py`, see `docs/drone-ai.md`; `loading` ->
`warming_up` -> `ready`, or `failed`) and only trusted if the process that wrote it is alive.
After a VLM restart the cached `image_id` is gone (410), so encode again.

If the VLM disappears **between the two passes of `/zoom_on`**, the zoom is still finished on
the first-pass box instead of failing half-way: the response has `"refine": {"status":
"failed", "code": "vlm_restarted", ...}`. If it fails during the first pass, the view is not moved.

## The `vlm` console

`vlm` (on the Jetson, `/usr/local/bin/vlm`) is a client of this API, nothing more. It needs
only python3, so you can also run it from your laptop: `VLM_API=http://192.168.55.1:8080 vlm`
(copy `platform/jetson/services/vlm/vlm`). It works whenever the API does, and fails with the same clear
messages while the VLM loads.

```
vlm> encode view                  keep the current view encoded (image id kept for you)
vlm> what is on the floor?        fast: reuses it
vlm> detect shoes                 boxes + overlay URL
vlm> zoom --all the shoes         find them and zoom the video on them
vlm> status                       VLM state, video API, cached image
```

`encode [full|view|CX,CY,ZOOM]` (default `full`) replaces the old `encode <path>`: the API only
looks at live camera images. Without a prior `encode`, each question snapshots and encodes
fresh. The old socket commands still exist in `vlm-server.py` and `drone_ai_server.py` but nothing uses them any more.

## Notes

- Moondream gives no confidence scores, so `largest` is the only automatic choice among
  several matches. Use `/vlm/detect` to see them all first.
- Single shot, not tracking: a detection takes seconds.
- The console `vlm` keeps working: it uses the same server through its own commands.
- Tests: `python3 -m unittest discover -s tests -v` (geometry, the whole flow against a fake
  video API and fake VLM, the VLM cache logic with a fake model, the forwarding; no Jetson).
