# Vision API: the VLM

Everything is on **one port, 8080**, together with the zoom API: the video service forwards
`/vlm/*` to the vision service (`platform/jetson/services/vision-api`), which only
listens on 127.0.0.1:8090. Access rule as for the zoom API: localhost, hotspot
(10.42.0.0/24) and USB (192.168.55.0/24) only, no authentication. If the vision service or
the model is down, the zoom API keeps working and these calls answer 502/503.

All coordinates in responses are **source pixels** (3840x2160), like the zoom API.

```
curl -X POST http://192.168.55.1:8080/vlm/query -d '{"question":"what is on the table?"}'
curl -X POST http://192.168.55.1:8080/vlm/detect -d '{"target":"shoes"}'
```

## Image source

`query`, `detect` and `encode` look at one image. Choose it with `source`:

| `source` | image |
|----------|-------|
| `"full"` (default) | the whole field of view, cut from the live 4K frame |
| `"view"` | what the video stream shows right now |
| `{"cx":..,"cy":..,"zoom":..}` | any window of the frame (source pixels, zoom 1..6) |

Every response has `region` (the part of the frame the image shows, source pixels), so
boxes are already converted back to the full frame.

### Keeping an image encoded: `image_id`

Encoding an image costs about 1.8 s; a query or detect on top is much cheaper. To ask
several things about the same image, encode it once:

```
curl -X POST .../vlm/encode -d '{"source":"view"}'           -> {"image_id": 7, ...}
curl -X POST .../vlm/query  -d '{"image_id":7,"question":"how many shoes?"}'
curl -X POST .../vlm/detect -d '{"image_id":7,"target":"shoes"}'
```

There is **one** cached image (the embeddings are large and the Jetson is short on RAM). It is
the slot of the server: encoding a new image expires the previous id. A stale or unknown id returns **410**
(`"code": "image_expired"`); encode again. `image_id` and `source` cannot be combined.
One-shot calls (no `image_id`) encode for that call only and do not touch the cache.

## Endpoints

| | body | returns |
|--|------|---------|
| `POST /vlm/query` | `question` (<=300 chars), `brief` (default true: a single short sentence) | `answer` |
| `POST /vlm/detect` | `target` | `found`, `boxes` (`x0,y0,x1,y1`) |
| `POST /vlm/encode` | `source` | `image_id` |
| `GET /vlm/health` | | VLM socket, video API, `cached_image_id` |

Articles are stripped from `target` ("the shoes" -> "shoes"). One job at a time: **429** if busy, **503** while the VLM loads,
**502** on a backend failure, **400** for bad input.

Zooming on an object is not an endpoint: `ducale` encodes, detects and then moves the view with `POST /view` (`docs/ducale.md`, `ducale/geo/zoom.py`).

**Removed on 2026-12-15, because nothing used them** (the journal of the vision service since 12-06 holds 10 encode, 10 detect and 3 query calls, nothing else):
`POST /zoom_on` (one call: detect, optional refine, zoom), `POST /vlm/points`, the `/find` alias, `GET /vlm/last`, `GET /vlm/overlay/<name>.png` and the annotated
images the model server drew for every detect, and the `vlm` console, which was their only user. `git log` has the code (the last commit that had them
is `2883693`).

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

## Notes

- Moondream gives no confidence scores, so there is no way to rank several matches except by size (`ducale` follows the largest).
- Single shot, not tracking: a detection takes seconds.
- Tests: `python3 -m unittest discover -s tests -v` (geometry, the whole flow against a fake
  video API and fake VLM, the VLM cache logic with a fake model, the forwarding; no Jetson).
