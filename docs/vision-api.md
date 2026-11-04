# Vision API ("zoom on the shoes")

HTTP/JSON on port **8090** (service `vision-api`, `services/vision-api/vision-api.py`).
Same access rule as the zoom API: localhost, hotspot (10.42.0.0/24) and USB
(192.168.55.0/24) only, no authentication. It combines the VLM (Moondream2) with the
video zoom API; all coordinates in responses are **source pixels** (3840x2160).

## Endpoints

### `POST /zoom_on`
```
curl -X POST http://192.168.55.1:8090/zoom_on -d '{"target": "the shoes"}'
```
| field | default | |
|-------|---------|--|
| `target` | required | what to find. Articles are stripped ("the shoes" -> "shoes"), max 100 chars |
| `padding` | 1.6 | final window = box x padding (1..10). Bigger = more context around the object |
| `duration` | 2.0 | zoom animation seconds (0..30) |
| `pick` | `"largest"` | several matches: `"largest"`, `"first"`, `"all"` (box enclosing all), or an index (0 = first) |
| `refine` | true | second pass, see below |

Returns 200 with `found`, all `boxes`, the `chosen` one, the final `view` (`cx`, `cy`,
`zoom`), the `refine` outcome, `timings_s` and `overlays` (annotated detection images,
served by image-server on :8000). Nothing found: **404** and the view is not moved.
Busy (one job at a time): **429**. VLM still loading: **503**. Backend failure: 502.

### `POST /find`
Same detection, no zoom. Optional `"region": {"cx":..,"cy":..,"zoom":..}` searches that
part of the frame instead of the whole field of view.

### `GET /health`, `GET /last`
Backend status; the last request and its result (handy for debugging from a browser).

## How it works

1. `GET video :8080/snapshot` - the whole field of view, 1280x720, cut from the live 4K frame
   (independent of the current zoom, so the target can be anywhere in front of the camera).
2. VLM `detect_image` -> boxes (0..1), converted to source pixels.
3. **Refine** (default): the video immediately starts flying to a wide window (box x 3)
   while a second snapshot of exactly that window is detected again. That snapshot is cut
   from the 4K source, so the object has far more detail than in the downscaled full frame
   and the tight box is much better. The final view comes from the second box. If the second
   pass finds nothing (`status: no_detection`) or nothing overlapping the first box
   (`no_overlap`), the first box is used.
4. `POST video :8080/view` with the final centre and zoom (zoom limited to 1..6).

Expect about 6-8 s end to end: 2 x (encode ~1.8 s + detect ~1.2 s) plus the final 2 s animation.
`"refine": false` halves the model time.

## Notes

- Moondream gives no confidence scores, so `largest` is the only automatic choice among
  several matches. Use `/find` to see them all first.
- One job at a time: the model and the RAM are tight on the Orin Nano (8 GB).
- Single shot, not tracking: a detection takes seconds.
- The `vlm` interactive console is not disturbed: the API uses the stateless `detect_image`
  command of the VLM server, not the shared "current image".
- Tests: `python3 -m unittest discover -s tests -v` (geometry and the whole flow against
  a fake video API and fake VLM; no Jetson needed).
