# Virtual zoom API

HTTP/JSON on port **8080**, served by `video-rtsp.py`. Only accepted from
localhost, the hotspot subnet (10.42.0.0/24) and the USB subnet (192.168.55.0/24);
other clients get 403. There is no authentication.

The sensor delivers 3840x2160. The service crops a 16:9 window and scales it to
a fixed 1280x720, so the RTSP stream never changes format.

## State

| field | meaning |
|-------|---------|
| `cx`, `cy` | centre of the window, in **full-frame source pixels** (0..3840, 0..2160) |
| `zoom` | relative to the full frame: window width = 3840 / zoom. x1 = whole sensor, x3 = native 1:1 crop (default), above x3 is upscaled. Range 1..6 |

The centre is clamped to what is reachable at the target zoom: at x1 it is always
the frame centre, so zooming out then back in returns to the middle.

## Endpoints

`GET /view` returns the current and target state, the crop rectangle, remaining
transition time and the RC wheel offset.

`POST /view` (JSON body, all fields optional):

| field | |
|-------|--|
| `zoom` | target zoom |
| `cx`, `cy` | target centre in source pixels |
| `view_x`, `view_y` | centre on a pixel of the **current 1280x720 image** (instead of `cx`/`cy`) |
| `duration` | transition seconds, 0..30 (default 2; 0 = instant) |

Missing fields keep the current target value. `POST /view/reset` returns to the
centre at x3 (accepts `duration`). Errors return 400 with `{"error": "..."}`.

## Examples

```
curl -X POST http://192.168.55.1:8080/view -d '{"zoom":1}'
curl -X POST http://192.168.55.1:8080/view -d '{"zoom":3}'
curl -X POST http://192.168.55.1:8080/view -d '{"view_x":1000,"view_y":150,"zoom":5,"duration":1}'
curl -X POST http://192.168.55.1:8080/view -d '{"cx":1920,"cy":1080,"zoom":2,"duration":0}'
curl -X POST http://192.168.55.1:8080/view/reset
curl http://192.168.55.1:8080/view
```

## One port

`/zoom_on`, `/find` and `/vlm/*` on this same port are forwarded to the vision service
(`docs/vision-api.md`).

## Snapshot

`GET /snapshot?cx=&cy=&zoom=` returns a 1280x720 JPEG cut from the live 4K frame for that
window, independent of the current view (default: the whole field of view). Header
`X-Rect: left,top,width,height` gives the exact source-pixel region. It costs about 50 ms
and does not disturb the stream. Used by the vision API (`docs/vision-api.md`).

The camera pipeline only exists while at least one RTSP client is connected (the RTSP server
tears it down when the last one leaves, whatever `suspend_mode` says; verified with the
original script too). `video-keepalive.service` is a permanent local client that keeps it up,
so snapshots, the vision API and `/tmp/latest.jpg` work with nobody watching. Without it,
`/snapshot` answers 504 `video_no_frame`. Cost: about 3 % of one core and 23 MB for the
client, plus the pipeline itself running all the time (about 1.8 cores of the 6). To go back
to "only while watched": `sudo systemctl disable --now video-keepalive`.

## Behaviour notes

- Transitions are frame-locked: the crop is set just before each frame, using that
  frame's timestamp. Zoom is interpolated geometrically (constant perceived speed),
  position and zoom share a smoothstep ease. A new request mid-transition starts
  from the current interpolated state.
- RC wheel (default channel 11) adds a vertical offset on top of the API position,
  +-720 source pixels over the wheel's travel; centred wheel = no offset.
  `GIMBAL_INVERT`, `GIMBAL_CHANNEL`, ... are set through the unit's environment.
- Measured over USB: steady 20 fps through x3 -> x1 -> x5 transitions, no frame
  gap above 80 ms.
