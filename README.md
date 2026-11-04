# drone-jetson

Everything that runs on the drone's Jetson Orin Nano (JetPack 6 / L4T R36.4.4,
kernel 5.15.148-tegra): the camera RTSP server with the virtual-zoom API, the
MAVLink router, the VLM server, and the Wi-Fi hotspot setup.

The Jetson is a deployment target, not the source of truth: edit here, then
`scripts/deploy.sh`.

## Layout

```
services/
  video-streaming/   RTSP server + virtual zoom/gimbal (video-rtsp.py), unit file
  mavlink-router/    main.conf (Pixhawk on /dev/ttyTHS1 -> TCP :5760 + UDP broadcast), debug.conf
  vlm/               Moondream2 server (vlm-server.py + vlm_api.py), unit file, and the `vlm`
                     console (a plain HTTP client of the API, also runnable from a laptop)
  vision-api/        VLM over HTTP (query/detect/points/encode) and "zoom on the shoes"; 127.0.0.1:8090
  image-server/      python http.server on :8000 serving /tmp (VLM images)
network/             hotspot (hostapd/dnsmasq units), NAT + fast-fail route script
scripts/             deploy.sh, manifest.sh, wifi-revert.sh
tests/               unit + flow tests for the vision API (no Jetson needed)
docs/                zoom-api.md, vision-api.md, network.md
```

## Deploy

```
scripts/deploy.sh -d            # what differs between repo and Jetson (no changes)
scripts/deploy.sh               # install changed files for video mavlink vlm console vision image
scripts/deploy.sh console       # only the `vlm` console (never reloads the model)
scripts/deploy.sh video         # only the video service
scripts/deploy.sh network       # network files; does NOT restart the hotspot
```

- Connects to `nano@192.168.55.1` (USB link). Override with `JETSON_HOST=nano@10.42.0.1`.
- Needs SSH key login on the Jetson. One `sudo` password prompt per deploy.
- Only differing files are touched; replaced files are backed up on the Jetson in
  `/var/backups/drone-jetson/<timestamp>/`.
- `scripts/manifest.sh` is the list of repo file -> Jetson path.
- Changing the hotspot over the hotspot link cuts your own connection. Use USB
  and restart `hotspot hotspot-dhcp hotspot-net-fix` by hand.

## Video streaming in short

- Camera: USB UVC, MJPEG 3840x2160 @ 20 fps -> `jpegdec` (software, ~23 fps ceiling).
- A `queue` after the decoder is required: without it decode and crop/scale share
  one thread and fps drops to ~14 while the zoom animates.
- Output is always 1280x720 H.264 on `rtsp://<jetson>:8554/video`.
- The camera pipeline exists only while an RTSP client is connected, so
  `video-keepalive.service` keeps one local client on it: snapshots and the vision API then
  work with nobody watching (the pipeline then runs permanently, ~1.8 of the 6 cores).
- Zoom/pan HTTP API on port 8080, see `docs/zoom-api.md`.
- RC wheel (channel 11) tilts the view through MAVLink (`tcp:127.0.0.1:5760`).
- `VIEW_SCALER` (or `/home/nano/video-scaler.conf`): `sw` (default) or `nv`
  (nvvidconv). `nv` measured slower here because the 4K frame has to be copied
  to NVMM; it is kept as an option.

## Vision API in short

One port for everything, **8080**: `POST /zoom_on {"target": "the shoes"}` finds the object
with the VLM on a full-field-of-view snapshot, refines on a high-detail crop and zooms the
video on it; `POST /vlm/query|detect|points|encode` expose the model itself (with an
`image_id` cache to ask several things about one image). The video service forwards these to
the vision service on 127.0.0.1:8090. Details in `docs/vision-api.md`. Deploying `vlm`
restarts the model server (~90 s to reload).

## Network

See `docs/network.md`. Quick reference:

| Link | Jetson address | Use |
|------|----------------|-----|
| Hotspot `JetsonNano5GHz` (wlan1) | 10.42.0.1 | flight: QGC, video, API |
| USB-C (`l4tbr0`, L4T device mode) | 192.168.55.1 | dev/debug from a laptop |
| Home Wi-Fi (wlP1p1s0) | DHCP | uplink for apt/pip, NAT for hotspot clients |

## Secrets

The hotspot passphrase is not in this repo. `network/hostapd.conf.example` has a
placeholder; the real `/etc/hostapd/hostapd.conf` stays on the Jetson and is never
deployed by `deploy.sh`.

## Not in this repo

- The VLM model weights and Python virtualenv (`/home/nano/vlm/env`, ~1.2 GB).
- The Jetson's own `vlm` git repo (local only, no remote) still exists at
  `/home/nano/vlm/.git`; this repo now carries the same code. Prefer editing here.
