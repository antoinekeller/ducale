# Jetson platform

Everything that runs on the drone's Jetson Orin Nano (JetPack 6 / L4T R36.4.4,
kernel 5.15.148-tegra): the camera RTSP server with the virtual-zoom API, the
MAVLink router, the model server (moondream2 VLM and the drone-command LLM), and the Wi-Fi hotspot setup.

The Jetson is a deployment target, not the source of truth: edit in this repo, then deploy from the
repo root with `scripts/deploy.sh`. The deploy tooling lives in
`scripts/` at the root because it also ships files from `ducale/`.

## Layout

```
services/
  video-streaming/   RTSP server + virtual zoom/pan (video-rtsp.py), unit file
  mavlink-router/    main.conf (Pixhawk on /dev/ttyTHS1 -> TCP :5760 + UDP broadcast); logger.conf + mavlink-logger.service (logs, below)
  drone-ai/          the model server that runs as drone-ai.service: moondream2 (int8) only; the Qwen
                     drone-command model (served by ducale.service, not by this one) and the int8 loader
  vlm/               original fp16 server (vlm-server.py, no longer started) and vlm_api.py (used by
                     drone-ai)
  vision-api/        VLM over HTTP (query/detect/encode); 127.0.0.1:8090
  image-server/      python http.server on :8000 serving /tmp (VLM images)
network/             hotspot (hostapd/dnsmasq units), NAT + fast-fail route script
tools/               memory probe and smoke test of the model server (run on the Jetson, not deployed)
```

## Deploy

```
scripts/deploy.sh -d            # (from the repo root) what differs between repo and Jetson (no changes)
scripts/deploy.sh               # install changed files for video mavlink clock wifi webserver journal watchdog vlm ai ducale vision image
scripts/deploy.sh ai            # the model server (restarts drone-ai, ~90 s to reload)
scripts/deploy.sh ducale        # the ducale package and its launcher (no restart)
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

- Camera: USB UVC, MJPEG 3840x2160 @ 20 fps (4:2:2, restart markers) -> `nvv4l2decoder mjpeg=1` (the Jetson's JPEG engine) -> `nvvidconv` (VIC) crops and scales to 1280x720, both for the stream and for `/snapshot`. All on the hardware since 2026-12-09 (before: `jpegdec` on one core, ~23 fps ceiling, then `videocrop`/`videoscale`). The H.264 encode stays on the CPU (`x264enc`): the Orin Nano has no hardware encoder. Never copy a 4K frame out of NVMM for a software element: it fails (`NvBufSurfaceCopy: buffer size mismatch`, garbage or green picture).
- A `queue` after the decoder is required: without it decode and crop/scale share
  one thread and fps drops to ~14 while the zoom animates.
- Output is always 1280x720 H.264 on `rtsp://<jetson>:8554/video`.
- The camera pipeline exists only while an RTSP client is connected, so
  `video-keepalive.service` keeps one local client on it: snapshots and the vision API then
  work with nobody watching (the pipeline then runs permanently, ~1.8 of the 6 cores).
- Zoom/pan HTTP API on port 8080, see `docs/zoom-api.md`.
  (nvvidconv). `nv` measured slower here because the 4K frame has to be copied
  to NVMM; it is kept as an option.

## Vision API in short

One port for everything, **8080**: `POST /vlm/query|detect|encode` expose the VLM (with an
`image_id` cache to ask several things about one image). The video service forwards these to
the vision service on 127.0.0.1:8090. Details in `docs/vision-api.md`. Deploying `vlm` or `ai`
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
- The Qwen drone-command model (`/home/nano/drone-ai/models/qwen05_v21`, about 1 GB): not in git, but `scripts/deploy.sh model` copies it from
  `models/runs/` (pull it with `scripts/thor.sh pull qwen05_v21`); how to make it is in
  `docs/drone-ai.md`.
- The Jetson's own `vlm` git repo (local only, no remote) still exists at
  `/home/nano/vlm/.git`; this repo now carries the same code. Prefer editing here.

## The two disks: where recordings and logs go

The root card (`mmcblk0p1`, 57 GB) is mostly full with the system, CUDA and Docker; the NVMe (`nvme0n1p1`, 115 GB, mounted at `/data`, root-owned) holds the models (bind-mounted
into `~/drone-ai/models`, `~/vlm` and `~/.cache/huggingface`). **Video recordings go to `/data/video` and the MAVLink logs to `/data/logs/mavlink`**, both made once, by root, for `nano`:

    sudo install -d -o nano -g nano /data/video /data/logs /data/logs/mavlink
    # then, to move what is already on the card (stop the logger first so that no file is open: sudo systemctl stop mavlink-logger):
    sudo mv ~/video/* /data/video/ ; sudo mv ~/logs/mavlink/* /data/logs/mavlink/ ; sudo chown -R nano:nano /data/video /data/logs

Until those folders exist the services keep using `~/video` and `~/logs/mavlink` on the card, nothing breaks. `scripts/imu_check.py` looks in both places. The `ducale` logs stay in `~/logs/ducale`.

## Flight logs on the Jetson

`mavlink-logger.service` is a second `mavlink-routerd` that connects to the routing instance (127.0.0.1:5760) and writes, to `/data/logs/mavlink/` (the NVMe; `/home/nano/logs/mavlink/` on the card if that folder is missing or not writable, so a flight is never left without a log),
the PX4 ULog (`.ulg`, streamed over MAVLink) and a telemetry log (`--telemetry-log`; the short `-T` is broken in v4-15: it demands an argument), **from the moment it starts, so also before arm**. Old files are deleted when
less than 500 MB is free or there are more than 60 (`logger.conf`). `scripts/deploy.sh mavlink` installs, enables and restarts it (it restarts the
routing instance too: a few seconds without telemetry).

- The `.ulg` only has pre-arm data if PX4 logs from boot: set `SDLOG_MODE = 1` and make sure `SDLOG_BACKEND` includes the MAVLink bit.
- Not verified on the drone yet: whether the telemetry log contains the commands that QGC and ducale send (it may only hold the FC's stream). If not, add
  `SnifferSysid=` to `main.conf`.
- Look at what is there: `ls -lh /data/logs/mavlink` (or `/home/nano/logs/mavlink`), `journalctl -u mavlink-logger -n 20`.

## Wi-Fi: 5 GHz or 2.4 GHz, and the field test

`wifi-mode.sh` (`scripts/deploy.sh network` puts it in `/usr/local/sbin`; it does not restart the hotspot) sets the hotspot's radio mode in `/etc/hostapd/hostapd.conf`, so it **survives a reboot and the watchdog**
(`wifi-switch.sh` is the other tool: a temporary test in `/run` that stops the watchdog and keeps nothing). The passphrase is never touched or printed; the previous config is kept as `hostapd.conf.before-wifi-mode`.

    sudo wifi-mode.sh 24 [1..13]   # 2.4 GHz, 20 MHz, channel 6 if none (1, 6 or 11 do not overlap), SSID JetsonNano24GHz
    sudo wifi-mode.sh 5            # 5 GHz channel 36, 80 MHz (the default; 36 to 48 is indoor-only in France), SSID JetsonNano5GHz
    sudo wifi-mode.sh 5 149        # 5 GHz channel 149, 40 MHz (outdoors; DFS channels do not work as an AP on this dongle)
    sudo wifi-mode.sh status       # the config, the radio now, the clients, the three services
    sudo wifi-mode.sh scan         # the networks around per channel (count, strongest): to pick the quietest 2.4 GHz channel (not tried on the Jetson yet)

The hotspot is down for about 10 s while it changes (start it over USB or the Jetson's ssh over the hotspot drops: join the other SSID). The two SSIDs differ on purpose: the laptop has a profile for each
(`JetsonNano5GHz`, auto-connect priority 100, and `JetsonNano24GHz`, priority 0, with the same passphrase) and joins whichever is on the air; a phone or a Mac needs the other network saved once.

**The field test** (5 GHz ch 36 was better than 2.4 GHz ch 13 in the building on 2026-12-10, where 5 networks share each of ch 1/6/11 and walls hurt; outdoors the order may change; this is the repeat that entry asked for):

1. Before: `sudo wifi-mode.sh scan` at the field and take the quietest of 1, 6, 11. Know the laptop is on the hotspot (not the home Wi-Fi).
2. At each spot (for example 10 m line of sight, 30 m, 50 m, 100 m, and one behind an obstacle), with the drone powered as in flight (ESC and the camera on, which is what shares the USB hub with the dongle), from the laptop:
   `scripts/link-test.py 30m-24 --seconds 30` (the label names the spot; the CSV `~/ducale-link-tests.csv` gets the mode too, in its `ap` column: SSID, channel, width). It measures ping, UDP at the video's 12 Mbit/s (loss, longest silence, 99th percentile of the gaps)
   and the signal each way. A video is as good as its worst gap: over 100 ms is a visible freeze.
3. Change the mode (`sudo wifi-mode.sh 24 6`, then `5`), wait for the SSID, and run the **same spots again**. Alternate the order (24, 5, 5, 24) so a drifting thing (the Wi-Fi crowd, the battery, the temperature) does not favour one mode.
4. Look at the stream itself in each mode: `ffplay -fflags nobuffer -flags low_delay -rtsp_transport udp rtsp://10.42.0.1:8554/video` at the far spot.
5. Compare on loss, longest silence and gap p99 first, signal second (the earlier test: 2.4 GHz had 6 dB more signal and still worse video).
6. Leave it in the mode you fly with (`status` says which), and put back what you want as the default.

## Power mode

The Jetson is an Orin Nano Super. Run it in `25W` (`sudo nvpmodel -m 1`, check with `sudo nvpmodel -q`): the VLM is about 1.4x faster than in the
default `15W` mode (`docs/vlm-speed.md`, "Power mode"). `MAXN_SUPER` (mode 2) is only a few percent faster and draws more; `7W` is mode 3.

The mode is stored and survives reboots, so a test in another mode stays until it is undone. On 2026-12-05 the Jetson flew in `7W` (left there
after the 11-28 balcony test): 4 cores capped at 960 MHz instead of 6, GPU at 408 MHz, while the CPU also encodes the video (software `x264enc`,
there is no NVENC on the Orin Nano) and serves the hotspot. `wifi-monitor` logs the mode with every sample and flags anything but `25W`.

## Clock

The Jetson has no battery-backed clock: after a power-off it restarts from the time it last saved, and at the field it has no network to
correct it (on 2026-11-28 it was 40 minutes slow). `clock-sync.service` (`scripts/deploy.sh clock`) listens to mavlink-router and, when
the autopilot has a 3D fix (PX4 then has the GPS time) and the network has not set the clock, steps the Jetson's clock to it and writes the
hardware clock. After a step over a minute it restarts `mavlink-logger` once, so that the logs opened from then on carry the right date in
their names (the first minute of a boot stays under the old name; the tlog and ULog contents are right either way, the autopilot's time is
inside them). It checks again every 10 minutes. At home, with internet, `systemd-timesyncd` sets the clock and the service does nothing.
Check: `journalctl -u clock-sync -b`. A coin cell in the carrier's RTC socket, if it has one, keeps the time across a power-off.

## Web server

`webserver.service` (`scripts/deploy.sh webserver`, runs as `nano`, low priority) serves a web page on `http://<jetson>/` (port 80) with three tabs. **Status** is read-only (`/api/status`
is the same data as JSON): CPU per core, GPU load, memory (CPU and GPU share one memory, so there is no separate VRAM figure),
temperatures, supply and the `nvpmodel` mode, the project's services and their state (any other failed service too), the hotspot's clients.
**Camera** (`/camera`) has the Start / Stop recording buttons (`POST /record/start|stop` on the video service, forwarded like the API tab's calls), the state
(time, frames, size, dropped pictures, free disk) and the recordings in `/data/video` where clicking a file's name plays it full screen (seeking works: the server answers Range requests; Esc closes it), a download icon saves it and a bin icon deletes it (after a confirmation, with its `.events.jsonl`; refused for the video being recorded; `DELETE /video/<name>.mp4`), served
read-only by the web server itself (`/video/<date>.mp4`, nothing else in the folder, so it still works when the video service is down). A recording is an H.264 MP4 of the whole field of view (the crop never moves), **in colour at 1280x720** (`DUCALE_RECORD_W`/`_H`, `DUCALE_RECORD_QP` for the quality), real
time on every picture, the index is rewritten every second so a power cut loses a second, not the file) in `/data/video` (the NVMe; `~/video` on the card if that folder is missing; `DUCALE_RECORD_DIR` overrides both), with `DATE.events.jsonl` next to it (the box the VLM
found, `started`, `lost`, `stopped`). It stops by itself with less than 1 GB of disk left or after 20 minutes (`DUCALE_RECORD_MAX_S`); the x264 encoder (2 threads) runs on the CPU (the Orin
Nano has no hardware encoder), **its cost next to the stream is not measured yet**: lower `DUCALE_RECORD_W`/`_H` to 960x540 if it does not keep up. It is refused while a tracking runs (a second whole-view copy and the encode would compete with the tracker). `tools/tracker_replay/replay.py` replays a recording (turned into the tracker's 960x540 grey) through MIL, KCF and
CSRT and prints their speed, how long each followed the object and how far apart they are, with `--out` an annotated MP4 per tracker. Needs `scripts/deploy.sh video ducale webserver`.
**API** (`/docs`) is Swagger UI on `openapi.yaml`, the spec of the camera API on :8080 (`/view`, `/snapshot`, `/track/*`, `/record/*`, `/vlm/*`; written by hand,
and `tests/test_webserver.py` fails when a route of the video or vision service is missing from it, or documented and gone). The Swagger files (swagger-ui-dist 5.36.0,
Apache-2.0, in `platform/jetson/services/webserver/swagger-ui/`) are served from the Jetson, not a CDN, so the page works offline. "Try it out" goes to
`/camera/...` on the same address, which the web server forwards to `127.0.0.1:8080`: no CORS setting is needed on the video service. **Those calls are real**
(they move the camera, start the tracker, run the VLM). Every request, the forwarding included, is answered only for localhost, the hotspot and the USB link, like :8080 itself.
It is a service of its own, not a route of the video service, so that it still answers when the video service is the thing that died. The numbers
come from `wifi-monitor.py`'s sampler, so that file must be deployed too (`scripts/deploy.sh wifi webserver`). Nothing is sampled while nobody has the page open.

## Wi-Fi monitor

`wifi-monitor.service` (`scripts/deploy.sh wifi`, runs as `nano`, low priority) writes one JSON line every 2 s to `/var/log/wifi-monitor/wifi-NNNN.jsonl`
(a new number at every start, the oldest files go past 200 MB). Each line: the hotspot dongle (present, channel, width), every client's signal,
bit rate and TX retry %, the throughput of the interface, the channel busy time and noise, the state of the other radio, CPU use per core and
frequency, temperatures, memory, the supply voltage and current (`VDD_IN`, INA3221) and the `nvpmodel` power mode. Between the samples it logs events:
kernel messages about USB / Wi-Fi / thermal / reset, hostapd (clients joining and leaving, with the reason), and the dongle disappearing or coming back.
Use `mono` (seconds since boot) to order and measure: the wall clock `t` is only right once the clock has been set.

```
wifi-monitor.py live                 # one refreshing line, e.g. over the USB link while you test (a wrong power mode shows "!! expected 25W")
wifi-monitor.py report /var/log/wifi-monitor/wifi-0007.jsonl     # signal, retries, rates, busy time, CPU, VDD_IN min, gaps, events
```

## Journal

By default the Jetson keeps the journal in RAM (`/var/log/journal` does not exist): every service log is gone after a power cycle, so on
2026-12-05 the hotspot logs of the flight day could not be recovered. `scripts/deploy.sh journal` installs
`/etc/systemd/journald.conf.d/persistent.conf` (persistent storage, 200 MB cap, written to disk every 10 s because the drone is powered
off by pulling the battery) and restarts `systemd-journald`. Boots are then listed with `journalctl --list-boots`, and a flight day is
`journalctl -b -1 -u hotspot`.

## Hotspot watchdog

The hotspot lives on a USB Wi-Fi dongle (MT7921U, `wlan1`). On 2026-12-06 at 16:17:48, in flight, the Jetson's USB link to it failed: about 1,600
kernel errors in 53 s (`mt7921u ... tx urb failed: -71`, `tegra-xusb ... ERROR Transfer event TRB DMA ptr`, first `usb 2-1.1: Disable of
device-initiated U1/U2 failed`), the client was dropped, then the kernel reset the device and `wlan1` came back. But `hotspot.service` has
`BindsTo=wlan1.device`: systemd had stopped it with the device and nothing started it again, so there was no Wi-Fi until the next power cycle.

`hotspot-watchdog.service` (`scripts/deploy.sh watchdog`, runs as root, restarting it does not touch the hotspot) checks every 2 s:

- **wlan1 back after a loss:** if the hotspot is not running 3 s later, it runs `systemctl start hotspot-dhcp hotspot` (retried every 10 s). A hotspot you
  stopped yourself while `wlan1` was there is left alone.
- **USB error storm:** 20 of those kernel errors within 5 s make it unbind and rebind the dongle's USB port (found from `/sys/class/net/wlan1/device`)
  instead of waiting for the kernel's own reset; at most once a minute. Expect about 10 s without Wi-Fi, instead of the minutes it took.
- **Silent radio stall:** on 2026-12-13 the link died twice with no error anywhere. The laptop stayed associated but nothing got through (first loss), or the
  access point stopped beaconing altogether (second loss: the laptop logged `BEACON-LOSS`, then `ssid-not-found`, until the Jetson was power-cycled), while
  `wlan1` looked healthy to the Jetson. Every 4 s it now pings the associated client (found with `iw dev wlan1 station dump` and `ip neigh`); when a client
  that had answered during this association stays silent for 20 s, it resets the port as above (at most once a minute; the client has to answer again
  before it is watched again). A client that never answers pings (a firewall), or has left, is never counted.

Its messages are in `journalctl -u hotspot-watchdog` (kept across boots). It repairs the symptom: the cause of the USB errors (connector, vibration,
USB 3 sensitivity, supply) is not known yet. `wifi-monitor` records the errors with timestamps, so a repeat is easy to place.

## Boot time

Measured on 2026-12-06 (docs in `docs/flight-2026-12-06/report.md` do not cover it; the journals are in `mavlink/1206pm/`): kernel 8 s, then VLM imports 24 s, VLM weights 51 s, VLM warm-up 11 s, then Qwen 32 s (it waits for the VLM on purpose): ready about 2 min 26 s after the kernel starts.
The root filesystem is the SD card (82 MB/s measured with `dd iflag=direct`), and the 3.85 GB `model.safetensors` alone takes 47 s to read. The board has an unused NVMe.

`platform/jetson/boot/nvme-data.sh` (run on the Jetson as root, `--format` the first time) formats the NVMe, copies `~/.cache/huggingface`, `~/vlm` and `~/drone-ai/models` to it and bind-mounts the copies over the originals
through `/etc/fstab` (`nofail`: without the NVMe the SD files show again). It is not part of `scripts/deploy.sh`: it is run once by hand.

Result (same day, after `nvme-data.sh` and a reboot, times since the kernel started): VLM weights 15 s (was 51), VLM ready at 63 s (was 108), Qwen loaded in 14 s (was 32), everything ready at 81 s (was 146).
`systemd-analyze` 1 min 3 s (was 2 min 2 s). What is left: about 22 s before `drone-ai` starts (kernel 9 s plus the boot services), the VLM imports and warm-up (about 20 s), the Qwen load that waits for the VLM, and the desktop
that is still running (gdm, gnome-software, packagekit, snapd: about 850 MB of free RAM only, 1.2 GB of swap used).

`platform/jetson/boot/console-boot.sh` (as root, `--undo` reverses it from `/var/lib/console-boot.state`) boots to `multi-user.target` (no gdm, X or GNOME session) and disables the self-updating timers (apt, fwupd, motd-news,
update-notifier, ua) and the CUPS snap. Nothing of the project uses the desktop. Updates are then manual: `sudo apt update && sudo apt upgrade`.

Result after `console-boot.sh` (times since the kernel started): `systemd-analyze` 58.6 s (was 1 min 3 s and, at the start of the day, 2 min 2 s); VLM ready at 58 s, Qwen loaded at 71 s, everything ready at 73 s (81 s before, 146 s at the start).
Swap in use went from 1.2 GB to 3 MB. The timeline now: kernel 8 s, boot services to `drone-ai` 8.5 s, VLM imports 13 s, skeleton 6 s, weights 14 s, VLM warm-up 8 s, Qwen load 13 s and warm-up 2 s.

`wait-for-vlm` (the `ExecStartPre` of `ducale.service`) lets Qwen start loading as soon as the VLM server says `warming_up` (weights in memory) instead of `ready`: the VLM's warm-up is GPU work, Qwen's start is file and import work.
`VLM_WAIT_FOR=ready` restores the old order if memory gets tight. `console-boot.sh` also disables `docker.service` and `containerd.service` (`docker.socket` stays: they start on demand); running it again only adds what is new.

Result with `wait-for-vlm` on `warming_up` and docker off (times since the kernel started): `systemd-analyze` 50.1 s; Qwen starts loading at 50 s (the VLM's weights were in at 48 s), VLM ready at 57 s, Qwen loaded at 63.5 s, everything ready at 65.8 s.
Memory at the end: 937 MB available, 92 MB of swap, no OOM message in the kernel log. Summary of the day: 146 s -> 81 s (NVMe) -> 73 s (console boot) -> 66 s.

Result of `drone-ai` starting after `basic.target` instead of `network.target` (and the no-gc loader): the server starts at 14.8 s instead of 21.6 s, the imports take the same 11.5 s although `nvpmodel` applies the 25W mode during them, VLM ready at 51 s, Qwen loaded at 57 s,
everything ready at 59.4 s; `systemd-analyze` 44.0 s. The day: 146 s -> 81 -> 73 -> 66 -> 59 s. Memory at the end: 858 MB available, 77 MB of swap, no OOM message.

Result of the one-process layout (`boot/one-process.sh on`, Qwen in a thread of `drone-ai`, started when the VLM skeleton is built; times since the kernel started): the VLM skeleton takes 0.9 s again, the weights are in at 47 s, Qwen was warmed up at 42 s and is served when the VLM is ready:
**everything ready at 54.3 s (59.4 s with two processes), 1585 MB available at the end (858 MB with two processes)**, no OOM message, `/llm` and `/vlm/health` fine. The VLM weights loop is a little slower while Qwen loads next to it (`to_gpu` 7.3 s and `quantise` 5.9 s, against 4.9 s and 4.6 s alone) and Qwen's warm-up too (4.4 s instead of 2.2 s):
the gain is less than the 8 s counted on, but the memory is the real benefit. Kept. A first loading of both at once (Qwen started with the imports) raced on torch's global `init_empty_weights` patch and made the VLM skeleton take 21 s: that is why Qwen waits for the skeleton.

**Rename (2026-12-08): `vlm-server.service` is now `drone-ai.service`** (the script, folder and doc were already `drone-ai`; the unit also serves Qwen in the one-process layout). Not done by `deploy.sh`, which would start the new unit next to the running old one: run
`sudo bash platform/jetson/boot/rename-drone-ai.sh /tmp/drone-ai.service` on the Jetson (after `scp`-ing the new unit there): it stops the old unit, installs the new one, moves the one-process drop-in, renames the unit in `ducale.service`, `vision-api.service`, `wait-for-vlm`
and the `ducale` launcher (the same substitution as in the repo, so `deploy.sh -d` shows nothing) and starts the new unit again. Older boots: `journalctl -u vlm-server`.
