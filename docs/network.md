# Network layout

```
 laptop ──USB-C── l4tbr0 192.168.55.1 ┐
                                      │
 phone/laptop ──Wi-Fi── wlan1 10.42.0.1 (hostapd AP "JetsonNano5GHz", ch 36, 5 GHz)
                                      │      dnsmasq DHCP 10.42.0.10-50
          Jetson ── wlP1p1s0 (home Wi-Fi, DHCP) ── internet
```

| Piece | Where |
|-------|-------|
| Access point | `hotspot.service` runs `hostapd /etc/hostapd/hostapd.conf` on `wlan1`, address 10.42.0.1/24, MTU 1450 |
| DHCP/DNS | `hotspot-dhcp.service`, dnsmasq with `platform/jetson/network/dnsmasq-hotspot.conf` |
| NAT + fast-fail | `hotspot-net-fix.service` -> `hotspot-net-fix.sh` |
| USB network | NVIDIA's `nv-l4t-usb-device-mode.service` (nothing custom) |

## Why `hotspot-net-fix.sh` exists

Without an uplink, packets from hotspot clients were silently dropped and QGC hung
~31 s in a Qt HTTP timeout while loading vehicle parameters. The script adds an
`unreachable default` route (metric 65000) so they fail instantly, and NATs hotspot
clients through the Jetson's own Wi-Fi uplink when one exists. dnsmasq uses
`no-resolv` plus explicit upstreams for the same reason (fast DNS failure).

## MAVLink

`mavlink-routerd` reads the Pixhawk on `/dev/ttyTHS1` at 921600 baud and offers it
as a TCP server on :5760 (QGC over the hotspot, and the video service's gimbal
reader on localhost) and as UDP broadcast to 10.42.0.255:14550.

## Wi-Fi driver

`scripts/wifi-revert.sh` removes the backported (mt7921) Wi-Fi driver stack and
returns to the kernel drivers if the backports misbehave. Reboot afterwards.

## Fresh Jetson checklist

1. Flash JetPack 6 (R36.4.4), create user `nano`, enable SSH, add your SSH key.
2. Install (apt): `hostapd`, `dnsmasq`, `python3-gi`, `gir1.2-gst-rtsp-server-1.0`,
   `v4l-utils` (check the gstreamer RTSP/x264 plugins with `gst-inspect-1.0`).
   Python (pip): `pymavlink`. `mavlink-router` is built from source (`mavlink-routerd`
   in `/usr/bin`). The VLM needs its own virtualenv at `/home/nano/vlm/env` (not in git).
3. Create `/etc/hostapd/hostapd.conf` from `platform/jetson/network/hostapd.conf.example` (set the passphrase).
4. `scripts/deploy.sh video mavlink vlm image network`, then enable the units.
5. Restart `hotspot hotspot-dhcp hotspot-net-fix` over the USB link.
