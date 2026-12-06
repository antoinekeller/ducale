# Flight of 2026-12-05: GPS, compass, flights, and the Wi-Fi trouble

The flight logs of 12-05 (`mavlink/`, copied from the Jetson) read together with the 12-03 field session and the 11-28 morning.
Figures and numbers come from `make_report.py` (`python3 docs/flight-2026-12-05/make_report.py`, run from the repo root; the logs are not tracked).

## Summary

| | Result |
|---|---|
| File dates | Wrong names, right contents. The Jetson restarts at the time it last saved (12-03 about 18:20) on every boot, and `clock-sync` was crash-looping so it never corrected it. The real times are in the GPS data: flights 12-05 12:01 to 12:22 UTC. |
| GPS | Fixed for practical purposes: 15 and 22 satellites, eph 2.5 and 1.35 m, epv 3.4 and 2.1 m, and a corrected solution (fix type 4, SBAS) 81% and 100% of the time. The morning of 11-28 was 9 satellites, eph 18 m. |
| Compass | `Pitch 180` is right. The compass is fused 100% of the time, its vertical innovation fell from 0.8 gauss to 0.01, the strength is 0.479 and 0.486 against 0.484 for the Earth model, and the heading pre-flight check never fails. |
| Flights | Two takeoffs to about 9 m and 10.7 m, position held to 0.15 to 0.28 m (median), 0.54 to 1.4 m (95th percentile); vertical 0.04 to 0.07 m. The 1 m goal is met. |
| Battery | Not depleted but it sags a lot: about 0.1 ohm, down to 10.87 V at 40 A. Worth fixing. |
| Wi-Fi | The Jetson was in the `7W` power mode (4 cores at 960 MHz) since the 11-28 balcony test, not `25W`. That very likely explains a sluggish video / VLM / API, not by itself the dongle going dark. The journal of the day is gone (it lives in RAM). The MAVLink traffic shows no Wi-Fi gap, so I could not see the total loss in the logs. |

## 1. Why the dates are wrong

`mavlink-logger` names a file with the Jetson's clock at the moment it opens it. The Jetson has no battery-backed clock, so after a power cycle it
restarts from the time it last saved. Both 12-05 boots started from 12-03 about 18:20 (the last time the clock was saved), and so
did the boot of 12-06: three boots produced three tlogs and three ULogs with almost the same stamp (`18-20-35`, `18-20-36`, `18-20-41`: the logger
starts a few tens of seconds after boot). The 12-03 files of #189 to #191 are named correctly because the clock was right then.

The real times are inside the files (GPS UTC):

| ULog | UTC | Content |
|---|---|---|
| `20261193` | 12-05 12:01:42 to 12:09:29 | two short hops (1.5 m and 3 m), then a flight of about 90 s to 5 m |
| `20261195` | 12-05 12:13:55 to 12:21:31 | two flights of about 77 s to 9 and 10.7 m |
| `20261197` | 112 s, no GPS | indoors, no fix |

Cause of the missing correction: `clock-sync.service` was deployed but crash-looping (`ModuleNotFoundError: No module named 'pymavlink'`, restart
counter 48 on 12-06). It runs as root and `pymavlink` is installed for the user `nano`. Fixed in the repo (`906d277`, the unit now sets
`PYTHONPATH`); it needs `scripts/deploy.sh clock` to take effect.

## 2. GPS

![GPS across sessions](figs/01_gps_across_sessions.png)

| Session | Satellites | HDOP | eph m | epv m | Corrected fix (type 4) |
|---|---|---|---|---|---|
| 11-28 morning | 9 | 1.17 | 18.3 | 28.1 | 0% |
| 12-03 #183 | 11 | 1.10 | 2.3 | 4.7 | 0% |
| 12-03 #185 | 11 | 1.06 | 3.2 | 6.6 | 0% |
| 12-03 #187 | 15 | 0.85 | 3.3 | 5.3 | 0% |
| 12-05 #193 | 15 | 0.68 | 2.5 | 3.4 | 81% |
| 12-05 #195 | 22 | 0.56 | 1.35 | 2.1 | 100% |

Medians over the 3D-fix samples. The big change on 12-05 is the fix type: 4 is a differential solution, here SBAS (EGNOS) corrections, which
`GPS_1_GNSS=23` (GPS + SBAS + Galileo + GLONASS, set on 12-03) switched on. On 12-03 the receiver never got to use them; on 12-05 it did after
about 2 minutes in #193 and from the start in #195 (the receiver was warm). I cannot say from the logs why it took until 12-05; the geometry of the
geostationary SBAS satellites and the time the receiver had are the obvious candidates.

![GPS timelines](figs/02_gps_timelines.png)

- The accuracy estimate is not steady. In #193 it sits at 2 to 3.5 m, rises to 5.7 / 8.4 m between 330 and 410 s (14 to 15 satellites), then drops
  to 1.0 / 1.7 m when the satellite count jumps to 19. In #195 it goes from 1.3 / 2.1 m to 2.6 / 3.8 m after 300 s and to 3.3 / 5.3 m at the end. Plan on
  a few metres at the worst moments, not 1 m.
- The second flight of #195 had epv 5.3 m, above the old `EKF2_REQ_EPV` of 5 m. With that limit Position mode would have refused. Keeping 8 m was right.
- The jamming indicator rose from a median of 17 (11-28) to 44 to 56 (12-03), 76 (#193) and 109 (#195), while the fix got better, so it is not hurting.
  I do not know why it moves; enabling more constellations changes what the receiver measures, but I did not verify that. Keep an eye on it.
- Satellite count alone was never the blocker on 12-03: the vertical accuracy (5.2 m against a 5 m limit) and then the compass were.

An M10N or an F10N is no longer needed to get going. The receiver is as good as a single-band module gets. Revisit it only if you need tighter
vertical hold.

## 3. Compass: `Pitch 180` is correct

![Compass](figs/03_compass.png)

| Session | Compass fused | Vertical innovation (gauss) | Strength / Earth model | Heading pre-flight check failing |
|---|---|---|---|---|
| 11-28 morning | 98% | 0.003 | 0.482 / (no model: no GPS) | 5% |
| 12-03 #183 | 38% | 0.804 | 0.439 / 0.484 | 70% |
| 12-03 #185 | 12% | 0.806 | 0.438 / 0.484 | 85% |
| 12-03 #187 | 0% | 0.734 | 0.323 / 0.484 | 0% (the compass was dropped) |
| 12-05 #193 | 100% | 0.010 | 0.479 / 0.484 | 0% |
| 12-05 #195 | 100% | 0.007 | 0.486 / 0.484 | 0% |

Evidence that the rotation is right now:
- The compass vertical innovation is 0.01 gauss, against 0.8 before the fix (the sign mismatch).
- The earth field the EKF carries is N 0.22, E 0.004 to 0.007, D +0.41 to +0.455 gauss, against the model (0.21, 0.006, +0.436): down is positive.
- No compass fault, 100% of the samples fused, 3D fusion in flight (`cs_mag_3d` 68 to 72%).
- The static north / east test on 12-03 gave the right headings and the right axes.

What I cannot show from these logs: the absolute heading against the direction of travel. The flights were too slow (only 9 samples above
0.8 m/s), so that test is inconclusive and I did not use it.

The inclination the EKF measures is 67.5 degrees against 64.2 for the model, 3 degrees off. That is within what a check would allow (the tolerance is 20), so
it is not a problem, but a compass calibration outdoors would refine it. `EKF2_MAG_CHECK=3` would add the inclination check, so a future orientation
problem shows up as a pre-flight message instead of a silent rejection.

## 4. The flights

![Flight 195](figs/04_flight_195.png)

| | #193 (last flight) | #195 first | #195 second |
|---|---|---|---|
| Armed | 95 s | 78 s | 76 s |
| Altitude reached | 5.1 m | 9.2 m | 10.7 m |
| Horizontal error to the setpoint, median / p95 | 0.28 / 1.43 m | 0.15 / 0.54 m | 0.23 / 0.71 m |
| Vertical error, median / p95 | 0.04 / 0.16 m | 0.07 / 0.15 m | 0.04 / 0.12 m |
| Roll / pitch, p95 | 4 / 9 deg | 5 / 6 deg | 5 / 4 deg |
| Hover thrust estimate | 0.425 | 0.421 | n/a |
| Battery: peak current, lowest voltage | 31 A, 11.63 V | 37.5 A, 11.27 V | 40.4 A, 10.87 V |

- Position hold meets the 1 m goal at the 95th percentile in the #195 flights, and is a bit looser in #193. The hover thrust estimate (0.42) agrees with
  the `MPC_THR_HOVER` of 0.41 you set.
- The battery was not flat: it rests at 15.2 to 16.8 V before the flights and 15.1 to 16 V after them (PX4 estimates 55 to 60% left from the voltage), with 672 and 805 mAh used. But it
  sags: a fit of voltage against current gives about 0.12 ohm (#193) and 0.09 ohm (#195), where a healthy 4S pack is typically 0.02 to 0.05 ohm. That is
  4 to 5 V of sag at 40 A, to 2.7 V per cell. It is the pack, its connectors or the wiring. Because `BAT1_CAPACITY` and `BAT1_R_INTERNAL` are not set
  (-1), PX4 estimates the remaining charge from the sagged voltage and showed 0 to 9% in flight; `COM_LOW_BAT_ACT=0` means that is a warning only. Setting
  `BAT1_R_INTERNAL` (about 0.1) and `BAT1_CAPACITY` makes the percentage honest.
- The EKF height wanders by metres while the drone is parked (in #195 it goes from 2 to 10 to 3 m between 250 and 420 s with the motors off). The
  take-off is referenced at arming, so the flights are not affected, but altitude readings on the ground are not to be trusted. `EKF2_HGT_REF` is the
  GPS; switching to the barometer is the thing to try. I did not verify the cause.

## 5. Wi-Fi: what is established and what is not

### Established

1. **The Jetson was not in 25W.** `nvpmodel` says `7W` (mode 3, stored in `/var/lib/nvpmodel/status`, so it survives reboots). It was set for the 11-28
   balcony A/B and nothing put it back, so the 12-03 field session and the 12-05 flights ran in it. At 7W: 4 of the 6 cores, capped at 960 MHz, and the GPU
   at 408 MHz. I should have flagged it at the end of the balcony test.
2. **At 7W the CPU is the bottleneck for the video.** The video is software-encoded (`x264enc`, 10 Mbit/s, 720p: the Orin Nano has no hardware encoder).
   With nobody connected, `video-rtsp.py` takes about 150% of a core (measured on 12-06, PID 1627) and one core is at 100% at 960 MHz. The same four cores also run hostapd, the Wi-Fi
   driver, mavlink-router and the VLM. "It was fine at 15W" fits this.
3. **The dropout happened in flight** (you told me on 12-06; the dongle LED was off). The tlogs do not show it: in boots 192, 194 and 196 there is no
   hole above 1.5 s in the GCS heartbeats while armed (only three ~2 s holes, disarmed, in 194), and no hole in the autopilot heartbeats, so the Jetson did
   not reboot. But QGC and ducale use the same MAVLink identity (system 255, component 190), so those heartbeats do not prove the Wi-Fi path stayed up
   (QGC may have been on USB, or ducale on the Jetson itself). Open question: was QGC on Wi-Fi when the LED went off, and did it keep working?
4. **The journal of the flight day is gone.** `/var/log/journal` does not exist: the journal is in RAM and keeps only the current boot
   (`journalctl --list-boots` shows one). I could not recover the hotspot logs. The laptop's journal is not readable either (no access to system
   messages for your user) and QGC saved no telemetry log on 12-05.
5. **The dongle is a MediaTek MT7921U** (`mt7921u`) on the Jetson's internal USB 2.0 hub, shared with the camera and the Bluetooth. USB autosuspend is off
   for it (`power/control=on`). The hotspot is on channel 36, 80 MHz. The PCIe card for the home Wi-Fi is on channel 48 at home, inside the same
   80 MHz block.

### Possible causes, in order of how much I believe them

1. **7W.** Starved CPU makes the video and the API slow and bursty, which is what a user reads as "bad Wi-Fi". Check: set 25W and repeat.
2. **A USB-level event on the dongle** (the LED off means no power or a reset): a power dip, an over-current on the hub, the connector shaking loose with
   the vibration, or a firmware crash of the MT7921U. **The Jetson is fed by a DC-DC converter on the same Y cable as the motors** (you told me): the pack
   sags to 10.87 V at about 40 A (internal resistance about 0.1 ohm), the converter input sees the ESC switching noise and the current steps, and the dongle
   gets its 5 V from the Jetson. The flight controller's own 5 V rail dipped to 4.66-4.71 V in flight, so the supply is not quiet. The Jetson stayed up, so it
   is at most a short dip or noise, enough to reset or latch off a USB port (which fits "no LED until power cycle"). Now the first suspect together with 7W.
3. **Self-interference of the two radios** in the same 5 GHz block, only when the PCIe card is scanning at the field. A test: turn that radio off in flight.
4. **The channel itself.** 5150 to 5250 MHz is indoor-only in France and the dongle reports a transmit power of 3 dBm, which may only be a driver
   quirk (your laptop saw the hotspot at 100% close up). Not a cause of a sudden failure.

### What was added to find out

- `wifi-monitor` (`scripts/deploy.sh wifi`): a service that logs, every 2 s, the hotspot's presence, channel, every client's signal, bit rate and TX retry
  percentage, throughput, channel busy time, the other radio, CPU per core and frequency, temperatures, the supply voltage and current (`VDD_IN`), the
  power mode, and the kernel / hostapd events (USB resets, clients leaving and why). `wifi-monitor.py live` shows it on one line, and flags a power mode
  other than 25W. `wifi-monitor.py report FILE` summarises a log. See `platform/jetson/README.md`.
- The ducale status bar shows the network quality (`ducale/netlink.py`): Wi-Fi signal in dBm and link rate in Mb/s of the laptop interface that routes to the
  camera host (the rate needs `iw`), and the round-trip time of the camera API; `⚠` when the signal is -75 dBm or worse, the API takes 500 ms or more, or it does
  not answer. A wired route shows `wired`, a local one only the time.
- A persistent journal (`scripts/deploy.sh journal`), written every 10 s because you power off by pulling the battery.
- `clock-sync` fixed (`scripts/deploy.sh clock`).

### Next steps

1. Done by you on 12-06: 25W active (`nvpmodel -q` says `25W`, mode 1).
2. `scripts/deploy.sh clock wifi journal` (one `sudo` prompt).
3. Fly again; afterwards read `wifi-monitor.py report /var/log/wifi-monitor/wifi-NNNN.jsonl` (the newest file). It shows the signal, retries, the CPU,
   the supply voltage and any USB event around the moment of a problem.
4. Check the wiring: the DC-DC input could get a bulk capacitor or an LC filter close to it, or a separate BEC; look at the Y cable, the XT60 and the pack.
5. If it happens again, note the time: the `mono` field of the log is the Jetson's uptime and does not depend on its clock.

## Not verified

- The cause of the total loss of the dongle.
- Whether 25W removes the sluggishness: it is the most likely cause, not a measured one.
- Why the receiver used SBAS corrections only from 12-05.
- The absolute heading in flight.
- What the DC-DC output does under motor load (needs a scope or a min-hold meter on the 5 V rail; the logs only show the FC's rail).
