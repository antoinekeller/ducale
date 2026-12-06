# Test field, 2026-12-06: what happened

Figures and numbers come from `make_report.py` (ULogs and tlogs copied from the Jetson into `mavlink/`, not tracked).

## In one paragraph

Four unrelated problems on the same day, which made it feel like one:

1. **Accelerometer** (lost about an hour). The calibration stored in the FC no longer matched the sensor, so gravity read 10.15 instead of 9.81 m/s2 and the EKF compensated with a Z bias of 0.36–0.40, right at its limit (`EKF2_ABL_LIM` 0.4). Pre-flight refuses above 0.32. Two recalibrations in QGC and my first fit did not fix it. A fit on bias-free data, written at 15:54, did.
2. **Landing too fast.** `MPC_LAND_SPEED` was 2.5 m/s, and `MPC_Z_VEL_ALL=5` forced it back whenever it was changed. Both are fixed.
3. **Wi-Fi blackout at 16:17:48.** Not radio range: the USB link of the Wi-Fi dongle failed, the kernel reset it 53 s later, and systemd never restarted the hotspot. A watchdog is written and committed, not yet deployed.
4. **Battery 0 % in flight.** PX4 estimates the percentage from the voltage. Under 20–40 A the 4S pack sags to 10 V, which maps to 0 %. The pack was fine (70 % again 30 s after landing).

## 1. Accelerometer

![gravity and EKF bias per session](figs/01_accelerometer.png)

| Session | Gravity at rest (true 9.81) | EKF Z bias |
|---|---|---|
| 12-05 flights | 9.74 | 0.08 |
| 15:05 start of the day | 10.15 | **0.36** |
| 15:16 after QGC recalibration | 10.48 | **0.40** (pinned at the limit) |
| 15:39 and 15:45 my first fit | 10.17 | **0.35 / 0.37** |
| 15:54 corrected fit | 9.80 | 0.01 |
| 16:25 later boot | 9.79 | 0.02 |

Gravity is measured on the bias-free signal (`sensor_combined` in the ULog), at rest, so it shows what the calibration does and not what the EKF compensates.

What happened:

- **The sensor's Z response shifted by about +0.4 m/s2** between 12-05 and the morning of 12-06. Cause not established (temperature, a mechanical change, the sensor itself). The stored calibration did not know.
- **The EKF absorbs a wrong offset as a "bias"**, up to its limit. Above 0.8 x limit the pre-flight check says *High Accelerometer Bias*. That is why a good-looking drone could not arm.
- **QGC recalibrations came out worse** (scale 1.05–1.08, gravity 10.48). A six-side calibration with one badly placed side gives exactly that, and QGC has no way to tell.
- **My first fit was wrong.** I fitted `HIGHRES_IMU`, which already has the EKF bias subtracted, so it was contaminated. It is why 15:39 and 15:45 look like 15:05. I told you at the time. The refit used `sensor_combined`.
- **Handling matters.** The EKF learns its bias in the first minute after boot. Moving the drone then gave the X/Y bias seen at 15:39 (-0.20, +0.32).

What is in place now: the corrected `CAL_ACC0_*` is in the FC and verified on two boots. `scripts/imu_check.py` checks gravity at rest, EKF bias, handling, height drift and the calibration scales from the last ULog, and `--fit` recomputes a calibration from a multi-pose log. It needs 8 distinct poses plus a repeated one, because six sides are exactly determined and a bad side cannot be detected.

Not answered: **why the sensor shifted.** If it happens again the check will show it in 10 seconds, and the fit takes 10 minutes.

## 2. Landing

![descent speed](figs/03_landing.png)

- The Land command descended at 2.4–2.7 m/s. `MPC_LAND_SPEED` was 2.5 (default 0.7).
- QGC refused 0.7 because `MPC_Z_VEL_ALL=5.0` overrides the vertical speeds. You fixed it.
- You took over with the sticks at 16:04:57 ("Pilot took over using sticks"), the drone went to Position mode and landed at 16:05:08.
- **An earlier drop at 16:04:48** (4.7 m, peak 2.4 m/s) happened in Hold mode, before the Land command. The command that caused it is **inferred, not confirmed**: ducale writes a log only with `--log`, and GCS to FC commands are not in the tlog.

To check at the next flight: `RTL_RETURN_ALT` is now 10 m, make sure there is clearance, and the RTL descent follows the same land speed.

## 3. Wi-Fi blackout at 16:17:48

![flight, battery and Wi-Fi at 16:17](figs/02_flight_1617.png)

- The signal was -58 to -68 dBm during the flight: fine. A weak signal is not the cause (it was weaker on the ground, -80 dBm, with no problem).
- At 16:17:48 the kernel log fills with `mt7921u ... failed: -71` and xHCI transfer errors: the **USB link** between the Jetson and the dongle broke. -71 is a protocol error on the bus, not a radio fault. The dongle sits behind a USB 3 hub (port 2-1.1).
- The kernel reset the device 53 s later. `hotspot.service` has `BindsTo=wlan1.device`, so systemd stopped it when the interface vanished, and nothing started it again. **No Wi-Fi until the power cycle.** That is the blackout: ssh and video dead, ducale blocked.
- Likely contributors, unproven: the motor current (up to 40 A) through the DC-DC and the cables, vibration on the connector, USB 3 link power management.

Done: `platform/jetson/network/hotspot-watchdog.py` restarts the hotspot when wlan1 comes back, and resets the USB port on an error storm. 14 tests, committed. **Not deployed and not tried on the real hardware.** Deploy with `scripts/deploy.sh watchdog`, then unbind/bind the port on the ground to check it.

Not done: ducale and ssh still freeze without Wi-Fi (tmux, mosh or keepalives, and a wrapper).

## 4. Battery percentage

Fourth panel of the figure above. In flight the voltage falls from 16 V to 10–12 V under 20–40 A and PX4 reports 0 % from 16:17:40 to 16:18:25, then 70 % half a minute after landing. The pack did not lose 70 % in 30 s: the voltage-based estimate is fooled by sag.

Written to the FC: `BAT1_R_INTERNAL=0.022` (per cell) and `BAT1_CAPACITY=5000` so PX4 compensates the sag. **Unverified until the next flight**: if it still drops to 0 % under load, the value needs to be raised.

## 5. The FC sound at power-on

The SD card is healthy (listed over MAVLink FTP). On the 18:53 boot the FC did not detect GPS or the RC receiver, which changes the start-up tune. Outcome of the cable checks unknown.

## Open

- Root cause of the USB errors (connector, vibration, USB 3, supply, heat).
- Why the sensor Z response shifted.
- The command behind the 16:04:48 descent.
- Not investigated yet: boot time (Jetson, VLM, Qwen loading) and Qwen latency (documented 290–860 ms, median 474 ms; `nvpmodel` mode 2 might help, unmeasured).
- ssh/ducale robustness without Wi-Fi, and a PX4 parameter snapshot/diff/restore tool (proposed, not built).
