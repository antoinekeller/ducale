#!/usr/bin/env python3
"""Figures and numbers for docs/flight-2026-11-28/report.md.

    python3 make_report.py [LOG_DIR]     LOG_DIR holds the files copied from the Jetson and the FC (default ../../20261128)

Reads: the Jetson's tlog (00020-*.tlog), the two ULogs the Jetson pulled over MAVLink (00021-*.ulg, 00022-*.ulg: decimated)
and the FC's own SD-card log (10_27_26.ulg: the second boot, flights 4 and 5, sensor_combined at 200 Hz).
Writes figs/*.png and figs/results.json. Needs pyulog, pymavlink, numpy, scipy, matplotlib (the system python3 has them)."""
import json
import os
import sys

os.environ["MAVLINK20"] = "1"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pymavlink import mavutil
from pyulog import ULog
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "20261128")
OUT = os.path.join(HERE, "figs")
R = {}                                                   # numbers quoted in the report

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .25, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9, "axes.titlesize": 10, "figure.facecolor": "white"})
C = {"gps": "#1f77b4", "bad": "#d62728", "ok": "#2ca02c", "grey": "#888888", "orange": "#ff7f0e", "purple": "#9467bd"}


def ulog(name):
    return ULog(os.path.join(LOGS, name))


def topic(u, name, mid=0):
    for d in u.data_list:
        if d.name == name and d.multi_id == mid:
            return d.data
    return None


def shade(ax, spans, label="armed"):
    for i, (a, b) in enumerate(spans):
        ax.axvspan(a, b, color="#f2c94c", alpha=.25, lw=0, label=label if i == 0 else None)


def spans_from(t, flag):
    out, start = [], None
    for x, f in zip(t, flag):
        if f and start is None:
            start = x
        if not f and start is not None:
            out.append((start, x))
            start = None
    if start is not None:
        out.append((start, t[-1]))
    return out


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=110)
    plt.close(fig)


# ------------------------------------------------------------------ the Jetson's tlog: GPS, heights, flights
m = mavutil.mavlink_connection(os.path.join(LOGS, "00020-2026-11-28_10-37-58.tlog"))
G, HB, LP, SP, VIB = [], [], [], [], []
t0 = None
while True:
    msg = m.recv_match(type=["GPS_RAW_INT", "HEARTBEAT", "LOCAL_POSITION_NED", "SCALED_PRESSURE", "VIBRATION"], blocking=False)
    if msg is None:
        break
    ts = msg._timestamp
    t0 = t0 or ts
    x, ty = ts - t0, msg.get_type()
    if ty == "GPS_RAW_INT":
        G.append((x, msg.fix_type, msg.lat / 1e7, msg.lon / 1e7, msg.alt / 1e3, msg.vel / 100, msg.satellites_visible, msg.h_acc / 1e3, msg.v_acc / 1e3, msg.vel_acc / 1e3, msg.eph / 100))
    elif ty == "HEARTBEAT" and msg.get_srcSystem() == 1:
        HB.append((x, 1 if msg.base_mode & 128 else 0))
    elif ty == "LOCAL_POSITION_NED":
        LP.append((x, -msg.z))
    elif ty == "SCALED_PRESSURE":
        SP.append((x, msg.press_abs, msg.temperature / 100))
    elif ty == "VIBRATION":
        VIB.append((x, msg.vibration_x, msg.vibration_y, msg.vibration_z))
G, HB, LP, SP, VIB = map(np.array, (G, HB, LP, SP, VIB))
armed_tl = spans_from(HB[:, 0], HB[:, 1])
R["tlog_flights_s"] = [[round(a), round(b)] for a, b in armed_tl]
good = G[:, 1] >= 3
Gd = G[(G[:, 1] >= 3) & (G[:, 7] < 1e3)]

# Fig 1: GPS quality over the whole session
fig, ax = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
ax[0].plot(Gd[:, 0], Gd[:, 6], color=C["gps"], lw=1)
ax[0].set_ylabel("satellites used")
ax[0].set_ylim(0, 14)
ax[0].set_title("GPS (M8N) over the session: normal satellite count, poor accuracy that gets worse with time (tlog, 5 Hz)")
ax[1].semilogy(Gd[:, 0], Gd[:, 7], color=C["bad"], lw=1, label="horizontal accuracy (hAcc)")
ax[1].semilogy(Gd[:, 0], Gd[:, 8], color=C["orange"], lw=1, label="vertical accuracy (vAcc)")
ax[1].axhline(3, color=C["bad"], ls="--", lw=.8)
ax[1].text(955, 2.6, "EKF2_REQ_EPH = 3 m", color=C["bad"], fontsize=8, ha="right")
ax[1].axhline(5, color=C["orange"], ls="--", lw=.8)
ax[1].text(955, 5.5, "EKF2_REQ_EPV = 5 m", color=C["orange"], fontsize=8, ha="right")
ax[1].set_ylabel("m (log)")
ax[1].set_ylim(1, 200)
ax[1].legend(loc="upper left", fontsize=8, ncol=2)
ax[2].plot(Gd[:, 0], Gd[:, 5], color=C["purple"], lw=.8)
ax[2].set_ylabel("GPS ground speed (m/s)")
ax[2].text(5, ax[2].get_ylim()[1] * .85, "while parked on the ground the GPS reports 1 to 2 m/s", fontsize=8)
ax[3].plot(LP[:, 0], LP[:, 1], color=C["ok"], lw=.8, label="EKF height (z up)")
sp0 = SP[0, 1]
ax[3].plot(SP[:, 0], (sp0 - SP[:, 1]) * 8.43, color=C["grey"], lw=.8, label="barometer height (from pressure)")
ax[3].set_ylabel("m")
ax[3].set_xlabel("seconds since the Jetson's tlog started (10:37:58 Jetson clock)")
ax[3].legend(loc="upper right", fontsize=8)
ax[3].text(50, 8, "EKF height jumps +17 m when the GPS starts reporting; the barometer does not move", fontsize=8)
for a in ax:
    shade(a, armed_tl)
ax[0].legend(loc="upper right", fontsize=8)
save(fig, "01_gps_session.png")
R["gps_first3min_hAcc_m"] = float(np.median(Gd[(Gd[:, 0] > 90) & (Gd[:, 0] < 180), 7]))
R["gps_hAcc_median_by_phase"] = {f"{a}-{b}s": float(np.median(Gd[(Gd[:, 0] >= a) & (Gd[:, 0] < b), 7])) for a, b in ((60, 180), (180, 360), (360, 570), (590, 760), (770, 940))}
R["gps_sats_median"] = float(np.median(Gd[:, 6]))

# Fig 2: parked drone position scatter
fig, ax = plt.subplots(1, 3, figsize=(10, 3.7), sharex=True, sharey=True)
for a, (lo, hi, title) in zip(ax, ((50, 115, "first minutes after power-on"), (205, 265, "3 to 4.5 min"), (345, 570, "6 to 9.5 min"))):
    s = (Gd[:, 0] >= lo) & (Gd[:, 0] < hi) & np.array([not any(p <= t < q for p, q in armed_tl) for t in Gd[:, 0]])
    la, lo_ = Gd[s, 2], Gd[s, 3]
    n, e = (la - np.median(la)) * 111320, (lo_ - np.median(lo_)) * 111320 * np.cos(np.radians(la.mean()))
    a.scatter(e, n, s=4, color=C["gps"], alpha=.6)
    a.add_patch(plt.Circle((0, 0), 1, fill=False, color=C["ok"], lw=1))
    a.set_title(f"{title}\nstd N {n.std():.1f} m, E {e.std():.1f} m")
    a.set_aspect("equal")
    a.set_xlabel("east (m)")
    R[f"parked_scatter_{lo}_{hi}"] = {"std_n": float(n.std()), "std_e": float(e.std()), "range_n": float(np.ptp(n)), "range_e": float(np.ptp(e))}
ax[0].set_ylabel("north (m)")
ax[0].set_xlim(-30, 30)
ax[0].set_ylim(-30, 30)
fig.suptitle("Where the GPS says the parked drone is (green circle = 1 m): it should be a dot", y=1.02)
save(fig, "02_gps_parked_scatter.png")

# Fig 3: receiver signal levels from the two Jetson-pulled ULogs
fig, ax = plt.subplots(3, 2, figsize=(10, 7), sharex="col")
for col, (name, title) in enumerate((("00021-2026-11-28_10-37-59.ulg", "boot 1 (flights 1 to 3)"), ("00022-2026-11-28_10-47-35.ulg", "boot 2 (flights 4 and 5)"))):
    u = ulog(name)
    g = topic(u, "sensor_gps")
    ar = topic(u, "actuator_armed")
    tg = (g["timestamp"] - u.start_timestamp) / 6e7
    spans = [(a / 60, b / 60) for a, b in spans_from((ar["timestamp"] - u.start_timestamp) / 1e6, ar["armed"])]
    for r, (key, lab, colr) in enumerate((("automatic_gain_control", "AGC (0 to 8191)", C["gps"]), ("noise_per_ms", "noise per ms", C["bad"]), ("jamming_indicator", "CW jamming indicator (0 to 255)", C["orange"]))):
        ax[r, col].plot(tg, g[key], ".-", color=colr, lw=.7, ms=3)
        ax[r, col].set_ylabel(lab)
        shade(ax[r, col], spans)
    ax[0, col].set_title(title)
    ax[2, col].set_xlabel("minutes since the log started")
    R[f"agc_{col}"] = {"first_min": float(np.median(g["automatic_gain_control"][tg < 3])), "last_min": float(np.median(g["automatic_gain_control"][tg > tg.max() - 3]))}
fig.suptitle("M8N receiver status: AGC falls in steps over each boot (as I read it, more RF power at the receiver input); yellow = armed", y=1.0)
save(fig, "03_gps_receiver_status.png")

# ------------------------------------------------------------------ the FC's own log (boot 2: flights 4 and 5)
u = ulog("10_27_26.ulg")
T0 = u.start_timestamp / 1e6


def T(name, mid=0):
    d = topic(u, name, mid)
    return d, d["timestamp"] / 1e6 - T0


ar, tar = T("actuator_armed")
fl = spans_from(tar, ar["armed"])
R["sd_flights_s"] = [[round(a), round(b)] for a, b in fl]
sc, tsc = T("sensor_combined")
fs = 200.0
x = np.arange(tsc[0] + 1, tsc[-1] - 1, 1 / fs)
ax_, ay_, az_ = (np.interp(x, tsc, sc[f"accelerometer_m_s2[{i}]"]) for i in range(3))
gx_, gy_, gz_ = (np.interp(x, tsc, sc[f"gyro_rad[{i}]"]) for i in range(3))
air = np.zeros_like(x, bool)
for a, b in fl:
    air |= (x > a + 6) & (x < b - 4)
ground = (x > 70) & (x < 100)
hp = signal.butter(4, 5, "hp", fs=fs, output="sos")
R["vibration_hp5Hz"] = {"hover": {"gyro_deg_s": [float(np.degrees(np.std(signal.sosfiltfilt(hp, g)[air]))) for g in (gx_, gy_, gz_)], "accel_m_s2": [float(np.std(signal.sosfiltfilt(hp, a)[air])) for a in (ax_, ay_, az_)]},
                        "ground_disarmed": {"gyro_deg_s": [float(np.degrees(np.std(signal.sosfiltfilt(hp, g)[ground]))) for g in (gx_, gy_, gz_)], "accel_m_s2": [float(np.std(signal.sosfiltfilt(hp, a)[ground])) for a in (ax_, ay_, az_)]}}

# Fig 4: spectrogram + PSD
fig, ax = plt.subplots(2, 2, figsize=(11, 7))
for a, (sig, nm) in zip((ax[0, 0], ax[0, 1]), ((az_, "accelerometer z (m/s2)"), (gx_, "gyro roll rate x (rad/s)"))):
    f, tt, S = signal.spectrogram(sig - sig.mean(), fs=fs, nperseg=256, noverlap=192)
    im = a.pcolormesh(tt + x[0], f, 10 * np.log10(S + 1e-12), shading="auto", cmap="magma", vmin=-40 if "acc" in nm else -60)
    a.set_ylim(0, 100)
    a.set_title(f"{nm}: spectrogram, FC SD log (200 Hz)")
    a.set_ylabel("Hz")
    a.set_xlabel("s")
    a.grid(False)
    plt.colorbar(im, ax=a, label="dB")
    for p, q in fl:
        a.axvline(p, color="w", lw=.6)
        a.axvline(q, color="w", lw=.6)
for a, (sig, nm) in zip((ax[1, 0], ax[1, 1]), ((az_, "accelerometer z"), (gx_, "gyro x"))):
    for mask, lab, colr in ((ground, "disarmed on the ground", C["grey"]), (air, "armed, airborne (flights 4 and 5)", C["bad"])):
        f, P = signal.welch((sig[mask] - sig[mask].mean()), fs=fs, nperseg=512)
        a.semilogy(f, P, color=colr, label=lab, lw=1)
    a.set_xlim(0, 100)
    a.set_xlabel("Hz")
    a.set_ylabel("power spectral density")
    a.set_title(f"{nm}: power spectrum")
    a.legend(fontsize=8)
save(fig, "04_vibration_spectra.png")

# peak frequency vs motor command
am, tam = T("actuator_motors")
pk = []
for a in np.arange(x[0] + 8, x[-1] - 3, 2.0):
    mm = (x >= a) & (x < a + 2)
    if not air[mm].all():
        continue
    f, P = signal.welch(az_[mm] - az_[mm].mean(), fs=fs, nperseg=256)
    sel = f > 30
    mo = np.mean([am[f"control[{i}]"][(tam >= a) & (tam < a + 2)].mean() for i in range(4)])
    pk.append((a, f[sel][P[sel].argmax()], mo))
pk = np.array(pk)
R["vib_peak_hz_median"] = float(np.median(pk[:, 1]))
R["vib_peak_vs_cmd_corr"] = float(np.corrcoef(pk[:, 1], pk[:, 2])[0, 1])
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.scatter(pk[:, 2], pk[:, 1], color=C["bad"], s=14)
ax.set_xlabel("mean motor command (0..1)")
ax.set_ylabel("dominant vibration frequency (Hz)")
ax.set_title(f"Dominant vibration frequency vs motor command\n(r = {R['vib_peak_vs_cmd_corr']:.2f}: no clear link)")
save(fig, "05_vibration_vs_throttle.png")

# Fig 6: motors, yaw trim, torque delivery
mo = np.array([am[f"control[{i}]"] for i in range(4)]).T
ld, tld = T("vehicle_land_detected")
airm = np.array([any(a + 3 < t < b - 3 for a, b in fl) for t in tam])
mo_air = mo[airm]
names = ["1 front-right (CCW)", "2 rear-left (CCW)", "3 front-left (CW)", "4 rear-right (CW)"]
R["motor_mean_airborne"] = dict(zip(names, map(float, mo_air.mean(0))))
R["motor_frac_below_0.10"] = dict(zip(names, map(float, (mo_air < .10).mean(0))))
R["motor_frac_above_0.90"] = dict(zip(names, map(float, (mo_air > .90).mean(0))))
R["cw_minus_ccw"] = float((mo_air[:, 2] + mo_air[:, 3] - mo_air[:, 0] - mo_air[:, 1]).mean() / 2)
rc_, trc = T("rate_ctrl_status")
ca, tca = T("control_allocator_status")
airc = np.array([any(a + 3 < t < b - 3 for a, b in fl) for t in tca])
R["torque_achieved_pct"] = float(100 * ca["torque_setpoint_achieved"][airc].mean())
airr = np.array([any(a + 3 < t < b - 3 for a, b in fl) for t in trc])
R["yaw_integrator_mean"] = float(rc_["yawspeed_integ"][airr].mean())
R["roll_integrator_mean"] = float(rc_["rollspeed_integ"][airr].mean())
R["pitch_integrator_mean"] = float(rc_["pitchspeed_integ"][airr].mean())
fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
cols = [C["gps"], C["ok"], C["orange"], C["purple"]]
for i in range(4):
    ax[0].hist(mo_air[:, i], bins=np.linspace(0, 1, 41), histtype="step", lw=1.4, color=cols[i], label=names[i])
ax[0].axvline(.1, color=C["bad"], ls=":", lw=.8)
ax[0].set_xlabel("motor command (0..1), airborne")
ax[0].set_ylabel("samples (9.8 Hz)")
ax[0].legend(fontsize=7)
ax[0].set_title("Motor commands in flight: CCW low, CW high", fontsize=9)
ax[1].plot(trc[airr] if False else trc, rc_["yawspeed_integ"], color=C["bad"], lw=.8, label="yaw")
ax[1].plot(trc, rc_["rollspeed_integ"], color=C["gps"], lw=.8, label="roll")
ax[1].plot(trc, rc_["pitchspeed_integ"], color=C["ok"], lw=.8, label="pitch")
ax[1].axhline(-.3, color=C["grey"], ls="--", lw=.8)
ax[1].text(2, -.28, "limit (MC_YR_INT_LIM)", fontsize=7, color=C["grey"])
shade(ax[1], fl)
ax[1].set_xlabel("s")
ax[1].set_title("Rate-controller integrators (yaw trim about -0.1)", fontsize=9)
ax[1].legend(fontsize=7)
k = 25                                                   # 5 s at 4.9 Hz
ach = np.convolve(100 * ca["torque_setpoint_achieved"].astype(float), np.ones(k) / k, mode="same")
ax[2].plot(tca, ach, color=C["purple"], lw=.9)
ax[2].set_ylim(0, 105)
ax[2].set_ylabel("% (5 s average)")
shade(ax[2], fl)
ax[2].set_title(f"Torque request fully delivered: {R['torque_achieved_pct']:.0f} % in flight", fontsize=9)
ax[2].set_xlabel("s")
save(fig, "06_motors_yaw_trim.png")

# Fig 7: hover thrust vs battery voltage
hte, th = T("hover_thrust_estimate")
ba, tb = T("battery_status")
V = np.interp(th, tb, ba["voltage_v"])
I = np.interp(th, tb, ba["current_a"])
ok = (hte["valid"] > 0) & np.array([any(a + 8 < t < b for a, b in fl) for t in th])
R["hover_thrust_estimate"] = {"p10": float(np.percentile(hte["hover_thrust"][ok], 10)), "median": float(np.median(hte["hover_thrust"][ok])), "p90": float(np.percentile(hte["hover_thrust"][ok], 90))}
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(th[ok], hte["hover_thrust"][ok], ".", ms=2, color=C["gps"])
ax[0].axhline(.5, color=C["bad"], ls="--", lw=1)
ax[0].text(th[ok][0], .505, "MPC_THR_HOVER = 0.5 (today)", color=C["bad"], fontsize=8)
ax[0].axhline(.42, color=C["ok"], ls="--", lw=1)
ax[0].text(th[ok][0], .425, "0.42 (suggested)", color=C["ok"], fontsize=8)
ax[0].set_ylim(.3, .56)
ax[0].set_xlabel("s (FC log time)")
ax[0].set_ylabel("hover thrust estimate")
ax[0].set_title("Hover thrust estimator (flights 4 and 5)")
ua = ulog("00021-2026-11-28_10-37-59.ulg")
hta = topic(ua, "hover_thrust_estimate")
ara = topic(ua, "actuator_armed")
fla = spans_from((ara["timestamp"] - ua.start_timestamp) / 1e6, ara["armed"])
tha = (hta["timestamp"] - ua.start_timestamp) / 1e6
for i, (p, q) in enumerate(fla):
    w = (tha > p + 8) & (tha < q) & (hta["valid"] > 0)
    if w.any():
        ax[1].plot(tha[w] - p, hta["hover_thrust"][w], lw=1.6, label=f"boot 1, flight {i + 1}")
        R[f"hover_thrust_boot1_flight{i + 1}"] = [float(hta["hover_thrust"][w][0]), float(hta["hover_thrust"][w][-1])]
ax[1].axhline(.5, color=C["bad"], ls="--", lw=1)
ax[1].axhline(.42, color=C["ok"], ls="--", lw=1)
ax[1].set_xlabel("seconds since arming")
ax[1].set_ylabel("hover thrust estimate")
ax[1].set_ylim(.3, .56)
ax[1].legend(fontsize=8)
ax[1].set_title("Same estimator, boot 1 (Jetson-pulled log)")
save(fig, "07_hover_thrust.png")

# Fig 8: battery
ib = ba["current_a"] > 8
A = np.c_[ba["current_a"][ib], np.ones(ib.sum())]
slope, icpt = np.linalg.lstsq(A, ba["voltage_v"][ib], rcond=None)[0]
R["battery"] = {"internal_resistance_ohm": float(-slope), "open_circuit_V": float(icpt), "min_V": float(ba["voltage_v"][ib].min()), "mean_current_A": float(ba["current_a"][ib].mean())}
sp, tsp = T("system_power")
R["rail_5V"] = {"min": float(sp["voltage5v_v"][sp["voltage5v_v"] > 3].min()), "median": float(np.median(sp["voltage5v_v"][sp["voltage5v_v"] > 3]))}
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
ax[0].plot(tb, ba["voltage_v"], color=C["gps"], lw=.7)
ax[0].plot(tb, ba["current_a"] / 3, color=C["orange"], lw=.7, label="current / 3 (A)")
ax[0].set_title("Battery voltage (V) and current")
ax[0].set_xlabel("s")
ax[0].legend(fontsize=7)
shade(ax[0], fl)
ax[1].plot(ba["current_a"][ib], ba["voltage_v"][ib], ".", ms=2, color=C["gps"])
xx = np.linspace(8, ba["current_a"].max(), 10)
ax[1].plot(xx, slope * xx + icpt, color=C["bad"])
ax[1].set_xlabel("current (A)")
ax[1].set_ylabel("voltage (V)")
ax[1].set_title(f"Sag: {-slope * 1000:.0f} mohm for the 4S pack")
ax[2].plot(tsp, sp["voltage5v_v"], color=C["ok"], lw=.7)
ax[2].set_ylim(4.4, 5.3)
ax[2].set_title("FC 5 V rail")
ax[2].set_xlabel("s")
shade(ax[2], fl)
save(fig, "08_battery_power.png")

# Fig 9: accelerometer bias and EKF
sb, tsb = T("estimator_sensor_bias")
fig, ax = plt.subplots(figsize=(7.5, 3.6))
for i, nm in enumerate("xyz"):
    ax.plot(tsb, sb[f"accel_bias[{i}]"], lw=.9, label=f"accel bias {nm}")
ax.axhline(.4, color=C["grey"], ls="--", lw=.8)
ax.axhline(-.4, color=C["grey"], ls="--", lw=.8)
ax.text(2, .37, "EKF2_ABL_LIM = 0.4 m/s2", fontsize=7, color=C["grey"])
shade(ax, fl)
ax.set_xlabel("s")
ax.set_ylabel("m/s2")
ax.set_title("EKF accelerometer bias estimate (flights 4 and 5, boot 2)")
ax.legend(fontsize=7)
save(fig, "09_accel_bias.png")
ua = ulog("00021-2026-11-28_10-37-59.ulg")
sba = topic(ua, "estimator_sensor_bias")
R["accel_bias_boot1_max_abs"] = [float(np.abs(sba[f"accel_bias[{i}]"]).max()) for i in range(3)]

# Fig 10: attitude, rate noise and altitude (FC log, flight 5, Stabilized)
vr, tvr = T("vehicle_angular_velocity")
rs, trs = T("vehicle_rates_setpoint")
ts_, tts = T("vehicle_torque_setpoint")
ms, tms = T("manual_control_setpoint")
lp, tlp = T("vehicle_local_position")
a, b = fl[1]
w = (tvr > a + 10) & (tvr < b - 5)
R["controller_rates_rms_deg_s"] = {"roll": float(np.degrees(vr["xyz[0]"][w].std())), "pitch": float(np.degrees(vr["xyz[1]"][w].std())), "yaw": float(np.degrees(vr["xyz[2]"][w].std()))}
wt = (tts > a + 10) & (tts < b - 5)
R["torque_setpoint_rms"] = {k: float(np.sqrt(np.mean(ts_[f"xyz[{i}]"][wt] ** 2))) for i, k in enumerate(("roll", "pitch", "yaw"))}
fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
s = (tvr > a + 5) & (tvr < b)
ax[0].plot(tvr[s], np.degrees(vr["xyz[0]"][s]), color=C["gps"], lw=.6, label="measured roll rate")
ax[0].plot(trs[(trs > a + 5) & (trs < b)], np.degrees(rs["roll"][(trs > a + 5) & (trs < b)]), color=C["bad"], lw=.8, label="roll rate setpoint")
ax[0].set_ylabel("deg/s")
ax[0].legend(fontsize=8, loc="upper right")
ax[0].set_title("Flight 5 (Stabilized): the measured rate is mostly noise the controller then reacts to (filtered, 49 Hz log)")
tq = (tts > a + 5) & (tts < b)
ax[1].plot(tts[tq], ts_["xyz[0]"][tq], color=C["gps"], lw=.6, label="roll torque")
ax[1].plot(tts[tq], ts_["xyz[1]"][tq], color=C["ok"], lw=.6, label="pitch torque")
ax[1].set_ylabel("normalised torque command")
ax[1].legend(fontsize=8, loc="upper right")
sl = (tlp > a + 5) & (tlp < b)
ax[2].plot(tlp[sl], -lp["z"][sl], color=C["ok"], label="EKF height (m)")
ax2 = ax[2].twinx()
ax2.plot(tms[(tms > a + 5) & (tms < b)], ms["throttle"][(tms > a + 5) & (tms < b)], color=C["orange"], lw=.8, label="throttle stick")
ax2.set_ylabel("throttle stick (-1..1)")
ax2.grid(False)
ax[2].set_ylabel("m")
ax[2].set_xlabel("s")
ax[2].legend(fontsize=8, loc="upper left")
save(fig, "10_flight5_rates_torque_altitude.png")

# ------------------------------------------------------------------ balcony test (SD log copied to LOGS/balcony_sess104.ulg), optional
BALCONY = os.path.join(LOGS, "balcony_sess104.ulg")
if os.path.exists(BALCONY):
    import datetime
    ub = ULog(BALCONY)
    g = topic(ub, "sensor_gps")
    tg = g["timestamp"] / 1e6
    utc = g["time_utc_usec"] / 1e6
    shift = np.median(utc[utc > 1.7e9] - tg[utc > 1.7e9])
    clock = np.array([datetime.datetime.fromtimestamp(t + shift, tz=datetime.timezone.utc).astimezone().replace(tzinfo=None) for t in tg])
    lo, hi = datetime.datetime(2026, 11, 28, 14, 52), datetime.datetime(2026, 11, 28, 15, 16)
    sel = (clock >= lo) & (clock <= hi)
    fixed = sel & (g["fix_type"] >= 3) & (g["eph"] < 1e3)
    fig, ax = plt.subplots(5, 1, figsize=(10, 9), sharex=True)
    ax[0].plot(clock[fixed], g["satellites_used"][fixed], color=C["gps"])
    ax[0].set_ylabel("satellites used")
    ax[0].set_title("Balcony test, Jetson 25 W, then 15 W (15:08), then 7 W after a Jetson reboot (15:12): no step in any receiver value")
    ax[1].plot(clock[fixed], g["eph"][fixed], color=C["bad"], label="hAcc")
    ax[1].plot(clock[fixed], g["epv"][fixed], color=C["orange"], label="vAcc")
    ax[1].set_ylabel("accuracy (m)")
    ax[1].legend(fontsize=8, loc="upper left")
    ax[2].plot(clock[sel], g["automatic_gain_control"][sel], color=C["gps"])
    ax[2].set_ylabel("AGC")
    ax[3].plot(clock[sel], g["noise_per_ms"][sel], color=C["bad"])
    ax[3].set_ylabel("noise per ms")
    ax[4].plot(clock[sel], g["jamming_indicator"][sel], color=C["orange"])
    ax[4].set_ylabel("jamming indicator")
    for a in ax:
        for t, lab in ((datetime.datetime(2026, 11, 28, 14, 56, 41), "first fix"), (datetime.datetime(2026, 11, 28, 15, 8), "15 W"), (datetime.datetime(2026, 11, 28, 15, 12), "7 W")):
            a.axvline(t, color=C["grey"], ls="--", lw=.8)
        a.set_xlim(lo, hi)
    for t, lab in ((datetime.datetime(2026, 11, 28, 14, 56, 41), "first fix"), (datetime.datetime(2026, 11, 28, 15, 8), "15 W"), (datetime.datetime(2026, 11, 28, 15, 12), "7 W")):
        ax[0].text(t, 14.3, lab, fontsize=8, ha="left")
    ax[0].set_ylim(0, 16)
    ax[4].set_xlabel("FC (GPS) clock, local time")
    save(fig, "11_balcony_power_modes.png")
    R["balcony"] = {}
    for name, a, b in (("25W", "14:58", "15:07"), ("15W", "15:08", "15:11"), ("7W_after_reboot", "15:13", "15:15")):
        m = (clock >= datetime.datetime.strptime("2026-11-28 " + a, "%Y-%m-%d %H:%M")) & (clock < datetime.datetime.strptime("2026-11-28 " + b, "%Y-%m-%d %H:%M")) & fixed
        R["balcony"][name] = {k: float(np.median(g[key][m])) for k, key in (("sats", "satellites_used"), ("hAcc", "eph"), ("vAcc", "epv"), ("agc", "automatic_gain_control"), ("noise", "noise_per_ms"), ("jam", "jamming_indicator"))}
    R["balcony"]["first_fix"] = "14:56:41"

json.dump(R, open(os.path.join(OUT, "results.json"), "w"), indent=1)
print(json.dumps(R, indent=1))
