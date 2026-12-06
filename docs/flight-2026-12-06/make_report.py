"""Figures for docs/flight-2026-12-06/report.md.

Reads the logs copied from the Jetson into mavlink/ and mavlink/1206pm/ (not tracked): ULogs for the accelerometer, the tlog of the 16:14 boot for the flight, the tlog of
the 15:45 boot for the landing, the wifi-monitor file wifi-0007.jsonl for the Wi-Fi signal. Writes figs/01..03_*.png.
Needs pyulog, pymavlink, numpy, matplotlib. From the repo root, with the venv's pymavlink and the system's pyulog and matplotlib:
  PYTHONPATH=$PWD/.venv/lib/python3.12/site-packages python3 docs/flight-2026-12-06/make_report.py
"""
import datetime as dt
import importlib.util
import json
import os

os.environ["MAVLINK20"] = "1"
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from pymavlink import mavutil

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
OUT = os.path.join(HERE, "figs")
M, PM = os.path.join(ROOT, "mavlink") + "/", os.path.join(ROOT, "mavlink", "1206pm") + "/"
BLUE, ORANGE, GREY, GRID = "#257de0", "#f47230", "#666666", "#e4e4e4"
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": "#bbbbbb", "axes.labelcolor": "#333333", "xtick.color": GREY,
                     "ytick.color": GREY, "text.color": "#191919", "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.4})

spec = importlib.util.spec_from_file_location("imu_check", os.path.join(ROOT, "scripts", "imu_check.py"))
ic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ic)

SESSIONS = [  # label, ULog
    ("12-05\nflights", M + "20261195-2026-12-03_18-20-36.ulg"),
    ("15:05\nstart", M + "20261203-2026-12-06_15-05-53.ulg"),
    ("15:16\nQGC\nrecalibrated", M + "20261208-2026-12-06_15-16-48.ulg"),
    ("15:39\nmy first\nfit", PM + "20261214-2026-12-06_15-39-21.ulg"),
    ("15:45\n(same)", PM + "20261218-2026-12-06_15-45-33.ulg"),
    ("15:54\ncorrected", PM + "20261219-2026-12-06_15-54-59.ulg"),
    ("16:25\nlater boot", PM + "20261234-2026-12-06_16-25-02.ulg"),
]
W = lambda t: dt.datetime.fromtimestamp(t)


def bars(ax, labels, vals, title, fmt, ref, ref_label, ylim):
    x = np.arange(len(labels))
    ax.bar(x, vals, width=0.62, color=BLUE, zorder=3)
    for i, v in enumerate(vals):
        ax.text(i, v + (ylim[1] - ylim[0]) * 0.015, fmt % v, ha="center", va="bottom", fontsize=8, bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=5)
    ax.axhline(ref, color=ORANGE, lw=1.4, zorder=4)
    ax.set_title(title + "\n" + ref_label, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(*ylim)
    ax.grid(axis="y", zorder=0)


def fig_accelerometer():
    res = {}
    for label, f in SESSIONS:
        L = ic.read_log(f)
        a, b, mean = ic.longest_rest(ic.still_bins(L["t"], L["acc"]), min_bins=15)
        bias = L["bias"][(L["bt"] >= a) & (L["bt"] <= b)].mean(0)
        res[label.replace("\n", " ")] = {"gravity_at_rest": float(np.linalg.norm(mean)), "ekf_bias_xyz": [float(v) for v in bias],
                                         "cal": {k: float(v) for k, v in L["params"].items() if k.startswith("CAL_ACC0_") and k[-3:] in ("OFF", "ALE")}}
    labels = [l for l, _ in SESSIONS]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9))
    bars(axs[0], labels, [res[l.replace("\n", " ")]["gravity_at_rest"] for l in labels], "Gravity measured at rest, bias-free (m/s2)", "%.2f", ic.G,
         "(orange line: true gravity 9.81)", (9.0, 10.9))
    bars(axs[1], labels, [abs(res[l.replace("\n", " ")]["ekf_bias_xyz"][2]) for l in labels], "EKF accelerometer bias on Z, magnitude (m/s2)", "%.2f", 0.32,
         "(orange: 0.32, the pre-flight check fails above)", (0, 0.46))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "01_accelerometer.png"), dpi=150)
    plt.close(fig)
    return res


def read_tlog(path, types):
    m = mavutil.mavlink_connection(path, dialect="common", robust_parsing=True)
    rows = {k: [] for k in types}
    while True:
        x = m.recv_match(blocking=False)
        if x is None:
            break
        ty = x.get_type()
        if ty in rows and getattr(x, "_timestamp", None) and x.get_srcSystem() == 1:
            rows[ty].append(x)
    return rows


def fig_flight():
    r = read_tlog(PM + "20261228-2026-12-06_16-14-15.tlog", ["SYS_STATUS", "GLOBAL_POSITION_INT", "HEARTBEAT"])
    sysst, gpi, hb = r["SYS_STATUS"], r["GLOBAL_POSITION_INT"], r["HEARTBEAT"]
    T0, T1 = W(dt.datetime.strptime("2026-12-06 16:16:30", "%Y-%m-%d %H:%M:%S").timestamp()), W(dt.datetime.strptime("2026-12-06 16:19:00", "%Y-%m-%d %H:%M:%S").timestamp())
    tt = lambda rows: np.array([W(x._timestamp) for x in rows])
    arm_t = [x._timestamp for x in hb if x.base_mode & 128]
    a0, a1 = W(min(arm_t)), W(max(arm_t))
    rows = [json.loads(l) for l in open(PM + "wifi-0007.jsonl") if l.strip()]
    last = [x for x in rows if "t" in x and "mono" in x][-1]
    off = last["t"] - last["mono"]
    samples = [x for x in rows if "sta" in x and x["sta"]]
    sig_t = np.array([W(x["mono"] + off) for x in samples])
    sig = np.array([x["sta"][0].get("signal", np.nan) for x in samples], float)
    usb_fail, ap_stop = W(dt.datetime.strptime("2026-12-06 16:17:48", "%Y-%m-%d %H:%M:%S").timestamp()), W(dt.datetime.strptime("2026-12-06 16:18:40", "%Y-%m-%d %H:%M:%S").timestamp())

    fig, axs = plt.subplots(5, 1, figsize=(10, 10), sharex=True)
    panels = [(tt(gpi), np.array([x.relative_alt / 1000 for x in gpi]), "m", "Height above the take-off point"),
              (tt(sysst), np.array([x.voltage_battery / 1000 for x in sysst]), "V", "Battery voltage (4S; rest is 16 V)"),
              (tt(sysst), np.array([x.current_battery / 100 for x in sysst]), "A", "Battery current"),
              (tt(sysst), np.array([x.battery_remaining for x in sysst], float), "%", "Battery remaining, as PX4 reported it"),
              (sig_t, sig, "dBm", "Wi-Fi signal of the laptop, as the drone's dongle saw it")]
    for ax, (t, y, unit, title) in zip(axs, panels):
        ax.plot(t, y, color=BLUE)
        ax.axvspan(a0, a1, color="#000000", alpha=0.07, lw=0)
        ax.axvline(usb_fail, color=ORANGE, lw=1.4)
        ax.axvline(ap_stop, color=GREY, lw=1.0, ls=":")
        ax.set_ylabel(unit)
        ax.set_title(title)
        ax.grid(axis="y")
    axs[3].set_ylim(-3, 100)
    axs[4].text(usb_fail, axs[4].get_ylim()[0] + 1, " 16:17:48 USB errors begin", color=ORANGE, fontsize=8, va="bottom", ha="left")
    axs[4].text(ap_stop, axs[4].get_ylim()[0] + 1, " 16:18:40 hotspot stops", color=GREY, fontsize=8, va="bottom", ha="left")
    axs[0].text(a1, -2.2, "armed (grey) ", color=GREY, fontsize=8, va="bottom", ha="right")
    axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    axs[-1].set_xlim(T0, T1)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "02_flight_1617.png"), dpi=150)
    plt.close(fig)


def fig_landing():
    r = read_tlog(PM + "20261217-2026-12-06_15-45-32.tlog", ["GLOBAL_POSITION_INT"])
    gpi = [x for x in r["GLOBAL_POSITION_INT"] if "16:04:40" <= W(x._timestamp).strftime("%H:%M:%S") <= "16:05:12"]
    t = np.array([W(x._timestamp) for x in gpi])
    vz = np.array([x.vz / 100 for x in gpi])
    d = lambda s: W(dt.datetime.strptime("2026-12-06 " + s, "%Y-%m-%d %H:%M:%S").timestamp())
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(t, vz, color=BLUE)
    ax.axhline(2.5, color=ORANGE, lw=1.4)
    ax.axhline(0.7, color=GREY, lw=1.0, ls=":")
    ax.text(t[0], 2.55, "MPC_LAND_SPEED then: 2.5 m/s", color=ORANGE, fontsize=8, va="bottom")
    ax.text(t[0], 0.75, "PX4 default: 0.7 m/s", color=GREY, fontsize=8, va="bottom")
    for s, label, y in (("16:04:48", "descent in Hold\n(before Land)", 2.9), ("16:04:55", "Land starts", 2.9), ("16:04:57", "pilot took over\nwith the sticks", 2.0), ("16:05:08", "landing detected", 0.9)):
        ax.axvline(d(s), color=GREY, lw=0.8, ls="--")
        ax.text(d(s), y, " " + label, fontsize=8, color="#191919", va="top" if y > 1.5 else "bottom")
    ax.set_ylim(-0.8, 3.3)
    ax.set_ylabel("m/s, down is positive")
    ax.set_title("Descent speed of the 16:03 flight")
    ax.grid(axis="y")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "03_landing.png"), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    res = fig_accelerometer()
    fig_flight()
    fig_landing()
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: {"gravity": round(v["gravity_at_rest"], 3), "bias": [round(x, 3) for x in v["ekf_bias_xyz"]]} for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
