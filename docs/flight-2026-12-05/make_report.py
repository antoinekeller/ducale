"""Figures and numbers for docs/flight-2026-12-05/report.md.

Reads the ULogs that mavlink-logger streamed to the Jetson and that were copied to mavlink/ (not tracked), plus the FC SD log of
2026-11-28 (20261128/10_27_26.ulg, not tracked); writes figs/01..04_*.png and figs/results.json. Needs pyulog, numpy, matplotlib
(system python3, not the repo .venv). Run from the repo root:  python3 docs/flight-2026-12-05/make_report.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyulog import ULog

M = "mavlink/"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
SESSIONS = [  # label, file, group
    ("11-28\nmorning", "20261128/10_27_26.ulg"),
    ("12-03\n#183", M + "20261183-2026-11-28_15-15-13.ulg"),
    ("12-03\n#185", M + "20261185-2026-11-28_15-34-15.ulg"),
    ("12-03\n#187", M + "20261187-2026-11-28_15-15-12.ulg"),
    ("12-05\n#193", M + "20261193-2026-12-03_18-20-36.ulg"),
    ("12-05\n#195", M + "20261195-2026-12-03_18-20-36.ulg"),
]
BLUE, ORANGE, GREY, GRID = "#257de0", "#f47230", "#666666", "#e4e4e4"

plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": "#bbbbbb", "axes.labelcolor": "#333333",
                     "xtick.color": GREY, "ytick.color": GREY, "text.color": "#191919", "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.4})


def load(path):
    u = ULog(path, disable_str_exceptions=True)
    return u, {x.name: x.data for x in u.data_list if x.multi_id == 0}


def stats(D):
    g = D["sensor_gps"]
    ok = g["fix_type"] >= 3
    am, es = D["estimator_aid_src_mag"], D["estimator_status"]
    return {
        "sats": float(np.median(g["satellites_used"][ok])), "hdop": float(np.median(g["hdop"][ok])),
        "eph": float(np.median(g["eph"][ok])), "epv": float(np.median(g["epv"][ok])),
        "fix4_pct": float(100 * np.mean(g["fix_type"][ok] == 4)), "jam": float(np.median(g["jamming_indicator"])),
        "mag_fused_pct": float(100 * np.mean(am["fused"] > 0)), "mag_z_innov": float(np.median(np.abs(am["innovation[2]"]))),
        "mag_strength": float(np.nanmedian(es["mag_strength_gs"])), "mag_ref": float(np.nanmedian(es["mag_strength_ref_gs"])),
        "heading_fail_pct": float(100 * np.mean(es["pre_flt_fail_innov_heading"] > 0)),
    }


def bars(ax, labels, vals, title, fmt, log=False, ref=None, ref_label=None):
    x = np.arange(len(labels))
    ax.bar(x, vals, width=0.62, color=BLUE, zorder=3)
    for i, v in enumerate(vals):
        ax.text(i, v * (1.12 if log else 1) + (0 if log else max(vals) * 0.02), fmt % v, ha="center", va="bottom", fontsize=8,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=5)
    if log:                                                            # scale first, then the limits (room for the labels under the title)
        ax.set_yscale("log")
        ax.set_ylim(min(vals) * 0.55, max(vals) * 3.2)
    else:
        ax.set_ylim(0, max(vals) * 1.18)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_title(title)
    ax.grid(axis="y", zorder=0)
    if ref is not None:
        ax.axhline(ref, color=ORANGE, lw=1.4, zorder=4)
        ax.set_title(title + "\n" + ref_label, fontsize=9)


def armed_spans(ax, D, t0):
    ar = D["actuator_armed"]
    t, a = ar["timestamp"] / 1e6 - t0, ar["armed"] > 0
    s = None
    for i in range(len(a)):
        if a[i] and s is None:
            s = t[i]
        if not a[i] and s is not None:
            ax.axvspan(s, t[i], color="#000000", alpha=0.07, lw=0)
            s = None
    if s is not None:
        ax.axvspan(s, t[-1], color="#000000", alpha=0.07, lw=0)


def main():
    os.makedirs(OUT, exist_ok=True)
    res, data = {}, {}
    for label, f in SESSIONS:
        u, D = load(f)
        data[label] = D
        res[label.replace("\n", " ")] = stats(D)

    # ---- fig 1: GPS across sessions
    labels = [l for l, _ in SESSIONS]
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.6))
    bars(axs[0], labels, [res[l.replace("\n", " ")]["sats"] for l in labels], "Satellites used (median)", "%.0f")
    bars(axs[1], labels, [res[l.replace("\n", " ")]["eph"] for l in labels], "Horizontal accuracy eph, m (log)", "%.1f", log=True,
         ref=3.0, ref_label="(orange line: EKF2_REQ_EPH 3 m)")
    bars(axs[2], labels, [res[l.replace("\n", " ")]["epv"] for l in labels], "Vertical accuracy epv, m (log)", "%.1f", log=True,
         ref=5.0, ref_label="(orange line: EKF2_REQ_EPV was 5 m)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "01_gps_across_sessions.png"), dpi=150)
    plt.close(fig)

    # ---- fig 2: GPS timelines of the two 12-05 sessions
    fig, axs = plt.subplots(2, 2, figsize=(11, 5.2), sharex="col")
    for c, label in enumerate(["12-05\n#193", "12-05\n#195"]):
        D = data[label]
        g = D["sensor_gps"]
        t0 = g["timestamp"][0] / 1e6
        t = g["timestamp"] / 1e6 - t0
        ax = axs[0, c]
        ax.step(t, g["satellites_used"], where="post", color=BLUE)
        armed_spans(ax, D, t0)
        ax.set_title(f"Session {label.split('#')[1]}: satellites used (grey = armed)")
        ax.set_ylim(0, 26)
        ax.grid(axis="y")
        ax = axs[1, c]
        ax.step(t, g["eph"], where="post", color=BLUE, label="eph (horizontal)")
        ax.step(t, g["epv"], where="post", color=ORANGE, label="epv (vertical)")
        armed_spans(ax, D, t0)
        ax.axhline(3, color=GREY, lw=0.8, ls=":")
        ax.set_ylim(0, 10)
        ax.set_ylabel("m")
        ax.set_xlabel("seconds since the start of the log")
        ax.grid(axis="y")
        ax.legend(frameon=False, loc="upper left", ncol=2)
        ax.set_title("accuracy estimate (dotted = EKF2_REQ_EPH 3 m)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "02_gps_timelines.png"), dpi=150)
    plt.close(fig)

    # ---- fig 3: compass across sessions
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    bars(axs[0], labels, [max(res[l.replace("\n", " ")]["mag_z_innov"], 1e-3) for l in labels],
         "Compass vertical innovation, gauss (median, log)", "%.3f", log=True)
    ref = res[labels[-1].replace("\n", " ")]["mag_ref"]
    bars(axs[1], labels, [res[l.replace("\n", " ")]["mag_strength"] for l in labels], "Measured field strength, gauss (median)", "%.3f",
         ref=ref, ref_label="(orange line: Earth model %.3f)" % ref)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "03_compass.png"), dpi=150)
    plt.close(fig)

    # ---- fig 4: flight in session 195
    D = data["12-05\n#195"]
    t0 = D["sensor_gps"]["timestamp"][0] / 1e6
    lp = D["vehicle_local_position"]
    tl = lp["timestamp"] / 1e6 - t0
    ld = D["vehicle_land_detected"]
    landed = np.interp(tl, ld["timestamp"] / 1e6 - t0, ld["landed"].astype(float)) > 0.5
    ar = D["actuator_armed"]
    ta, armed = ar["timestamp"] / 1e6 - t0, ar["armed"] > 0
    z = np.full(len(tl), np.nan)                       # the EKF height wanders by metres while parked: show it only while armed,
    edges = np.where(np.diff(armed.astype(int)) != 0)[0]  # zeroed where each flight starts
    starts = [ta[i + 1] for i in edges if armed[i + 1]]
    ends = [ta[i + 1] for i in edges if not armed[i + 1]] + [ta[-1]]
    for a, b in zip(starts, ends):
        m = (tl >= a - 0.5) & (tl <= b)
        pre = (tl >= a - 6) & (tl < a)
        z[m] = -lp["z"][m] - np.median((-lp["z"])[pre] if pre.any() else (-lp["z"])[m][:3])
    sp = D["vehicle_local_position_setpoint"]
    tsp = sp["timestamp"] / 1e6 - t0
    herr = np.hypot(np.interp(tsp, tl, lp["x"]) - sp["x"], np.interp(tsp, tl, lp["y"]) - sp["y"])
    bat = D["battery_status"]
    tb = bat["timestamp"] / 1e6 - t0
    fig, axs = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
    axs[0].plot(tl, z, color=BLUE)
    axs[0].set_ylabel("m above start")
    axs[0].set_title("Altitude above the take-off point (only while armed)")
    axs[1].plot(tsp, herr, color=BLUE, label="horizontal error to the setpoint")
    axs[1].plot(tsp, np.abs(np.interp(tsp, tl, lp["z"]) - sp["z"]), color=ORANGE, label="vertical error")
    axs[1].set_ylim(0, 3)
    axs[1].set_ylabel("m")
    axs[1].set_title("Position hold: distance to the setpoint")
    axs[1].legend(frameon=False, loc="upper right")
    axs[2].plot(tb, bat["voltage_v"], color=BLUE)
    axs[2].axhline(12.0, color=GREY, lw=0.8, ls=":")
    axs[2].set_ylabel("V")
    axs[2].set_title("Battery voltage (4S; dotted = 3.0 V per cell)")
    axs[3].plot(tb, bat["current_a"], color=BLUE)
    axs[3].set_ylabel("A")
    axs[3].set_title("Battery current")
    axs[3].set_xlabel("seconds since the start of the log")
    for ax in axs:
        armed_spans(ax, D, t0)
        ax.grid(axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "04_flight_195.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
