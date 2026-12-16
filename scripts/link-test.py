#!/usr/bin/env python3
"""Measure the Wi-Fi link between this laptop and the Jetson's hotspot, from the laptop, with what the video stream actually experiences.

    scripts/link-test.py LABEL [--seconds 20] [--mbit 12] [--jetson 10.42.0.1] [--user nano]

LABEL names the spot ("desk", "10m", "30m-behind-tree"). One run takes about --seconds + 15 s and appends a row to ~/ducale-link-tests.csv. What it does:

  ping       0.2 s apart for --seconds: loss and round-trip time (both directions: a lost echo is lost either way)
  udp        the Jetson sends --mbit Mbit/s of UDP to this laptop for --seconds (the size of the video stream, 1200-byte packets): loss, the
             longest silence, the 99th percentile of the gap between packets, and the throughput. A sender is started over ssh from the code
             below (nothing is left on the Jetson). A video stream is as good as its worst gap: 100 ms of silence is a visible freeze.
  signal     this laptop's signal (dBm) from /proc/net/wireless before and after, and what the Jetson sees of this laptop (signal, bit rate,
             retries, failures: `iw dev wlan1 station dump`)

Needs only python3, ping and ssh (keys; the Jetson must be reachable at --jetson: join the hotspot, no USB cable needed).
"""
import argparse
import csv
import os
import re
import socket
import statistics
import subprocess
import sys
import time

PORT = 5301
PKT = 1200

SENDER = r'''
import socket, struct, sys, time
host, port, seconds, mbit = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
pkt = 1200
interval = pkt * 8 / (mbit * 1e6)
n = int(seconds / interval)
pad = b"\0" * (pkt - 12)
t0 = time.monotonic()
for i in range(n):
    s.sendto(struct.pack("!IQ", i, int(time.monotonic() * 1e6) & 0xFFFFFFFFFFFFFFFF)[:12] + pad, (host, port))
    delay = t0 + (i + 1) * interval - time.monotonic()
    if delay > 0:
        time.sleep(delay)
print("sent", n)
'''


def my_ip_towards(host):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.connect((host, 9))
    ip = s.getsockname()[0]
    s.close()
    return ip


def wireless_signal():
    """(interface, dBm) of the Wi-Fi interface from /proc/net/wireless, or (None, None)."""
    try:
        for line in open("/proc/net/wireless").read().splitlines()[2:]:
            parts = line.split()
            return parts[0].rstrip(":"), float(parts[3].rstrip("."))
    except (OSError, ValueError, IndexError):
        pass
    return None, None


def ping(host, seconds):
    count = max(5, int(seconds / 0.2))
    out = subprocess.run(["ping", "-i", "0.2", "-c", str(count), "-W", "1", host], capture_output=True, text=True).stdout
    loss = re.search(r"([\d.]+)% packet loss", out)
    rtt = re.search(r"= ([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+) ms", out)
    return {"ping_loss_pct": float(loss.group(1)) if loss else 100.0,
            "rtt_min_ms": float(rtt.group(1)) if rtt else None, "rtt_avg_ms": float(rtt.group(2)) if rtt else None,
            "rtt_max_ms": float(rtt.group(3)) if rtt else None}


def udp_down(user, jetson, seconds, mbit):
    """The Jetson sends, this laptop receives; every packet is timed on arrival (this laptop's clock only)."""
    me = my_ip_towards(jetson)
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
    rx.bind(("0.0.0.0", PORT))
    rx.settimeout(0.2)
    ssh = subprocess.Popen(["ssh", "-o", "ConnectTimeout=8", "-o", "BatchMode=yes", f"{user}@{jetson}", "python3", "-", me, str(PORT), str(seconds), str(mbit)],
                           stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    ssh.stdin.write(SENDER)
    ssh.stdin.close()
    ssh.stdin = None                  # communicate() below must not flush a closed pipe
    seen, arrival = set(), []
    first = None
    end = time.monotonic() + seconds + 8
    while time.monotonic() < end:
        try:
            data, _ = rx.recvfrom(2048)
        except socket.timeout:
            if ssh.poll() is not None and first is not None and time.monotonic() - arrival[-1] > 1.0:
                break
            continue
        now = time.monotonic()
        seq = int.from_bytes(data[:4], "big")
        if first is None:
            first = now
        if seq not in seen:
            seen.add(seq)
            arrival.append(now)
    rx.close()
    try:
        out, err = ssh.communicate(timeout=10)
    except subprocess.TimeoutExpired:      # the link was too bad for ssh to report: count from the rate
        ssh.kill()
        out, err = ssh.communicate()
        out = "sent %d (estimated: the sender's report did not arrive)" % int(seconds * mbit * 1e6 / 8 / PKT)
    sent = int(re.search(r"sent (\d+)", out).group(1)) if "sent" in out else None
    if sent is None:
        return {"error": (err.strip().splitlines() or ["the sender did not start"])[-1][:120]}
    got = len(seen)
    gaps = [b - a for a, b in zip(arrival, arrival[1:])]
    expected = PKT * 8 / (mbit * 1e6)
    window = (arrival[-1] - arrival[0]) if len(arrival) > 1 else seconds
    return {"udp_sent": sent, "udp_got": got, "udp_loss_pct": round(100.0 * (sent - got) / sent, 2) if sent else None,
            "udp_mbit": round(got * PKT * 8 / max(window, 1e-3) / 1e6, 2),
            "max_gap_ms": round(max(gaps) * 1000, 1) if gaps else None,
            "gap_p99_ms": round(statistics.quantiles(gaps, n=100)[98] * 1000, 1) if len(gaps) > 100 else None,
            "gaps_over_100ms": sum(1 for g in gaps if g > 0.1), "expected_gap_ms": round(expected * 1000, 2)}


def jetson_view(user, jetson):
    cmd = "iw dev wlan1 station dump 2>/dev/null | grep -E 'Station|signal:|tx bitrate|tx retries|tx failed|rx bitrate'"
    out = subprocess.run(["ssh", "-o", "ConnectTimeout=8", "-o", "BatchMode=yes", f"{user}@{jetson}", cmd], capture_output=True, text=True).stdout
    return " | ".join(" ".join(line.split()) for line in out.splitlines())


def jetson_radio(user, jetson):
    """The access point's own setting as the Jetson reports it now: 'JetsonNano24GHz ch 6 2437 MHz 20 MHz' (so a run is labelled by the radio mode, not only by the name typed)."""
    cmd = "iw dev wlan1 info 2>/dev/null | grep -E 'ssid|channel'"
    out = subprocess.run(["ssh", "-o", "ConnectTimeout=8", "-o", "BatchMode=yes", f"{user}@{jetson}", cmd], capture_output=True, text=True).stdout
    ssid = re.search(r"ssid (\S+)", out)
    chan = re.search(r"channel (\d+) \((\d+) MHz\), width: (\d+) MHz", out)
    return " ".join(x for x in (ssid.group(1) if ssid else "?", f"ch {chan.group(1)} {chan.group(2)} MHz {chan.group(3)} MHz" if chan else "") if x)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("label")
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--mbit", type=float, default=12)
    ap.add_argument("--jetson", default="10.42.0.1")
    ap.add_argument("--user", default="nano")
    a = ap.parse_args()

    iface, sig0 = wireless_signal()
    print(f"[{a.label}] laptop {iface} signal {sig0} dBm; pinging {a.jetson} for {a.seconds:.0f} s ...", flush=True)
    radio = jetson_radio(a.user, a.jetson)
    print(f"    access point: {radio}", flush=True)
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "label": a.label, "ap": radio, "laptop_dbm_before": sig0}
    row.update(ping(a.jetson, a.seconds))
    print(f"    ping: loss {row['ping_loss_pct']}%  rtt min/avg/max {row['rtt_min_ms']}/{row['rtt_avg_ms']}/{row['rtt_max_ms']} ms", flush=True)
    print(f"    udp {a.mbit:g} Mbit/s Jetson -> laptop for {a.seconds:.0f} s ...", flush=True)
    udp = udp_down(a.user, a.jetson, a.seconds, a.mbit)
    row.update(udp)
    _, sig1 = wireless_signal()
    row["laptop_dbm_after"] = sig1
    row["jetson_sees"] = jetson_view(a.user, a.jetson)
    if "error" in udp:
        print(f"    udp FAILED: {udp['error']}")
    else:
        print(f"    udp: loss {udp['udp_loss_pct']}% ({udp['udp_got']}/{udp['udp_sent']})  {udp['udp_mbit']} Mbit/s  longest silence {udp['max_gap_ms']} ms  "
              f"gap p99 {udp['gap_p99_ms']} ms  gaps over 100 ms: {udp['gaps_over_100ms']}")
    print(f"    laptop signal {sig0} -> {sig1} dBm;  the Jetson sees: {row['jetson_sees']}")
    path = os.path.expanduser("~/ducale-link-tests.csv")
    fields = ["time", "label", "laptop_dbm_before", "laptop_dbm_after", "ping_loss_pct", "rtt_min_ms", "rtt_avg_ms", "rtt_max_ms", "udp_sent", "udp_got",
              "udp_loss_pct", "udp_mbit", "max_gap_ms", "gap_p99_ms", "gaps_over_100ms", "error", "jetson_sees", "ap"]
    new = not os.path.exists(path)
    if not new:                       # a file from before the `ap` column: the new column goes at the end, the old rows just have none
        with open(path, newline="") as f:
            lines = f.read().split("\n", 1)
        if "ap" not in lines[0].split(","):
            with open(path, "w", newline="") as f:
                f.write(lines[0] + ",ap" + ("\n" + lines[1] if len(lines) > 1 else "\n"))
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"    appended to {path}")


if __name__ == "__main__":
    sys.exit(main())
