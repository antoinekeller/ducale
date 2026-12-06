"""How good the network path to the camera computer is, in a few words for the status bar: "Wi-Fi -58 dBm 433 Mb/s 12 ms".

The round-trip time of the camera API is measured by the caller (it is what the operator feels, whatever the transport). The signal comes from the wireless interface that
carries the route to the camera host (/proc/net/wireless, no tool needed) and the link rate from `iw` when it is installed. A wired or USB route shows no signal.
"""
import re
import subprocess

WEAK_DBM, SLOW_MS = -75, 500          # worth a warning in the status bar


def route_dev(host, run=subprocess.run):
    """The interface that carries the traffic to `host` ('wlp2s0', 'enx...', 'lo'), or None."""
    try:
        out = run(["ip", "-o", "route", "get", host], capture_output=True, text=True, timeout=2).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"\bdev (\S+)", out)
    return m.group(1) if m else None


def wifi_dbm(dev, read=lambda: open("/proc/net/wireless").read()):
    """Signal level in dBm of a wireless interface, None when it is not one (or not associated)."""
    try:
        lines = read().splitlines()[2:]
    except OSError:
        return None
    for line in lines:
        name, _, rest = line.partition(":")
        if name.strip() == dev:
            f = rest.split()
            try:
                level = float(f[2].rstrip("."))
            except (IndexError, ValueError):
                return None
            return level if level < 0 else level - 256 if level > 100 else None      # some drivers report 0 or 0..70 quality units
    return None


def link_mbps(dev, run=subprocess.run):
    """Receive link rate in Mb/s from `iw dev DEV link` (None when iw is missing or the interface is not associated)."""
    try:
        out = run(["iw", "dev", dev, "link"], capture_output=True, text=True, timeout=2).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"rx bitrate:\s*([\d.]+) MBit/s", out)
    return float(m.group(1)) if m else None


def describe(host, rtt_ms, dev=None, dbm=None, mbps=None):
    """(text, warn). rtt_ms is None when the camera API did not answer. dev/dbm/mbps are looked up when not given."""
    dev = dev or route_dev(host)
    if dev and dev != "lo" and dbm is None:
        dbm = wifi_dbm(dev)
        mbps = link_mbps(dev) if dbm is not None else None
    parts, warn = [], rtt_ms is None
    if dbm is not None:
        parts.append(f"Wi-Fi {dbm:.0f} dBm" + (f" {mbps:.0f} Mb/s" if mbps else ""))
        warn = warn or dbm <= WEAK_DBM
    elif dev and dev != "lo":
        parts.append("wired")
    if rtt_ms is None:
        parts.append("no answer")
    else:
        parts.append(f"{rtt_ms:.0f} ms")
        warn = warn or rtt_ms >= SLOW_MS
    return " ".join(parts), warn
