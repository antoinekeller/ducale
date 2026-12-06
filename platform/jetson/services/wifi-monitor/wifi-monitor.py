#!/usr/bin/env python3
"""wifi-monitor: how healthy is the hotspot, and is the Jetson able to serve it?

  wifi-monitor.py daemon [--dir /var/log/wifi-monitor]   log one JSON line every --every seconds (a systemd service)
  wifi-monitor.py live                                    the same numbers on one refreshing line, for a terminal
  wifi-monitor.py report FILE...                          summarise one or more log files

Each sample holds the hotspot (the USB dongle, wlan1): is it there, channel, every client's signal / bit rate / retries,
the interface throughput, the channel busy time and noise; the other radio (the PCIe card); CPU use and frequency, the
temperatures, the supply voltage and current (INA3221), free memory and the nvpmodel power mode. Next to the samples the
log gets the events that explain a drop: kernel messages about USB / Wi-Fi / thermal, hostapd (clients joining and
leaving, with the reason), and the dongle disappearing or coming back.

Every line carries the wall clock `t` (which can be wrong: the Jetson has no battery clock) and `mono`, seconds since boot
(always right): use `mono` to order and measure, `t` only once the clock has been set. Standard library only, no root:
it reads /sys, /proc and runs `iw`, `nvpmodel -q`, `journalctl`.
"""
import argparse
import glob
import json
import os
import queue
import re
import statistics
import subprocess
import sys
import threading
import time

IFACE = "wlan1"            # the hotspot (USB MediaTek dongle)
UPLINK = "wlP1p1s0"        # the PCIe card, home Wi-Fi
EXPECT_MODE = "25W"        # the power mode the Jetson is meant to run in
KERNEL_RE = re.compile(r"usb|xhci|mt7921|mt76|wlan1|wlP1p1s0|rtw|thermal|throttl|brown|oom|over-?current|reset|firmware|hostapd",
                       re.I)


# ---- parsing the output of iw ---------------------------------------------------------------------------------------

def _num(s, default=None):
    m = re.search(r"-?\d+(?:\.\d+)?", s or "")
    return float(m.group()) if m else default


def parse_stations(text):
    """`iw dev X station dump` -> one dict per client."""
    out, cur = [], None
    for line in text.splitlines():
        m = re.match(r"Station ([0-9a-fA-F:]{17}) ", line)
        if m:
            cur = {"mac": m.group(1).lower()}
            out.append(cur)
            continue
        if cur is None or ":" not in line:
            continue
        key, val = (x.strip() for x in line.split(":", 1))
        if key == "inactive time":
            cur["inactive_ms"] = _num(val)
        elif key in ("rx bytes", "tx bytes", "rx packets", "tx packets", "tx retries", "tx failed", "rx drop misc"):
            cur[key.replace(" ", "_")] = int(_num(val, 0))
        elif key == "signal":
            cur["signal"] = _num(val)
        elif key == "signal avg":
            cur["signal_avg"] = _num(val)
        elif key == "tx bitrate":
            cur["tx_mbit"] = _num(val)
            cur["tx_desc"] = val.split("MBit/s", 1)[-1].strip()
        elif key == "rx bitrate":
            cur["rx_mbit"] = _num(val)
        elif key == "expected throughput":
            cur["expected_mbps"] = _num(val)
        elif key == "connected time":
            cur["connected_s"] = _num(val)
    return out


def parse_survey(text):
    """`iw dev X survey dump` -> the channel in use: noise (dBm) and the active / busy / rx / tx times (ms)."""
    for block in re.split(r"(?=^\s*frequency:)", text, flags=re.M):
        if "[in use]" not in block:
            continue
        d = {"freq": _num(re.search(r"frequency:\s*(\d+)", block).group(1)) if re.search(r"frequency:\s*(\d+)", block) else None}
        for key, name in (("noise", "noise"), ("channel active time", "active_ms"), ("channel busy time", "busy_ms"),
                          ("channel receive time", "rx_ms"), ("channel transmit time", "tx_ms")):
            m = re.search(rf"{key}:\s*(-?\d+)", block)
            if m:
                d[name] = int(m.group(1))
        return d
    return {}


def parse_info(text):
    """`iw dev X info` -> channel, frequency, width, tx power."""
    d = {}
    m = re.search(r"channel (\d+) \((\d+) MHz\), width: (\d+) MHz", text)
    if m:
        d.update(channel=int(m.group(1)), freq=int(m.group(2)), width=int(m.group(3)))
    m = re.search(r"txpower (-?[\d.]+) dBm", text)
    if m:
        d["txpower_dbm"] = float(m.group(1))
    m = re.search(r"type (\w+)", text)
    if m:
        d["type"] = m.group(1)
    return d


def parse_link(text):
    """`iw dev X link` (a client interface) -> connected, signal, frequency."""
    if "Not connected" in text or not text.strip():
        return {"connected": False}
    d = {"connected": True}
    m = re.search(r"signal: (-?\d+) dBm", text)
    if m:
        d["signal"] = int(m.group(1))
    m = re.search(r"freq: (\d+)", text)
    if m:
        d["freq"] = int(m.group(1))
    return d


def parse_power_mode(text):
    m = re.search(r"NV Power Mode:\s*(\S+)", text or "")
    return m.group(1) if m else None


# ---- reading the machine --------------------------------------------------------------------------------------------

def run(cmd, timeout=3):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def read(path, default=None):
    try:
        with open(path) as f:
            return f.read().strip()
    except (OSError, TypeError, ValueError):       # TypeError: a Tegra sysfs file that answers "try again" to a read (seen on the Jetson)
        return default


def read_counters(iface):
    base = f"/sys/class/net/{iface}/statistics/"
    return {k: int(read(base + k, 0) or 0) for k in
            ("rx_bytes", "tx_bytes", "rx_packets", "tx_packets", "rx_errors", "tx_errors", "rx_dropped", "tx_dropped")}


def read_cpu():
    """Jiffies per core: [(busy, total), ...] from /proc/stat."""
    out = []
    for line in (read("/proc/stat", "") or "").splitlines():
        if re.match(r"cpu\d+ ", line):
            v = [int(x) for x in line.split()[1:]]
            idle = v[3] + (v[4] if len(v) > 4 else 0)
            out.append((sum(v) - idle, sum(v)))
    return out


def read_temps():
    out = {}
    for z in glob.glob("/sys/class/thermal/thermal_zone*"):
        name, t = read(z + "/type"), read(z + "/temp")
        if name and t and t.lstrip("-").isdigit():
            out[name.replace("-thermal", "")] = round(int(t) / 1000, 1)
    return out


def read_power():
    for h in glob.glob("/sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*"):
        mv, ma = read(h + "/in1_input"), read(h + "/curr1_input")      # channel 1 = VDD_IN
        if mv and mv.isdigit():
            return {"vin_mv": int(mv), "vin_ma": int(ma) if ma and ma.isdigit() else None}
    return {}


def read_mem_available_mb():
    m = re.search(r"MemAvailable:\s+(\d+) kB", read("/proc/meminfo", "") or "")
    return round(int(m.group(1)) / 1024) if m else None


def read_freqs_mhz():
    out = []
    for c in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*"), key=lambda p: int(p.rsplit("cpu", 1)[1])):
        if read(c + "/online", "1") == "0":
            continue
        f = read(c + "/cpufreq/scaling_cur_freq")
        if f and f.isdigit():
            out.append(round(int(f) / 1000))
    return out


# ---- the sampler ----------------------------------------------------------------------------------------------------

class Sampler:
    """One call = one sample. Keeps the previous counters to turn them into rates."""

    def __init__(self, iface=IFACE, uplink=UPLINK, runner=run, clock=time.time, mono=time.monotonic):
        self.iface, self.uplink, self.run, self.clock, self.mono = iface, uplink, runner, clock, mono
        self.prev = {}
        self.mode, self.mode_at = None, -1e9

    def power_mode(self, now):
        if now - self.mode_at > 30:                                    # nvpmodel is slow: ask every 30 s
            self.mode, self.mode_at = parse_power_mode(self.run(["nvpmodel", "-q"])), now
        return self.mode

    def sample(self):
        t, mono = self.clock(), self.mono()
        prev = self.prev
        present = os.path.exists(f"/sys/class/net/{self.iface}")
        s = {"t": round(t, 3), "mono": round(mono, 2), "ap": {"iface": self.iface, "present": present}}
        dt = mono - prev["mono"] if "mono" in prev else None
        cur = {"mono": mono}
        if present:
            s["ap"]["oper"] = read(f"/sys/class/net/{self.iface}/operstate")
            s["ap"].update(parse_info(self.run(["iw", "dev", self.iface, "info"])))
            stas = parse_stations(self.run(["iw", "dev", self.iface, "station", "dump"]))
            old = {x["mac"]: x for x in prev.get("sta", [])}
            for x in stas:
                o = old.get(x["mac"])
                if o and x.get("tx_packets", 0) >= o.get("tx_packets", 0) and x.get("tx_retries", 0) >= o.get("tx_retries", 0):
                    dp, dr = x.get("tx_packets", 0) - o.get("tx_packets", 0), x.get("tx_retries", 0) - o.get("tx_retries", 0)
                    x["tx_retry_pct"] = round(100 * dr / dp, 1) if dp > 0 else 0.0
                    if dt:
                        x["rx_mbps"] = round(8 * (x.get("rx_bytes", 0) - o.get("rx_bytes", 0)) / dt / 1e6, 2)
                        x["tx_mbps"] = round(8 * (x.get("tx_bytes", 0) - o.get("tx_bytes", 0)) / dt / 1e6, 2)
            s["sta"] = stas
            cur["sta"] = stas
            cnt = read_counters(self.iface)
            net = {"rx_err": cnt["rx_errors"], "tx_err": cnt["tx_errors"], "rx_drop": cnt["rx_dropped"], "tx_drop": cnt["tx_dropped"]}
            if "cnt" in prev and dt:
                for d, k in (("rx_mbps", "rx_bytes"), ("tx_mbps", "tx_bytes")):
                    delta = cnt[k] - prev["cnt"][k]
                    net[d] = round(8 * delta / dt / 1e6, 2) if delta >= 0 else None
            s["net"] = net
            cur["cnt"] = cnt
            sv = parse_survey(self.run(["iw", "dev", self.iface, "survey", "dump"]))
            if sv:
                air = {"noise": sv.get("noise")}
                if "survey" in prev and sv.get("active_ms") is not None and prev["survey"].get("active_ms") is not None:
                    da, db = sv["active_ms"] - prev["survey"]["active_ms"], sv.get("busy_ms", 0) - prev["survey"].get("busy_ms", 0)
                    if da > 0 and db >= 0:
                        air["busy_pct"] = round(100 * db / da, 1)
                s["air"] = air
                cur["survey"] = sv
        link = parse_link(self.run(["iw", "dev", self.uplink, "link"]))
        s["uplink"] = {"iface": self.uplink, **link}
        cores = read_cpu()
        if cores:
            pc = prev.get("cores")
            pct = None
            if pc and len(pc) == len(cores):
                pct = [round(100 * (b - pb) / (tt - pt), 0) if tt > pt else 0 for (b, tt), (pb, pt) in zip(cores, pc)]
            cur["cores"] = cores
            s["cpu"] = {"pct_cores": pct, "pct": round(statistics.mean(pct)) if pct else None,
                        "mhz": read_freqs_mhz(), "load1": float((read("/proc/loadavg", "0") or "0").split()[0])}
        s["mem_avail_mb"] = read_mem_available_mb()
        s["temp"] = read_temps()
        s["power"] = {"mode": self.power_mode(mono), **read_power()}
        self.prev = {**cur}
        return s


# ---- event streams (kernel, hostapd, the dongle appearing / vanishing) ----------------------------------------------

class Stream(threading.Thread):
    """Runs a long-lived command and queues each of its lines as an event."""

    def __init__(self, name, cmd, q, keep=None, mono=time.monotonic, clock=time.time):
        super().__init__(daemon=True)
        self.name_, self.cmd, self.q, self.keep, self.mono, self.clock = name, cmd, q, keep, mono, clock

    def run(self):
        try:
            p = subprocess.Popen(self.cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        except OSError:
            return
        for line in p.stdout:
            line = line.rstrip()
            if line and (self.keep is None or self.keep.search(line)):
                self.q.put({"ev": self.name_, "t": round(self.clock(), 3), "mono": round(self.mono(), 2), "msg": line[:300]})


def start_streams(q, iface=IFACE):
    streams = [
        Stream("kernel", ["journalctl", "-k", "-f", "-n", "0", "-o", "cat", "--no-pager"], q, KERNEL_RE),
        Stream("hostapd", ["journalctl", "-u", "hotspot", "-u", "hotspot-dhcp", "-f", "-n", "0", "-o", "cat", "--no-pager"], q),
        Stream("iw", ["iw", "event", "-t"], q, re.compile(rf"{iface}|station|deauth|disassoc|disconnect|connect", re.I)),
    ]
    for s in streams:
        s.start()
    return streams


# ---- the log files --------------------------------------------------------------------------------------------------

class Log:
    """wifi-NNNN.jsonl, a new number at every start; the oldest files go when the folder passes max_mb."""

    def __init__(self, folder, max_mb=200):
        os.makedirs(folder, exist_ok=True)
        nums = [int(m.group(1)) for f in os.listdir(folder) if (m := re.match(r"wifi-(\d+)\.jsonl$", f))]
        self.path = os.path.join(folder, f"wifi-{max(nums, default=0) + 1:04d}.jsonl")
        self.folder, self.max = folder, max_mb * 1e6
        self.f = open(self.path, "a", buffering=1)

    def write(self, obj, sync=False):
        self.f.write(json.dumps(obj, separators=(",", ":")) + "\n")
        if sync:
            self.f.flush()
            os.fsync(self.f.fileno())

    def close(self):
        self.f.close()

    def prune(self):
        files = sorted(glob.glob(os.path.join(self.folder, "wifi-*.jsonl")))
        total = sum(os.path.getsize(f) for f in files)
        while total > self.max and len(files) > 1 and files[0] != self.path:
            total -= os.path.getsize(files[0])
            os.remove(files.pop(0))


def safe_sample(sampler, clock=time.time, mono=time.monotonic):
    """(sample, None), or (None, an error event): one sensor misbehaving must never stop the log."""
    try:
        return sampler.sample(), None
    except Exception as e:                                         # noqa: BLE001 - the monitor has to outlive everything it watches
        return None, {"ev": "error", "t": round(clock(), 3), "mono": round(mono(), 2), "msg": repr(e)[:200]}


def daemon(args):
    log, sampler, q = Log(args.dir, args.max_mb), Sampler(args.iface, args.uplink), queue.Queue()
    log.write({"hdr": {"version": 1, "iface": args.iface, "uplink": args.uplink, "every": args.every, "expect_mode": args.expect_mode,
                       "boot_id": read("/proc/sys/kernel/random/boot_id"), "t": round(time.time(), 3), "mono": round(time.monotonic(), 2)}}, sync=True)
    start_streams(q, args.iface)
    was_present, n = None, 0
    while True:
        s, err = safe_sample(sampler)
        if err:
            log.write(err, sync=True)
            time.sleep(args.every)
            continue
        if s["ap"]["present"] != was_present:
            log.write({"ev": "iface", "t": s["t"], "mono": s["mono"], "msg": f"{args.iface} {'present' if s['ap']['present'] else 'MISSING'}"}, sync=True)
            was_present = s["ap"]["present"]
        while True:
            try:
                log.write(q.get_nowait())
            except queue.Empty:
                break
        log.write(s, sync=True)
        n += 1
        if n % 300 == 0:
            log.prune()
        time.sleep(max(0.0, args.every - (time.monotonic() - s["mono"])))


# ---- live line ------------------------------------------------------------------------------------------------------

def render_line(s, expect_mode=EXPECT_MODE):
    ap = s["ap"]
    if not ap["present"]:
        head = f"{ap['iface']} MISSING"
    else:
        head = f"{ap['iface']} {ap.get('oper', '?')} ch{ap.get('channel', '?')}/{ap.get('width', '?')}"
    stas = s.get("sta") or []
    if stas:
        st = stas[0]
        sta = "sta %d sig %s dBm link %s/%s Mbit retry %s%%" % (
            len(stas), st.get("signal", "?"), st.get("tx_mbit", "?"), st.get("rx_mbit", "?"), st.get("tx_retry_pct", "?"))
    else:
        sta = "no client"
    net = s.get("net", {})
    rate = "tx %s rx %s Mbit/s" % (net.get("tx_mbps", "?"), net.get("rx_mbps", "?"))
    air = s.get("air", {})
    air_s = "busy %s%%" % air["busy_pct"] if "busy_pct" in air else ""
    cpu = s.get("cpu", {})
    mhz = cpu.get("mhz") or []
    cpu_s = "cpu %s%% %s MHz" % (cpu.get("pct", "?"), round(statistics.mean(mhz)) if mhz else "?")
    temps = s.get("temp") or {}
    temp_s = "%s C" % max(temps.values()) if temps else ""
    pw = s.get("power", {})
    mode = pw.get("mode")
    mode_s = f"{mode}" + ("" if mode == expect_mode else f"  !! expected {expect_mode}")
    vin = "%.2f V %s mA" % (pw["vin_mv"] / 1000, pw.get("vin_ma", "?")) if pw.get("vin_mv") else ""
    return " | ".join(x for x in (head, sta, rate, air_s, cpu_s, temp_s, mode_s, vin) if x)


def live(args):
    sampler, tty = Sampler(args.iface, args.uplink), sys.stdout.isatty()
    while True:
        s, err = safe_sample(sampler)
        line = render_line(s, args.expect_mode) if s else "error: " + err["msg"]
        print(("\r\033[K" + line) if tty else line, end="" if tty else "\n", flush=True)
        time.sleep(args.every)


# ---- report ---------------------------------------------------------------------------------------------------------

def pct(vals, p):
    vals = sorted(v for v in vals if v is not None)
    return vals[min(len(vals) - 1, int(len(vals) * p / 100))] if vals else None


def load(files):
    rows = []
    for f in files:
        with open(f) as fh:
            for line in fh:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass                                              # a half-written last line after a power cut
    return rows


def report(rows, expect_mode=EXPECT_MODE):
    samples = [r for r in rows if "ap" in r]
    evs = [r for r in rows if "ev" in r]
    hdrs = [r for r in rows if "hdr" in r]
    if not samples:
        return "no samples"
    lines = [f"{len(samples)} samples in {len(hdrs)} run(s), {len(evs)} events"]
    every = statistics.median(b["mono"] - a["mono"] for a, b in zip(samples, samples[1:])) if len(samples) > 1 else 2
    gaps = [(a["mono"], b["mono"]) for a, b in zip(samples, samples[1:]) if 0 < b["mono"] - a["mono"] > max(5 * every, 10)]
    lines.append(f"sample interval {every:.1f} s; gaps in the log (monitor or Jetson down): " +
                 (", ".join(f"{a:.0f}->{b:.0f} s ({b - a:.0f} s)" for a, b in gaps) if gaps else "none"))
    missing = sum(1 for s in samples if not s["ap"]["present"])
    lines.append(f"hotspot interface missing in {missing} samples")
    sig = [x.get("signal") for s in samples for x in s.get("sta", [])]
    if sig:
        lines.append("client signal dBm: min %s p5 %s median %s max %s" % (min(v for v in sig if v is not None), pct(sig, 5), pct(sig, 50), max(v for v in sig if v is not None)))
    retry = [x.get("tx_retry_pct") for s in samples for x in s.get("sta", [])]
    if any(v is not None for v in retry):
        lines.append("tx retries %%: median %s p95 %s max %s" % (pct(retry, 50), pct(retry, 95), max(v for v in retry if v is not None)))
    txr = [x.get("tx_mbit") for s in samples for x in s.get("sta", [])]
    if any(v is not None for v in txr):
        lines.append("link bit rate to the client Mbit/s: min %s median %s" % (min(v for v in txr if v is not None), pct(txr, 50)))
    for key, label in (("rx_mbps", "rx"), ("tx_mbps", "tx")):
        v = [s.get("net", {}).get(key) for s in samples]
        if any(x is not None for x in v):
            lines.append("hotspot %s Mbit/s: median %s p95 %s max %s" % (label, pct(v, 50), pct(v, 95), max(x for x in v if x is not None)))
    busy = [s.get("air", {}).get("busy_pct") for s in samples]
    if any(v is not None for v in busy):
        lines.append("channel busy %%: median %s p95 %s" % (pct(busy, 50), pct(busy, 95)))
    cpu = [s.get("cpu", {}).get("pct") for s in samples]
    if any(v is not None for v in cpu):
        lines.append("cpu %%: median %s p95 %s max %s" % (pct(cpu, 50), pct(cpu, 95), max(v for v in cpu if v is not None)))
    mhz = [statistics.mean(s["cpu"]["mhz"]) for s in samples if s.get("cpu", {}).get("mhz")]
    if mhz:
        lines.append("cpu MHz (mean of online cores): median %.0f max %.0f" % (statistics.median(mhz), max(mhz)))
    hot = [max(s["temp"].values()) for s in samples if s.get("temp")]
    if hot:
        lines.append("hottest zone C: median %s max %s" % (statistics.median(hot), max(hot)))
    vin = [s["power"]["vin_mv"] for s in samples if s.get("power", {}).get("vin_mv")]
    if vin:
        lines.append("VDD_IN V: min %.3f median %.3f max %.3f" % (min(vin) / 1000, statistics.median(vin) / 1000, max(vin) / 1000))
    modes = sorted({s.get("power", {}).get("mode") for s in samples} - {None})
    lines.append("power mode(s): %s%s" % (", ".join(modes) or "unknown",
                                          "" if modes == [expect_mode] else f"   !! expected {expect_mode}"))
    mem = [s.get("mem_avail_mb") for s in samples if s.get("mem_avail_mb") is not None]
    if mem:
        lines.append("memory available MB: min %s median %s" % (min(mem), statistics.median(mem)))
    if evs:
        lines.append("events (first 40):")
        for e in evs[:40]:
            lines.append("  %9.1f s  %-8s %s" % (e.get("mono", 0), e["ev"], e["msg"]))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("daemon", "live"):
        p = sub.add_parser(name)
        p.add_argument("--iface", default=IFACE)
        p.add_argument("--uplink", default=UPLINK)
        p.add_argument("--every", type=float, default=2.0 if name == "daemon" else 1.0)
        p.add_argument("--expect-mode", default=EXPECT_MODE)
        if name == "daemon":
            p.add_argument("--dir", default="/var/log/wifi-monitor")
            p.add_argument("--max-mb", type=int, default=200)
    r = sub.add_parser("report")
    r.add_argument("files", nargs="+")
    r.add_argument("--expect-mode", default=EXPECT_MODE)
    a = ap.parse_args(argv)
    if a.cmd == "daemon":
        daemon(a)
    elif a.cmd == "live":
        try:
            live(a)
        except KeyboardInterrupt:
            print()
    else:
        print(report(load(a.files), a.expect_mode))


if __name__ == "__main__":
    main()
