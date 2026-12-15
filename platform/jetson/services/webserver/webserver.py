#!/usr/bin/env python3
"""webserver: a read-only web page about the Jetson itself (http://<jetson>/, port 80).

  webserver.py [--port 80] [--bind 0.0.0.0]

What it shows, refreshed every 2 s while the page is open: CPU per core, GPU load, memory (the Orin has one memory for CPU and GPU, so there is no
separate VRAM figure), temperatures, supply power and the nvpmodel mode, the project's systemd services with their state (and
any failed service), the hotspot's clients (signal, bit rate, retries, throughput). Nothing on the page changes anything.

It is a service of its own, not a route of the video service: a status page that lives in the process it reports on would go down with it.
The numbers come from wifi-monitor.py (the sampler of the Wi-Fi monitor: /sys, /proc, iw, nvpmodel -q), loaded from /usr/local/bin or from the repo.
Standard library only, runs as `nano`, no root. Nothing is sampled while nobody looks at the page.
"""
import argparse
import importlib.util
import json
import os
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 80                                                # the web default: the unit gives nano the right to bind it (AmbientCapabilities)
GPU_LOAD = "/sys/devices/platform/gpu.0/load"            # 0..1000 (per mille)
CACHE_S = 1.5                                            # several browsers at once share one sample
# the services that make the drone work, in the order they matter (the others are shown only when they have failed)
UNITS = ["video-streaming", "drone-ai", "mavlink-router", "mavlink-logger", "video-keepalive", "hotspot", "hotspot-dhcp", "hotspot-watchdog",
         "hotspot-net-fix", "wifi-monitor", "clock-sync", "image-server", "webserver"]


def load_monitor():
    """The wifi-monitor module (its file name has a dash, so it is loaded by path): where it is deployed, else next to this one in the repo."""
    here = os.path.dirname(os.path.abspath(__file__))
    for path in ("/usr/local/bin/wifi-monitor.py", os.path.join(here, "..", "wifi-monitor", "wifi-monitor.py")):
        if os.path.exists(path):
            spec = importlib.util.spec_from_file_location("wifi_monitor", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    return None


def run(cmd, timeout=3):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def read(path, default=None):
    try:
        with open(path) as f:
            return f.read().strip()
    except (OSError, ValueError, TypeError):
        return default


def parse_meminfo(text):
    """/proc/meminfo -> MB: total, available, used, swap_total, swap_used."""
    kb = {m.group(1): int(m.group(2)) for m in re.finditer(r"^(\w+):\s+(\d+) kB", text or "", re.M)}
    if "MemTotal" not in kb:
        return {}
    mb = lambda k: round(kb.get(k, 0) / 1024)
    avail = mb("MemAvailable")
    return {"total": mb("MemTotal"), "available": avail, "used": mb("MemTotal") - avail,
            "swap_total": mb("SwapTotal"), "swap_used": mb("SwapTotal") - mb("SwapFree")}


def parse_systemctl(text):
    """`systemctl list-units --type=service --all --no-legend --plain` -> {unit name without .service: {active, sub}}."""
    out = {}
    for line in (text or "").splitlines():
        parts = line.split(None, 4)
        if len(parts) >= 4 and parts[0].endswith(".service"):
            out[parts[0][:-8]] = {"active": parts[2], "sub": parts[3]}
    return out


def services(listing, units=UNITS):
    """The project's services in order (a unit that is not installed says so), then any other service that has failed."""
    rows = [{"name": u, **listing.get(u, {"active": "missing", "sub": "not installed"})} for u in units]
    rows += [{"name": n, **v} for n, v in sorted(listing.items()) if v["active"] == "failed" and n not in units]
    return rows


def gpu_percent(raw):
    return round(int(raw) / 10) if raw and raw.isdigit() else None


class Status:
    """One shared sampler; get() gives the latest sample (at most CACHE_S old), taken by whoever asks first."""

    def __init__(self, monitor=None, runner=run, clock=time.monotonic):
        self.run, self.clock = runner, clock
        self.sampler = monitor.Sampler() if monitor is not None else None
        self.lock, self.at, self.data = threading.Lock(), -1e9, None

    def get(self):
        with self.lock:
            if self.clock() - self.at > CACHE_S:
                self.data, self.at = self.collect(), self.clock()
            return self.data

    def collect(self):
        d = {"t": round(time.time(), 1), "uptime_s": round(float((read("/proc/uptime", "0") or "0").split()[0]))}
        if self.sampler is not None:
            try:
                d["monitor"] = self.sampler.sample()                 # cpu, temp, power, hotspot clients, uplink
            except Exception as e:                               # noqa: BLE001 - one sensor must not blank the page
                d["monitor"] = {"error": repr(e)[:150]}
        else:
            d["monitor"] = {"error": "wifi-monitor.py not found"}
        d["gpu_pct"] = gpu_percent(read(GPU_LOAD))
        d["mem"] = parse_meminfo(read("/proc/meminfo", ""))
        d["services"] = services(parse_systemctl(self.run(["systemctl", "list-units", "--type=service", "--all", "--no-legend", "--plain", "--no-pager"])))
        return d


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>webserver</title>
<style>
:root{color-scheme:dark;--bg:#1a1a1a;--card:#242424;--line:#333;--text:#e6e6e6;--dim:#999;--accent:#d77757;--ok:#5fb878;--warn:#ffc107;--bad:#e5534b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace}
header{display:flex;gap:12px;align-items:baseline;padding:14px 18px;border-bottom:1px solid var(--line)}
h1{font-size:16px;margin:0;color:var(--accent)}header span{color:var(--dim)}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:14px;padding:14px 18px}
section{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px}
h2{font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--dim);margin:0 0 10px}
.row{display:flex;justify-content:space-between;gap:10px;padding:2px 0}.row b{font-weight:600}.dim{color:var(--dim)}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;margin:3px 0 7px}.bar i{display:block;height:100%;background:var(--accent)}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:8px;background:var(--dim)}
.ok{background:var(--ok)}.warn{background:var(--warn)}.bad{background:var(--bad)}
table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:2px 8px 2px 0;font-weight:400;white-space:nowrap}th{color:var(--dim)}
.err{color:var(--bad)}
</style></head><body>
<header><h1>webserver</h1><span id="sub">loading…</span></header>
<main>
<section><h2>System</h2><div id="sys"></div></section>
<section><h2>CPU cores</h2><div id="cores"></div></section>
<section><h2>Memory</h2><div id="mem"></div></section>
<section><h2>Services</h2><div id="svc"></div></section>
<section><h2>Hotspot</h2><div id="wifi"></div></section>
</main>
<script>
const $=id=>document.getElementById(id);
function el(tag,cls,text){const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e}
function row(k,v,cls){const r=el('div','row');r.append(el('span','dim',k),el('b',cls||'',v));return r}
function bar(pct){const b=el('div','bar'),i=el('i');i.style.width=Math.max(0,Math.min(100,pct||0))+'%';b.append(i);return b}
function fill(node,...kids){node.replaceChildren(...kids)}
const fmt=(v,u='')=>v===null||v===undefined?'–':v+u;
function dur(s){const d=Math.floor(s/86400),h=Math.floor(s%86400/3600),m=Math.floor(s%3600/60);return (d?d+'d ':'')+h+'h '+m+'m'}
function render(d){
  const m=d.monitor||{},cpu=m.cpu||{},pw=m.power||{},temps=m.temp||{},mem=d.mem||{};
  $('sub').textContent='up '+dur(d.uptime_s)+' · '+new Date().toLocaleTimeString();
  const hot=Math.max(0,...Object.values(temps));
  fill($('sys'),row('CPU (mean)',fmt(cpu.pct,' %')),bar(cpu.pct),row('GPU',fmt(d.gpu_pct,' %')),bar(d.gpu_pct),
    row('hottest zone',fmt(hot||null,' °C'),hot>80?'err':''),
    row('power mode',fmt(pw.mode),pw.mode&&pw.mode!=='25W'?'err':''),
    row('supply',pw.vin_mv?(pw.vin_mv/1000).toFixed(2)+' V '+fmt(pw.vin_ma,' mA'):'–'),
    row('load (1 min)',fmt(cpu.load1)),m.error?row('monitor',m.error,'err'):el('span'));
  const cores=el('div'),pc=cpu.pct_cores||[],mhz=cpu.mhz||[];
  pc.forEach((p,i)=>{cores.append(row('core '+i,p+' %'+(mhz[i]?'  '+mhz[i]+' MHz':'')),bar(p))});
  fill($('cores'),cores);
  const kids=[row('used',fmt(mem.used,' MB')+' / '+fmt(mem.total,' MB')),bar(mem.total?100*mem.used/mem.total:0),
    row('available',fmt(mem.available,' MB')),row('swap',fmt(mem.swap_used,' MB')+' / '+fmt(mem.swap_total,' MB')),el('div','dim','CPU and GPU share this memory')];
  fill($('mem'),...kids);
  const rows=(d.services||[]).map(s=>{const tr=el('tr'),td=el('td'),dot=el('span','dot '+(s.active==='active'?'ok':s.active==='failed'?'bad':s.active==='missing'?'':'warn'));
    td.append(dot,s.name);tr.append(td,el('td','dim',s.active+' ('+s.sub+')'));return tr});
  const t=el('table');t.append(...rows);fill($('svc'),t);
  const ap=m.ap||{},sta=m.sta||[],air=m.air||{},up=m.uplink||{},net=m.net||{};
  const w=[row('AP '+(ap.iface||'?'),ap.present?'ch '+fmt(ap.channel)+' · '+fmt(ap.width,' MHz'):'absent',ap.present?'':'err'),
    row('airtime busy',fmt(air.busy_pct,' %')),row('throughput',fmt(net.tx_mbps)+' ↓ / '+fmt(net.rx_mbps)+' ↑ Mbit/s'),
    row('uplink '+(up.iface||''),up.connected?fmt(up.signal,' dBm'):'not connected')];
  if(!sta.length)w.push(el('div','dim','no client'));
  const st=el('table'),head=el('tr');['client','signal','tx Mbit/s','retries','↓','↑'].forEach(h=>head.append(el('th','',h)));st.append(head);
  sta.forEach(s=>{const r=el('tr');[s.mac.slice(-8),fmt(s.signal,' dBm'),fmt(s.tx_mbit),fmt(s.tx_retry_pct,' %'),fmt(s.tx_mbps),fmt(s.rx_mbps)].forEach(x=>r.append(el('td','',x)));st.append(r)});
  fill($('wifi'),...w,...(sta.length?[st]:[]));
}
async function tick(){try{const r=await fetch('api/status',{cache:'no-store'});render(await r.json())}catch(e){$('sub').textContent='no answer from the Jetson'}}
tick();setInterval(tick,2000);
</script></body></html>
"""


def make_handler(status):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            if path == "/api/status":
                return self._send(200, json.dumps(status.get()).encode(), "application/json")
            if path == "/health":
                return self._send(200, b"ok", "text/plain")
            self._send(404, b'{"error": "not found"}', "application/json")

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--bind", default="0.0.0.0")
    a = ap.parse_args()
    srv = ThreadingHTTPServer((a.bind, a.port), make_handler(Status(load_monitor())))
    print(f"webserver on http://{a.bind}:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
