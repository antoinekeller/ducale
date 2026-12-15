#!/usr/bin/env python3
"""webserver: a web page about the Jetson (http://<jetson>/, port 80): a Status tab and an API tab.

  webserver.py [--port 80] [--bind 0.0.0.0]

What it shows, refreshed every 2 s while the page is open: CPU per core, GPU load, memory (the Orin has one memory for CPU and GPU, so there is no
separate VRAM figure), temperatures, supply power and the nvpmodel mode, the project's systemd services with their state (and
any failed service), the hotspot's clients (signal, bit rate, retries, throughput). That page (Status tab) changes nothing.

The API tab (/docs) is Swagger UI on openapi.yaml, which documents the camera API on port 8080 (view, snapshot, tracker, VLM). The Swagger files are
served from here, not from a CDN: the Jetson is often offline. "Try it out" goes to this same address under /camera/..., which is forwarded to
127.0.0.1:8080, so it works without any CORS setting on the video service. Those calls are real (they move the camera, run the VLM).
Like the video API, everything here answers only localhost, the hotspot (10.42.0.0/24) and the USB link (192.168.55.0/24): 403 to anyone else.

It is a service of its own, not a route of the video service: a status page that lives in the process it reports on would go down with it.
The numbers come from wifi-monitor.py (the sampler of the Wi-Fi monitor: /sys, /proc, iw, nvpmodel -q), loaded from /usr/local/bin or from the repo.
Standard library only, runs as `nano`, no root. Nothing is sampled while nobody looks at the page.
"""
import argparse
import importlib.util
import ipaddress
import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 80                                                # the web default: the unit gives nano the right to bind it (AmbientCapabilities)
CAMERA_API = "http://127.0.0.1:8080"                     # the video service, which the API tab's "Try it out" is forwarded to
CAMERA_PORT = 8080
PROXY_TIMEOUT = 120.0                                    # a VLM job can take a while
ALLOWED_NETS = [ipaddress.ip_network(n) for n in ("127.0.0.0/8", "10.42.0.0/24", "192.168.55.0/24")]    # the same rule as the video API
# what /camera/... may reach: exactly the routes of openapi.yaml (a test compares that file with the code)
CAMERA_PATHS = re.compile(r"^/(view|snapshot|track(/(prepare|start|stop))?|vlm/(query|detect|encode|health))$")
STATIC = {"swagger-ui-bundle.js": "application/javascript", "swagger-ui.css": "text/css", "LICENSE": "text/plain", "NOTICE": "text/plain",
          "swagger-ui-bundle.js.LICENSE.txt": "text/plain"}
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


def assets_dir():
    """The folder with openapi.yaml and swagger-ui/: where it is deployed, else next to this file (the repo)."""
    here = os.path.dirname(os.path.abspath(__file__))
    for d in ("/usr/local/share/webserver", here):
        if os.path.exists(os.path.join(d, "openapi.yaml")):
            return d
    return here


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
nav{display:flex;gap:4px}nav a{color:var(--dim);text-decoration:none;padding:3px 10px;border-radius:5px}nav a.on{color:var(--text);background:var(--card);border:1px solid var(--line)}nav a:hover{color:var(--text)}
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
<header><h1>webserver</h1><nav><a class="on" href="./">Status</a><a href="docs">API</a></nav><span id="sub">loading…</span></header>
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


DOCS = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>webserver - API</title>
<link rel="stylesheet" href="swagger-ui/swagger-ui.css">
<style>
:root{color-scheme:dark;--bg:#1a1a1a;--card:#242424;--line:#333;--text:#e6e6e6;--dim:#999;--accent:#d77757}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace}
header{display:flex;gap:12px;align-items:baseline;padding:14px 18px;border-bottom:1px solid var(--line)}
h1{font-size:16px;margin:0;color:var(--accent)}
nav{display:flex;gap:4px}nav a{color:var(--dim);text-decoration:none;padding:3px 10px;border-radius:5px}nav a.on{color:var(--text);background:var(--card);border:1px solid var(--line)}nav a:hover{color:var(--text)}
/* Swagger UI has no dark theme: invert it, and turn the hues back so that the colours stay readable */
#swagger{filter:invert(90%) hue-rotate(180deg);background:#fff;margin:14px 18px;border-radius:8px}
#swagger .swagger-ui .microlight{filter:invert(100%) hue-rotate(180deg)}
</style></head><body>
<header><h1>webserver</h1><nav><a href="./">Status</a><a class="on" href="docs">API</a></nav></header>
<div id="swagger"></div>
<script src="swagger-ui/swagger-ui-bundle.js"></script>
<script>
SwaggerUIBundle({url: 'openapi.yaml', dom_id: '#swagger', deepLinking: true, docExpansion: 'list', defaultModelsExpandDepth: -1, tryItOutEnabled: false});
</script></body></html>
"""


def allowed(ip, nets=ALLOWED_NETS):
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return any(addr in n for n in nets)


def make_handler(status, camera=CAMERA_API, assets=None, nets=ALLOWED_NETS):
    assets = assets or assets_dir()

    class Handler(BaseHTTPRequestHandler):
        server_version = "webserver/1"

        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype, extra=()):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in extra:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj).encode() + b"\n", "application/json")

        def _file(self, path, ctype):
            try:
                with open(path, "rb") as f:
                    data = f.read()
            except OSError:
                return self._json(404, {"error": "not found"})
            self._send(200, data, ctype)

        def _camera(self, method):
            """Forward /camera/<path> to the video service as the same request, so that the API tab's "Try it out" is same-origin."""
            url = self.path[len("/camera"):]
            path = url.split("?")[0].rstrip("/")
            if not CAMERA_PATHS.match(path):
                return self._json(404, {"error": "not a camera API path"})
            body = None
            if method == "POST":
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    return self._json(400, {"error": "bad Content-Length"})
                if n > 8192:
                    return self._json(400, {"error": "body too large"})
                body = self.rfile.read(n)
            hosthdr = self.headers.get("Host") or ""
            host = hosthdr.rsplit(":", 1)[0] if re.search(r":\d+$", hosthdr) else hosthdr
            headers = {"Content-Type": self.headers.get("Content-Type", "application/json")}
            if host:
                headers["Host"] = f"{host}:{CAMERA_PORT}"        # overlay URLs in the answers then point at an address that works
            req = urllib.request.Request(camera + url, data=body, method=method, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=PROXY_TIMEOUT) as r:
                    code, hdrs, data = r.status, r.headers, r.read()
            except urllib.error.HTTPError as e:                  # the service's own error: relay it
                code, hdrs, data = e.code, e.headers, e.read()
            except (urllib.error.URLError, OSError) as e:
                return self._json(502, {"error": f"the video service did not answer: {getattr(e, 'reason', e)}"})
            extra = [(h, hdrs[h]) for h in ("X-Rect", "X-Source", "Retry-After") if hdrs.get(h)]
            self._send(code, data, hdrs.get("Content-Type", "application/json"), extra)

        def do_GET(self):
            if not allowed(self.client_address[0], nets):
                return self._json(403, {"error": "forbidden"})
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            if path in ("/docs", "/docs/"):
                return self._send(200, DOCS.encode(), "text/html; charset=utf-8")
            if path == "/openapi.yaml":
                return self._file(os.path.join(assets, "openapi.yaml"), "application/yaml; charset=utf-8")
            if path.startswith("/swagger-ui/") and path[len("/swagger-ui/"):] in STATIC:        # an exact list of names: no path can climb out
                name = path[len("/swagger-ui/"):]
                return self._file(os.path.join(assets, "swagger-ui", name), STATIC[name])
            if path == "/api/status":
                return self._send(200, json.dumps(status.get()).encode(), "application/json")
            if path == "/health":
                return self._send(200, b"ok", "text/plain")
            if path.startswith("/camera/"):
                return self._camera("GET")
            self._json(404, {"error": "not found"})

        def do_POST(self):
            if not allowed(self.client_address[0], nets):
                return self._json(403, {"error": "forbidden"})
            if self.path.startswith("/camera/"):
                return self._camera("POST")
            self._json(405, {"error": "the page is read-only; only /camera/... takes a POST"})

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
