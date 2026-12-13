#!/usr/bin/env python3
"""Combined drone AI server: moondream2 (int8 text/vision linears) + the Qwen2.5-0.5B drone-command model in ONE
process, so both share a single CUDA context (a second process would pay ~0.7 GB again on this 8 GB Jetson).

Drop-in for /home/nano/vlm/vlm-server.py: same unix socket (/tmp/vlm.sock), same msgpack protocol (legacy
encode/query/detect/points + the VlmApi commands), same status file (/tmp/vlm-status.json). The vision API and the
video service keep working unchanged. It does NOT modify anything under /home/nano/vlm (VlmApi is imported).
Added: HTTP on 127.0.0.1:8091   POST /llm {"text": "go forward 10 m"} -> {"out": "mv 10 0 0", "ms": 63}
                                GET  /llm/health
One lock serialises GPU use, so an LLM request waits for a VLM request in progress (and vice versa).
"""
import argparse, gc, json, os, socket, sys, threading, time
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
sys.path.insert(0, "/home/nano/vlm")                       # VlmApi (read-only import)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument("--vlm-snapshot", default=os.path.expanduser(
    "~/.cache/huggingface/hub/models--vikhyatk--moondream2/snapshots/6b714b26eea5cbd9f31e4edb2541c170afa935ba"))
ap.add_argument("--no-int8", action="store_true", help="load moondream in plain fp16 (A/B comparison)")
ap.add_argument("--no-cuda-graph", action="store_true", help="decode eagerly instead of replaying a CUDA graph (decode_graph.py)")
ap.add_argument("--compile", action="store_true", help="torch.compile the VLM like vlm-server.py (off by default)")
ap.add_argument("--no-llm", action="store_true", help="VLM only (for memory comparison)")
ap.add_argument("--llm-path", default="/home/nano/drone-ai/models/qwen05_v21")
ap.add_argument("--qwen-models", default=None, help="ONE-PROCESS MODE: serve the ducale command model (a models folder with a `current` file, or a model folder) "
                "on --llm-host/--llm-port from a thread of this process, with ducale.qwen_server.QwenServer: the same service ducale.service runs, "
                "without a second Python, torch import and CUDA context. Needs --no-llm. Disable ducale.service when using it (platform/jetson/boot/one-process.sh)")
ap.add_argument("--llm-host", default="127.0.0.1")
ap.add_argument("--llm-port", type=int, default=8091)
ap.add_argument("--socket", default="/tmp/vlm.sock")
ap.add_argument("--status", default="/tmp/vlm-status.json")
ap.add_argument("--warmup-image", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "warmup.jpg"),
                help="the picture of the warm-up: a fixed 1280x720 camera snapshot shipped with the script (the size the vision API sends)")
ap.add_argument("--watchdog-mb", type=int, default=0, help="abort if MemAvailable drops below this (0 = off)")
ap.add_argument("--protect", action="store_true", help="make this process the first OOM-kill victim (tests only)")
args = ap.parse_args()
if args.qwen_models and not args.no_llm:
    sys.exit("--qwen-models needs --no-llm (the older in-process LLM path would load Qwen a second time)")

T0 = time.time()                        # wall clock: only to tell when it started; the Jetson's clock jumps by hours when clock-sync sets it from the GPS, so every duration uses time.monotonic()
T0M = time.monotonic()
def meminfo():
    d = {}
    for l in open("/proc/meminfo"):
        k, v = l.split(":"); d[k] = int(v.split()[0]) // 1024
    return d
def used_mb():
    m = meminfo(); return m["MemTotal"] - m["MemFree"] - m["Buffers"] - m["Cached"] - m["SReclaimable"]
BASE_USED = used_mb()
def say(msg):
    m = meminfo()
    cu = ""
    if "torch" in sys.modules and sys.modules["torch"].cuda.is_initialized():
        t = sys.modules["torch"]; cu = f" | torch alloc {t.cuda.memory_allocated()/2**20:.0f} MB"
    print(f"[{time.monotonic()-T0M:5.0f}s | used {used_mb()-BASE_USED:+5d} MB | avail {m['MemAvailable']:4d} MB{cu}] {msg}", flush=True)

def set_status(state, detail=None):
    tmp = args.status + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"state": state, "pid": os.getpid(), "started": T0, "started_mono": T0M, "since": time.time(), "since_mono": time.monotonic(), "detail": detail}, f)
    os.replace(tmp, args.status)

if os.path.exists(args.socket):
    os.remove(args.socket)
set_status("loading")
if args.protect:
    open("/proc/self/oom_score_adj", "w").write("1000")
if args.watchdog_mb:
    def _watchdog():
        while True:
            a = meminfo()["MemAvailable"]
            if a < args.watchdog_mb:
                print(f"WATCHDOG: only {a} MB available, aborting to protect the board", flush=True)
                set_status("failed", "memory watchdog")
                os._exit(3)
            time.sleep(0.3)
    threading.Thread(target=_watchdog, daemon=True).start()

import msgpack, torch, cv2, numpy as np
from PIL import Image
from vlm_api import VlmApi
say("imports done")

qwen = {"server": None}
qwen_warmed, qwen_gate, vlm_idle = threading.Event(), threading.Event(), threading.Event()
if args.qwen_models:
    # Qwen loads in a thread while the VLM weights stream in. transformers is imported here, once, because two threads importing it for the first time can race.
    import transformers, accelerate
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
    say("transformers imported")

    def _start_qwen():
        try:
            from ducale.qwen_server import QwenServer, resolve, model_name
            from ducale.backends import LocalModel
            path = resolve(args.qwen_models)
            qwen["server"] = QwenServer(lambda: LocalModel(path), model_name(path), args.llm_host, args.llm_port,
                                        log=lambda m: say("qwen: " + m), warmed=qwen_warmed, gate=qwen_gate, warm_after=vlm_idle)
            say(f"qwen: serving {model_name(path)} on http://{args.llm_host}:{args.llm_port}/llm (loading, in a thread)")
            qwen["server"].start()
        except Exception as ex:
            import traceback; traceback.print_exc()
            say(f"qwen: could not start ({type(ex).__name__}: {ex}); the VLM goes on without it")
            qwen_warmed.set()
    def start_qwen_once():
        if not qwen.get("started"):
            qwen["started"] = True
            threading.Thread(target=_start_qwen, daemon=True).start()
    # NOT started here: building a model patches global torch state (init_empty_weights), and Qwen's from_pretrained does the same. Run together on 2026-12-06 they made the
    # VLM's skeleton take 21 s instead of 1 s (it was built with real allocations). So Qwen starts when the VLM skeleton is built (on_skeleton below), while the weights stream in.

try:
    if args.no_int8:
        from transformers import AutoModelForCausalLM
        vlm = AutoModelForCausalLM.from_pretrained(args.vlm_snapshot, trust_remote_code=True, dtype=torch.float16,
                                                   device_map="cuda", local_files_only=True).eval()
    else:
        from int8_loader import load_moondream_int8
        vlm = load_moondream_int8(args.vlm_snapshot, log=say, on_skeleton=start_qwen_once if args.qwen_models else None)
    if args.compile:
        vlm = torch.compile(vlm)
    say("VLM loaded" + (" (fp16)" if args.no_int8 else " (int8 linears)"))
    if args.qwen_models:
        start_qwen_once()                                   # --no-int8 has no skeleton hook: Qwen starts after the VLM
    if not args.no_cuda_graph and not args.compile:
        try:
            from decode_graph import enable as enable_decode_graph
            enable_decode_graph(vlm.model, log=say)         # captured at the first decode: the warm-up query below
        except Exception as e:
            say(f"no CUDA graph for the decode step ({type(e).__name__}: {e})")

    llm = tok = None
    if not args.no_llm:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.llm_path)
        llm = AutoModelForCausalLM.from_pretrained(args.llm_path, dtype=torch.bfloat16, device_map="cuda").eval()
        say("Qwen loaded (bf16)")
except Exception as e:
    import traceback; traceback.print_exc()
    set_status("failed", f"model load failed: {e}")
    sys.exit(1)

SYSTEM = "Drone command parser."          # must match generate_dataset.SYSTEM used for training
def llm_generate(text):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to("cuda")
    with torch.no_grad():
        out = llm.generate(**ids, max_new_tokens=192, do_sample=False, pad_token_id=tok.pad_token_id)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()

gpu_lock = threading.Lock()
image_embeds = original_image = None
def _sync():
    torch.cuda.synchronize()
def _slot_get():
    return image_embeds, original_image
def _slot_set(embeds, image):
    global image_embeds, original_image
    image_embeds, original_image = embeds, image

def draw_boxes(pil_image, objects, label, out_path):
    img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR); h, w = img.shape[:2]
    for b in objects:
        x1, y1, x2, y2 = int(b["x_min"]*w), int(b["y_min"]*h), int(b["x_max"]*w), int(b["y_max"]*h)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, label, (x1, max(y1 - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.imwrite(out_path, img)
def draw_points(pil_image, points, label, out_path):
    img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR); h, w = img.shape[:2]
    for p in points:
        x, y = int(p["x"]*w), int(p["y"]*h)
        cv2.circle(img, (x, y), 5, (0, 0, 255), -1)
        cv2.putText(img, label, (x, max(y - 8, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.imwrite(out_path, img)

api = VlmApi(vlm, _slot_get, _slot_set, sync=_sync, draw_boxes=draw_boxes, draw_points=draw_points)

# ---- warm-up: first encode also creates the 0.4 GB KV cache and loads the lazily-loaded CUDA kernels
if args.qwen_models:
    # the VLM captures a CUDA graph during its warm-up: no other thread may touch the GPU then, so Qwen's load and first generation come first
    # (they run while the weights stream in and are normally over by now); /llm answers 503 until the gate opens below
    # Qwen's first generation captures its own CUDA graph: it must not overlap the VLM's weight loading (torch.cuda.synchronize() fails during a capture),
    # so it starts only now, with this thread waiting for it
    vlm_idle.set()
    t_wait = time.monotonic()
    ok = qwen_warmed.wait(120)
    say(f"qwen: {'ready to serve' if ok else 'still not warmed up after 120 s, going on'} (waited {time.monotonic() - t_wait:.1f} s for it before the VLM warm-up)")
set_status("warming_up")
try:
    if os.path.exists(args.warmup_image):
        img = Image.open(args.warmup_image).convert("RGB")
    else:
        say(f"warm-up picture {args.warmup_image} not found: warming up on noise (deploy.sh ai installs it)")
        img = Image.fromarray(np.random.randint(0, 256, (720, 1280, 3), dtype=np.uint8), "RGB")
    for i in (1, 2):
        t = time.monotonic(); e = vlm.encode_image(img); _sync(); say(f"warm-up encode #{i}: {time.monotonic()-t:.2f}s")
    vlm.query(e, "What is in this image?. Answer in a single short sentence."); _sync(); say("warm-up query")
    vlm.detect(e, "object"); vlm.point(e, "object"); _sync(); say("warm-up detect+point")
    if llm is not None:
        t = time.monotonic(); out = llm_generate("go forward by 10 m"); say(f"warm-up LLM: {out!r} in {time.monotonic()-t:.2f}s")
    del e
    gc.collect(); torch.cuda.empty_cache()
except Exception as ex:
    print(f"warm-up problem (continuing): {ex}", flush=True)

# ---- LLM HTTP endpoint
if llm is not None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    class LlmHandler(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        def do_GET(self):
            if self.path.rstrip("/") == "/llm/health":
                return self._send(200, {"ok": True, "model": os.path.basename(args.llm_path.rstrip("/"))})
            self._send(404, {"error": "not found"})
        def do_POST(self):
            if self.path.rstrip("/") != "/llm":
                return self._send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length", 0))
                text = str(json.loads(self.rfile.read(n))["text"]).replace("\n", " ").strip()[:500]
                if not text:
                    return self._send(400, {"error": "empty text"})
                t = time.monotonic()
                with gpu_lock:
                    out = llm_generate(text)
                self._send(200, {"out": out, "ms": round((time.monotonic() - t) * 1000)})
            except Exception as ex:
                self._send(400, {"error": str(ex)})
    srv = ThreadingHTTPServer((args.llm_host, args.llm_port), LlmHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    say(f"LLM endpoint on http://{args.llm_host}:{args.llm_port}/llm")

# ---- VLM unix socket (same protocol as vlm-server.py)
def handle(request):
    global image_embeds, original_image
    cmd = request.get("cmd")
    if cmd == "encode":
        original_image = Image.open(request["path"])
        image_embeds = vlm.encode_image(original_image)
        api.invalidate()
        return f"✅ Image ({original_image.size[0]}x{original_image.size[1]}) encoded"
    if cmd in ("query", "detect", "points") and (image_embeds is None or original_image is None):
        return "❌ Error: No image encoded"
    if cmd == "query":
        return vlm.query(image_embeds, f"{request['question']}. Answer in a single short sentence.")["answer"]
    if cmd == "detect":
        objs = vlm.detect(image_embeds, request["question"])["objects"]
        draw_boxes(original_image, objs, request["question"], "/tmp/detect.png")
        return {"objects": objs, "image": "/tmp/detect.png"}
    if cmd == "points":
        pts = vlm.point(image_embeds, request["question"])["points"]
        draw_points(original_image, pts, request["question"], "/tmp/points.png")
        return {"points": pts, "image": "/tmp/points.png"}
    if cmd in VlmApi.COMMANDS:
        return api.handle(request)
    return "❌ Error: Unknown command"

server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
server.bind(args.socket)
server.listen(1)
set_status("ready")
qwen_gate.set()                       # one-process mode: /llm goes from loading to ready now
say("✅ Server ready")
while True:
    conn, _ = server.accept()
    try:
        request = msgpack.unpackb(conn.recv(10_000_000))
        with gpu_lock:
            response = handle(request)
    except Exception as ex:               # never die: a crash costs a full model reload
        response = {"error": f"{type(ex).__name__}: {ex}", "code": None}
    try:
        conn.send(msgpack.packb(response))
    except Exception:
        pass
    conn.close()
