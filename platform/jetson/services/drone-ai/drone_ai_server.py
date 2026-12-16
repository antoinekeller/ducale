#!/usr/bin/env python3
"""The drone AI server: moondream2 (int8 text/vision linears) as the VLM behind a unix socket, and, with --qwen-models, the
Qwen2.5-0.5B drone-command model in a thread of the same process, so both share a single CUDA context (a second process would
pay ~0.7 GB again on this 8 GB Jetson).

It replaced the original vlm-server.py (removed) with the same unix socket (/tmp/vlm.sock), same msgpack protocol (legacy
encode/query/detect/points + the VlmApi commands) and same status file (/tmp/vlm-status.json), so the vision API and the
video service work unchanged. VlmApi is imported from /home/nano/vlm.
With --qwen-models: HTTP on 127.0.0.1:8091   POST /llm {"text": "go forward 10 m"} -> {"out": "mv 10 0 0", "ms": 63}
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
ap.add_argument("--compile", action="store_true", help="torch.compile the VLM (off by default)")
ap.add_argument("--no-llm", action="store_true", help="accepted and ignored: this server is VLM-only (Qwen is --qwen-models or ducale), the unit still passes it")
ap.add_argument("--qwen-models", default=None, help="ONE-PROCESS MODE: serve the ducale command model (a models folder with a `current` file, or a model folder) "
                "on --llm-host/--llm-port from a thread of this process, with ducale.qwen.server.QwenServer: the same service ducale.service runs, "
                "without a second Python, torch import and CUDA context. Disable ducale.service when using it (platform/jetson/boot/one-process.sh)")
ap.add_argument("--llm-host", default="127.0.0.1")
ap.add_argument("--llm-port", type=int, default=8091)
ap.add_argument("--socket", default="/tmp/vlm.sock")
ap.add_argument("--status", default="/tmp/vlm-status.json")
ap.add_argument("--warmup-image", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "warmup.jpg"),
                help="the picture of the warm-up: a fixed 1280x720 camera snapshot shipped with the script (the size the vision API sends)")
ap.add_argument("--watchdog-mb", type=int, default=0, help="abort if MemAvailable drops below this (0 = off)")
ap.add_argument("--protect", action="store_true", help="make this process the first OOM-kill victim (tests only)")
args = ap.parse_args()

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

import msgpack, torch, numpy as np
from PIL import Image
from vlm_api import VlmApi
say("imports done")

qwen = {"server": None}
qwen_warmed, qwen_gate, vlm_idle = threading.Event(), threading.Event(), threading.Event()
if args.qwen_models:
    # Qwen loads in a thread while the VLM weights stream in. transformers is imported here, once, because two threads importing it for the first time can race.
    import transformers, accelerate  # noqa: F401  (a deliberate pre-import: see above)
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig  # noqa: F401
    say("transformers imported")

    def _start_qwen():
        try:
            from ducale.qwen.server import QwenServer, resolve, model_name
            from ducale.qwen.local import LocalModel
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

except Exception as e:
    import traceback; traceback.print_exc()
    set_status("failed", f"model load failed: {e}")
    sys.exit(1)

gpu_lock = threading.Lock()
image_embeds = original_image = None
def _sync():
    torch.cuda.synchronize()
def _slot_get():
    return image_embeds, original_image
def _slot_set(embeds, image):
    global image_embeds, original_image
    image_embeds, original_image = embeds, image

api = VlmApi(vlm, _slot_get, _slot_set, sync=_sync)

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
    del e
    gc.collect(); torch.cuda.empty_cache()
except Exception as ex:
    print(f"warm-up problem (continuing): {ex}", flush=True)

# ---- VLM unix socket (the protocol of the former vlm-server.py)
def handle(request):
    if request.get("cmd") in VlmApi.COMMANDS:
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
