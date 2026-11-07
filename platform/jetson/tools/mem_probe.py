"""Jetson memory probe. Run ON the Jetson with the model service stopped (sudo systemctl stop vlm-server):
  /home/nano/vlm/env/bin/python3 -u platform/jetson/tools/mem_probe.py   (copy the file over first; ~40 s, allocates < 2 GB)
Answers:
  1. what a CUDA context + first kernels cost in system RAM
  2. does freed GPU memory return to the OS (fragmentation vs driver behaviour)
  3. what Qwen2.5-0.5B really needs next to the VLM: bf16 vs int8 weights, including generation
Gauge: 'used' = MemTotal - MemFree - Buffers - Cached - SReclaimable (page cache excluded, unlike MemAvailable).
Safety: watchdog aborts below 600 MB MemAvailable; total allocations stay under ~2 GB; unbuffered log.
"""
import gc, os, sys, threading, time
def meminfo():
    d = {}
    for l in open("/proc/meminfo"):
        k, v = l.split(":"); d[k] = int(v.split()[0]) // 1024
    return d
def used():
    m = meminfo(); return m["MemTotal"] - m["MemFree"] - m["Buffers"] - m["Cached"] - m["SReclaimable"]
PEAK = [0]
def watchdog():
    while True:
        m = meminfo(); u = m["MemTotal"] - m["MemFree"] - m["Buffers"] - m["Cached"] - m["SReclaimable"]
        PEAK[0] = max(PEAK[0], u)
        if m["MemAvailable"] < 600:
            print(f"WATCHDOG: only {m['MemAvailable']} MB available, aborting", flush=True); os._exit(3)
        time.sleep(0.1)
if meminfo()["MemAvailable"] < 3500:
    sys.exit(f"only {meminfo()['MemAvailable']} MB available; is the VLM service stopped?")
threading.Thread(target=watchdog, daemon=True).start()
open("/proc/self/oom_score_adj", "w").write("1000")
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import torch, torch.nn as nn, torch.nn.functional as F
T0 = time.time(); BASE = used()
def say(tag):
    m = meminfo()
    cu = f" | torch alloc {torch.cuda.memory_allocated()/2**20:.0f} reserved {torch.cuda.memory_reserved()/2**20:.0f} MB" \
        if torch.cuda.is_initialized() else ""
    print(f"[{time.time()-T0:5.0f}s] used +{used()-BASE:5d} MB (peak +{PEAK[0]-BASE}) | avail {m['MemAvailable']:5d}{cu}  <- {tag}", flush=True)
    PEAK[0] = used()
say(f"baseline (used {BASE} MB, nothing of ours loaded)")

# ---- 1. CUDA context and first kernels
torch.zeros(1, device="cuda"); torch.cuda.synchronize(); say("CUDA context created")
a = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16); (a @ a).softmax(-1).sum().item()
torch.cuda.synchronize(); say("first matmul/softmax kernels")
del a

# ---- 2. does freed GPU memory come back?
MB = 2**20
ts = [torch.empty(64 * MB, dtype=torch.uint8, device="cuda") for _ in range(16)]
torch.cuda.synchronize(); say("allocated 16 x 64 MB")
for i in range(0, 16, 2): ts[i] = None
gc.collect(); torch.cuda.empty_cache(); say("freed every other tensor + empty_cache")
ts = None; gc.collect(); torch.cuda.empty_cache(); say("freed all + empty_cache")
big = torch.empty(512 * MB, dtype=torch.uint8, device="cuda"); torch.cuda.synchronize(); say("one 512 MB block")
del big; gc.collect(); torch.cuda.empty_cache(); say("freed the 512 MB block + empty_cache")

# ---- 3. Qwen2.5-0.5B (the drone-command model)
from transformers import AutoModelForCausalLM, AutoTokenizer
SYSTEM = "Drone command parser."          # same as models/generate_dataset.py
PATH = "/home/nano/drone-ai/models/qwen05_v9"
tok = AutoTokenizer.from_pretrained(PATH)
PROMPTS = ["Go forward by 10m", "zoom sur les fleurs", "take off then zoom on the tree"]
def gen(model):
    outs = []
    for p in PROMPTS:
        ids = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}],
                                      add_generation_prompt=True, return_tensors="pt", return_dict=True).to("cuda")
        with torch.no_grad():
            o = model.generate(**ids, max_new_tokens=40, do_sample=False, pad_token_id=tok.pad_token_id)
        outs.append(tok.decode(o[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip())
    return outs

model = AutoModelForCausalLM.from_pretrained(PATH, dtype=torch.bfloat16).to("cuda").eval()
torch.cuda.synchronize(); say("Qwen bf16 loaded")
o_bf16 = gen(model); say("Qwen bf16 after 3 generations"); print("   ", o_bf16, flush=True)
del model; gc.collect(); torch.cuda.empty_cache(); say("Qwen bf16 deleted + empty_cache")

class Int8Linear(nn.Module):
    def __init__(self, lin):          # lin is on CPU: quantise there, only int8 + scale go to the GPU
        super().__init__()
        w = lin.weight.data
        q = torch.empty(w.shape, dtype=torch.int8); scale = torch.empty(w.shape[0], 1, dtype=w.dtype)
        for i in range(0, w.shape[0], 512):
            blk = w[i:i + 512].float(); s = blk.abs().amax(1, keepdim=True).clamp(min=1e-8) / 127
            q[i:i + 512] = torch.round(blk / s).clamp(-127, 127).to(torch.int8); scale[i:i + 512] = s.to(w.dtype)
        self.register_buffer("q", q.to("cuda")); self.register_buffer("scale", scale.to("cuda"))
        self.bias = None if lin.bias is None else nn.Parameter(lin.bias.data.to("cuda"), requires_grad=False)
        self.out_dtype = w.dtype
    @property
    def weight(self): return self.q.to(self.out_dtype) * self.scale
    def forward(self, x): return F.linear(x, self.weight, self.bias)

model = AutoModelForCausalLM.from_pretrained(PATH, dtype=torch.bfloat16).eval()   # on CPU
for name in [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and not n.endswith("lm_head")]:
    parent_path, _, cname = name.rpartition("."); parent = model.get_submodule(parent_path)
    child = getattr(parent, cname); setattr(parent, cname, Int8Linear(child)); del child
gc.collect(); model.to("cuda")   # embeddings / norms / tied lm_head stay bf16
torch.cuda.synchronize(); gc.collect(); say("Qwen int8 (linears) loaded")
o_int8 = gen(model); say("Qwen int8 after 3 generations"); print("   ", o_int8, flush=True)
print("outputs identical bf16 vs int8:", o_bf16 == o_int8, flush=True)
del model; gc.collect(); torch.cuda.empty_cache(); say("Qwen int8 deleted + empty_cache")
print("PROBE_DONE", flush=True)
