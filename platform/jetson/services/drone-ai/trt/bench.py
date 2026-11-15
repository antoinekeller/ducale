"""Benchmark moondream2 on the machine it runs on: memory and time per stage.

    python bench.py int8|bf16|trt [--plans DIR] [--images A B ..] [--reps N] [--json FILE]

  int8   what vlm-server runs today (int8_loader: int8 linears, bf16 activations, PyTorch/CUDA)
  bf16   the checkpoint as it is (no quantisation), PyTorch/CUDA
  trt    the engines of build_engines.py, bf16 (the PyTorch model without block weights + attach)

Memory is read from the system (MemAvailable, sampled at 50 Hz: the Jetson's CPU and GPU share one pool and TensorRT
allocates outside PyTorch's allocator) and from CUDA (mem_get_info). Greedy decoding, so answers can be compared."""
import argparse
import json
import os
import statistics as st
import sys
import threading
import time

import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.dirname(HERE))      # int8_loader.py sits next to trt/
if os.environ.get("LOADER_DIR"):                # try another int8_loader.py without deploying it
    sys.path.insert(0, os.environ["LOADER_DIR"])
from common import GREEDY, QUESTIONS, REPO, REVISION, load_model, snapshot


def mem_available_mib():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1024


def gpu_used_mib():
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 2**20


class Sampler(threading.Thread):
    """lowest MemAvailable seen since start()"""
    def __init__(self):
        super().__init__(daemon=True)
        self.low, self.stop_flag = mem_available_mib(), False

    def run(self):
        while not self.stop_flag:
            self.low = min(self.low, mem_available_mib())
            time.sleep(0.02)

    def stop(self):
        self.stop_flag = True
        self.join()
        return self.low


class Timers:
    """wraps the three hooks and accumulates synchronised wall time per stage"""
    def __init__(self, m):
        self.t = {}
        orig_vis, orig_pre, orig_dec = m._vis_enc, m._prefill, m._decode_one_tok

        def wrap(f, name_of):
            def g(*a, **k):
                name = name_of(a)
                torch.cuda.synchronize(); t0 = time.perf_counter()
                r = f(*a, **k)
                torch.cuda.synchronize()
                self.t.setdefault(name, []).append((time.perf_counter() - t0) * 1000)
                return r
            return g
        m._vis_enc = wrap(orig_vis, lambda a: "vision")
        m._prefill = wrap(orig_pre, lambda a: "prefill_image" if a[0].shape[1] > 100 else "prefill_prompt")
        m._decode_one_tok = wrap(orig_dec, lambda a: "decode_token")

    def take(self):
        t, self.t = self.t, {}
        return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ctx", "int8", "bf16", "trt"])
    ap.add_argument("--plans", default="plans")
    ap.add_argument("--images", nargs="*", default=["/home/nano/vlm/lena.png", "/home/nano/vlm/parking.png", "/home/nano/vlm/f450.png"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--json")
    ap.add_argument("--graph", action="store_true", help="replay the decode step as a CUDA graph (decode_graph.py)")
    a = ap.parse_args()

    base_avail = mem_available_mib()
    if a.mode == "ctx":
        # what PyTorch's CUDA runtime alone costs: context + cuBLAS (+ the lazily loaded kernels of one bf16 matmul), no model
        torch.cuda.init()
        x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
        (x @ x).sum().item()
        torch.nn.functional.layer_norm(x, (256,)).sum().item()
        torch.cuda.synchronize()
        time.sleep(1)
        print(json.dumps({"mode": "ctx", "mem_used_mib": round(base_avail - mem_available_mib())}, indent=1))
        return
    torch.cuda.init()
    base_gpu = gpu_used_mib()
    sampler = Sampler(); sampler.start()
    t0 = time.time()
    if a.mode == "int8":
        from int8_loader import load_moondream_int8
        hf = load_moondream_int8(snapshot(), log=lambda *x: None)
        hf._setup_caches(); m = hf.model
    elif a.mode == "bf16":
        m = load_model()
    else:
        from runtime import attach, load_for_trt
        hf = load_for_trt(log=lambda *x: None)
        hf._setup_caches(); m = hf.model
        attach(m, a.plans)
    if a.graph:
        import decode_graph
        decode_graph.enable(m)
    torch.cuda.synchronize()
    load_s = time.time() - t0
    after_load = base_avail - mem_available_mib()
    timers = Timers(m)

    images = [(os.path.basename(p), Image.open(p).convert("RGB")) for p in a.images]
    questions = QUESTIONS[:3]
    # first call alone: CUDA kernels and cuDNN/cuBLAS handles are created lazily
    t0 = time.perf_counter(); m.encode_image(images[0][1]); torch.cuda.synchronize()
    first_encode_ms = (time.perf_counter() - t0) * 1000
    timers.take()
    m.query(m.encode_image(images[0][1]), questions[0], settings=GREEDY); timers.take()      # warm-up of the decode path

    enc_ms, stage, query_ms, tok_per_s, answers = [], {}, [], [], {}
    for rep in range(a.reps):
        for name, img in images:
            torch.cuda.synchronize(); t0 = time.perf_counter()
            enc = m.encode_image(img)
            torch.cuda.synchronize(); enc_ms.append((time.perf_counter() - t0) * 1000)
            for k, v in timers.take().items():
                stage.setdefault(k, []).extend(v)
            for q in questions:
                torch.cuda.synchronize(); t0 = time.perf_counter()
                ans = m.query(enc, q, settings=GREEDY)["answer"]
                torch.cuda.synchronize(); dt = (time.perf_counter() - t0) * 1000
                tt = timers.take()
                for k, v in tt.items():
                    stage.setdefault(k, []).extend(v)
                n_dec = len(tt.get("decode_token", []))
                if q == questions[0]:
                    query_ms.append(dt)
                answers[f"{name} | {q}"] = ans
                if n_dec > 5:
                    tok_per_s.append((n_dec + 1) / (dt / 1000))
    low = sampler.stop()
    out = {
        "mode": a.mode, "device": torch.cuda.get_device_name(0), "load_s": round(load_s, 1),
        "mem_after_load_mib": round(after_load), "mem_peak_mib": round(base_avail - low),
        "mem_steady_mib": round(base_avail - mem_available_mib()),
        "gpu_used_after_mib": round(gpu_used_mib() - base_gpu), "torch_max_alloc_mib": round(torch.cuda.max_memory_allocated() / 2**20),
        "first_encode_ms": round(first_encode_ms),
        "encode_ms_median": round(st.median(enc_ms)), "encode_ms_min": round(min(enc_ms)),
        "stage_ms_median": {k: round(st.median(v), 1) for k, v in stage.items()},
        "query_short_ms_median": round(st.median(query_ms)), "tokens_per_s_median": round(st.median(tok_per_s), 1) if tok_per_s else None,
        "answers": answers,
    }
    print(json.dumps({k: v for k, v in out.items() if k != "answers"}, indent=1))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
