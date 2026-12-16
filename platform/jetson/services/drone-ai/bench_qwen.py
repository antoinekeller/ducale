"""Benchmark the Qwen command model's decoding on the Jetson: HuggingFace generate() against a hand-written loop against a CUDA graph.

    python bench_qwen.py [--model DIR] [--modes generate loop graph] [--reps 5] [--json FILE] [--force]

  generate  what the service runs today (LocalModel.translate: model.generate, greedy, bf16, dynamic KV cache)
  loop      our own greedy loop on the same model and cache: shows how much of the time is generate()'s own overhead
  graph     our loop with a static KV cache and the one-token decode step captured in a CUDA graph and replayed (the VLM does this,
            decode_graph.py): one launch per token instead of ~600 small kernels launched from Python

Why: a token costs about 100 ms in the service (go forward 10 m = 9 tokens = 0.9 s) on a 0.5B model that should need 15-30 ms; pinning the
GPU clock at 918 MHz only gained 10-15 %, so the time is the CPU launching tiny kernels, not the GPU computing. This script measures that
and what a graph would give, on the same prompts, and checks that the graph's greedy output is identical to generate()'s.

Run it with drone-ai STOPPED (the Jetson has no room for a second Qwen next to the VLM: the out-of-memory killer would pick drone-ai):
    sudo systemctl stop drone-ai
    /home/nano/vlm/env/bin/python3 /home/nano/drone-ai/bench_qwen.py --json /tmp/bench-qwen.json
    sudo systemctl start drone-ai          # back in ~55 s
The script refuses to start when less than 2000 MB are available (--force overrides). It touches nothing but its own process.
"""
import argparse
import json
import os
import statistics as st
import sys
import time

SYSTEM = "Drone command parser."          # the prompt the model was trained with (ducale/qwen/local.py SYSTEM)
PROMPTS = ["go forward 10 m", "take off", "describe", "zoom on the car", "land", "go up 5 m and turn right 90 degrees",
           "what is my battery?", "avance de 10 m"]
MAX_NEW = 80
CACHE_LEN = 256                           # static cache length: the prompt (~30 tokens) plus MAX_NEW, rounded up
MIN_AVAILABLE_MB = 2000


def mem_available_mb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except OSError:
        pass
    return None


def summarise(rows):
    """rows: [{'prompt', 'tokens', 'ms'}] of one mode over all reps -> median total ms, median ms per token, median tokens."""
    if not rows:
        return {}
    per_tok = [r["ms"] / r["tokens"] for r in rows if r["tokens"]]
    return {"median_ms": round(st.median(r["ms"] for r in rows), 1),
            "median_ms_per_token": round(st.median(per_tok), 1) if per_tok else None,
            "median_tokens": st.median(r["tokens"] for r in rows), "n": len(rows)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.environ.get("DRONE_MODEL", "/home/nano/drone-ai/models/qwen05_v21"))
    ap.add_argument("--modes", nargs="+", default=["generate", "loop", "graph"], choices=["generate", "loop", "graph"])
    ap.add_argument("--reps", type=int, default=5, help="passes over the prompts after the first (warm-up) one")
    ap.add_argument("--json", help="write the numbers to this file")
    ap.add_argument("--force", action="store_true", help="run even when less than %d MB are available" % MIN_AVAILABLE_MB)
    a = ap.parse_args()

    avail = mem_available_mb()
    if avail is not None and avail < MIN_AVAILABLE_MB and not a.force:
        sys.exit(f"only {avail} MB available (< {MIN_AVAILABLE_MB}): stop drone-ai first (sudo systemctl stop drone-ai), or pass --force")

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = "cuda"
    assert torch.cuda.is_available(), "no CUDA: this benchmark is for the Jetson's GPU"
    print(f"torch {torch.__version__}  transformers {transformers.__version__}  model {a.model}  available {avail} MB")
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(dev).eval()
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos if eos is not None else tok.eos_token_id])

    def encode(text):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
        return tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(dev)

    def decode_text(ids):
        return tok.decode(ids, skip_special_tokens=True).strip()

    # -- generate: the service's code path
    def run_generate(text):
        enc = encode(text)
        n = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id)
        new = out[0][n:].tolist()
        return decode_text(new), len(new)

    # -- loop: the same model and a dynamic cache, our own greedy loop (no generate())
    def run_loop(text):
        enc = encode(text)
        ids = enc["input_ids"]
        out = []
        with torch.no_grad():
            r = model(input_ids=ids, use_cache=True)
            cache = r.past_key_values
            nxt = r.logits[:, -1].argmax(-1)
            for _ in range(MAX_NEW):
                t = int(nxt)
                out.append(t)
                if t in eos:
                    break
                r = model(input_ids=nxt.view(1, 1), past_key_values=cache, use_cache=True)
                cache = r.past_key_values
                nxt = r.logits[:, -1].argmax(-1)
        return decode_text(out), len(out)

    # -- graph: a static cache and the one-token step captured once
    graph_state = {}

    def make_static_cache():
        from transformers import StaticCache
        tries = (dict(config=model.config, max_batch_size=1, max_cache_len=CACHE_LEN, device=dev, dtype=torch.bfloat16),
                 dict(config=model.config, max_cache_len=CACHE_LEN, device=dev, dtype=torch.bfloat16),
                 dict(config=model.config, max_batch_size=1, max_cache_len=CACHE_LEN))
        last = None
        for kw in tries:                      # the constructor's arguments changed between transformers versions
            try:
                return StaticCache(**kw)
            except TypeError as e:
                last = e
        raise last

    def reset_cache(cache):
        if hasattr(cache, "reset"):
            cache.reset()
        else:
            for layer in cache.layers:
                layer.reset()

    def run_graph(text):
        enc = encode(text)
        ids = enc["input_ids"]
        n = ids.shape[1]
        if "cache" not in graph_state:
            graph_state["cache"] = make_static_cache()
        cache = graph_state["cache"]
        reset_cache(cache)
        out = []
        with torch.no_grad():
            pos = torch.arange(n, device=dev)
            r = model(input_ids=ids, position_ids=pos.unsqueeze(0), cache_position=pos, past_key_values=cache, use_cache=True)
            nxt = r.logits[:, -1].argmax(-1)
            if "graph" not in graph_state:                       # capture on the first decode, once the cache buffers exist
                s_tok = torch.zeros((1, 1), dtype=torch.long, device=dev)
                s_pos = torch.zeros((1,), dtype=torch.long, device=dev)

                def step():
                    o = model(input_ids=s_tok, position_ids=s_pos.unsqueeze(0), cache_position=s_pos, past_key_values=cache, use_cache=True)
                    return o.logits[:, -1].argmax(-1)

                s_tok.copy_(nxt.view(1, 1))
                s_pos.fill_(n)
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):                     # cuBLAS handles etc. outside the capture; rewrites the same slot
                    for _ in range(2):
                        step()
                torch.cuda.current_stream().wait_stream(side)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    s_out = step()
                graph_state.update(graph=g, s_tok=s_tok, s_pos=s_pos, s_out=s_out)
            g, s_tok, s_pos, s_out = (graph_state[k] for k in ("graph", "s_tok", "s_pos", "s_out"))
            for i in range(MAX_NEW):
                t = int(nxt)
                out.append(t)
                if t in eos or n + i + 1 >= CACHE_LEN:
                    break
                s_tok.copy_(nxt.view(1, 1))
                s_pos.fill_(n + i)
                g.replay()
                nxt = s_out
        return decode_text(out), len(out)

    runners = {"generate": run_generate, "loop": run_loop, "graph": run_graph}
    results, texts, firsts = {}, {}, {}
    for mode in a.modes:
        fn = runners[mode]
        rows, texts[mode] = [], {}
        try:
            t = time.monotonic()
            fn(PROMPTS[0])                                         # first call: the capture / lazy initialisation
            torch.cuda.synchronize()
            firsts[mode] = round((time.monotonic() - t) * 1000)
            for p in PROMPTS:                                      # the rest of the warm-up pass
                texts[mode][p] = fn(p)[0]
            for _ in range(a.reps):
                for p in PROMPTS:
                    torch.cuda.synchronize()
                    t = time.monotonic()
                    text, n_tok = fn(p)
                    torch.cuda.synchronize()
                    rows.append({"prompt": p, "tokens": n_tok, "ms": (time.monotonic() - t) * 1000})
        except Exception as e:                                     # report it and go on with the other modes
            print(f"\n[{mode}] FAILED: {type(e).__name__}: {str(e)[:300]}")
            results[mode] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
            continue
        results[mode] = {"summary": summarise(rows), "first_call_ms": firsts[mode],
                         "per_prompt": {p: summarise([r for r in rows if r["prompt"] == p]) for p in PROMPTS}}

    print("\nmode       median ms   ms/token   tokens   first call")
    for mode in a.modes:
        r = results.get(mode, {})
        s = r.get("summary")
        print(f"{mode:9s}  " + (f"{s['median_ms']:9.1f}  {s['median_ms_per_token']:9.1f}  {s['median_tokens']:6g}   {r['first_call_ms']} ms" if s else "failed"))
    print("\nper prompt (median ms):")
    print("  " + "prompt".ljust(40) + "".join(m.rjust(10) for m in a.modes) + "   output")
    for p in PROMPTS:
        cells = "".join((f"{results[m]['per_prompt'][p]['median_ms']:10.0f}" if "per_prompt" in results.get(m, {}) else "         -") for m in a.modes)
        ref = next((texts[m][p] for m in a.modes if p in texts.get(m, {})), "")
        print("  " + p[:38].ljust(40) + cells + "   " + ref)
    ref_mode = "generate" if "generate" in texts and texts["generate"] else None
    for mode in a.modes:
        if mode != ref_mode and ref_mode and texts.get(mode):
            diff = [p for p in PROMPTS if texts[mode].get(p) != texts[ref_mode].get(p)]
            print(f"\n{mode}: greedy output {'IDENTICAL to generate() on all prompts' if not diff else 'DIFFERS on ' + str(diff)}")
            results[mode]["identical_to_generate"] = not diff
    print(f"\nGPU memory allocated {torch.cuda.memory_allocated() // 2**20} MB, available now {mem_available_mb()} MB")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"torch": torch.__version__, "transformers": transformers.__version__, "results": results}, f, indent=1)
        print(f"written {a.json}")


if __name__ == "__main__":
    main()
