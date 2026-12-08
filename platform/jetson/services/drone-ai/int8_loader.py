"""Build moondream2 directly with int8 text/vision linear layers, never holding the fp16 weights.

The model is created on the meta device (no memory), the big nn.Linear layers are swapped for Int8Linear shells,
then model.safetensors is streamed tensor by tensor: each Linear weight is quantised on the GPU in 512-row chunks
the moment it is read and only the int8 tensor + a per-row scale are kept. Everything else (embeddings, norms,
the box/point decoder heads in `region`) is loaded as fp16. Plain PyTorch, no extra packages.
"""
import gc
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


try:
    import int8_kernels as _kernels        # fused int8 kernels (CUDA, compiled on first use); optional
except ImportError:
    _kernels = None

_scratch_buf = {}


def _scratch(numel, device):
    """one reusable bf16 buffer for dequantised weights (the layers run one after the other)"""
    buf = _scratch_buf.get(device)
    if buf is None or buf.numel() < numel:
        _scratch_buf[device] = None
        _scratch_buf[device] = buf = torch.empty(numel, dtype=torch.bfloat16, device=device)
    return buf


class Int8Linear(nn.Module):
    """Per-output-channel symmetric int8 weight; `.weight` dequantises on access so code that reads it still works."""

    def __init__(self, in_f, out_f, has_bias, dtype):
        super().__init__()
        self.register_buffer("q", torch.empty(out_f, in_f, dtype=torch.int8, device="meta"))
        self.register_buffer("scale", torch.empty(out_f, 1, dtype=dtype, device="meta"))
        self.bias = nn.Parameter(torch.empty(out_f, dtype=dtype, device="meta"), requires_grad=False) if has_bias else None
        self.out_dtype = dtype

    def set_weight(self, w):
        """w: fp16 [out, in] tensor on the target device. Quantise in 512-row chunks so temporaries stay tiny.
        (2048-row chunks were tried on 2026-12-06: the same 4.5 s per boot, so the time is memory traffic, not launches.)"""
        q = torch.empty(w.shape, dtype=torch.int8, device=w.device)
        scale = torch.empty(w.shape[0], 1, dtype=w.dtype, device=w.device)
        for i in range(0, w.shape[0], 512):
            blk = w[i:i + 512].float()
            s = blk.abs().amax(1, keepdim=True).clamp(min=1e-8) / 127
            q[i:i + 512] = torch.round(blk / s).clamp(-127, 127).to(torch.int8)
            scale[i:i + 512] = s.to(w.dtype)
        self._buffers["q"], self._buffers["scale"] = q, scale

    @property
    def weight(self):
        return self.q.to(self.out_dtype) * self.scale

    def forward(self, x):
        k = _kernels
        if k is not None and x.is_cuda and x.dtype == torch.bfloat16 and self.q.shape[1] % 16 == 0 and k.available():
            out_f, in_f = self.q.shape
            scale = self.scale.view(-1)
            x2 = x.reshape(-1, in_f)
            if x2.shape[0] <= k.SMALL_M:
                # decode / prompt: one pass over the int8 weights, no dequantised copy
                bias = self.bias if self.bias is not None else x.new_empty(0)
                return k.gemv(x2.contiguous(), self.q, scale, bias).reshape(*x.shape[:-1], out_f)
            buf = _scratch(out_f * in_f, x.device)
            k.dequant(self.q, scale, buf)
            return F.linear(x, buf[: out_f * in_f].view(out_f, in_f), self.bias)
        return F.linear(x, self.weight, self.bias)


def load_moondream_int8(snapshot, device="cuda", dtype=torch.bfloat16, log=print, quantize=True,
                        repo="vikhyatk/moondream2", on_skeleton=None):
    """`on_skeleton()`, if given, is called once the empty model is built and its Linear layers are swapped, before the weights stream in: building a model patches global
    torch state (accelerate's init_empty_weights), so another model must not be built in another thread before this point (drone_ai_server.py --qwen-models starts Qwen here)."""
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    t0 = time.monotonic()
    # Resolve the custom code by repo id + pinned revision from the local HF cache (the way vlm-server.py does):
    # pointing from_pretrained at the snapshot folder makes transformers copy only part of the helper modules.
    config = AutoConfig.from_pretrained(repo, revision=os.path.basename(snapshot.rstrip("/")),
                                        trust_remote_code=True, local_files_only=True)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
    log(f"model skeleton built on meta in {time.monotonic()-t0:.1f}s")

    import sys
    layers_mod = sys.modules.get(type(model.model).__module__.rsplit(".", 1)[0] + ".layers")
    if layers_mod is not None:
        orig_linear = layers_mod.linear
        layers_mod.linear = lambda x, w: w(x) if isinstance(w, Int8Linear) else orig_linear(x, w)

    shells = {}
    if quantize:
        names = [n for n, m in model.named_modules()
                 if isinstance(m, nn.Linear) and (".text." in f".{n}." or ".vision." in f".{n}.")]
        for n in names:
            parent_path, _, cname = n.rpartition(".")
            parent = model.get_submodule(parent_path)
            old = getattr(parent, cname)
            shell = Int8Linear(old.in_features, old.out_features, old.bias is not None, dtype)
            setattr(parent, cname, shell)
            shells[n] = shell
        log(f"{len(shells)} Linear layers swapped for int8 shells")
    if on_skeleton is not None:
        on_skeleton()

    n_int8 = n_other = 0
    spent = {"read": 0.0, "to_gpu": 0.0, "quantise": 0.0, "set_other": 0.0, "empty_cache": 0.0}     # where the time of the loop goes (logged below)
    clock = time.perf_counter

    def _sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    with safe_open(f"{snapshot}/model.safetensors", framework="pt", device="cpu") as f:
        keys = list(f.keys())
        for k, key in enumerate(keys, 1):
            module_path, _, pname = key.rpartition(".")
            a = clock()
            raw = f.get_tensor(key)
            b = clock()
            t = raw.to(device=device, dtype=dtype)
            _sync()
            c = clock()
            spent["read"] += b - a
            spent["to_gpu"] += c - b
            shell = shells.get(module_path)
            if shell is not None and pname == "weight":
                shell.set_weight(t)
                _sync()
                spent["quantise"] += clock() - c
                n_int8 += 1
            else:
                set_module_tensor_to_device(model, key, device, value=t, dtype=dtype)
                spent["set_other"] += clock() - c
                n_other += 1
            del t, raw
            if k % 40 == 0:
                g = clock()
                torch.cuda.empty_cache()                        # no gc.collect() here: it took 0.23 s per call (3.5 s in all), the tensors are freed by reference counting
                spent["empty_cache"] += clock() - g
                log(f"  streamed {k}/{len(keys)} tensors; torch alloc {torch.cuda.memory_allocated()/2**20:.0f} MB")
    gc.collect(); torch.cuda.empty_cache()
    log("weights loop: " + ", ".join(f"{name} {sec:.1f}s" for name, sec in spent.items()))

    left = [n for n, p in model.named_parameters() if p.device.type == "meta"] + \
           [n for n, b in model.named_buffers() if b.device.type == "meta"]
    if left:
        raise RuntimeError(f"{len(left)} tensors were not in the checkpoint, e.g. {left[:5]}")
    model.to(device)          # small real CPU buffers created in __init__ (attention mask, ...)
    log(f"loaded {n_int8} int8 + {n_other} other tensors in {time.monotonic()-t0:.0f}s; "
        f"torch alloc {torch.cuda.memory_allocated()/2**20:.0f} MB")
    return model.eval()
