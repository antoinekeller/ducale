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


class Int8Linear(nn.Module):
    """Per-output-channel symmetric int8 weight; `.weight` dequantises on access so code that reads it still works."""

    def __init__(self, in_f, out_f, has_bias, dtype):
        super().__init__()
        self.register_buffer("q", torch.empty(out_f, in_f, dtype=torch.int8, device="meta"))
        self.register_buffer("scale", torch.empty(out_f, 1, dtype=dtype, device="meta"))
        self.bias = nn.Parameter(torch.empty(out_f, dtype=dtype, device="meta"), requires_grad=False) if has_bias else None
        self.out_dtype = dtype

    def set_weight(self, w):
        """w: fp16 [out, in] tensor on the target device. Quantise in chunks so temporaries stay tiny."""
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
        return F.linear(x, self.weight, self.bias)


def load_moondream_int8(snapshot, device="cuda", dtype=torch.bfloat16, log=print, quantize=True,
                        repo="vikhyatk/moondream2"):
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    t0 = time.time()
    # Resolve the custom code by repo id + pinned revision from the local HF cache (the way vlm-server.py does):
    # pointing from_pretrained at the snapshot folder makes transformers copy only part of the helper modules.
    config = AutoConfig.from_pretrained(repo, revision=os.path.basename(snapshot.rstrip("/")),
                                        trust_remote_code=True, local_files_only=True)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
    log(f"model skeleton built on meta in {time.time()-t0:.1f}s")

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

    n_int8 = n_other = 0
    with safe_open(f"{snapshot}/model.safetensors", framework="pt", device="cpu") as f:
        keys = list(f.keys())
        for k, key in enumerate(keys, 1):
            module_path, _, pname = key.rpartition(".")
            t = f.get_tensor(key).to(device=device, dtype=dtype)
            shell = shells.get(module_path)
            if shell is not None and pname == "weight":
                shell.set_weight(t)
                n_int8 += 1
            else:
                set_module_tensor_to_device(model, key, device, value=t, dtype=dtype)
                n_other += 1
            del t
            if k % 40 == 0:
                gc.collect(); torch.cuda.empty_cache()
                log(f"  streamed {k}/{len(keys)} tensors; torch alloc {torch.cuda.memory_allocated()/2**20:.0f} MB")
    gc.collect(); torch.cuda.empty_cache()

    left = [n for n, p in model.named_parameters() if p.device.type == "meta"] + \
           [n for n, b in model.named_buffers() if b.device.type == "meta"]
    if left:
        raise RuntimeError(f"{len(left)} tensors were not in the checkpoint, e.g. {left[:5]}")
    model.to(device)          # small real CPU buffers created in __init__ (attention mask, ...)
    log(f"loaded {n_int8} int8 + {n_other} other tensors in {time.time()-t0:.0f}s; "
        f"torch alloc {torch.cuda.memory_allocated()/2**20:.0f} MB")
    return model.eval()
