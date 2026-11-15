"""Run moondream2 on TensorRT: `attach(model, plan_dir)` swaps the three hooks the model already has for
torch.compile (`_vis_enc`, `_prefill`, `_decode_one_tok`) for the engines of build_engines.py. Everything else (image
cropping, the vision projection, the embedding lookup, lm_head, sampling, detect/point heads, the tokenizer) is the
model's own code, so `encode_image`, `query`, `caption`, `detect`, `point` and `EncodedImage` behave as before.

The KV cache stays where the model keeps it (per block, `kv_cache.k_cache/v_cache`), but those buffers become views of
one tensor so that the new keys/values returned by the engine are written with a single index_copy_."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import Engine


def attach(model, plan_dir, free_torch_weights=False):
    mod = sys.modules[type(model).__module__]
    cfg = model.config.text
    dev = model.device
    n_layers, ctx = cfg.n_layers, cfg.max_context
    vision = Engine(os.path.join(plan_dir, "vision.plan"))
    text = Engine(os.path.join(plan_dir, "text.plan"))

    kv = torch.zeros(n_layers, 2, 1, cfg.n_heads, ctx, cfg.dim // cfg.n_heads, dtype=torch.bfloat16, device=dev)
    cache_feeds = {}
    for i in range(n_layers):
        cache_feeds[f"k{i}"], cache_feeds[f"v{i}"] = kv[i, 0], kv[i, 1]

    def setup_caches():
        kv.zero_()
        for i, b in enumerate(model.text.blocks):
            if not hasattr(b, "kv_cache"):
                b.kv_cache = mod.KVCache(cfg.n_heads, cfg.n_kv_heads, ctx, cfg.dim, device=dev, dtype=torch.bfloat16)
            b.kv_cache.k_cache, b.kv_cache.v_cache = kv[i, 0], kv[i, 1]

    def vis_enc(crops):
        return vision.run({"crops": crops.contiguous()})["features"]

    def step(x, mask, pos_ids, lora):
        if lora is not None:
            raise NotImplementedError("LoRA variants are not supported by the TensorRT engines")
        T = x.shape[1]
        if T > 1024:
            raise ValueError(f"prompt of {T} tokens: the engine takes at most 1024 at once")
        pos = pos_ids.to(dev, non_blocking=True)
        feeds = {"x": x.contiguous(), "pos_ids": pos, "mask": mask.reshape(1, 1, T, ctx).contiguous(), **cache_feeds}
        out = text.run(feeds, profile=0 if T == 1 else 1)
        kv.index_copy_(4, pos, out["present"])
        return out["hidden"]

    def decode_one_tok(x, mask, pos_ids, lora):
        hidden = step(x, mask, pos_ids, lora)
        return mod.lm_head(hidden, model.text), hidden

    setup_caches()
    model._setup_caches = setup_caches
    model._vis_enc = vis_enc
    model._prefill = step
    model._decode_one_tok = decode_one_tok

    if free_torch_weights:
        # the engines hold their own copy: drop the PyTorch ones (3 GB of the 3.7 GB)
        for b in model.text.blocks:
            for name in ("ln", "attn", "mlp"):
                if name in b:
                    del b[name]
        del model.vision["blocks"]
        torch.cuda.empty_cache()
    return model
