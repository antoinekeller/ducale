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
from build_engines import CROPS_PER_RUN, IMAGE_TOKENS, PREFILL_MAX, TEXT_GROUPS
from engine import Engine, Scratch


def attach(model, plan_dir, free_torch_weights=False):
    mod = sys.modules[type(model).__module__]
    cfg = model.config.text
    dev = model.device
    n_layers, ctx = cfg.n_layers, cfg.max_context
    scratch = Scratch()
    vision = Engine(os.path.join(plan_dir, "vision.plan"), scratch)
    groups = [Engine(os.path.join(plan_dir, f"text{g}.plan"), scratch) for g in range(TEXT_GROUPS)]
    per = n_layers // TEXT_GROUPS

    kv = torch.zeros(n_layers, 2, 1, cfg.n_heads, ctx, cfg.dim // cfg.n_heads, dtype=torch.bfloat16, device=dev)
    cache_feeds = [{} for _ in range(TEXT_GROUPS)]
    for i in range(n_layers):
        cache_feeds[i // per][f"k{i}"], cache_feeds[i // per][f"v{i}"] = kv[i, 0], kv[i, 1]
    static = [set(c) for c in cache_feeds]
    win_buf = torch.zeros(ctx, dtype=torch.int8, device=dev)
    decode_out = [{} for _ in range(TEXT_GROUPS)]

    def setup_caches():
        kv.zero_()
        for i, b in enumerate(model.text.blocks):
            if not hasattr(b, "kv_cache"):
                b.kv_cache = mod.KVCache(cfg.n_heads, cfg.n_kv_heads, ctx, cfg.dim, device=dev, dtype=torch.bfloat16)
            b.kv_cache.k_cache, b.kv_cache.v_cache = kv[i, 0], kv[i, 1]

    def vis_enc(crops):
        crops = crops.contiguous()
        outs = [vision.run({"crops": crops[i:i + CROPS_PER_RUN].contiguous()})["features"]
                for i in range(0, crops.shape[0], CROPS_PER_RUN)]
        return outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)

    def run_text(x, mask, pos, p0):
        """x [1,T,2048], mask [1,1,T,2048], pos [T] on the device, p0 = position of the first token (cached positions: p0)"""
        T = x.shape[1]
        profile = 0 if T == 1 else 1 if T == IMAGE_TOKENS and p0 == 0 else 2
        win = win_buf[:max(p0, 1)]
        for g, eng in enumerate(groups):         # the groups of layers, one after the other
            feeds = {"x": x, "pos_ids": pos, "mask": mask, "win": win, **cache_feeds[g]}
            out = eng.run(feeds, profile=profile, outputs=decode_out[g] if profile == 0 else None, static=static[g])
            if profile == 0:
                decode_out[g].update(out)       # the next decode step reuses these buffers
            kv[g * per:(g + 1) * per].index_copy_(4, pos, out["present"])
            x = out["hidden"]
        return x

    def step(x, mask, pos_ids, lora):
        if lora is not None:
            raise NotImplementedError("LoRA variants are not supported by the TensorRT engines")
        T = x.shape[1]
        p0 = int(pos_ids[0])          # decode: the device tensor was just written by the sampling loop, which syncs every token anyway
        pos = pos_ids.to(dev)
        x = x.contiguous()
        mask = mask.reshape(1, 1, T, ctx)
        if T == 1 or T == IMAGE_TOKENS and p0 == 0 or T <= PREFILL_MAX:
            return run_text(x, mask.contiguous(), pos, p0)
        # a long prompt: causal chunks (positions after the image attend causally, so chunking changes nothing)
        hs = []
        for c in range(0, T, PREFILL_MAX):
            n = min(PREFILL_MAX, T - c)
            hs.append(run_text(x[:, c:c + n].contiguous(), mask[:, :, c:c + n].contiguous(), pos[c:c + n].contiguous(), p0 + c))
        return torch.cat(hs, dim=1)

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


def load_for_trt(device="cuda", log=print):
    """The model for `attach`, WITHOUT the weights of the vision and text blocks (3 GB of the 3.7 GB): the engines hold
    them. Built on the meta device, the block modules dropped, the remaining tensors (embeddings, lm_head, vision
    projection, region heads) streamed from the checkpoint to the GPU. -> HfMoondream"""
    import gc
    import time
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM
    from common import REPO, REVISION, snapshot

    t0 = time.time()
    config = AutoConfig.from_pretrained(REPO, revision=REVISION, trust_remote_code=True, local_files_only=True)
    with init_empty_weights():
        hf = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
    for b in hf.model.text.blocks:
        for name in ("ln", "attn", "mlp"):
            del b[name]
    del hf.model.vision["blocks"]
    names = {n for n, _ in hf.named_parameters()} | {n for n, _ in hf.named_buffers()}
    n = 0
    with safe_open(f"{snapshot()}/model.safetensors", framework="pt", device="cpu") as f:
        for key in f.keys():
            if key not in names:
                continue                         # a block weight: it is in the engine
            set_module_tensor_to_device(hf, key, device, value=f.get_tensor(key).to(device=device, dtype=torch.bfloat16),
                                        dtype=torch.bfloat16)
            n += 1
    gc.collect()
    left = [k for k, p in hf.named_parameters() if p.device.type == "meta"] + \
           [k for k, b in hf.named_buffers() if b.device.type == "meta"]
    if left:
        raise RuntimeError(f"{len(left)} tensors not in the checkpoint, e.g. {left[:5]}")
    hf.to(device)
    log(f"model without block weights: {n} tensors in {time.time()-t0:.1f}s, torch alloc {torch.cuda.memory_allocated()/2**20:.0f} MiB")
    return hf.eval()
