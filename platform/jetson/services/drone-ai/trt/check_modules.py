"""Step 1, no ONNX and no TensorRT: do the wrappers of modules.py reproduce the original model's tensors in eager torch?
Run:  python check_modules.py IMAGE [IMAGE ...]"""
import sys
import time

import torch
from PIL import Image

sys.path.insert(0, __import__("os").path.dirname(__file__))
from common import load_model
from modules import Num, TextStep, VisionEncoder


def rel(a, b):
    a, b = a.float(), b.float()
    return f"max|d|={(a - b).abs().max().item():.4g}  rel={((a - b).norm() / b.norm()).item():.3g}  equal={bool(torch.equal(a, b))}"


m = load_model()
vis = VisionEncoder(m).eval()
txt = TextStep(m).eval()
txt_bf = TextStep(m, Num('')).eval()
for path in sys.argv[1:]:
    img = Image.open(path).convert("RGB")
    mod = sys.modules[type(m).__module__]
    crops, tiling = mod.prepare_crops(img, m.config.vision, device=m.device)
    with torch.inference_mode():
        ref = m._vis_enc(crops)
        out = vis(crops)
        print(f"{path}: crops {tuple(crops.shape)} vision: {rel(out, ref)}")
        # whole prefill vs the original text_decoder
        img_emb = m._vis_proj(ref[0], mod.reconstruct_from_crops(
            ref[1:].view(-1, 27, 27, 1152), tiling, patch_size=1, overlap_margin=m.config.vision.overlap_margin))
        bos = mod.text_encoder(torch.tensor([[m.config.tokenizer.bos_id]], device=m.device), m.text)
        x = torch.cat([bos, img_emb[None]], dim=1)
        T = x.shape[1]
        mask = m.attn_mask[:, :, 0:T, :]
        pos = torch.arange(T, dtype=torch.long)
        for b in m.text.blocks:
            b.kv_cache.k_cache.zero_(); b.kv_cache.v_cache.zero_()
        ref_h = m._prefill(x, mask, pos, None)
        k_ref = torch.stack([b.kv_cache.k_cache[:, :, :T] for b in m.text.blocks]).clone()
        caches = [b.kv_cache.k_cache for b in m.text.blocks] + [b.kv_cache.v_cache for b in m.text.blocks]
        for b in m.text.blocks:
            b.kv_cache.k_cache.zero_(); b.kv_cache.v_cache.zero_()
        for name, mod_ in (("fp32 scores", txt), ("bf16 scores", txt_bf)):
            h, present = mod_(x, pos.to(m.device), mask, *caches)
            print(f"  prefill T={T} [{name}]  hidden: {rel(h, ref_h)}   keys: {rel(present[:, 0], k_ref)}")
