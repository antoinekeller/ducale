"""How far is each bf16 computation from an fp32 run of the same weights? (so that "different from torch" can be told
apart from "as close to the truth as torch is")."""
import sys

import torch
from PIL import Image

sys.path.insert(0, __import__("os").path.dirname(__file__))
from common import load_model
from modules import TextStep


def rel(a, b):
    a, b = a.float(), b.float()
    return (a - b).norm().item() / b.norm().item()


m = load_model()
mod = sys.modules[type(m).__module__]
img = Image.open(sys.argv[1]).convert("RGB")
crops, tiling = mod.prepare_crops(img, m.config.vision, device=m.device)
with torch.inference_mode():
    feats = m._vis_enc(crops)
    emb = m._vis_proj(feats[0], mod.reconstruct_from_crops(feats[1:].view(-1, 27, 27, 1152), tiling, patch_size=1,
                                                           overlap_margin=m.config.vision.overlap_margin))
    bos = mod.text_encoder(torch.tensor([[m.config.tokenizer.bos_id]], device=m.device), m.text)
    x = torch.cat([bos, emb[None]], dim=1)
T = x.shape[1]
pos = torch.arange(T, dtype=torch.long)


def zero(model):
    for b in model.text.blocks:
        b.kv_cache.k_cache.zero_(); b.kv_cache.v_cache.zero_()


def keys(model):
    return [b.kv_cache.k_cache[:, :, :T].clone() for b in model.text.blocks]


with torch.inference_mode():
    mask = m.attn_mask[:, :, 0:T, :]
    zero(m); h_orig = m._prefill(x, mask, pos, None); k_orig = keys(m)
    from torch.nn.attention import sdpa_kernel, SDPBackend
    zero(m)
    with sdpa_kernel(SDPBackend.MATH):
        h_math = m._prefill(x, mask, pos, None)
    k_math = keys(m)
    caches = [b.kv_cache.k_cache for b in m.text.blocks] + [b.kv_cache.v_cache for b in m.text.blocks]
    zero(m)
    h_mine, pres = TextStep(m).eval()(x, pos.to(m.device), mask, *caches)
    k_mine = [pres[i, 0] for i in range(24)]
    zero(m)

    # fp32 truth: same weights upcast
    m.float()
    for b in m.text.blocks:
        b.kv_cache.k_cache = b.kv_cache.k_cache.float(); b.kv_cache.v_cache = b.kv_cache.v_cache.float()
    m.text.freqs_cis = m.text.freqs_cis.float()
    zero(m)
    h_true = m._prefill(x.float(), mask, pos, None); k_true = keys(m)

print(f"prefill T={T}, distance to the fp32 run (relative norm), hidden / keys averaged over layers / keys of layers 0, 1, 12, 23")
for name, h, k in (("torch default SDPA", h_orig, k_orig), ("torch math SDPA   ", h_math, k_math),
                   ("mine (fp32 scores)", h_mine, k_mine)):
    per = [rel(k[i], k_true[i]) for i in range(24)]
    print(f"  {name}: hidden {rel(h, h_true):.4f}   keys mean {sum(per)/24:.5f}   L0 {per[0]:.5f} L1 {per[1]:.5f} L12 {per[12]:.5f} L23 {per[23]:.5f}")
print("  hidden max |value| (fp32 run):", h_true.abs().max().item())
