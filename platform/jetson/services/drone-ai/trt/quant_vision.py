"""W8A8 (int8 weights AND activations) vision encoder for TensorRT: calibrate, evaluate, export with explicit Q/DQ nodes.

    python quant_vision.py calibrate IMAGE... --out scales.json [--pct 99.99]
    python quant_vision.py eval      IMAGE... --scales scales.json         (feature error against an fp32 run, eager torch)
    python quant_vision.py export    OUTDIR   --scales scales.json         (ONNX with Q/DQ; build with build_engines.py)

What is quantised: the four linears of every block (qkv, proj, fc1, fc2): per-channel symmetric int8 weights, per-tensor
symmetric int8 activations at their inputs (scale from a percentile of |x| over calibration crops). Everything else (patch
embedding, layer norms, softmax, attention matmuls, gelu, residuals) stays as in modules.VisionEncoder. TensorRT turns a
Q -> DQ -> MatMul pattern into an int8 GEMM, so the matmul inside is computed in fp32 on the dequantised values here (the
simulation of int8 GEMM) and cast back to bf16 after it."""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_model
from modules import Num, VisionEncoder, create_patches

QMIN, QMAX = -128, 127


class QVisionEncoder(VisionEncoder):
    def __init__(self, model, num=None, scales=None, observe=None, pct=99.99, only=None):
        super().__init__(model, num)
        self.scales, self.observe, self.pct = scales, observe, pct
        self.only = only          # None: every linear is quantised; else the set of keys that are (the others stay bf16)

    def _act(self, x, key):
        if self.observe is not None:
            flat = x.detach().abs().float().flatten()
            k = max(1, int(flat.numel() * self.pct / 100))
            self.observe.setdefault(key, []).append(torch.kthvalue(flat, k).values.item())
            return x.float()
        s = self.scales[key]
        return torch.fake_quantize_per_tensor_affine(x.float(), s, 0, QMIN, QMAX)

    def _weight(self, w):
        w = w.float()
        s = (w.abs().amax(1) / 127).clamp(min=1e-8)
        return torch.fake_quantize_per_channel_affine(w, s, torch.zeros_like(s, dtype=torch.int32), 0, QMIN, QMAX)

    def _lin(self, x, lin, key):
        if self.only is not None and key not in self.only:
            return F.linear(x, lin.weight, lin.bias)
        xq = self._act(x, key)
        wq = lin.weight.float() if self.observe is not None else self._weight(lin.weight)
        return F.linear(xq, wq, lin.bias.float()).to(x.dtype)

    def _attn_q(self, x, w, key):
        n, l, c = x.shape
        h = self.cfg.enc_n_heads
        d = c // h
        q, k, v = [t.view(n, l, h, d).transpose(1, 2) for t in self._lin(x, w.qkv, key + ".qkv").chunk(3, dim=-1)]
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, l, c)
        return self._lin(out, w.proj, key + ".proj")

    def forward(self, crops):
        v, num = self.vision, self.num
        x = v.patch_emb(create_patches(crops, self.cfg.enc_patch_size)) + v.pos_emb
        for i, b in enumerate(v.blocks):
            key = f"b{i}"
            x = x + self._attn_q(num.norm(x, b.ln1), b.attn, key)
            h = self._lin(num.norm(x, b.ln2), b.mlp.fc1, key + ".fc1")
            x = x + self._lin(num.gelu(h), b.mlp.fc2, key + ".fc2")
        return num.norm(x, v.post_ln)


def crops_of(m, path):
    vmod = sys.modules[type(m).__module__.rsplit(".", 1)[0] + ".vision"]
    return vmod.prepare_crops(Image.open(path).convert("RGB"), m.config.vision, device=m.device)[0]


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm()).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate", "eval", "export", "sensitivity"])
    ap.add_argument("items", nargs="+")
    ap.add_argument("--out"); ap.add_argument("--scales"); ap.add_argument("--pct", type=float, default=99.99)
    a = ap.parse_args()
    m = load_model()
    num = Num("norm,gelu")
    if a.cmd == "calibrate":
        obs = {}
        enc = QVisionEncoder(m, num, observe=obs, pct=a.pct).eval()
        with torch.inference_mode():
            for p in a.items:
                c = crops_of(m, p)
                for i in range(0, c.shape[0], 2):
                    enc(c[i:i + 2])
        scales = {k: (sum(v) / len(v)) / 127 for k, v in obs.items()}
        json.dump({"pct": a.pct, "scales": scales}, open(a.out, "w"), indent=1)
        print(f"{len(scales)} activation scales from {len(a.items)} images -> {a.out}")
    elif a.cmd == "eval":
        import copy
        sc = json.load(open(a.scales))["scales"]
        enc = QVisionEncoder(m, num, scales=sc).eval()
        vis32 = copy.deepcopy(m.vision).float()
        vmod = sys.modules[type(m).__module__.rsplit(".", 1)[0] + ".vision"]
        with torch.inference_mode():
            for p in a.items:
                c = crops_of(m, p)
                truth = vmod.vision_encoder(c.float(), vis32, m.config.vision)
                bf = m._vis_enc(c)
                q8 = torch.cat([enc(c[i:i + 4]) for i in range(0, c.shape[0], 4)])
                print(f"{os.path.basename(p):18s} crops {c.shape[0]:2d}  to fp32 truth: bf16 {rel(bf, truth):.4f}  W8A8 {rel(q8, truth):.4f}")
    elif a.cmd == "sensitivity":
        import copy
        sc = json.load(open(a.scales))["scales"]
        vis32 = copy.deepcopy(m.vision).float()
        vmod = sys.modules[type(m).__module__.rsplit(".", 1)[0] + ".vision"]
        c = crops_of(m, a.items[0])[:4]
        with torch.inference_mode():
            truth = vmod.vision_encoder(c.float(), vis32, m.config.vision)
            base = rel(QVisionEncoder(m, num, scales=sc, only=set()).eval()(c), truth)
            res = []
            for key in sc:
                res.append((rel(QVisionEncoder(m, num, scales=sc, only={key}).eval()(c), truth), key))
        print(f"no quantisation (bf16 with fp32 norm/gelu): {base:.4f}; one linear quantised at a time, worst first:")
        for e, k in sorted(res, reverse=True)[:14]:
            print(f"  {k:12s} {e:.4f}   (input scale {sc[k]*127:.1f} = max |x| at the clip)")
        print("  ... median", sorted(r[0] for r in res)[len(res) // 2], " best", min(res))
        # cumulative: quantise the least harmful linears first; how much of the GEMM work can go to int8, at what error?
        cost = {"qkv": 3 * 1152 * 1152, "proj": 1152 * 1152, "fc1": 4304 * 1152, "fc2": 4304 * 1152}
        total = sum(cost[k.split(".", 1)[1]] for _, k in res)
        order = [k for _, k in sorted(res)]
        print("cumulative (least harmful first):  linears quantised / share of the GEMM work / error to the fp32 truth")
        with torch.inference_mode():
            for n in (6, 12, 24, 36, 48, 60, 72, 84, 96, 108):
                keys = set(order[:n])
                share = sum(cost[k.split(".", 1)[1]] for k in keys) / total
                print(f"  {n:3d} linears  {100 * share:4.0f}%  error {rel(QVisionEncoder(m, num, scales=sc, only=keys).eval()(c), truth):.4f}")
        by = {}
        for e, k in res:
            by.setdefault(k.split(".", 1)[1], []).append(e)
        for kind, es in by.items():
            print(f"  {kind:5s} mean error when quantised alone: {sum(es) / len(es):.4f}")
    else:
        sc = json.load(open(a.scales))["scales"]
        d = os.path.join(a.items[0], "vision")
        os.makedirs(d, exist_ok=True)
        x = torch.randn(2, 3, 378, 378, dtype=torch.bfloat16, device=m.device)
        with torch.inference_mode():
            torch.onnx.export(QVisionEncoder(m, num, scales=sc).eval(), (x,), os.path.join(d, "vision.onnx"),
                              input_names=["crops"], output_names=["features"],
                              dynamic_axes={"crops": {0: "n"}, "features": {0: "n"}}, opset_version=17, dynamo=False)
        print("exported to", d)


if __name__ == "__main__":
    main()
