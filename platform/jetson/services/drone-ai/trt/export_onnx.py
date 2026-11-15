"""Export moondream2's vision encoder and text step to ONNX (bf16, weights as they are in the checkpoint).

    python export_onnx.py OUTDIR [vision|text ...]

Runs anywhere with torch + the model (thor is fastest); the ONNX files are portable, the TensorRT engines are not
(build them on the machine that runs them: build_engines.py)."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_model
from modules import Num, TextStep, VisionEncoder

OPSET = 17


def export_vision(m, out, num):
    x = torch.randn(2, 3, 378, 378, dtype=torch.bfloat16, device=m.device)
    torch.onnx.export(VisionEncoder(m, num).eval(), (x,), out, input_names=["crops"], output_names=["features"],
                      dynamic_axes={"crops": {0: "n"}, "features": {0: "n"}}, opset_version=OPSET, dynamo=False)


def cache_names(layers):
    return [f"k{i}" for i in layers] + [f"v{i}" for i in layers]


def group_layers(name):
    """'text2' -> layers of group 2 (TEXT_GROUPS groups of consecutive layers); 'text' -> all"""
    from build_engines import TEXT_GROUPS
    g = name[len("text"):]
    if not g:
        return list(range(24))
    per = 24 // TEXT_GROUPS
    return list(range(int(g) * per, (int(g) + 1) * per))


def export_text(m, out, num, layers):
    T = 3
    dev = m.device
    x = torch.randn(1, T, 2048, dtype=torch.bfloat16, device=dev)
    pos = torch.arange(7, 7 + T, dtype=torch.long, device=dev)
    mask = torch.ones(1, 1, T, 2048, dtype=torch.bool, device=dev)
    win = torch.zeros(7, dtype=torch.int8, device=dev)
    caches = [torch.randn(1, 32, 2048, 64, dtype=torch.bfloat16, device=dev) for _ in range(2 * len(layers))]
    names = ["x", "pos_ids", "mask", "win"] + cache_names(layers)
    axes = {"x": {1: "t"}, "pos_ids": {0: "t"}, "mask": {2: "t"}, "win": {0: "p"}, "hidden": {1: "t"}, "present": {4: "t"}}
    torch.onnx.export(TextStep(m, num, layers).eval(), (x, pos, mask, win, *caches), out, input_names=names,
                      output_names=["hidden", "present"], dynamic_axes=axes, opset_version=OPSET, dynamo=False)


def default_names():
    from build_engines import TEXT_GROUPS
    return ["vision"] + [f"text{g}" for g in range(TEXT_GROUPS)]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir"); ap.add_argument("which", nargs="*")
    ap.add_argument("--num", default=None, help="operations computed in fp32 inside the graph (modules.Num); default: vision norm,gelu (attention left to TensorRT's fused kernel), text scores,norm,gelu")
    ap.add_argument("--tag", default="", help="subfolder name for a variant")
    a = ap.parse_args()
    outdir, which = a.outdir, a.which or default_names()
    m = load_model()
    for name in which:
        d = os.path.join(outdir, a.tag, name) if a.tag else os.path.join(outdir, name)
        os.makedirs(d, exist_ok=True)
        print("exporting", name, "->", d, flush=True)
        with torch.inference_mode():
            if name == "vision":
                export_vision(m, os.path.join(d, f"{name}.onnx"), Num(a.num if a.num is not None else "norm,gelu"))
            else:
                export_text(m, os.path.join(d, f"{name}.onnx"), Num(a.num if a.num is not None else "scores,norm,gelu"), group_layers(name))
        print("  files:", len(os.listdir(d)), "size", sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)) // 2**20, "MiB")
