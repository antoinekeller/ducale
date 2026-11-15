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


def cache_names():
    return [f"k{i}" for i in range(24)] + [f"v{i}" for i in range(24)]


def export_text(m, out, num):
    T = 3
    dev = m.device
    x = torch.randn(1, T, 2048, dtype=torch.bfloat16, device=dev)
    pos = torch.arange(7, 7 + T, dtype=torch.long, device=dev)
    mask = torch.ones(1, 1, T, 2048, dtype=torch.bool, device=dev)
    caches = [torch.randn(1, 32, 2048, 64, dtype=torch.bfloat16, device=dev) for _ in range(48)]
    names = ["x", "pos_ids", "mask"] + cache_names()
    axes = {"x": {1: "t"}, "pos_ids": {0: "t"}, "mask": {2: "t"}, "hidden": {1: "t"}, "present": {4: "t"}}
    torch.onnx.export(TextStep(m, num).eval(), (x, pos, mask, *caches), out, input_names=names,
                      output_names=["hidden", "present"], dynamic_axes=axes, opset_version=OPSET, dynamo=False)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir"); ap.add_argument("which", nargs="*")
    ap.add_argument("--num", default="scores,norm,gelu", help="operations computed in fp32 inside the graph (modules.Num)")
    ap.add_argument("--tag", default="", help="subfolder name for a variant")
    a = ap.parse_args()
    outdir, which, num = a.outdir, a.which or ["vision", "text"], Num(a.num)
    m = load_model()
    for name in which:
        d = os.path.join(outdir, a.tag, name) if a.tag else os.path.join(outdir, name)
        os.makedirs(d, exist_ok=True)
        print("exporting", name, "->", d, flush=True)
        with torch.inference_mode():
            (export_vision if name == "vision" else export_text)(m, os.path.join(d, f"{name}.onnx"), num)
        print("  files:", len(os.listdir(d)), "size", sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)) // 2**20, "MiB")
