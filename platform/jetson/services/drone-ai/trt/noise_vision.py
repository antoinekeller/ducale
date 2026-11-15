"""Vision: distance of torch bf16 and of TensorRT engines (variants) to an fp32 run of the same weights.
    python noise_vision.py PLAN[,PLAN...] IMAGE [IMAGE ...]"""
import copy
import sys
import time
import torch
from PIL import Image
sys.path.insert(0, __import__("os").path.dirname(__file__))
from common import load_model
from engine import Engine


def rel(a, b):
    a, b = a.float(), b.float(); return (a - b).norm().item() / b.norm().item()


m = load_model(); mod = sys.modules[type(m).__module__]
engines = {p: Engine(p) for p in sys.argv[1].split(",")}
vis32 = copy.deepcopy(m.vision).float()
vmod = sys.modules[type(m).__module__.rsplit(".", 1)[0] + ".vision"]
for path in sys.argv[2:]:
    crops, _ = vmod.prepare_crops(Image.open(path).convert("RGB"), m.config.vision, device=m.device)
    with torch.inference_mode():
        ref = m._vis_enc(crops)
        truth = vmod.vision_encoder(crops.float(), vis32, m.config.vision)
        line = f"{path.split('/')[-1]:12s} torch {rel(ref, truth):.4f}"
        for p, e in engines.items():
            n = crops.shape[0]
            run = lambda: torch.cat([e.run({"crops": crops[i:i + 4].contiguous()})["features"] for i in range(0, n, 4)])
            out = run()
            torch.cuda.synchronize(); t0 = time.time()
            for _ in range(5): run()
            torch.cuda.synchronize(); ms = (time.time() - t0) / 5 * 1000
            line += f" | {p.split('/')[-2] if p.count('/') > 1 else p} {rel(out, truth):.4f} (vs torch {rel(out, ref):.4f}) {ms:.0f} ms"
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(5): m._vis_enc(crops)
        torch.cuda.synchronize(); line += f" | torch {(time.time() - t0) / 5 * 1000:.0f} ms"
    print(line)
