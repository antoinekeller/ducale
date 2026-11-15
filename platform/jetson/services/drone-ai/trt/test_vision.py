"""Vision engine vs the original torch vision encoder on real crops."""
import sys, time
import torch
from PIL import Image
sys.path.insert(0, __import__("os").path.dirname(__file__))
from common import load_model
from engine import Engine

plan = sys.argv[1]
m = load_model()
mod = sys.modules[type(m).__module__]
eng = Engine(plan)
print("engine IO:", {n: (str(eng.dtype(n))) for n in eng.inputs + eng.outputs})
for path in sys.argv[2:]:
    crops, _ = mod.prepare_crops(Image.open(path).convert("RGB"), m.config.vision, device=m.device)
    with torch.inference_mode():
        ref = m._vis_enc(crops)
        out = eng.run({"crops": crops.contiguous()})["features"]
        torch.cuda.synchronize()
        d = (out.float() - ref.float())
        n = 5
        t0 = time.time()
        for _ in range(n): m._vis_enc(crops)
        torch.cuda.synchronize(); t_torch = (time.time() - t0) / n
        t0 = time.time()
        for _ in range(n): eng.run({"crops": crops.contiguous()})
        torch.cuda.synchronize(); t_trt = (time.time() - t0) / n
    print(f"{path}: crops {tuple(crops.shape)} max|d|={d.abs().max().item():.4g} rel={(d.norm()/ref.float().norm()).item():.3g} "
          f"equal={torch.equal(out, ref)}   torch {t_torch*1000:.1f} ms  trt {t_trt*1000:.1f} ms")
