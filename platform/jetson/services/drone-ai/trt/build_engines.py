"""ONNX -> TensorRT plan, on the machine that will run it (plans are specific to the GPU and the TensorRT version).

    python build_engines.py ONNXDIR PLANDIR [vision|text ...] [--workspace-mb N] [--opt-level N]

Strongly typed: the engine uses exactly the dtypes of the ONNX graph (bf16), TensorRT does not pick lower precisions."""
import argparse
import os
import time

import tensorrt as trt

# input name -> list of optimisation profiles, each (min, opt, max) shape; inputs not listed are static
PROFILES = {
    "vision": [{"crops": ((1, 3, 378, 378), (7, 3, 378, 378), (13, 3, 378, 378))}],
    # profile 0: one decoded token; profile 1: a prefill (the 730-token image, or the prompt)
    "text": [
        {"x": ((1, 1, 2048),) * 3, "pos_ids": ((1,),) * 3, "mask": ((1, 1, 1, 2048),) * 3},
        {"x": ((1, 2, 2048), (1, 730, 2048), (1, 1024, 2048)), "pos_ids": ((2,), (730,), (1024,)),
         "mask": ((1, 1, 2, 2048), (1, 1, 730, 2048), (1, 1, 1024, 2048))},
    ],
}


def build(name, onnx_path, plan_path, workspace_mb, opt_level, log):
    logger = trt.Logger(trt.Logger.INFO if log else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(onnx_path):
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        raise SystemExit("ONNX parse failed")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb << 20)
    config.builder_optimization_level = opt_level
    for prof in PROFILES[name]:
        p = builder.create_optimization_profile()
        for inp, (lo, opt, hi) in prof.items():
            p.set_shape(inp, lo, opt, hi)
        config.add_optimization_profile(p)
    t0 = time.time()
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise SystemExit("engine build failed")
    with open(plan_path, "wb") as f:
        f.write(plan)
    print(f"{name}: built in {time.time()-t0:.0f}s, plan {os.path.getsize(plan_path)/2**20:.0f} MiB -> {plan_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx_dir"); ap.add_argument("plan_dir"); ap.add_argument("which", nargs="*")
    ap.add_argument("--workspace-mb", type=int, default=2048)
    ap.add_argument("--opt-level", type=int, default=3)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.plan_dir, exist_ok=True)
    for name in a.which or ["vision", "text"]:
        build(name, os.path.join(a.onnx_dir, name, f"{name}.onnx"), os.path.join(a.plan_dir, f"{name}.plan"),
              a.workspace_mb, a.opt_level, a.verbose)
