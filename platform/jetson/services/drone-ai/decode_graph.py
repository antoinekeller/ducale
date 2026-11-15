"""CUDA graph for moondream2's decode step (one token).

A decoded token is about 700 tiny kernels (24 blocks x ~30). Launched from Python that takes about 72 ms on the Orin Nano's
CPU cores, more than the GPU needs, so the GPU waits. Captured once into a CUDA graph and replayed, the same work is one
launch. Same kernels, same arithmetic: the greedy output is identical.

    import decode_graph
    decode_graph.enable(model)        # model: the MoondreamModel (HfMoondream.model); the first decode captures the graph

The decode step has static shapes (a [1,1,dim] embedding, the [1,1,max_context] mask, one position id, the KV cache buffers of
fixed address), which is what makes capture possible. Anything else (another shape, a LoRA variant) runs eagerly as before.
The first decode after enable() pays the capture (about a second): the server's warm-up query takes it.
"""
import torch


def enable(model, log=print):
    if getattr(model, "_decode_graph", False):
        return model
    eager = model._decode_one_tok
    dim = model.config.text.dim
    ctx = model.config.text.max_context
    state = {}

    def matches(x, mask, pos_ids):
        return (x.shape == (1, 1, dim) and x.dtype == torch.bfloat16 and x.is_cuda
                and mask.shape[-1] == ctx and mask.numel() == ctx and mask.dtype == torch.bool and mask.is_cuda
                and pos_ids.shape == (1,) and pos_ids.dtype == torch.long and pos_ids.is_cuda)

    def capture(x, mask, pos_ids):
        sx, sm, sp = x.clone(), mask.clone(), pos_ids.clone()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):                  # warm-up (cuBLAS handles, the int8 kernels) outside the capture
            for _ in range(2):
                eager(sx, sm, sp, None)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = eager(sx, sm, sp, None)
        state.update(graph=graph, sx=sx, sm=sm, sp=sp, out=out)
        log("decode step captured in a CUDA graph")

    def decode_one_tok(x, mask, pos_ids, lora):
        if lora is not None or not matches(x, mask, pos_ids) or state.get("broken"):
            return eager(x, mask, pos_ids, lora)
        if "graph" not in state:
            try:
                capture(x, mask, pos_ids)
            except Exception as e:                     # never take the server down for an optimisation
                state["broken"] = True
                log(f"CUDA graph capture failed, decoding eagerly: {type(e).__name__}: {str(e)[:120]}")
                return eager(x, mask, pos_ids, lora)
        state["sx"].copy_(x)
        state["sm"].copy_(mask.reshape(state["sm"].shape))
        state["sp"].copy_(pos_ids)
        state["graph"].replay()
        logits, hidden = state["out"]
        return logits.clone(), hidden.clone()          # the next replay overwrites these buffers

    model._decode_one_tok = decode_one_tok
    model._decode_graph = True
    return model
