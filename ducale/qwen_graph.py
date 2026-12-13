"""Greedy decoding of the Qwen command model with the one-token step captured in a CUDA graph.

Measured on the Jetson (platform/jetson/services/drone-ai/bench_qwen.py, 2026-12-09): HuggingFace generate() costs 108 ms a token on
the Orin Nano because each token is ~600 small kernels launched from Python (the CPU is the bottleneck, not the GPU: pinning the GPU
clock gave 10 %). With a static KV cache and the step replayed from a CUDA graph it is 37 ms a token, the greedy output identical:
"go forward 10 m" 962 ms -> 285 ms. The prompt (prefill) is still run eagerly: it is most of what is left for short commands.

    decoder = GraphDecoder(model, eos_ids)
    token_ids = decoder.generate(input_ids)        # a list of new token ids, up to max_new, stops at an end-of-sequence id
    decoder.generate(...) returns None when this prompt cannot use the graph (too long): the caller falls back to generate()

The first call captures the graph (about 1 s: the service's warm-up takes it). Any failure in the capture marks the decoder broken
and returns None from then on, so that an optimisation never takes the service down. One decoder, one thread at a time (the caller's lock).
"""
import torch

MAX_NEW = 192             # a plan of 10 steps with long targets and coordinates is up to ~150 tokens (a cut answer would run as a shorter plan)
CACHE_LEN = 384          # prompt (system + at most 500 characters of text) + MAX_NEW, with room to spare: the cache is a few MB


def make_static_cache(model, length, device):
    from transformers import StaticCache
    tries = (dict(config=model.config, max_batch_size=1, max_cache_len=length, device=device, dtype=torch.bfloat16),
             dict(config=model.config, max_cache_len=length, device=device, dtype=torch.bfloat16),
             dict(config=model.config, max_batch_size=1, max_cache_len=length))
    last = None
    for kw in tries:                                   # the constructor's arguments changed between transformers versions
        try:
            return StaticCache(**kw)
        except TypeError as e:
            last = e
    raise last


class GraphDecoder:
    def __init__(self, model, eos_ids, device="cuda", max_new=MAX_NEW, cache_len=CACHE_LEN, log=lambda m: None):
        self.model, self.eos, self.dev = model, set(eos_ids), device
        self.max_new, self.cache_len, self.log = max_new, cache_len, log
        self.cache = None
        self.graph = None
        self.broken = False

    def _reset(self):
        if hasattr(self.cache, "reset"):
            self.cache.reset()
        else:
            for layer in self.cache.layers:
                layer.reset()

    def _capture(self, first_token, n):
        m, cache = self.model, self.cache
        s_tok = torch.zeros((1, 1), dtype=torch.long, device=self.dev)
        s_pos = torch.zeros((1,), dtype=torch.long, device=self.dev)

        def step():
            o = m(input_ids=s_tok, position_ids=s_pos.unsqueeze(0), cache_position=s_pos, past_key_values=cache, use_cache=True)
            return o.logits[:, -1].argmax(-1)

        s_tok.copy_(first_token.view(1, 1))
        s_pos.fill_(n)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):                  # cuBLAS handles etc. outside the capture; it rewrites the slot the real step rewrites
            for _ in range(2):
                step()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):                  # no other thread may touch the GPU meanwhile (see QwenServer's warm_after)
            out = step()
        self.graph, self.s_tok, self.s_pos, self.s_out = graph, s_tok, s_pos, out
        self.log("qwen decode step captured in a CUDA graph")

    def generate(self, input_ids):
        n = input_ids.shape[1]
        if self.broken or n + self.max_new > self.cache_len:
            return None
        try:
            return self._generate(input_ids, n)
        except Exception as e:                         # never take the service down for an optimisation
            self.broken = True
            self.log(f"qwen CUDA graph failed, decoding eagerly from now on: {type(e).__name__}: {str(e)[:160]}")
            return None

    def _generate(self, input_ids, n):
        if self.cache is None:
            self.cache = make_static_cache(self.model, self.cache_len, self.dev)
        self._reset()
        out = []
        with torch.no_grad():
            pos = torch.arange(n, device=self.dev)
            r = self.model(input_ids=input_ids, position_ids=pos.unsqueeze(0), cache_position=pos, past_key_values=self.cache, use_cache=True)
            nxt = r.logits[:, -1].argmax(-1)
            if self.graph is None:                     # capture on the first decode, once the cache buffers exist
                self._capture(nxt, n)
            for i in range(self.max_new):
                t = int(nxt)
                out.append(t)
                if t in self.eos:
                    break
                self.s_tok.copy_(nxt.view(1, 1))
                self.s_pos.fill_(n + i)
                self.graph.replay()
                nxt = self.s_out
        return out
