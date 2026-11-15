# moondream2 on TensorRT

Goal: run the VLM (moondream2, `vikhyatk/moondream2` revision `6b714b26`) on TensorRT instead of PyTorch/CUDA on the
Jetson, **without quantisation** (bf16 weights, as in the checkpoint), and measure VRAM and inference time of both.
Code: `platform/jetson/services/drone-ai/trt/` (deployed to `/home/nano/drone-ai/trt/` by `scripts/deploy.sh trt`).

## How it is built

```
thor (RTX 4090)                                    Jetson (TensorRT 10.3, sm_87)
  export_onnx.py  torch -> ONNX (bf16)   ──scp──►  build_engines.py  ONNX -> vision.plan, text.plan
  compare_e2e.py  torch vs TensorRT                runtime.attach(model, plans)  swaps the model's three hooks
```

- Two engines: the **vision encoder** (`[N,3,378,378]` crops -> `[N,729,1152]`, N = 1..13) and the **text step**
  (24 decoder blocks over T new tokens; one engine with two optimisation profiles: T=1 decode, T=2..1024 prefill, so the
  weights exist once). The embedding lookup, `lm_head`, the vision projection, the box/point heads, sampling and the
  tokenizer stay in PyTorch (tiny, and then exactly the model's own code).
- `runtime.attach` replaces `_vis_enc`, `_prefill` and `_decode_one_tok`, the hooks the model already has for
  `torch.compile`. `encode_image`, `query`, `caption`, `detect`, `point` and `EncodedImage` work unchanged.
- The KV cache stays in the model's buffers (views of one tensor). The text engine reads the cache (positions < pos)
  and the keys/values of the new tokens separately (two matmuls, one softmax) and returns the new keys/values, which the
  host writes with one `index_copy_`. Concatenating them in the graph would copy 400 MB per token.
- **Strongly typed** networks: the engine uses exactly the dtypes of the ONNX graph, TensorRT never picks a lower precision.
- Numerics: PyTorch's kernels compute attention scores, softmax, layer norm and gelu in fp32 internally and round to bf16.
  A plain bf16 graph rounds after every elementary operation and was 3x further from the fp32 truth than PyTorch; with those
  four operations written out in fp32 (`modules.Num`) the engine is as close to the fp32 truth as PyTorch is (vision:
  0.022 / 0.049 / 0.021 / 0.027 vs PyTorch 0.0235 / 0.054 / 0.021 / 0.028 relative error on four images).
- Engines are specific to the GPU and the TensorRT version: build them on the machine that runs them.

## Is the output the same?

Not bit for bit, and it cannot be: a different kernel changes the last bit of some bf16 values, which flips a token when two
candidates are almost tied. Measured on thor (RTX 4090), greedy decoding (`temperature=0`; the server's default is
`temperature=0.5, top_p=0.3`, so the server's own output is not reproducible), 5 images x (5 questions + caption), with the
decoder following the PyTorch token path (teacher forcing) so one flip does not hide the rest:

| candidate vs torch default | identical strings | top-1 flips | largest top-5 logit gap |
|---|---|---|---|
| torch with another SDPA kernel (control) | 23/30 | 13/787 tokens (1.65 %) | 1.00 |
| TensorRT (bf16) | 21/30 | 13/787 tokens (1.65 %) | 0.88 |

TensorRT disagrees with PyTorch exactly as much as PyTorch disagrees with itself when only its attention kernel changes.
Short answers ("is it day or night?", counts, colours, boxes) are identical; long free-form answers (captions) diverge at a
near-tie and then take another, equally valid path. `python compare_e2e.py PLAN_DIR|--control IMAGE...` reproduces this.
