"""Pure-tensor wrappers around moondream2's vision encoder and text decoder, written so that torch.onnx.export gives
a graph TensorRT can run, with the SAME arithmetic as the PyTorch model (bf16 weights, bf16 activations, fp32 attention
scores and softmax like PyTorch's SDPA kernels).

Nothing here is quantised or approximated. Two differences of form, neither of value:

* the text step does not write the KV cache. It reads the model's cache buffers (positions < pos) and the keys/values
  of the T new tokens separately (two matmuls whose scores are concatenated before one softmax), and returns the new
  keys/values; the host copies them into the cache. Concatenating cache and new keys inside the graph would copy the
  whole cache (400 MB) at every token.
* the lm_head, the embedding lookup and the vision projection stay in PyTorch (they are tiny and already exact).

`MoondreamModel` is the object from the model's own code (HfMoondream.model).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def create_patches(x, p):
    """vision.create_patches: [B, C, H, W] -> [B, (H/p)*(W/p), C*p*p]."""
    b, c, h, w = x.shape
    x = x.reshape(b, c, h // p, p, w // p, p).permute(0, 2, 4, 1, 3, 5)
    return x.reshape(b, (h // p) * (w // p), c * p * p)


class Num:
    """Which operations are made to compute in fp32 inside the graph (PyTorch's eager kernels do all of these in fp32
    internally and round the result to bf16; a bf16 graph would round after every elementary op). Names: scores
    (attention scores + softmax), norm (layer norm), gelu."""

    def __init__(self, spec="scores,norm,gelu"):
        self.spec = {x for x in spec.split(",") if x}
        bad = self.spec - {"scores", "norm", "gelu"}
        if bad:
            raise ValueError(f"unknown numerics {bad}")

    def __contains__(self, name):
        return name in self.spec

    def norm(self, x, ln):
        if "norm" in self:
            return F.layer_norm(x.float(), ln.bias.shape, ln.weight.float(), ln.bias.float()).to(x.dtype)
        return F.layer_norm(x, ln.bias.shape, ln.weight, ln.bias)

    def gelu(self, x):
        if "gelu" in self:
            return F.gelu(x.float(), approximate="tanh").to(x.dtype)
        return F.gelu(x, approximate="tanh")


class VisionEncoder(nn.Module):
    """[N, 3, 378, 378] bf16 (normalised crops) -> [N, 729, 1152] bf16. Same computation as `MoondreamModel._vis_enc`
    (vision.vision_encoder), the attention written out so that its numerics can be chosen."""

    def __init__(self, model, num=None):
        super().__init__()
        self.vision = model.vision
        self.cfg = model.config.vision
        self.num = num or Num()

    def _attn(self, x, w):
        n, l, c = x.shape
        h = self.cfg.enc_n_heads
        d = c // h
        q, k, v = [t.view(n, l, h, d).transpose(1, 2) for t in w.qkv(x).chunk(3, dim=-1)]
        if "scores" in self.num:
            s = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (d ** -0.5)
            p = torch.softmax(s, dim=-1).to(x.dtype)
        else:
            p = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * (d ** -0.5), dim=-1)
        return w.proj(torch.matmul(p, v).transpose(1, 2).reshape(n, l, c))

    def forward(self, crops):
        v, num = self.vision, self.num
        x = v.patch_emb(create_patches(crops, self.cfg.enc_patch_size)) + v.pos_emb
        for b in v.blocks:
            x = x + self._attn(num.norm(x, b.ln1), b.attn)
            x = x + b.mlp.fc2(num.gelu(b.mlp.fc1(num.norm(x, b.ln2))))
        return num.norm(x, v.post_ln)


def _rotary(x, cos, sin, rot_dim=32):
    """Same as rope.apply_rotary_emb (interleave=False): the first `rot_dim` channels rotated in fp32, the rest passed."""
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    half = rot_dim // 2
    xr, xi = x_rot[..., :half], x_rot[..., half:]
    out_r = xr * cos - xi * sin           # bf16 * fp32 -> fp32, as in torch
    out_i = xr * sin + xi * cos
    out = torch.stack((out_r, out_i), dim=-1).flatten(-2)
    return torch.cat([out.to(x.dtype), x_pass], dim=-1)


class TextStep(nn.Module):
    """One pass of the 24 text blocks over T new tokens (T=1: a decode step, T>1: a prefill).

    inputs : x        [1, T, 2048] bf16   embeddings of the new tokens
             pos_ids  [T] int64           their positions (pos .. pos+T-1)
             mask     [1, 1, T, 2048] bool  the model's attention mask rows for those positions
             k0..k23, v0..v23 [1, 32, 2048, 64] bf16   the KV cache buffers (only positions < pos are read)
    outputs: hidden   [1, T, 2048] bf16
             present  [24, 2, 1, 32, T, 64] bf16   new keys (index 0) and values (index 1) of every layer
    """

    def __init__(self, model, num=None):
        super().__init__()
        self.text = model.text
        self.cfg = model.config.text
        self.num = num or Num()
        self.fp32_scores = "scores" in self.num
        self.n_ctx = self.cfg.max_context

    def forward(self, x, pos_ids, mask, *cache):
        cfg, w = self.cfg, self.text
        n_layers, H, D = cfg.n_layers, cfg.n_heads, cfg.dim // cfg.n_heads
        T = x.shape[1]
        assert cfg.n_kv_heads == H and len(cache) == 2 * n_layers

        # attention mask over [cache positions | the T new positions]
        ar = torch.arange(self.n_ctx, device=x.device)
        mask_cache = mask & (ar < pos_ids[0]).view(1, 1, 1, self.n_ctx)
        idx = pos_ids.view(1, 1, 1, T).expand(1, 1, T, T)
        mask_new = torch.gather(mask, 3, idx)
        full_mask = torch.cat([mask_cache, mask_new], dim=-1)

        freqs = w.freqs_cis                                   # [max_context, 16, 2] fp32
        cos = freqs[..., 0][pos_ids, :].unsqueeze(0).unsqueeze(0)
        sin = freqs[..., 1][pos_ids, :].unsqueeze(0).unsqueeze(0)

        presents = []
        for i, block in enumerate(w.blocks):
            ck, cv = cache[i], cache[n_layers + i]
            l_in = self.num.norm(x, block.ln)

            qkv = block.attn.qkv(l_in)
            q, k, v = qkv.split([cfg.dim, cfg.dim, cfg.dim], dim=-1)
            q = q.view(1, T, H, D).transpose(1, 2)
            k = k.view(1, T, H, D).transpose(1, 2)
            v = v.view(1, T, H, D).transpose(1, 2)
            q = _rotary(q, cos, sin)
            k = _rotary(k, cos, sin)
            presents.append(torch.stack([k, v], dim=0))

            if self.fp32_scores:
                qf = q.float()
                sc = torch.matmul(qf, ck.float().transpose(-1, -2))
                sn = torch.matmul(qf, k.float().transpose(-1, -2))
            else:
                sc = torch.matmul(q, ck.transpose(-1, -2))
                sn = torch.matmul(q, k.transpose(-1, -2))
            s = torch.cat([sc, sn], dim=-1) * (1.0 / math.sqrt(D))
            s = torch.where(full_mask, s, torch.full_like(s, float("-inf")))
            p = torch.softmax(s.float(), dim=-1).to(x.dtype)
            attn = torch.matmul(p[..., : self.n_ctx], cv) + torch.matmul(p[..., self.n_ctx:], v)
            attn = attn.transpose(1, 2).reshape(1, T, cfg.dim)
            attn = block.attn.proj(attn)

            mlp = block.mlp.fc2(self.num.gelu(block.mlp.fc1(l_in)))
            x = x + attn + mlp
        return x, torch.stack(presents, dim=0)
