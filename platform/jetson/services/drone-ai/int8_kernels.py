"""CUDA kernels for the int8 weights of int8_loader.Int8Linear (per-output-channel scale, bf16 activations).

Why: `Int8Linear.weight` used to dequantise the whole matrix on every call (`q.to(bf16) * scale`: two elementwise passes
over a matrix that is then thrown away). On the Jetson that cost 5.3 ms for the 16 MiB fc1 of one text block, against 0.6 ms
for a bf16 matmul on the same shape, so a decoded token took 446 ms instead of 71 ms.

  gemv(x, q, scale, bias)   M <= SMALL_M tokens (decode, the prompt): y = (x @ q^T) * scale + bias, reading every int8
                            weight once, accumulating in fp32. Memory-bound, so it reads half the bytes of a bf16 matmul.
  dequant(q, scale, out)    M larger (the 730-token image prefill, the vision encoder): q * scale written to a reusable
                            bf16 buffer in one vectorised pass (bit-identical to `q.to(bf16) * scale`), then cuBLAS.

Compiled on first use with torch's cpp_extension (nvcc from /usr/local/cuda, cached in TORCH_EXTENSIONS_DIR); if that is not
possible `available()` is False and Int8Linear keeps its previous behaviour.
"""
import os

SMALL_M = 8          # measured on the Orin Nano: the gemv wins up to about 8 tokens, dequant + cuBLAS above

_CUDA = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>

typedef __nv_bfloat16 bf16;

// one warp per output row; MT tokens per pass; weights read as 16 int8 per lane and iteration
template <int MT>
__global__ void gemv_kernel(const bf16* __restrict__ x, const int8_t* __restrict__ q, const bf16* __restrict__ scale,
                            const bf16* __restrict__ bias, bf16* __restrict__ y, int M, int N, int K) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = blockIdx.x * 8 + warp;
  const int m0 = blockIdx.y * MT;
  if (n >= N) return;
  const int8_t* row = q + (size_t)n * K;
  float acc[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) acc[m] = 0.f;
  for (int k = lane * 16; k < K; k += 512) {
    const int4 raw = *reinterpret_cast<const int4*>(row + k);
    const int8_t* w8 = reinterpret_cast<const int8_t*>(&raw);
    float w[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) w[j] = (float)w8[j];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      if (m0 + m < M) {
        const bf16* xp = x + (size_t)(m0 + m) * K + k;
        const int4 xa = *reinterpret_cast<const int4*>(xp);
        const int4 xb = *reinterpret_cast<const int4*>(xp + 8);
        const bf16* pa = reinterpret_cast<const bf16*>(&xa);
        const bf16* pb = reinterpret_cast<const bf16*>(&xb);
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s = fmaf(w[j], __bfloat162float(pa[j]), s);
#pragma unroll
        for (int j = 0; j < 8; ++j) s = fmaf(w[8 + j], __bfloat162float(pb[j]), s);
        acc[m] += s;
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MT; ++m)
    for (int off = 16; off > 0; off >>= 1) acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], off);
  if (lane == 0) {
    const float sc = __bfloat162float(scale[n]);
    const float b = bias ? __bfloat162float(bias[n]) : 0.f;
#pragma unroll
    for (int m = 0; m < MT; ++m)
      if (m0 + m < M) y[(size_t)(m0 + m) * N + n] = __float2bfloat16(acc[m] * sc + b);
  }
}

__global__ void dequant_kernel(const int8_t* __restrict__ q, const bf16* __restrict__ scale, bf16* __restrict__ out,
                               long rows, long K) {
  const long chunks_per_row = K / 16;
  const long total = rows * chunks_per_row;
  for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) {
    const long r = i / chunks_per_row;
    const int4 raw = reinterpret_cast<const int4*>(q)[i];
    const int8_t* w8 = reinterpret_cast<const int8_t*>(&raw);
    const bf16 sc = scale[r];
    int4 o[2];
    bf16* po = reinterpret_cast<bf16*>(o);
#pragma unroll
    for (int j = 0; j < 16; ++j) po[j] = __hmul(__float2bfloat16((float)w8[j]), sc);   // bf16 multiply, as `q.to(bf16) * scale`
    reinterpret_cast<int4*>(out)[2 * i] = o[0];
    reinterpret_cast<int4*>(out)[2 * i + 1] = o[1];
  }
}

torch::Tensor gemv(torch::Tensor x, torch::Tensor q, torch::Tensor scale, torch::Tensor bias) {
  const int M = x.size(0), K = x.size(1), N = q.size(0);
  TORCH_CHECK(K % 16 == 0, "K must be a multiple of 16");
  auto y = torch::empty({M, N}, x.options());
  const bf16* bp = bias.numel() ? reinterpret_cast<const bf16*>(bias.data_ptr<at::BFloat16>()) : nullptr;
  auto stream = c10::cuda::getCurrentCUDAStream();
  dim3 block(256);
  constexpr int MT = 4;
  dim3 grid((N + 7) / 8, (M + MT - 1) / MT);
  gemv_kernel<MT><<<grid, block, 0, stream>>>(reinterpret_cast<const bf16*>(x.data_ptr<at::BFloat16>()), q.data_ptr<int8_t>(),
      reinterpret_cast<const bf16*>(scale.data_ptr<at::BFloat16>()), bp, reinterpret_cast<bf16*>(y.data_ptr<at::BFloat16>()), M, N, K);
  return y;
}

void dequant(torch::Tensor q, torch::Tensor scale, torch::Tensor out) {
  const long rows = q.size(0), K = q.size(1);
  TORCH_CHECK(K % 16 == 0 && out.numel() >= rows * K, "bad shapes");
  auto stream = c10::cuda::getCurrentCUDAStream();
  const long total = rows * (K / 16);
  const int blocks = (int)std::min<long>((total + 255) / 256, 4096);
  dequant_kernel<<<blocks, 256, 0, stream>>>(q.data_ptr<int8_t>(), reinterpret_cast<const bf16*>(scale.data_ptr<at::BFloat16>()),
      reinterpret_cast<bf16*>(out.data_ptr<at::BFloat16>()), rows, K);
}
"""

_CPP = """
torch::Tensor gemv(torch::Tensor x, torch::Tensor q, torch::Tensor scale, torch::Tensor bias);
void dequant(torch::Tensor q, torch::Tensor scale, torch::Tensor out);
"""

_ext = None
_failed = None


def _load():
    global _ext, _failed
    if _ext is not None or _failed is not None:
        return
    try:
        os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.7")
        os.environ.setdefault("TORCH_EXTENSIONS_DIR", os.path.expanduser("~/.cache/torch_extensions_int8"))
        from torch.utils.cpp_extension import load_inline
        _ext = load_inline("ducale_int8", cpp_sources=_CPP, cuda_sources=_CUDA, functions=["gemv", "dequant"],
                           extra_cuda_cflags=["-O3", "--use_fast_math"], verbose=False)
    except Exception as e:                      # no nvcc, no ninja, wrong GPU...: the caller falls back
        _failed = f"{type(e).__name__}: {str(e)[:200]}"


def available():
    _load()
    return _ext is not None


def why_not():
    return _failed


def gemv(x, q, scale, bias):
    """x [M, K] bf16 contiguous, q [N, K] int8, scale [N] bf16, bias [N] bf16 or an empty tensor -> [M, N] bf16"""
    return _ext.gemv(x, q, scale, bias)


def dequant(q, scale, out):
    """writes q * scale (bf16) into the first N*K elements of `out`"""
    _ext.dequant(q, scale, out)
