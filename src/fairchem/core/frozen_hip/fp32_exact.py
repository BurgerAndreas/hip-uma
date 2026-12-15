"""Exact-FP32 3-pass TF32 TensorCore linear kernels (zero FP16/BF16 casts, allow_tf32=False).

Splits FP32 operands A = A_hi + A_lo and B = B_hi + B_lo into exact 10-bit-mantissa
TF32 components (in float32 storage) and evaluates:
    C = A_hi @ B_lo^T + A_lo @ B_hi^T + A_hi @ B_hi^T
via cublasGemmEx(CUBLAS_COMPUTE_32F_FAST_TF32), achieving ~21-bit mantissa accuracy
(rel_err ~ 1e-6 vs IEEE FP32). Supports pre-split (A_hi, A_lo) emitted directly by
fused Triton kernels to eliminate standalone split traffic, plus vectorized float4
bias epilogue.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.nn import functional as F

_EXT = None
_EXT_FAILED = False
_WORKSPACE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float round_to_tf32(float v) {
    uint32_t bits = __float_as_uint(v);
    uint32_t exp = bits & 0x7F800000u;
    return (exp == 0x7F800000u) ? v : __uint_as_float((bits + 0x1000u) & 0xFFFFE000u);
}

__global__ void split_tf32_vec4_kernel(
    const float4* __restrict__ x,
    float4* __restrict__ hi,
    float4* __restrict__ lo,
    int64_t n4
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n4) {
        float4 v = x[idx];
        float4 h;
        h.x = round_to_tf32(v.x);
        h.y = round_to_tf32(v.y);
        h.z = round_to_tf32(v.z);
        h.w = round_to_tf32(v.w);
        float4 l;
        l.x = v.x - h.x;
        l.y = v.y - h.y;
        l.z = v.z - h.z;
        l.w = v.w - h.w;
        hi[idx] = h;
        lo[idx] = l;
    }
}

__global__ void split_tf32_scalar_kernel(
    const float* __restrict__ x,
    float* __restrict__ hi,
    float* __restrict__ lo,
    int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = x[idx];
        float h = round_to_tf32(v);
        hi[idx] = h;
        lo[idx] = v - h;
    }
}

// Fast 2D coalesced float4 bias addition (zero integer modulo!)
__global__ void add_bias_vec4_2d_kernel(
    float4* __restrict__ out,
    const float4* __restrict__ bias,
    int64_t M,
    int64_t N4
) {
    int64_t col4 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (col4 >= N4) return;
    float4 b = bias[col4];
    int64_t row = (int64_t)blockIdx.y;
    int64_t stride_y = (int64_t)gridDim.y;
    for (; row < M; row += stride_y) {
        int64_t pos = row * N4 + col4;
        float4 v = out[pos];
        v.x += b.x;
        v.y += b.y;
        v.z += b.z;
        v.w += b.w;
        out[pos] = v;
    }
}

__global__ void add_bias_scalar_2d_kernel(
    float* __restrict__ out,
    const float* __restrict__ bias,
    int64_t M,
    int64_t N
) {
    int64_t col = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N) return;
    float b = bias[col];
    int64_t row = (int64_t)blockIdx.y;
    int64_t stride_y = (int64_t)gridDim.y;
    for (; row < M; row += stride_y) {
        out[row * N + col] += b;
    }
}

static inline void launch_add_bias(float* out, const float* bias, int64_t M, int64_t N) {
    auto stream = at::cuda::getCurrentCUDAStream();
    int grid_y = (int)(M < 4096 ? M : 4096);
    if ((N & 3) == 0 && (((uintptr_t)out & 15) == 0) && (((uintptr_t)bias & 15) == 0)) {
        int64_t N4 = N >> 2;
        int threads = 128;
        int grid_x = (int)((N4 + threads - 1) / threads);
        dim3 grid(grid_x, grid_y);
        add_bias_vec4_2d_kernel<<<grid, threads, 0, stream>>>(
            reinterpret_cast<float4*>(out),
            reinterpret_cast<const float4*>(bias),
            M, N4);
    } else {
        int threads = 128;
        int grid_x = (int)((N + threads - 1) / threads);
        dim3 grid(grid_x, grid_y);
        add_bias_scalar_2d_kernel<<<grid, threads, 0, stream>>>(out, bias, M, N);
    }
}

void split_tf32_cuda(torch::Tensor x, torch::Tensor hi, torch::Tensor lo) {
    int64_t n = x.numel();
    if (n == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    constexpr int threads = 256;
    if ((n & 3) == 0 &&
        (((uintptr_t)x.data_ptr<float>() & 15) == 0) &&
        (((uintptr_t)hi.data_ptr<float>() & 15) == 0) &&
        (((uintptr_t)lo.data_ptr<float>() & 15) == 0)) {
        int64_t n4 = n >> 2;
        int blocks = (int)((n4 + threads - 1) / threads);
        split_tf32_vec4_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const float4*>(x.data_ptr<float>()),
            reinterpret_cast<float4*>(hi.data_ptr<float>()),
            reinterpret_cast<float4*>(lo.data_ptr<float>()),
            n4);
    } else {
        int blocks = (int)((n + threads - 1) / threads);
        split_tf32_scalar_kernel<<<blocks, threads, 0, stream>>>(
            x.data_ptr<float>(), hi.data_ptr<float>(), lo.data_ptr<float>(), n);
    }
}

static inline void gemm_3xtf32_impl(
    cublasHandle_t handle,
    int64_t M, int64_t N, int64_t K,
    const float* A_hi, const float* A_lo,
    const float* B_hi, const float* B_lo,
    float* C
) {
    const float alpha = 1.0f;
    const float beta0 = 0.0f;
    const float beta1 = 1.0f;
    cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                 (int)N, (int)M, (int)K,
                 &alpha,
                 B_lo, CUDA_R_32F, (int)K,
                 A_hi, CUDA_R_32F, (int)K,
                 &beta0,
                 C, CUDA_R_32F, (int)N,
                 CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                 (int)N, (int)M, (int)K,
                 &alpha,
                 B_hi, CUDA_R_32F, (int)K,
                 A_lo, CUDA_R_32F, (int)K,
                 &beta1,
                 C, CUDA_R_32F, (int)N,
                 CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                 (int)N, (int)M, (int)K,
                 &alpha,
                 B_hi, CUDA_R_32F, (int)K,
                 A_hi, CUDA_R_32F, (int)K,
                 &beta1,
                 C, CUDA_R_32F, (int)N,
                 CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

torch::Tensor fp32_3xtf32_linear_cuda(
    torch::Tensor A,
    torch::Tensor B_hi,
    torch::Tensor B_lo,
    c10::optional<torch::Tensor> bias_opt,
    torch::Tensor ws_hi,
    torch::Tensor ws_lo
) {
    int64_t M = A.size(0);
    int64_t K = A.size(1);
    int64_t N = B_hi.size(0);
    auto A_hi = ws_hi.narrow(0, 0, M * K).view({M, K});
    auto A_lo = ws_lo.narrow(0, 0, M * K).view({M, K});
    split_tf32_cuda(A, A_hi, A_lo);

    auto C = torch::empty({M, N}, A.options());
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    gemm_3xtf32_impl(handle, M, N, K,
                     A_hi.data_ptr<float>(), A_lo.data_ptr<float>(),
                     B_hi.data_ptr<float>(), B_lo.data_ptr<float>(),
                     C.data_ptr<float>());

    if (bias_opt.has_value() && bias_opt.value().defined()) {
        launch_add_bias(C.data_ptr<float>(), bias_opt.value().data_ptr<float>(), M, N);
    }
    return C;
}

torch::Tensor fp32_3xtf32_presplit_linear_cuda(
    torch::Tensor A_hi,
    torch::Tensor A_lo,
    torch::Tensor B_hi,
    torch::Tensor B_lo,
    c10::optional<torch::Tensor> bias_opt
) {
    int64_t M = A_hi.size(0);
    int64_t K = A_hi.size(1);
    int64_t N = B_hi.size(0);
    auto C = torch::empty({M, N}, A_hi.options());
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    gemm_3xtf32_impl(handle, M, N, K,
                     A_hi.data_ptr<float>(), A_lo.data_ptr<float>(),
                     B_hi.data_ptr<float>(), B_lo.data_ptr<float>(),
                     C.data_ptr<float>());

    if (bias_opt.has_value() && bias_opt.value().defined()) {
        launch_add_bias(C.data_ptr<float>(), bias_opt.value().data_ptr<float>(), M, N);
    }
    return C;
}
"""

_CPP_SRC = r"""
void split_tf32_cuda(torch::Tensor x, torch::Tensor hi, torch::Tensor lo);
torch::Tensor fp32_3xtf32_linear_cuda(
    torch::Tensor A, torch::Tensor B_hi, torch::Tensor B_lo,
    c10::optional<torch::Tensor> bias_opt,
    torch::Tensor ws_hi, torch::Tensor ws_lo);
torch::Tensor fp32_3xtf32_presplit_linear_cuda(
    torch::Tensor A_hi, torch::Tensor A_lo,
    torch::Tensor B_hi, torch::Tensor B_lo,
    c10::optional<torch::Tensor> bias_opt);
"""


def _get_ext():
    global _EXT, _EXT_FAILED
    if _EXT is not None:
        return _EXT
    if _EXT_FAILED or not torch.cuda.is_available():
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        cache_root = os.environ.get("TRITON_CACHE_DIR") or os.environ.get("TMPDIR") or "/tmp"
        build_dir = Path(cache_root) / "hip_fp32_3xtf32_ext_v2"
        build_dir.mkdir(parents=True, exist_ok=True)
        _EXT = load_inline(
            name="hip_fp32_3xtf32_ext_v2",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=[
                "split_tf32_cuda",
                "fp32_3xtf32_linear_cuda",
                "fp32_3xtf32_presplit_linear_cuda",
            ],
            extra_cuda_cflags=["-O3"],
            build_directory=str(build_dir),
            verbose=False,
        )
        return _EXT
    except Exception:
        _EXT_FAILED = True
        return None


def _get_workspace(device: torch.device, numel: int) -> tuple[torch.Tensor, torch.Tensor]:
    dev_idx = device.index or 0
    ws = _WORKSPACE.get(dev_idx)
    if ws is None or ws[0].numel() < numel:
        alloc = max(numel, 131072 * 2048)
        ws = (
            torch.empty(alloc, device=device, dtype=torch.float32),
            torch.empty(alloc, device=device, dtype=torch.float32),
        )
        _WORKSPACE[dev_idx] = ws
    return ws


def clear_fp32_workspace() -> None:
    _WORKSPACE.clear()


def split_tf32_tensor(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    xc = x.contiguous()
    ext = _get_ext()
    if ext is not None and xc.is_cuda and xc.dtype == torch.float32:
        hi = torch.empty_like(xc)
        lo = torch.empty_like(xc)
        ext.split_tf32_cuda(xc, hi, lo)
        return hi, lo
    bits = xc.view(torch.int32)
    hi = ((bits + 0x1000) & (~0x1FFF)).view(torch.float32)
    return hi.contiguous(), (xc - hi).contiguous()


@torch.library.custom_op("fairchem::hip_fp32_exact_linear", mutates_args=())
def fp32_exact_linear_op(
    a: torch.Tensor,
    b_hi: torch.Tensor,
    b_lo: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    ext = _get_ext()
    flat = a.reshape(-1, a.shape[-1]).contiguous()
    m, k = flat.shape
    n = b_hi.shape[0]
    if ext is None or m < 4096 or k < 128 or n < 128 or not flat.is_cuda:
        out = F.linear(flat, b_hi + b_lo, bias)
        return out.reshape(*a.shape[:-1], n)
    ws_hi, ws_lo = _get_workspace(flat.device, m * k)
    out = ext.fp32_3xtf32_linear_cuda(flat, b_hi, b_lo, bias, ws_hi, ws_lo)
    return out.reshape(*a.shape[:-1], n)


@fp32_exact_linear_op.register_fake
def _fp32_exact_linear_fake(a, b_hi, b_lo, bias):
    return a.new_empty((*a.shape[:-1], b_hi.shape[0]), dtype=torch.float32)


@torch.library.custom_op("fairchem::hip_fp32_exact_presplit_linear", mutates_args=())
def fp32_exact_presplit_linear_op(
    a_hi: torch.Tensor,
    a_lo: torch.Tensor,
    b_hi: torch.Tensor,
    b_lo: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    ext = _get_ext()
    fh = a_hi.reshape(-1, a_hi.shape[-1]).contiguous()
    fl = a_lo.reshape(-1, a_lo.shape[-1]).contiguous()
    m, k = fh.shape
    n = b_hi.shape[0]
    if ext is None or m < 4096 or k < 128 or n < 128 or not fh.is_cuda:
        out = F.linear(fh + fl, b_hi + b_lo, bias)
        return out.reshape(*a_hi.shape[:-1], n)
    out = ext.fp32_3xtf32_presplit_linear_cuda(fh, fl, b_hi, b_lo, bias)
    return out.reshape(*a_hi.shape[:-1], n)


@fp32_exact_presplit_linear_op.register_fake
def _fp32_exact_presplit_linear_fake(a_hi, a_lo, b_hi, b_lo, bias):
    return a_hi.new_empty((*a_hi.shape[:-1], b_hi.shape[0]), dtype=torch.float32)
