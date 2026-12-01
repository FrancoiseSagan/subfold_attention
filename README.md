# SubFold-FP4 SM120 Kernel

Blackwell (`sm_120a`) NVFP4 fused attention extension implementing **SubFold-FP4** for `head_dim = 128` (`BF16` I/O, `Q: [B, H, N_q, 128]`, `K, V: [B, H, N_k, 128]`, with native `N_q != N_k` support).

## Features

- **Channel-axis subspace folding**: Joint value-weighted covariance basis (`W_QK` with DCT-96 / FWHT-32, plus on-demand `W_V` when value token-norm outliers exceed the threshold), Global-K / Global-QK smoothing, zero-write Block-128 V centering, and Dual-NVFP4 `192`-dim QK / `160`- or `128`-dim transposed V packing.
- **Sequence-axis peak peeling & SM120 execution**: Persistent TMA warp-specialized NVFP4 (`m16n8k64`) attention kernel with single-pass online margin peak peeling, packed FP16x2 `ex2.approx.f16x2` softmax, native asymmetric sequence lengths (`N_q != N_k`, both `N_q < N_k` and `N_q > N_k`), and Programmatic Dependent Launch (PDL) overlap across pre-packing and attention.

## Directory Layout

```text
subfold_kernel/
├── build.py                    # JIT build script for _subfold_sm120_ext (sm_120a)
├── subfold_fp4/
│   ├── __init__.py             # Public exports
│   ├── _ext.py                 # Lazy CUDA extension loader
│   ├── basis.py                # SubFoldBasisCache & subspace basis estimation
│   └── attention.py            # subfold_fp4_attention() end-to-end API
├── csrc/
│   ├── nvfp4_ptx.cuh           # SM120 NVFP4 MMA, TMA, mbarrier, and PDL PTX primitives
│   ├── subfold_kernels.cuh     # Internal C++ launcher declarations
│   ├── subfold_stats.cu        # Global scales, channel means, smoothing stats, Block-128 centering
│   ├── subfold_rotate.cu       # BF16 TensorCore 128x128 rotation GEMM + fused stats
│   ├── subfold_pack.cu         # Dual-NVFP4 192-dim QK & transposed V packing kernels
│   ├── subfold_basis.cu        # Subsampling, Cholesky/Householder QR, ortho-complement, subspace iter
│   ├── subfold_attn_sm120.cu   # Warp-specialized SM120 NVFP4 attention kernel
│   └── bindings.cpp            # PyTorch / pybind11 bindings and L2-resident prepack pipeline
├── test_correctness.py         # PTX MMA, packing, symmetric & asymmetric (N_q != N_k) SNR verification
└── bench_sm120.py              # Kernel-only and end-to-end latency benchmarks
```

## Requirements

- NVIDIA Blackwell GPU (`sm_120a`, e.g., RTX PRO 6000 Blackwell / RTX 5090)
- CUDA Toolkit 12.8+ / 13.x and PyTorch with CUDA support

## Build & Usage

Build the extension ahead of time (it is also compiled lazily on first import):

```bash
python build.py
```

Basic Python usage:

```python
import torch
from subfold_fp4 import SubFoldBasisCache, subfold_fp4_attention

# Supports both N_q == N_k and N_q != N_k (returns [B, H, N_q, 128])
Q = torch.randn(1, 16, 4096, 128, device="cuda", dtype=torch.bfloat16)
K = torch.randn(1, 16, 4096, 128, device="cuda", dtype=torch.bfloat16)
V = torch.randn(1, 16, 4096, 128, device="cuda", dtype=torch.bfloat16)

cache = SubFoldBasisCache()
# Refresh orthogonal subspace basis (e.g., every K denoising steps)
O = subfold_fp4_attention(Q, K, V, cache=cache, update_cache=True)
# Reuse cached basis on subsequent steps
O = subfold_fp4_attention(Q, K, V, cache=cache, update_cache=False)
```

## Verification & Benchmark

```bash
python test_correctness.py
python bench_sm120.py
```
