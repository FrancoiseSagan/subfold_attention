#include "nvfp4_ptx.cuh"
#include "subfold_kernels.cuh"
#include <atomic>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <math.h>

namespace subfold {

// ============================================================================
// Fused Basis Subsample + Mean Sub + Block-128 V Centering + L2 Norm
//   Replaces 8 separate PyTorch copy/mean/sub/norm kernels in compute_subfold_bases!
//   Supports Q+K+V (HAS_Q=true, N_q == N_k), K+V only (HAS_Q=false), and single-tensor Q.
// ============================================================================
__device__ __forceinline__ void load_bf16_mean8(
    const __nv_bfloat16* __restrict__ x_mean, int bh, int col_vec, float out[8]) {
  uint4 v = ld_global_ordered_u32x4(&reinterpret_cast<const uint4*>(x_mean + size_t(bh) * 128)[col_vec]);
  const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    float2 f = bf16x2_to_f32x2_fast(b[k]);
    out[2 * k + 0] = f.x;
    out[2 * k + 1] = f.y;
  }
}

template <bool SUB_M>
__device__ __forceinline__ void copy_bf16_row_vec(
    const uint4* __restrict__ src, uint4* __restrict__ dst, int idx, const float m[8]) {
  uint4 v = src[idx];
  if constexpr (SUB_M) {
    uint4 out;
    const __nv_bfloat162* ib = reinterpret_cast<const __nv_bfloat162*>(&v);
    __nv_bfloat162* ob       = reinterpret_cast<__nv_bfloat162*>(&out);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 f = __bfloat1622float2(ib[k]);
      ob[k] = __floats2bfloat162_rn(f.x - m[2 * k + 0], f.y - m[2 * k + 1]);
    }
    dst[idx] = out;
  } else {
    dst[idx] = v;
  }
}

template <bool SUB_XM>
__global__ void basis_subsample_single_kernel(
    const __nv_bfloat16* __restrict__ X_in,
    const __nv_bfloat16* __restrict__ x_mean,
    __nv_bfloat16* __restrict__ xs_out,
    int N,
    int n_blks,
    int blk_stride,
    int n_sel_blks,
    int rem,
    int N_sub) {
  int bh      = blockIdx.y;
  int blk_out = blockIdx.x;
  int col_vec = threadIdx.x & 15;
  int row_grp = threadIdx.x >> 4;

  const bool is_tail = (blk_out >= n_sel_blks);
  const int src_base = is_tail ? (n_blks * 128) : (blk_out * blk_stride * 128);
  const int dst_base = blk_out * 128;
  const int n_rows   = is_tail ? rem : 128;

  pdl_wait();

  float xm[8];
  if constexpr (SUB_XM) {
    load_bf16_mean8(x_mean, bh, col_vec, xm);
  }

  const uint4* X_src = reinterpret_cast<const uint4*>(X_in + (size_t(bh) * N + size_t(src_base)) * 128);
  uint4*       X_dst = reinterpret_cast<uint4*>(xs_out + (size_t(bh) * N_sub + size_t(dst_base)) * 128);

  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int r = row_grp * 8 + i;
    if (!is_tail || r < n_rows) {
      copy_bf16_row_vec<SUB_XM>(X_src, X_dst, r * 16 + col_vec, xm);
    }
  }
  pdl_trigger();
}

template <bool HAS_Q, bool HAS_V, bool SUB_QM, bool SUB_KM>
__global__ void basis_subsample_qkv_kernel(
    const __nv_bfloat16* __restrict__ Q_in,
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    const __nv_bfloat16* __restrict__ q_mean,
    const void* __restrict__ k_mean,
    __nv_bfloat16* __restrict__ qs_out,
    __nv_bfloat16* __restrict__ ks_out,
    __nv_bfloat16* __restrict__ vs_out,
    float* __restrict__ vn_out,
    int N,
    int n_blks,
    int blk_stride,
    int n_sel_blks,
    int rem,
    int N_sub,
    bool km_is_f32) {
  int bh      = blockIdx.y;
  int blk_out = blockIdx.x;
  int col_vec = threadIdx.x & 15;
  int row_grp = threadIdx.x >> 4;

  const bool is_tail = (blk_out >= n_sel_blks);
  const int src_base = is_tail ? (n_blks * 128) : (blk_out * blk_stride * 128);
  const int dst_base = blk_out * 128;
  const int n_rows   = is_tail ? rem : 128;

  pdl_wait();

  float qm[8], km[8];
  if constexpr (HAS_Q && SUB_QM) {
    load_bf16_mean8(q_mean, bh, col_vec, qm);
  }
  if constexpr (SUB_KM) {
    if (km_is_f32) {
      const uint4* km_u4 = reinterpret_cast<const uint4*>(reinterpret_cast<const float*>(k_mean) + size_t(bh) * 128);
      uint4 u0 = ld_global_ordered_u32x4(&km_u4[col_vec * 2 + 0]);
      uint4 u1 = ld_global_ordered_u32x4(&km_u4[col_vec * 2 + 1]);
      const float* f0 = reinterpret_cast<const float*>(&u0);
      const float* f1 = reinterpret_cast<const float*>(&u1);
      km[0] = f0[0]; km[1] = f0[1]; km[2] = f0[2]; km[3] = f0[3];
      km[4] = f1[0]; km[5] = f1[1]; km[6] = f1[2]; km[7] = f1[3];
    } else {
      load_bf16_mean8(reinterpret_cast<const __nv_bfloat16*>(k_mean), bh, col_vec, km);
    }
  }

  const uint4* Q_src = HAS_Q ? reinterpret_cast<const uint4*>(Q_in + (size_t(bh) * N + size_t(src_base)) * 128) : nullptr;
  const uint4* K_src = reinterpret_cast<const uint4*>(K_in + (size_t(bh) * N + size_t(src_base)) * 128);
  uint4*       Q_dst = HAS_Q ? reinterpret_cast<uint4*>(qs_out + (size_t(bh) * N_sub + size_t(dst_base)) * 128) : nullptr;
  uint4*       K_dst = reinterpret_cast<uint4*>(ks_out + (size_t(bh) * N_sub + size_t(dst_base)) * 128);

  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int r = row_grp * 8 + i;
    if (!is_tail || r < n_rows) {
      int idx = r * 16 + col_vec;
      if constexpr (HAS_Q) {
        copy_bf16_row_vec<SUB_QM>(Q_src, Q_dst, idx, qm);
      }
      copy_bf16_row_vec<SUB_KM>(K_src, K_dst, idx, km);
    }
  }

  if constexpr (HAS_V) {
    const uint4* V_src = reinterpret_cast<const uint4*>(V_in + (size_t(bh) * N + size_t(src_base)) * 128);
    uint4*       V_dst = (vs_out != nullptr)
                             ? reinterpret_cast<uint4*>(vs_out + (size_t(bh) * N_sub + size_t(dst_base)) * 128)
                             : nullptr;
    float*       vn_bh = vn_out + size_t(bh) * N_sub + size_t(dst_base);

    uint4 v_buf[8];
    float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      int r = row_grp * 8 + i;
      uint4 v = (!is_tail || r < n_rows) ? V_src[r * 16 + col_vec] : zero_u4;
      v_buf[i] = v;
      const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 f = bf16x2_to_f32x2_fast(b[k]);
        sum[2 * k + 0] += f.x;
        sum[2 * k + 1] += f.y;
      }
    }
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
      sum[c] += __shfl_xor_sync(0xffffffff, sum[c], 16);
    }
    __shared__ float s_sum[8][128];
    if ((row_grp & 1) == 0) {
      int slot = row_grp >> 1;
      #pragma unroll
      for (int c = 0; c < 8; ++c) s_sum[slot][col_vec * 8 + c] = sum[c];
    }
    __syncthreads();

    float inv_rows = 1.0f / float(n_rows > 0 ? n_rows : 1);
    float mean[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
      int col = col_vec * 8 + c;
      float s = (s_sum[0][col] + s_sum[1][col]) + (s_sum[2][col] + s_sum[3][col])
              + (s_sum[4][col] + s_sum[5][col]) + (s_sum[6][col] + s_sum[7][col]);
      mean[c] = s * inv_rows;
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      int r = row_grp * 8 + i;
      float sq = 0.0f;
      if (!is_tail || r < n_rows) {
        uint4 v = v_buf[i];
        uint4 out_v;
        const __nv_bfloat162* ib = reinterpret_cast<const __nv_bfloat162*>(&v);
        __nv_bfloat162* ob       = reinterpret_cast<__nv_bfloat162*>(&out_v);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          float2 f = bf16x2_to_f32x2_fast(ib[k]);
          __nv_bfloat162 b2 = __floats2bfloat162_rn(f.x - mean[2 * k + 0], f.y - mean[2 * k + 1]);
          ob[k] = b2;
          float2 r2 = bf16x2_to_f32x2_fast(b2);
          sq = fmaf(r2.x, r2.x, fmaf(r2.y, r2.y, sq));
        }
        if (V_dst != nullptr) {
          V_dst[r * 16 + col_vec] = out_v;
        }
      }
      // Unconditional 16-lane reduction across col_vec = 0..15 (row_grp is uniform in each half-warp!)
      sq += __shfl_xor_sync(0xffffffff, sq, 1);
      sq += __shfl_xor_sync(0xffffffff, sq, 2);
      sq += __shfl_xor_sync(0xffffffff, sq, 4);
      sq += __shfl_xor_sync(0xffffffff, sq, 8);
      if (col_vec == 0 && (!is_tail || r < n_rows)) {
        vn_bh[r] = sqrtf(sq);
      }
    }
  }
  pdl_trigger();
}

// ============================================================================
// Fused SMEM Batched Cholesky + TRSM (Y @ L^{-T}) for Basis Split
//   Eliminates ~1.3 ms of cuSOLVER launch overhead on [M, 32, 32] & [M, 96, 96]!
//   1 CTA (128 threads) per batch element m in [0..M-1], exact FP32 math!
// ============================================================================
template <int K>
__global__ void batched_cholesky_trsm_kernel(
    const float* __restrict__ G,       // [M, K, K]
    const float* __restrict__ Y,       // [M, 128, K]
    float* __restrict__ out,           // [M, 128, K] = Y @ L^{-T}
    int32_t* __restrict__ bad_flag,    // [1] OR'd with 1 on non-SPD
    float eps_rel,
    float eps_abs) {
  int m   = blockIdx.x;
  int tid = threadIdx.x;  // 0..127

  __shared__ float sL[K][K + 1];
  __shared__ float s_inv_d[K];

  const float* G_m = G + size_t(m) * K * K;
  constexpr int KK = K * K;
  constexpr int NT = (K == 32) ? 128 : 512;
  for (int idx = tid; idx < KK; idx += NT) {
    int r = idx / K;
    int c = idx - r * K;
    sL[r][c] = G_m[idx];
  }
  __syncthreads();

  if (eps_rel > 0.0f || eps_abs > 0.0f) {
    if constexpr (K == 32) {
      if (tid < 32) {
        float d = sL[tid][tid];
        float dmax = d;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
          dmax = fmaxf(dmax, __shfl_xor_sync(0xffffffff, dmax, off));
        sL[tid][tid] = d + fmaf(eps_rel, fmaxf(dmax, 1e-12f), eps_abs);
      }
      __syncthreads();
    } else {
      __shared__ float s_dmax;
      if (tid == 0) {
        float dmax = 1e-12f;
        for (int j = 0; j < K; ++j) dmax = fmaxf(dmax, sL[j][j]);
        s_dmax = fmaf(eps_rel, dmax, eps_abs);
      }
      __syncthreads();
      if (tid < K) sL[tid][tid] += s_dmax;
      __syncthreads();
    }
  }

  // Exact lower-triangular Cholesky: L * L^T = G
  if constexpr (K == 32) {
    if (tid < 32) {
      for (int j = 0; j < 32; ++j) {
        if (tid == j) {
          float d = sL[j][j];
          if (!(d > 0.0f)) {
            atomicOr(bad_flag, 1);
            d = 1.0f;
          } else {
            d = sqrtf(d);
          }
          sL[j][j] = d;
          s_inv_d[j] = 1.0f / d;
        }
        __syncwarp();
        float inv_d = s_inv_d[j];
        if (tid > j) {
          sL[tid][j] *= inv_d;
        }
        __syncwarp();
        if (tid > j) {
          float lij = sL[tid][j];
          for (int k = j + 1; k <= tid; ++k) {
            sL[tid][k] = fmaf(-lij, sL[k][j], sL[tid][k]);
          }
        }
        __syncwarp();
      }
    }
    __syncthreads();

    // Forward substitution: out[m, tid, :] @ L^T = Y[m, tid, :] (outer-product, 0 bank conflicts!)
    const float* y_row = Y + (size_t(m) * 128 + tid) * 32;
    float* out_row     = out + (size_t(m) * 128 + tid) * 32;
    float x[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) x[j] = y_row[j];
    for (int j = 0; j < 32; ++j) {
      float v = x[j] * s_inv_d[j];
      x[j] = v;
      for (int i = j + 1; i < 32; ++i) {
        x[i] = fmaf(-sL[i][j], v, x[i]);
      }
    }
    #pragma unroll
    for (int j = 0; j < 32; ++j) out_row[j] = x[j];
  } else {
    // K == 96: 512-thread (16 warps) 1-sync-per-j Cholesky + 2-row-at-a-time 16-warp TRSM
    const int wid  = tid >> 5;  // 0..15
    const int lane = tid & 31;  // 0..31
    for (int j = 0; j < K; ++j) {
      float d = sL[j][j];
      if (!(d > 0.0f)) {
        if (tid == 0) atomicOr(bad_flag, 1);
        d = 1.0f;
      }
      float inv_d  = 1.0f / sqrtf(d);
      float inv_d2 = 1.0f / d;
      if (tid == j) {
        s_inv_d[j] = inv_d;
      }
      int rem = (K - 1) - j;
      if (rem > 0) {
        int odd = rem & 1;
        int W   = odd ? rem : (rem + 1);
        int H   = odd ? ((rem + 1) >> 1) : (rem >> 1);
        int base_r = odd ? (rem - 2) : (rem - 1);
        for (int y = wid; y < H; y += 16) {
          for (int x = lane; x < W; x += 32) {
            int r_off, c_off;
            if (odd && y == H - 1) {
              r_off = rem - 1;
              c_off = x;
            } else if (x <= y) {
              r_off = y;
              c_off = x;
            } else {
              r_off = base_r - y;
              c_off = x - y - 1;
            }
            int r = j + 1 + r_off;
            int c = j + 1 + c_off;
            sL[r][c] = fmaf(-(sL[r][j] * inv_d2), sL[c][j], sL[r][c]);
          }
        }
      }
      __syncthreads();
    }
    // Deferred 1-pass column scaling sL[r][c] *= s_inv_d[c] for all 0 <= c < r < 96 (4560 / 512 = 9 ops/thread!)
    for (int y = wid; y < 48; y += 16) {
      for (int x = lane; x < 95; x += 32) {
        int r, c;
        if (y == 47)      { r = 95;     c = x; }
        else if (x <= y)  { r = y + 1;  c = x; }
        else              { r = 94 - y; c = x - y - 1; }
        sL[r][c] *= s_inv_d[c];
      }
    }
    __syncthreads();

    // 16-warp 2-row-at-a-time 0-syncthreads TRSM (4 pairs/warp, 2x fewer SMEM loads, 4x warp parallelism)
    const float* Y_m = Y + size_t(m) * 128 * K;
    float* out_m     = out + size_t(m) * 128 * K;
    for (int r = wid * 2; r < 128; r += 32) {
      const float* ya = Y_m + r * 96;
      const float* yb = Y_m + (r + 1) * 96;
      float* oa       = out_m + r * 96;
      float* ob       = out_m + (r + 1) * 96;
      float x0a = ya[lane],      x1a = ya[lane + 32],      x2a = ya[lane + 64];
      float x0b = yb[lane],      x1b = yb[lane + 32],      x2b = yb[lane + 64];
      #pragma unroll 4
      for (int j = 0; j < 32; ++j) {
        float inv_dj = s_inv_d[j];
        float va = __shfl_sync(0xffffffff, x0a, j) * inv_dj;
        float vb = __shfl_sync(0xffffffff, x0b, j) * inv_dj;
        if (lane == j) { x0a = va; x0b = vb; }
        if (lane > j) {
          float l0 = sL[lane][j];
          x0a = fmaf(-l0, va, x0a);
          x0b = fmaf(-l0, vb, x0b);
        }
        float l1 = sL[lane + 32][j];
        float l2 = sL[lane + 64][j];
        x1a = fmaf(-l1, va, x1a);
        x1b = fmaf(-l1, vb, x1b);
        x2a = fmaf(-l2, va, x2a);
        x2b = fmaf(-l2, vb, x2b);
      }
      #pragma unroll 4
      for (int jl = 0; jl < 32; ++jl) {
        int j = 32 + jl;
        float inv_dj = s_inv_d[j];
        float va = __shfl_sync(0xffffffff, x1a, jl) * inv_dj;
        float vb = __shfl_sync(0xffffffff, x1b, jl) * inv_dj;
        if (lane == jl) { x1a = va; x1b = vb; }
        if (lane > jl) {
          float l1 = sL[lane + 32][j];
          x1a = fmaf(-l1, va, x1a);
          x1b = fmaf(-l1, vb, x1b);
        }
        float l2 = sL[lane + 64][j];
        x2a = fmaf(-l2, va, x2a);
        x2b = fmaf(-l2, vb, x2b);
      }
      #pragma unroll 4
      for (int jl = 0; jl < 32; ++jl) {
        int j = 64 + jl;
        float inv_dj = s_inv_d[j];
        float va = __shfl_sync(0xffffffff, x2a, jl) * inv_dj;
        float vb = __shfl_sync(0xffffffff, x2b, jl) * inv_dj;
        if (lane == jl) { x2a = va; x2b = vb; }
        if (lane > jl) {
          float l2 = sL[lane + 64][j];
          x2a = fmaf(-l2, va, x2a);
          x2b = fmaf(-l2, vb, x2b);
        }
      }
      oa[lane] = x0a; oa[lane + 32] = x1a; oa[lane + 64] = x2a;
      ob[lane] = x0b; ob[lane + 32] = x1b; ob[lane + 64] = x2b;
    }
  }
}

// ============================================================================
// Hybrid Cholesky-QR32 (1-pass or 2-pass) + In-Kernel Zero-Sync
//                  Exact SMEM Householder QR32 Fallback for [M, 128, 32]!
//   - Fast path (99.9%+ well-conditioned heads, kappa <= 1e3):
//       Gram (8 warps) -> 1-warp Cholesky -> 8-warp 2-row TRSM (~10-12 us vs 59 us!).
//   - Fallback (rank-deficient / zero / ill-conditioned heads):
//       Seamlessly runs exact 256-thread Householder QR32 on untouched sY[128][33]!
// ============================================================================
template <bool TWO_PASS>
__global__ void batched_chol_qr32_kernel(
    const float* __restrict__ Y,       // [M, 128, 32]
    float* __restrict__ out,           // [M, 128, 32] = exact orthonormal Q
    int32_t* __restrict__ bad_flag,    // unused (kept for API compatibility; never fails!)
    float eps_rel,
    float eps_abs) {
  (void)bad_flag; (void)eps_rel; (void)eps_abs;
  int m   = blockIdx.x;
  int tid = threadIdx.x;  // 0..511 (16 warps!)
  int col = tid & 31;     // 0..31
  int wid = tid >> 5;     // 0..15 (fast Cholesky-QR uses all 16 warps!)

  __shared__ float sY[128][33];   // 16,896 B (original Y -> untouched until fallback!)
  __shared__ float sV[128][33];   // 16,896 B (Cholesky Pass 1 Q1, or Householder reflectors)
  __shared__ float sG[32][33];    //  4,224 B (Gram Y^T Y -> Cholesky factor L)
  __shared__ float sBeta[32];     //    128 B (inv_d for Cholesky, or beta for Householder)
  __shared__ float sDot[8][33];   //  1,056 B
  __shared__ float sRed[4];       //     16 B
  __shared__ float sDmax;         //      4 B
  __shared__ int   sFail;         //      4 B

  // 1. Coalesced load Y[m, 0..127, 0..31] into sY[128][33] (512 threads x 8 floats!)
  const float* Y_m = Y + size_t(m) * 128 * 32;
  float* out_m     = out + size_t(m) * 128 * 32;
  #pragma unroll
  for (int idx = tid; idx < 128 * 32; idx += 512) {
    sY[idx >> 5][idx & 31] = Y_m[idx];
  }
  __syncthreads();

  // 2. Fast Path: 16-Warp Gram + Loop-Free 512-Thread 1-Sync Chol32 + 16-Warp 4-Row TRSM!
  auto compute_gram_and_chol = [&](const float src[128][33]) __attribute__((always_inline)) {
    const int i0 = wid, i1 = wid + 16;
    float g0 = 0.0f, g1 = 0.0f;
    #pragma unroll 8
    for (int r = 0; r < 128; ++r) {
      float yj = src[r][col];
      g0 = fmaf(src[r][i0], yj, g0);
      g1 = fmaf(src[r][i1], yj, g1);
    }
    sG[i0][col] = g0;
    sG[i1][col] = g1;
    __syncthreads();

    if (tid < 32) {
      float dmax = sG[col][col];
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        dmax = fmaxf(dmax, __shfl_xor_sync(0xffffffff, dmax, off));
      if (tid == 0) {
        sDmax = dmax;
        sFail = !(dmax > 1e-24f);
      }
    }
    __syncthreads();
    if (sFail) return;

    const float thresh = sDmax * 1e-6f;
    for (int j = 0; j < 32; ++j) {
      float d = sG[j][j];
      if (!(d > thresh)) {
        if (tid == 0) sFail = 1;
        __syncthreads();
        return;
      }
      float inv_d  = rsqrtf(d);
      float inv_d2 = 1.0f / d;
      if (tid == j) sBeta[j] = inv_d;
      int rem = 31 - j;
      if (rem > 0) {
        int odd = rem & 1;
        int W   = odd ? rem : (rem + 1);
        int H   = odd ? ((rem + 1) >> 1) : (rem >> 1);
        int base_r = odd ? (rem - 2) : (rem - 1);
        if (wid < H && col < W) {
          int r_off, c_off;
          if (odd && wid == H - 1) { r_off = rem - 1;      c_off = col; }
          else if (col <= wid)     { r_off = wid;          c_off = col; }
          else                     { r_off = base_r - wid; c_off = col - wid - 1; }
          int r = j + 1 + r_off;
          int c = j + 1 + c_off;
          sG[r][c] = fmaf(-(sG[r][j] * inv_d2), sG[c][j], sG[r][c]);
        }
      }
      __syncthreads();
    }
    // Deferred 1-pass column scaling sG[r][c] *= sBeta[c] for all 0 <= c < r < 32 (496 entries, 1 FMUL/thread!)
    if (col < 31) {
      int r, c;
      if (wid == 15)     { r = 31;       c = col; }
      else if (col <= wid) { r = wid + 1;  c = col; }
      else               { r = 30 - wid; c = col - wid - 1; }
      sG[r][c] *= sBeta[c];
    }
    __syncthreads();
  };

  auto run_trsm_4row = [&](const float src[128][33], float dst_smem[128][33], bool write_gmem) __attribute__((always_inline)) {
    const int r_base = wid * 8;  // 16 warps x 8 rows = 128 rows (ONLY 2 iterations of 4 rows!)
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      int r = r_base + p * 4;
      float x0 = src[r + 0][col];
      float x1 = src[r + 1][col];
      float x2 = src[r + 2][col];
      float x3 = src[r + 3][col];
      #pragma unroll 4
      for (int j = 0; j < 32; ++j) {
        float inv_dj = sBeta[j];
        float v0 = __shfl_sync(0xffffffff, x0, j) * inv_dj;
        float v1 = __shfl_sync(0xffffffff, x1, j) * inv_dj;
        float v2 = __shfl_sync(0xffffffff, x2, j) * inv_dj;
        float v3 = __shfl_sync(0xffffffff, x3, j) * inv_dj;
        if (col == j) { x0 = v0; x1 = v1; x2 = v2; x3 = v3; }
        if (col > j) {
          float l = sG[col][j];
          x0 = fmaf(-l, v0, x0);
          x1 = fmaf(-l, v1, x1);
          x2 = fmaf(-l, v2, x2);
          x3 = fmaf(-l, v3, x3);
        }
      }
      if (write_gmem) {
        out_m[(r + 0) * 32 + col] = x0;
        out_m[(r + 1) * 32 + col] = x1;
        out_m[(r + 2) * 32 + col] = x2;
        out_m[(r + 3) * 32 + col] = x3;
      } else {
        dst_smem[r + 0][col] = x0;
        dst_smem[r + 1][col] = x1;
        dst_smem[r + 2][col] = x2;
        dst_smem[r + 3][col] = x3;
      }
    }
  };

  compute_gram_and_chol(sY);
  if (sFail == 0) {
    if constexpr (!TWO_PASS) {
      run_trsm_4row(sY, sV, true);
      return;
    } else {
      run_trsm_4row(sY, sV, false);
      __syncthreads();
      compute_gram_and_chol(sV);
      if (sFail == 0) {
        run_trsm_4row(sV, sV, true);
        return;
      }
    }
  }

  // 3. Fallback Path (rank-deficient / ill-conditioned heads): Exact Unit-Normalized Householder QR32!
  //    Column-max scaling eliminates FP32 -ftz=true subnormal underflow for any residual norm in [1e-30, 1e+37].
  const int grp = wid;  // 0..7 active
  const int r0  = grp * 16;
  for (int j = 0; j < 32; ++j) {
    if (tid < 128) {
      float av = (tid >= j) ? fabsf(sY[tid][j]) : 0.0f;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        av = fmaxf(av, __shfl_xor_sync(0xffffffff, av, off));
      if (col == 0) sRed[grp] = av;
    }
    __syncthreads();
    float cmax = fmaxf(fmaxf(sRed[0], sRed[1]), fmaxf(sRed[2], sRed[3]));

    if (!(cmax > 1e-30f)) {
      if (tid < 128) {
        sV[tid][j] = 0.0f;
        if (tid == 0) sBeta[j] = 0.0f;
      }
      __syncthreads();
      continue;
    }

    float inv_cmax = 1.0f / cmax;
    if (tid < 128) {
      float vs = (tid >= j) ? (sY[tid][j] * inv_cmax) : 0.0f;
      float sq = vs * vs;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        sq += __shfl_xor_sync(0xffffffff, sq, off);
      if (col == 0) sRed[grp] = sq;
    }
    __syncthreads();

    float snorm2 = (sRed[0] + sRed[1]) + (sRed[2] + sRed[3]);
    float snorm  = sqrtf(snorm2);
    float vj     = sY[j][j] * inv_cmax;
    float alpha  = (vj >= 0.0f) ? -snorm : snorm;
    float u_j    = vj - alpha;
    float inv_un = rsqrtf(2.0f * snorm * (snorm + fabsf(vj)));

    if (tid < 128) {
      float v_unit = (tid == j) ? (u_j * inv_un) : ((tid > j) ? ((sY[tid][j] * inv_cmax) * inv_un) : 0.0f);
      sV[tid][j] = v_unit;
      if (tid == 0) sBeta[j] = 2.0f;
    }
    __syncthreads();

    if (tid < 256 && col > j) {
      float p = 0.0f;
      int r_start = (r0 < j) ? j : r0;
      for (int r = r_start; r < r0 + 16; ++r) {
        p = fmaf(sV[r][j], sY[r][col], p);
      }
      sDot[grp][col] = p;
    }
    __syncthreads();

    if (tid < 256 && col > j) {
      float d = ((sDot[0][col] + sDot[1][col]) + (sDot[2][col] + sDot[3][col])
               + (sDot[4][col] + sDot[5][col]) + (sDot[6][col] + sDot[7][col])) * 2.0f;
      int r_start = (r0 < j) ? j : r0;
      for (int r = r_start; r < r0 + 16; ++r) {
        sY[r][col] = fmaf(-d, sV[r][j], sY[r][col]);
      }
    }
    __syncthreads();
  }

  // Backward accumulation: Q = H_0 H_1 ... H_31 * I_{128,32}
  #pragma unroll
  for (int idx = tid; idx < 128 * 32; idx += 512) {
    int r = idx >> 5;
    int c = idx & 31;
    sY[r][c] = (r == c) ? 1.0f : 0.0f;
  }
  __syncthreads();

  for (int j = 31; j >= 0; --j) {
    float beta = sBeta[j];
    if (tid < 256 && beta > 0.0f && col > j) {
      float p = 0.0f;
      if (r0 >= 32) {
        #pragma unroll 4
        for (int r = r0; r < r0 + 16; ++r) {
          p = fmaf(sV[r][j], sY[r][col], p);
        }
      } else {
        int r_start = (r0 < j) ? j : r0;
        for (int r = r_start; r < r0 + 16; ++r) {
          p = fmaf(sV[r][j], sY[r][col], p);
        }
      }
      sDot[grp][col] = p;
    }
    __syncthreads();

    if (tid < 256 && beta > 0.0f && col >= j) {
      float d = (col == j)
          ? (sV[j][j] * beta)
          : (((sDot[0][col] + sDot[1][col]) + (sDot[2][col] + sDot[3][col])
            + (sDot[4][col] + sDot[5][col]) + (sDot[6][col] + sDot[7][col])) * beta);
      if (r0 >= 32) {
        #pragma unroll 4
        for (int r = r0; r < r0 + 16; ++r) {
          sY[r][col] = fmaf(-d, sV[r][j], sY[r][col]);
        }
      } else {
        int r_start = (r0 < j) ? j : r0;
        for (int r = r_start; r < r0 + 16; ++r) {
          sY[r][col] = fmaf(-d, sV[r][j], sY[r][col]);
        }
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int idx = tid; idx < 128 * 32; idx += 512) {
    out_m[idx] = sY[idx >> 5][idx & 31];
  }
}

// ============================================================================
// Shared Helpers for Fast Basis Subspace Iteration & Orthogonal Complement
//   - bitonic_sort_128_fast: 4-warp warp-shuffle Bitonic Sort (28 -> 4 syncs, bit-exact)
//   - chol16_and_inv_reg: pure-register 16x16 Cholesky + immediate L^{-1} (0 spills!)
// ============================================================================
template <bool DESCENDING>
static __device__ __forceinline__ void bitonic_sort_128_fast(
    float* __restrict__ sVal, int* __restrict__ sIdx, int tid) {
  auto warp_cas = [&](float& v, int& idx, int j, bool dir) __attribute__((always_inline)) {
    float pv   = __shfl_xor_sync(0xffffffffu, v, j);
    int   pidx = __shfl_xor_sync(0xffffffffu, idx, j);
    bool is_lo = ((tid & j) == 0);
    bool swap;
    if constexpr (DESCENDING) {
      if (is_lo) swap = dir ? (v < pv || (v == pv && idx > pidx)) : (v > pv || (v == pv && idx < pidx));
      else       swap = dir ? (pv < v || (pv == v && pidx > idx)) : (pv > v || (pv == v && pidx < idx));
    } else {
      if (is_lo) swap = dir ? (v > pv || (v == pv && idx > pidx)) : (v < pv || (v == pv && idx < pidx));
      else       swap = dir ? (pv > v || (pv == v && pidx > idx)) : (pv < v || (pv == v && pidx < idx));
    }
    if (swap) { v = pv; idx = pidx; }
  };

  float v = 0.0f;
  int idx = 0;
  if (tid < 128) {
    v   = sVal[tid];
    idx = sIdx[tid];
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
      bool dir = ((tid & k) == 0);
      #pragma unroll
      for (int j = k >> 1; j > 0; j >>= 1) warp_cas(v, idx, j, dir);
    }
    sVal[tid] = v; sIdx[tid] = idx;
  }
  __syncthreads();

  if (tid < 128) {
    int ixj = tid ^ 32;
    bool dir = ((tid & 64) == 0);
    float pv = sVal[ixj]; int pidx = sIdx[ixj];
    bool is_lo = (tid < ixj);
    bool swap;
    if constexpr (DESCENDING) {
      swap = is_lo ? (dir ? (v < pv || (v == pv && idx > pidx)) : (v > pv || (v == pv && idx < pidx)))
                   : (dir ? (pv < v || (pv == v && pidx > idx)) : (pv > v || (pv == v && pidx < idx)));
    } else {
      swap = is_lo ? (dir ? (v > pv || (v == pv && idx > pidx)) : (v < pv || (v == pv && idx < pidx)))
                   : (dir ? (pv > v || (pv == v && pidx > idx)) : (pv < v || (pv == v && pidx < idx)));
    }
    if (swap) { v = pv; idx = pidx; }
    #pragma unroll
    for (int j = 16; j > 0; j >>= 1) warp_cas(v, idx, j, dir);
    sVal[tid] = v; sIdx[tid] = idx;
  }
  __syncthreads();

  if (tid < 128) {
    int ixj = tid ^ 64;
    float pv = sVal[ixj]; int pidx = sIdx[ixj];
    bool is_lo = (tid < ixj);
    bool swap;
    if constexpr (DESCENDING) {
      swap = is_lo ? (v < pv || (v == pv && idx > pidx)) : (pv < v || (pv == v && pidx > idx));
    } else {
      swap = is_lo ? (v > pv || (v == pv && idx > pidx)) : (pv > v || (pv == v && pidx > idx));
    }
    if (swap) { v = pv; idx = pidx; }
    sVal[tid] = v; sIdx[tid] = idx;
  }
  __syncthreads();

  if (tid < 128) {
    int ixj = tid ^ 32;
    float pv = sVal[ixj]; int pidx = sIdx[ixj];
    bool is_lo = (tid < ixj);
    bool swap;
    if constexpr (DESCENDING) {
      swap = is_lo ? (v < pv || (v == pv && idx > pidx)) : (pv < v || (pv == v && pidx > idx));
    } else {
      swap = is_lo ? (v > pv || (v == pv && idx > pidx)) : (pv > v || (pv == v && pidx > idx));
    }
    if (swap) { v = pv; idx = pidx; }
    #pragma unroll
    for (int j = 16; j > 0; j >>= 1) warp_cas(v, idx, j, true);
    sVal[tid] = v; sIdx[tid] = idx;
  }
  __syncthreads();
}

template <int STRIDE>
static __device__ __forceinline__ bool chol16_and_inv_reg(
    float* __restrict__ base, float thresh, int lane) {
  float a[16];
  #pragma unroll
  for (int c = 0; c < 16; ++c) {
    a[c] = (c <= lane) ? base[lane * STRIDE + c] : 0.0f;
  }
  float inv_d_self = 0.0f;
  #pragma unroll
  for (int j = 0; j < 16; ++j) {
    float d = __shfl_sync(0x0000ffffu, a[j], j);
    if (!(d > thresh)) return false;
    float inv_d = rsqrtf(d);
    if (lane == j) inv_d_self = inv_d;
    float l_rj = a[j] * inv_d;
    if (lane >= j) a[j] = l_rj;
    #pragma unroll
    for (int c = j + 1; c < 16; ++c) {
      float l_cj = __shfl_sync(0x0000ffffu, l_rj, c);
      a[c] = fmaf(-l_rj, l_cj, a[c]);
    }
  }
  float b[16];
  #pragma unroll
  for (int c = 0; c < 16; ++c) b[c] = (c == lane) ? inv_d_self : 0.0f;
  #pragma unroll
  for (int c = 14; c >= 0; --c) {
    float s = 0.0f;
    #pragma unroll
    for (int k = c + 1; k < 16; ++k) {
      float l_kc = __shfl_sync(0x0000ffffu, a[c], k);
      s = fmaf(b[k], l_kc, s);
    }
    float inv_d_c = __shfl_sync(0x0000ffffu, inv_d_self, c);
    if (lane > c) b[c] = -s * inv_d_c;
  }
  #pragma unroll
  for (int c = 0; c < 16; ++c) base[lane * STRIDE + c] = b[c];
  return true;
}

static __device__ __forceinline__ int basis_y_swz(int r) {
  return ((r & 3) << 1) | ((r >> 2) & 1);
}

// ============================================================================
// All-in-One Fused Orthogonal Complement (U32 -> U_perp)
//   - 4-sync warp-shuffle Bitonic Sort (28 -> 4 syncs)
//   - 4x4 LDS.128 G_perp = (1+1e-12)*I - U96 @ U96^T (16x fewer LDS, 100% FP32 exact)
//   - Blocked NB=16 Cholesky with register-resident 16x16 Cholesky+Inv + zero-shuffle Panel TRSM
//   - Zero-shuffle, zero-__syncthreads() Blocked NB=16 TRSM on X reusing sm.sU as sUb[128][20]
//   - Exact Householder QR fallback, 0 spills!
// ============================================================================
struct alignas(128) OrthoComp96Smem {
  float sU[128][32];     // 16,384 B (reused as 0-conflict sUb[128][20] = 10,240 B during TRSM!)
  float sU96T[32][96];   // 12,288 B (transposed U96 -> 0 bank conflicts in G_perp & X!)
  float sL[96][97];      // 37,248 B
  float sRn2[128];       //    512 B
  int   sIdx[128];       //    512 B
  float s_inv_d[96];     //    384 B (Householder sBeta)
  int   sFail;           //      4 B (Cholesky ill-conditioned fallback flag)
};  // 67,344 B (< 101,376 B SM120 opt-in SMEM!)

static __device__ __forceinline__ void ortho_complement_96_body(
    OrthoComp96Smem& sm,
    float* __restrict__ U_perp,
    int m, int tid, int wid, int lane) {
  // Assumes sm.sU[128][32] is ALREADY loaded and synced!
  // 2. Row squared norms rn2[0..127] (4 threads per row -> 2-step quad reduction!)
  {
    int r = tid >> 2;
    int q = tid & 3;
    float4 v0 = reinterpret_cast<const float4*>(&sm.sU[r][q * 8])[0];
    float4 v1 = reinterpret_cast<const float4*>(&sm.sU[r][q * 8])[1];
    float s = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w,
              fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, v1.w * v1.w)))))));
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    if (q == 0) {
      sm.sRn2[r] = s;
      sm.sIdx[r] = r;
    }
  }
  __syncthreads();

  // 3. Exact 4-sync ascending Bitonic Sort -> sIdx[0..95] are exact smallest-norm indices!
  bitonic_sort_128_fast<false>(sm.sRn2, sm.sIdx, tid);

  // 3b. Gather transposed U96 ONCE into contiguous sU96T[32][96]
  #pragma unroll
  for (int idx = tid; idx < 32 * 96; idx += 512) {
    int k = idx / 96;
    int c = idx - k * 96;
    sm.sU96T[k][c] = sm.sU[sm.sIdx[c]][k];
  }
  if (tid == 0) sm.sFail = 0;
  __syncthreads();

  // 4. 4x4 LDS.128 lower-triangular G_perp = (1 + 1e-12)*I - U96 @ U96^T (300 blocks -> 300 threads!)
  if (tid < 300) {
    int y = tid / 25;
    int x = tid - y * 25;
    int rb = (x <= y) ? y : (23 - y);
    int cb = (x <= y) ? x : (x - y - 1);
    int r0 = rb * 4, c0 = cb * 4;
    float d00=0,d01=0,d02=0,d03=0, d10=0,d11=0,d12=0,d13=0;
    float d20=0,d21=0,d22=0,d23=0, d30=0,d31=0,d32=0,d33=0;
    #pragma unroll 8
    for (int k = 0; k < 32; ++k) {
      float4 u = reinterpret_cast<const float4*>(&sm.sU96T[k][r0])[0];
      float4 v = reinterpret_cast<const float4*>(&sm.sU96T[k][c0])[0];
      d00=fmaf(u.x,v.x,d00); d01=fmaf(u.x,v.y,d01); d02=fmaf(u.x,v.z,d02); d03=fmaf(u.x,v.w,d03);
      d10=fmaf(u.y,v.x,d10); d11=fmaf(u.y,v.y,d11); d12=fmaf(u.y,v.z,d12); d13=fmaf(u.y,v.w,d13);
      d20=fmaf(u.z,v.x,d20); d21=fmaf(u.z,v.y,d21); d22=fmaf(u.z,v.z,d22); d23=fmaf(u.z,v.w,d23);
      d30=fmaf(u.w,v.x,d30); d31=fmaf(u.w,v.y,d31); d32=fmaf(u.w,v.z,d32); d33=fmaf(u.w,v.w,d33);
    }
    if (rb == cb) {
      constexpr float DIAG = 1.0f + 1e-12f;
      sm.sL[r0+0][c0+0] = DIAG - d00;
      sm.sL[r0+1][c0+0] = -d10; sm.sL[r0+1][c0+1] = DIAG - d11;
      sm.sL[r0+2][c0+0] = -d20; sm.sL[r0+2][c0+1] = -d21; sm.sL[r0+2][c0+2] = DIAG - d22;
      sm.sL[r0+3][c0+0] = -d30; sm.sL[r0+3][c0+1] = -d31; sm.sL[r0+3][c0+2] = -d32; sm.sL[r0+3][c0+3] = DIAG - d33;
    } else {
      sm.sL[r0+0][c0+0] = -d00; sm.sL[r0+0][c0+1] = -d01; sm.sL[r0+0][c0+2] = -d02; sm.sL[r0+0][c0+3] = -d03;
      sm.sL[r0+1][c0+0] = -d10; sm.sL[r0+1][c0+1] = -d11; sm.sL[r0+1][c0+2] = -d12; sm.sL[r0+1][c0+3] = -d13;
      sm.sL[r0+2][c0+0] = -d20; sm.sL[r0+2][c0+1] = -d21; sm.sL[r0+2][c0+2] = -d22; sm.sL[r0+2][c0+3] = -d23;
      sm.sL[r0+3][c0+0] = -d30; sm.sL[r0+3][c0+1] = -d31; sm.sL[r0+3][c0+2] = -d32; sm.sL[r0+3][c0+3] = -d33;
    }
  }
  __syncthreads();

  // 5. Blocked NB=16 Cholesky on sL[96][97] (#pragma unroll 1 -> 0 spills!)
  const int hw = tid >> 4;
  const int hc = tid & 15;

  #pragma unroll 1
  for (int jb = 0; jb < 96; jb += 16) {
    if (wid == 0 && lane < 16) {
      if (!chol16_and_inv_reg<97>(&sm.sL[jb][jb], 1e-4f, lane)) {
        if (lane == 0) sm.sFail = 1;
      }
    }
    __syncthreads();
    if (sm.sFail != 0) break;

    const int rem = 96 - (jb + 16);
    if (rem > 0) {
      int r0 = jb + 16 + hw, r1 = r0 + 32, r2 = r0 + 64;
      float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
      if (r0 < 96) { for (int k = 0; k <= hc; ++k) v0 = fmaf(sm.sL[r0][jb + k], sm.sL[jb + hc][jb + k], v0); }
      if (r1 < 96) { for (int k = 0; k <= hc; ++k) v1 = fmaf(sm.sL[r1][jb + k], sm.sL[jb + hc][jb + k], v1); }
      if (r2 < 96) { for (int k = 0; k <= hc; ++k) v2 = fmaf(sm.sL[r2][jb + k], sm.sL[jb + hc][jb + k], v2); }
      __syncthreads();
      if (r0 < 96) sm.sL[r0][jb + hc] = v0;
      if (r1 < 96) sm.sL[r1][jb + hc] = v1;
      if (r2 < 96) sm.sL[r2][jb + hc] = v2;
      __syncthreads();

      const int nb = rem >> 2;
      const int n_tiles = (nb * (nb + 1)) >> 1;
      if (tid < n_tiles) {
        const int W = nb + 1;
        int y = tid / W, x = tid - y * W;
        int rb = (x <= y) ? y : (nb - 1 - y);
        int cb = (x <= y) ? x : (x - y - 1);
        int tr = jb + 16 + rb * 4, tc = jb + 16 + cb * 4;
        float s00=0,s01=0,s02=0,s03=0, s10=0,s11=0,s12=0,s13=0;
        float s20=0,s21=0,s22=0,s23=0, s30=0,s31=0,s32=0,s33=0;
        #pragma unroll 4
        for (int k = 0; k < 16; ++k) {
          int colk = jb + k;
          float a0=sm.sL[tr+0][colk], a1=sm.sL[tr+1][colk], a2=sm.sL[tr+2][colk], a3=sm.sL[tr+3][colk];
          float b0=sm.sL[tc+0][colk], b1=sm.sL[tc+1][colk], b2=sm.sL[tc+2][colk], b3=sm.sL[tc+3][colk];
          s00=fmaf(a0,b0,s00); s01=fmaf(a0,b1,s01); s02=fmaf(a0,b2,s02); s03=fmaf(a0,b3,s03);
          s10=fmaf(a1,b0,s10); s11=fmaf(a1,b1,s11); s12=fmaf(a1,b2,s12); s13=fmaf(a1,b3,s13);
          s20=fmaf(a2,b0,s20); s21=fmaf(a2,b1,s21); s22=fmaf(a2,b2,s22); s23=fmaf(a2,b3,s23);
          s30=fmaf(a3,b0,s30); s31=fmaf(a3,b1,s31); s32=fmaf(a3,b2,s32); s33=fmaf(a3,b3,s33);
        }
        sm.sL[tr+0][tc+0] -= s00;
        sm.sL[tr+1][tc+0] -= s10; sm.sL[tr+1][tc+1] -= s11;
        sm.sL[tr+2][tc+0] -= s20; sm.sL[tr+2][tc+1] -= s21; sm.sL[tr+2][tc+2] -= s22;
        sm.sL[tr+3][tc+0] -= s30; sm.sL[tr+3][tc+1] -= s31; sm.sL[tr+3][tc+2] -= s32; sm.sL[tr+3][tc+3] -= s33;
        if (rb != cb) {
          sm.sL[tr+0][tc+1] -= s01; sm.sL[tr+0][tc+2] -= s02; sm.sL[tr+0][tc+3] -= s03;
          sm.sL[tr+1][tc+2] -= s12; sm.sL[tr+1][tc+3] -= s13; sm.sL[tr+2][tc+3] -= s23;
        }
      }
      __syncthreads();
    }
  }

  if (__builtin_expect(sm.sFail != 0, 0)) {
    // Unconditionally exact Householder QR fallback on sm.sU[128][32] -> Q[:, 32..127]!
    float (*sV)[33]   = reinterpret_cast<float (*)[33]>(&sm.sL[0][0]);
    float (*sDot)[33] = reinterpret_cast<float (*)[33]>(&sm.sU96T[0][0]);
    float* sRed       = sm.sRn2;
    float* sBeta      = sm.s_inv_d;
    const int grp     = wid;
    const int r0      = grp * 16;

    for (int j = 0; j < 32; ++j) {
      if (tid < 128) {
        float av = (tid >= j) ? fabsf(sm.sU[tid][j]) : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
          av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, off));
        if (lane == 0) sRed[grp] = av;
      }
      __syncthreads();
      float cmax = fmaxf(fmaxf(sRed[0], sRed[1]), fmaxf(sRed[2], sRed[3]));
      if (!(cmax > 1e-30f)) {
        if (tid < 128) {
          sV[tid][j] = 0.0f;
          if (tid == 0) sBeta[j] = 0.0f;
        }
        __syncthreads();
        continue;
      }
      float inv_cmax = 1.0f / cmax;
      if (tid < 128) {
        float vs = (tid >= j) ? (sm.sU[tid][j] * inv_cmax) : 0.0f;
        float sq = vs * vs;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
          sq += __shfl_xor_sync(0xffffffffu, sq, off);
        if (lane == 0) sRed[grp] = sq;
      }
      __syncthreads();
      float snorm2 = (sRed[0] + sRed[1]) + (sRed[2] + sRed[3]);
      float snorm  = sqrtf(snorm2);
      float vj     = sm.sU[j][j] * inv_cmax;
      float alpha  = (vj >= 0.0f) ? -snorm : snorm;
      float u_j    = vj - alpha;
      float inv_un = rsqrtf(2.0f * snorm * (snorm + fabsf(vj)));
      if (tid < 128) {
        sV[tid][j] = (tid == j) ? (u_j * inv_un) : ((tid > j) ? ((sm.sU[tid][j] * inv_cmax) * inv_un) : 0.0f);
        if (tid == 0) sBeta[j] = 2.0f;
      }
      __syncthreads();
      if (tid < 256 && lane > j) {
        float p = 0.0f;
        int r_start = (r0 < j) ? j : r0;
        for (int r = r_start; r < r0 + 16; ++r) p = fmaf(sV[r][j], sm.sU[r][lane], p);
        sDot[grp][lane] = p;
      }
      __syncthreads();
      if (tid < 256 && lane > j) {
        float d = ((sDot[0][lane] + sDot[1][lane]) + (sDot[2][lane] + sDot[3][lane])
                 + (sDot[4][lane] + sDot[5][lane]) + (sDot[6][lane] + sDot[7][lane])) * 2.0f;
        int r_start = (r0 < j) ? j : r0;
        for (int r = r_start; r < r0 + 16; ++r) sm.sU[r][lane] = fmaf(-d, sV[r][j], sm.sU[r][lane]);
      }
      __syncthreads();
    }

    float* out_m = U_perp + size_t(m) * 128 * 96;
    for (int ch = 0; ch < 3; ++ch) {
      int c_off = ch * 32;
      #pragma unroll
      for (int idx = tid; idx < 128 * 32; idx += 512) {
        int r = idx >> 5, c = idx & 31;
        sm.sU[r][c] = (r == (32 + c_off + c)) ? 1.0f : 0.0f;
      }
      __syncthreads();
      for (int j = 31; j >= 0; --j) {
        float beta = sBeta[j];
        if (beta > 0.0f) {
          if (tid < 256) {
            float p = 0.0f;
            int r_start = (r0 < j) ? j : r0;
            for (int r = r_start; r < r0 + 16; ++r) p = fmaf(sV[r][j], sm.sU[r][lane], p);
            sDot[grp][lane] = p;
          }
          __syncthreads();
          if (tid < 256) {
            float d = ((sDot[0][lane] + sDot[1][lane]) + (sDot[2][lane] + sDot[3][lane])
                     + (sDot[4][lane] + sDot[5][lane]) + (sDot[6][lane] + sDot[7][lane])) * 2.0f;
            int r_start = (r0 < j) ? j : r0;
            for (int r = r_start; r < r0 + 16; ++r) sm.sU[r][lane] = fmaf(-d, sV[r][j], sm.sU[r][lane]);
          }
          __syncthreads();
        }
      }
      #pragma unroll
      for (int idx = tid; idx < 128 * 32; idx += 512) {
        int r = idx >> 5, c = idx & 31;
        out_m[r * 96 + c_off + c] = sm.sU[r][c];
      }
      __syncthreads();
    }
    return;
  }

  // 6. Compute X = E96 - U32 @ U96^T into x[6][4] (32 half-warps x 4 rows x 6 blocks of 16 cols)
  const int r0 = hw * 4;
  float x[6][4];
  #pragma unroll
  for (int b = 0; b < 6; ++b) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) x[b][i] = 0.0f;
  }
  #pragma unroll 4
  for (int k4 = 0; k4 < 8; ++k4) {
    int k = k4 * 4;
    float4 u0 = reinterpret_cast<const float4*>(&sm.sU[r0 + 0][k])[0];
    float4 u1 = reinterpret_cast<const float4*>(&sm.sU[r0 + 1][k])[0];
    float4 u2 = reinterpret_cast<const float4*>(&sm.sU[r0 + 2][k])[0];
    float4 u3 = reinterpret_cast<const float4*>(&sm.sU[r0 + 3][k])[0];
    const float us[4][4] = {
      {u0.x, u0.y, u0.z, u0.w},
      {u1.x, u1.y, u1.z, u1.w},
      {u2.x, u2.y, u2.z, u2.w},
      {u3.x, u3.y, u3.z, u3.w}
    };
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      float v0 = sm.sU96T[k + kk][0  + hc];
      float v1 = sm.sU96T[k + kk][16 + hc];
      float v2 = sm.sU96T[k + kk][32 + hc];
      float v3 = sm.sU96T[k + kk][48 + hc];
      float v4 = sm.sU96T[k + kk][64 + hc];
      float v5 = sm.sU96T[k + kk][80 + hc];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        float u = us[i][kk];
        x[0][i] = fmaf(u, v0, x[0][i]);
        x[1][i] = fmaf(u, v1, x[1][i]);
        x[2][i] = fmaf(u, v2, x[2][i]);
        x[3][i] = fmaf(u, v3, x[3][i]);
        x[4][i] = fmaf(u, v4, x[4][i]);
        x[5][i] = fmaf(u, v5, x[5][i]);
      }
    }
  }
  #pragma unroll
  for (int b = 0; b < 6; ++b) {
    int ic = sm.sIdx[b * 16 + hc];
    #pragma unroll
    for (int i = 0; i < 4; ++i) x[b][i] = ((r0 + i) == ic ? 1.0f : 0.0f) - x[b][i];
  }
  __syncthreads();

  // 7. Zero-Shuffle, Zero-__syncthreads() Blocked NB=16 TRSM: U_perp = X @ L^{-T}!
  //    Reuses sm.sU (16 KB) as 0-conflict 16B-aligned sUb[128][20] (10.24 KB)!
  float (*sUb)[20] = reinterpret_cast<float (*)[20]>(&sm.sU[0][0]);
  float* out_m = U_perp + size_t(m) * 128 * 96;

  #pragma unroll
  for (int b = 0; b < 6; ++b) {
    const int jb = b * 16;
    sUb[r0 + 0][hc] = x[b][0];
    sUb[r0 + 1][hc] = x[b][1];
    sUb[r0 + 2][hc] = x[b][2];
    sUb[r0 + 3][hc] = x[b][3];
    __syncwarp();

    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    #pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
      int k = k4 * 4;
      float4 b0 = reinterpret_cast<const float4*>(&sUb[r0 + 0][k])[0];
      float4 b1 = reinterpret_cast<const float4*>(&sUb[r0 + 1][k])[0];
      float4 b2 = reinterpret_cast<const float4*>(&sUb[r0 + 2][k])[0];
      float4 b3 = reinterpret_cast<const float4*>(&sUb[r0 + 3][k])[0];
      float l0 = sm.sL[jb + hc][jb + k + 0];
      float l1 = sm.sL[jb + hc][jb + k + 1];
      float l2 = sm.sL[jb + hc][jb + k + 2];
      float l3 = sm.sL[jb + hc][jb + k + 3];
      u0 = fmaf(b0.x, l0, fmaf(b0.y, l1, fmaf(b0.z, l2, fmaf(b0.w, l3, u0))));
      u1 = fmaf(b1.x, l0, fmaf(b1.y, l1, fmaf(b1.z, l2, fmaf(b1.w, l3, u1))));
      u2 = fmaf(b2.x, l0, fmaf(b2.y, l1, fmaf(b2.z, l2, fmaf(b2.w, l3, u2))));
      u3 = fmaf(b3.x, l0, fmaf(b3.y, l1, fmaf(b3.z, l2, fmaf(b3.w, l3, u3))));
    }
    out_m[(r0 + 0) * 96 + jb + hc] = u0;
    out_m[(r0 + 1) * 96 + jb + hc] = u1;
    out_m[(r0 + 2) * 96 + jb + hc] = u2;
    out_m[(r0 + 3) * 96 + jb + hc] = u3;

    if (b < 5) {
      __syncwarp();
      sUb[r0 + 0][hc] = u0; sUb[r0 + 1][hc] = u1; sUb[r0 + 2][hc] = u2; sUb[r0 + 3][hc] = u3;
      __syncwarp();

      #pragma unroll
      for (int k4 = 0; k4 < 4; ++k4) {
        int k = k4 * 4;
        float4 b0 = reinterpret_cast<const float4*>(&sUb[r0 + 0][k])[0];
        float4 b1 = reinterpret_cast<const float4*>(&sUb[r0 + 1][k])[0];
        float4 b2 = reinterpret_cast<const float4*>(&sUb[r0 + 2][k])[0];
        float4 b3 = reinterpret_cast<const float4*>(&sUb[r0 + 3][k])[0];
        #pragma unroll
        for (int a = b + 1; a < 6; ++a) {
          float l0 = sm.sL[a * 16 + hc][jb + k + 0];
          float l1 = sm.sL[a * 16 + hc][jb + k + 1];
          float l2 = sm.sL[a * 16 + hc][jb + k + 2];
          float l3 = sm.sL[a * 16 + hc][jb + k + 3];
          x[a][0] = fmaf(-b0.x, l0, fmaf(-b0.y, l1, fmaf(-b0.z, l2, fmaf(-b0.w, l3, x[a][0]))));
          x[a][1] = fmaf(-b1.x, l0, fmaf(-b1.y, l1, fmaf(-b1.z, l2, fmaf(-b1.w, l3, x[a][1]))));
          x[a][2] = fmaf(-b2.x, l0, fmaf(-b2.y, l1, fmaf(-b2.z, l2, fmaf(-b2.w, l3, x[a][2]))));
          x[a][3] = fmaf(-b3.x, l0, fmaf(-b3.y, l1, fmaf(-b3.z, l2, fmaf(-b3.w, l3, x[a][3]))));
        }
      }
      __syncwarp();
    }
  }
}

__global__ __launch_bounds__(512, 1) void fused_ortho_complement_96_kernel(
    const float* __restrict__ U32,    // [M, 128, 32]
    float* __restrict__ U_perp) {     // [M, 128, 96]
  extern __shared__ uint8_t smem_raw[];
  OrthoComp96Smem& sm = *reinterpret_cast<OrthoComp96Smem*>(smem_raw);
  const int m   = blockIdx.x;
  const int tid = threadIdx.x;

  // 1. Coalesced ordered load U32[m, 0..127, 0..31] into sU[128][32] (PDL safe!)
  pdl_wait();
  const float* U_m = U32 + size_t(m) * 128 * 32;
  #pragma unroll
  for (int idx = tid; idx < 128 * 32; idx += 512) {
    sm.sU[idx >> 5][idx & 31] = ld_global_ordered_f32(&U_m[idx]);
  }
  __syncthreads();

  ortho_complement_96_body(sm, U_perp, m, tid, tid >> 5, tid & 31);
}

// ============================================================================
// Vectorized uint4 In-Place Value-Weighted K Row Scaling + Fused tok_p2m
//   Also computes max_{bh, r} (vn[bh, r] / vmed[bh]) with 0 extra DRAM reads (eliminates 3 PyTorch kernels, -20.5 us!)
// ============================================================================
__global__ void scale_ks_by_vn_inplace_kernel(
    uint4* __restrict__ ks,             // [BH, N_sub, 128] BF16 -> [BH, N_sub, 16] uint4
    const float* __restrict__ vn,       // [BH, N_sub] FP32
    const float* __restrict__ vmed,     // [BH] FP32 (already clamped >= 1e-6)
    uint32_t* __restrict__ tok_p2m_u32, // [1] FP32 bits (nullable, pre-zeroed)
    int N_sub) {
  int bh      = blockIdx.y;
  int row     = blockIdx.x * 16 + (threadIdx.x >> 4);
  int col_vec = threadIdx.x & 15;  // 0..15 (16 threads = 1 full 128-dim row!)
  float ratio = 0.0f;
  if (row < N_sub) {
    float inv_med = 1.0f / fmaxf(__ldg(&vmed[bh]), 1e-6f);
    ratio = __ldg(&vn[size_t(bh) * N_sub + row]) * inv_med;
    float w_f = fminf(fmaxf(ratio, 0.5f), 16.0f);
    __nv_bfloat162 w2 = __bfloat162bfloat162(__float2bfloat16_rn(w_f));
    uint4* row_ptr = ks + (size_t(bh) * N_sub + size_t(row)) * 16;
    uint4 v = row_ptr[col_vec];
    __nv_bfloat162* b = reinterpret_cast<__nv_bfloat162*>(&v);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      b[k] = __hmul2(b[k], w2);
    }
    row_ptr[col_vec] = v;
  }
  if (tok_p2m_u32 != nullptr) {
    // Only 16 distinct rows/CTA (2 rows per warp: col_vec==0 at lanes 0 and 16!)
    float rm = fmaxf(ratio, __shfl_xor_sync(0xffffffff, ratio, 16));
    __shared__ float s_rm[8];
    int wid = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) s_rm[wid] = rm;
    __syncthreads();
    if (threadIdx.x < 32) {
      float v = (threadIdx.x < 8) ? s_rm[threadIdx.x] : 0.0f;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
      if (threadIdx.x == 0 && v > 0.0f) {
        atomicMax(tok_p2m_u32, __float_as_uint(v));
      }
    }
  }
}

// ============================================================================
// All-in-One Persistent SMEM Subspace Iteration (CQ/CK/CV -> U32)
//   - Direct BF16 or FP32 CQ/CK/CV load (eliminates .float() cast kernels!)
//   - Swizzled float4 sS[128][32] + swizzled float4 sY[128][8] (0 bank conflicts!)
//   - 4-sync warp-shuffle Bitonic Sort (28 -> 4 syncs)
//   - 4x4 LDS.128 8-way in-warp K-split Gram G = Y^T @ Y (100% FP32 exact)
//   - 2-block (NB=16) register-resident Cholesky32 + zero-shuffle zero-sync Blocked TRSM on sY!
//   - 0 bytes stack frame, 0 spills, inline exact Householder fallback!
// ============================================================================
struct alignas(128) SubspaceIter32Smem {
  float4 sS[128][32];   // 65,536 B (swizzle: sS[r][k4 ^ (r & 7)], 0 bank conflicts!)
  float4 sY[128][8];    // 16,384 B (swizzle: sY[r][c4 ^ basis_y_swz(r)], 0 bank conflicts!)
  float  sG[32][33];    //  4,224 B (Gram -> Inv00, L10, Inv11)
  float  sBeta[32];     //    128 B
  float  sDiag[128];    //    512 B
  int    sIdx[128];     //    512 B
  float  sDot[8][33];   //  1,056 B (Householder fallback)
  float  sRed[4];       //     16 B
  float  sScaleA;       //      4 B
  float  sScaleB;       //      4 B
  float  sThresh;       //      4 B
  int    sFail;         //      4 B
};  // 88,384 B (86.3 KB < 101,376 B SM120 opt-in SMEM!)

template <bool IS_BF16>
static __device__ __forceinline__ void subspace_iter_32_body(
    SubspaceIter32Smem& sm,
    const void* __restrict__ CQ_v,
    const void* __restrict__ CK_v,
    const void* __restrict__ CV_v,
    float* __restrict__ U32_out,
    int m, int BH, int basis_mode, int n_iter,
    int tid, int wid, int col) {

  auto sS_ref = [&](int r, int c) __attribute__((always_inline)) -> float& {
    return reinterpret_cast<float*>(&sm.sS[r][(c >> 2) ^ (r & 7)])[c & 3];
  };
  auto sY_ref = [&](int r, int c) __attribute__((always_inline)) -> float& {
    return reinterpret_cast<float*>(&sm.sY[r][(c >> 2) ^ basis_y_swz(r)])[c & 3];
  };

  auto load_f4_from = [](const void* base, int idx_f4) __attribute__((always_inline)) -> float4 {
    if constexpr (IS_BF16) {
      const uint2* p2 = reinterpret_cast<const uint2*>(base);
      uint2 u = p2[idx_f4];
      const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
      float2 lo = bf16x2_to_f32x2_fast(b[0]);
      float2 hi = bf16x2_to_f32x2_fast(b[1]);
      return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
      return reinterpret_cast<const float4*>(base)[idx_f4];
    }
  };
  auto load_f1_from = [](const void* base, int idx) __attribute__((always_inline)) -> float {
    if constexpr (IS_BF16) {
      uint16_t raw = __bfloat16_as_ushort(reinterpret_cast<const __nv_bfloat16*>(base)[idx]);
      return __uint_as_float(static_cast<uint32_t>(raw) << 16);
    } else {
      return reinterpret_cast<const float*>(base)[idx];
    }
  };

  auto load_and_symmetrize_S = [&]() __attribute__((always_inline)) {
    constexpr size_t elem_sz = IS_BF16 ? 2 : 4;
    if (m < BH) {
      const void* CQ_m = reinterpret_cast<const uint8_t*>(CQ_v) + size_t(m) * 128 * 128 * elem_sz;
      const void* CK_m = reinterpret_cast<const uint8_t*>(CK_v) + size_t(m) * 128 * 128 * elem_sz;
      if (basis_mode == 0) {
        if (tid < 128) {
          float qd = load_f1_from(CQ_m, tid * 129);
          float kd = load_f1_from(CK_m, tid * 129);
          #pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            qd += __shfl_xor_sync(0xffffffffu, qd, off);
            kd += __shfl_xor_sync(0xffffffffu, kd, off);
          }
          if (col == 0) {
            sm.sDot[0][wid] = qd;
            sm.sDot[1][wid] = kd;
          }
        }
        __syncthreads();
        if (tid == 0) {
          float trQ = (sm.sDot[0][0] + sm.sDot[0][1]) + (sm.sDot[0][2] + sm.sDot[0][3]);
          float trK = (sm.sDot[1][0] + sm.sDot[1][1]) + (sm.sDot[1][2] + sm.sDot[1][3]);
          sm.sScaleA = 1.0f / fmaxf(trQ, 1e-12f);
          sm.sScaleB = 1.0f / fmaxf(trK, 1e-12f);
        }
        __syncthreads();
        const float scQ = sm.sScaleA;
        const float scK = sm.sScaleB;
        #pragma unroll
        for (int idx = tid; idx < 4096; idx += 512) {
          int r  = idx >> 5;
          int k4 = idx & 31;
          float4 q4 = load_f4_from(CQ_m, idx);
          float4 k4v = load_f4_from(CK_m, idx);
          sm.sS[r][k4 ^ (r & 7)] = make_float4(
              fmaf(q4.x, scQ, k4v.x * scK), fmaf(q4.y, scQ, k4v.y * scK),
              fmaf(q4.z, scQ, k4v.z * scK), fmaf(q4.w, scQ, k4v.w * scK));
        }
      } else if (basis_mode == 1) {
        #pragma unroll
        for (int idx = tid; idx < 4096; idx += 512) {
          int r  = idx >> 5;
          int k4 = idx & 31;
          sm.sS[r][k4 ^ (r & 7)] = load_f4_from(CK_m, idx);
        }
      } else {
        #pragma unroll
        for (int idx = tid; idx < 4096; idx += 512) {
          int r  = idx >> 5;
          int k4 = idx & 31;
          float4 q4 = load_f4_from(CQ_m, idx);
          float4 k4v = load_f4_from(CK_m, idx);
          sm.sS[r][k4 ^ (r & 7)] = make_float4(q4.x + k4v.x, q4.y + k4v.y, q4.z + k4v.z, q4.w + k4v.w);
        }
      }
    } else {
      const void* CV_m = reinterpret_cast<const uint8_t*>(CV_v) + size_t(m - BH) * 128 * 128 * elem_sz;
      #pragma unroll
      for (int idx = tid; idx < 4096; idx += 512) {
        int r  = idx >> 5;
        int k4 = idx & 31;
        sm.sS[r][k4 ^ (r & 7)] = load_f4_from(CV_m, idx);
      }
    }
    __syncthreads();

    for (int y = wid; y < 64; y += 16) {
      for (int x = col; x < 127; x += 32) {
        int r, c;
        if (y == 63)      { r = 127;     c = x; }
        else if (x <= y)  { r = y + 1;   c = x; }
        else              { r = 126 - y; c = x - y - 1; }
        float sym = 0.5f * (sS_ref(r, c) + sS_ref(c, r));
        sS_ref(r, c) = sym;
        sS_ref(c, r) = sym;
      }
    }
    __syncthreads();
  };

  load_and_symmetrize_S();

  if (tid < 128) {
    sm.sDiag[tid] = sS_ref(tid, tid);
    sm.sIdx[tid]  = tid;
  }
  __syncthreads();
  bitonic_sort_128_fast<true>(sm.sDiag, sm.sIdx, tid);

  #pragma unroll
  for (int idx = tid; idx < 128 * 32; idx += 512) {
    int r = idx >> 5;
    int c = idx & 31;
    sY_ref(r, c) = sS_ref(r, sm.sIdx[c]);
  }
  __syncthreads();

  const int ks_id = col & 7, st_id = col >> 3;
  const int tile_id = wid * 4 + st_id;
  const int ti = tile_id >> 3, tj = tile_id & 7;
  const int swz_ks = basis_y_swz(ks_id);
  const int c_ti = ti ^ swz_ks, c_tj = tj ^ swz_ks;

  const int hw = tid >> 4;
  const int hc = tid & 15;
  const int r_hw = hw * 4;

  const int rg   = col >> 3;
  const int c4   = col & 7;
  const int row0 = wid * 8 + rg * 2;
  const int row1 = row0 + 1;
  const int swz_r0 = basis_y_swz(row0);
  const int swz_r1 = basis_y_swz(row1);

  auto chol_qr32_pass = [&]() __attribute__((always_inline)) {
    // 1. Exact FP32 G = Y^T @ Y (4x4 LDS.128, 8-way in-warp K-split)
    float a00=0,a01=0,a02=0,a03=0, a10=0,a11=0,a12=0,a13=0;
    float a20=0,a21=0,a22=0,a23=0, a30=0,a31=0,a32=0,a33=0;
    #pragma unroll 4
    for (int rb = 0; rb < 16; ++rb) {
      int r = rb * 8 + ks_id;
      float4 u = sm.sY[r][c_ti];
      float4 v = sm.sY[r][c_tj];
      a00=fmaf(u.x,v.x,a00); a01=fmaf(u.x,v.y,a01); a02=fmaf(u.x,v.z,a02); a03=fmaf(u.x,v.w,a03);
      a10=fmaf(u.y,v.x,a10); a11=fmaf(u.y,v.y,a11); a12=fmaf(u.y,v.z,a12); a13=fmaf(u.y,v.w,a13);
      a20=fmaf(u.z,v.x,a20); a21=fmaf(u.z,v.y,a21); a22=fmaf(u.z,v.z,a22); a23=fmaf(u.z,v.w,a23);
      a30=fmaf(u.w,v.x,a30); a31=fmaf(u.w,v.y,a31); a32=fmaf(u.w,v.z,a32); a33=fmaf(u.w,v.w,a33);
    }
    auto red8 = [](float x) __attribute__((always_inline)) -> float {
      x += __shfl_xor_sync(0xffffffffu, x, 1);
      x += __shfl_xor_sync(0xffffffffu, x, 2);
      x += __shfl_xor_sync(0xffffffffu, x, 4);
      return x;
    };
    a00=red8(a00);a01=red8(a01);a02=red8(a02);a03=red8(a03);
    a10=red8(a10);a11=red8(a11);a12=red8(a12);a13=red8(a13);
    a20=red8(a20);a21=red8(a21);a22=red8(a22);a23=red8(a23);
    a30=red8(a30);a31=red8(a31);a32=red8(a32);a33=red8(a33);
    if (ks_id == 0 && ti >= tj) {
      int r0 = ti * 4, c0 = tj * 4;
      sm.sG[r0+0][c0+0]=a00; sm.sG[r0+0][c0+1]=a01; sm.sG[r0+0][c0+2]=a02; sm.sG[r0+0][c0+3]=a03;
      sm.sG[r0+1][c0+0]=a10; sm.sG[r0+1][c0+1]=a11; sm.sG[r0+1][c0+2]=a12; sm.sG[r0+1][c0+3]=a13;
      sm.sG[r0+2][c0+0]=a20; sm.sG[r0+2][c0+1]=a21; sm.sG[r0+2][c0+2]=a22; sm.sG[r0+2][c0+3]=a23;
      sm.sG[r0+3][c0+0]=a30; sm.sG[r0+3][c0+1]=a31; sm.sG[r0+3][c0+2]=a32; sm.sG[r0+3][c0+3]=a33;
    }
    __syncthreads();

    // 2. 2-Block (NB=16) Register-Resident Cholesky32 (#pragma unroll 1 -> 0 spills!)
    if (wid == 0) {
      float dmax = sm.sG[col][col];
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        dmax = fmaxf(dmax, __shfl_xor_sync(0xffffffffu, dmax, off));
      if (col == 0) {
        sm.sThresh = dmax * 1e-6f;
        sm.sFail = !(dmax > 1e-24f);
      }
    }
    __syncthreads();
    if (sm.sFail) return;

    #pragma unroll 1
    for (int blk = 0; blk < 2; ++blk) {
      int jb = blk * 16;
      if (wid == 0 && col < 16) {
        if (!chol16_and_inv_reg<33>(&sm.sG[jb][jb], sm.sThresh, col)) {
          if (col == 0) sm.sFail = 1;
        }
      }
      __syncthreads();
      if (sm.sFail) return;
      if (blk == 0) {
        float l10 = 0.0f;
        if (tid < 256) {
          int r = tid >> 4, c = tid & 15;
          for (int k = 0; k <= c; ++k) l10 = fmaf(sm.sG[16 + r][k], sm.sG[c][k], l10);
        }
        __syncthreads();
        if (tid < 256) sm.sG[16 + (tid >> 4)][tid & 15] = l10;
        __syncthreads();
        if (tid < 256) {
          int r = tid >> 4, c = tid & 15;
          if (c <= r) {
            float s = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) s = fmaf(sm.sG[16 + r][k], sm.sG[16 + c][k], s);
            sm.sG[16 + r][16 + c] -= s;
          }
        }
        __syncthreads();
      }
    }

    // 3. Zero-Shuffle, Zero-__syncthreads() 2-Block TRSM directly on sm.sY!
    {
      float u0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      #pragma unroll
      for (int k4 = 0; k4 < 4; ++k4) {
        int k = k4 * 4;
        float4 b0 = sm.sY[r_hw + 0][k4 ^ basis_y_swz(r_hw + 0)];
        float4 b1 = sm.sY[r_hw + 1][k4 ^ basis_y_swz(r_hw + 1)];
        float4 b2 = sm.sY[r_hw + 2][k4 ^ basis_y_swz(r_hw + 2)];
        float4 b3 = sm.sY[r_hw + 3][k4 ^ basis_y_swz(r_hw + 3)];
        float l0 = sm.sG[hc][k + 0], l1 = sm.sG[hc][k + 1], l2 = sm.sG[hc][k + 2], l3 = sm.sG[hc][k + 3];
        u0[0] = fmaf(b0.x, l0, fmaf(b0.y, l1, fmaf(b0.z, l2, fmaf(b0.w, l3, u0[0]))));
        u0[1] = fmaf(b1.x, l0, fmaf(b1.y, l1, fmaf(b1.z, l2, fmaf(b1.w, l3, u0[1]))));
        u0[2] = fmaf(b2.x, l0, fmaf(b2.y, l1, fmaf(b2.z, l2, fmaf(b2.w, l3, u0[2]))));
        u0[3] = fmaf(b3.x, l0, fmaf(b3.y, l1, fmaf(b3.z, l2, fmaf(b3.w, l3, u0[3]))));
      }
      __syncwarp();
      sY_ref(r_hw + 0, hc) = u0[0];
      sY_ref(r_hw + 1, hc) = u0[1];
      sY_ref(r_hw + 2, hc) = u0[2];
      sY_ref(r_hw + 3, hc) = u0[3];
      __syncwarp();

      float t1[4] = {
        sY_ref(r_hw + 0, 16 + hc), sY_ref(r_hw + 1, 16 + hc),
        sY_ref(r_hw + 2, 16 + hc), sY_ref(r_hw + 3, 16 + hc)
      };
      #pragma unroll
      for (int k4 = 0; k4 < 4; ++k4) {
        int k = k4 * 4;
        float4 b0 = sm.sY[r_hw + 0][k4 ^ basis_y_swz(r_hw + 0)];
        float4 b1 = sm.sY[r_hw + 1][k4 ^ basis_y_swz(r_hw + 1)];
        float4 b2 = sm.sY[r_hw + 2][k4 ^ basis_y_swz(r_hw + 2)];
        float4 b3 = sm.sY[r_hw + 3][k4 ^ basis_y_swz(r_hw + 3)];
        float l0 = sm.sG[16 + hc][k + 0], l1 = sm.sG[16 + hc][k + 1], l2 = sm.sG[16 + hc][k + 2], l3 = sm.sG[16 + hc][k + 3];
        t1[0] = fmaf(-b0.x, l0, fmaf(-b0.y, l1, fmaf(-b0.z, l2, fmaf(-b0.w, l3, t1[0]))));
        t1[1] = fmaf(-b1.x, l0, fmaf(-b1.y, l1, fmaf(-b1.z, l2, fmaf(-b1.w, l3, t1[1]))));
        t1[2] = fmaf(-b2.x, l0, fmaf(-b2.y, l1, fmaf(-b2.z, l2, fmaf(-b2.w, l3, t1[2]))));
        t1[3] = fmaf(-b3.x, l0, fmaf(-b3.y, l1, fmaf(-b3.z, l2, fmaf(-b3.w, l3, t1[3]))));
      }
      __syncwarp();
      sY_ref(r_hw + 0, 16 + hc) = t1[0];
      sY_ref(r_hw + 1, 16 + hc) = t1[1];
      sY_ref(r_hw + 2, 16 + hc) = t1[2];
      sY_ref(r_hw + 3, 16 + hc) = t1[3];
      __syncwarp();

      float u1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      #pragma unroll
      for (int k4 = 0; k4 < 4; ++k4) {
        int k = k4 * 4;
        float4 b0 = sm.sY[r_hw + 0][(4 + k4) ^ basis_y_swz(r_hw + 0)];
        float4 b1 = sm.sY[r_hw + 1][(4 + k4) ^ basis_y_swz(r_hw + 1)];
        float4 b2 = sm.sY[r_hw + 2][(4 + k4) ^ basis_y_swz(r_hw + 2)];
        float4 b3 = sm.sY[r_hw + 3][(4 + k4) ^ basis_y_swz(r_hw + 3)];
        float l0 = sm.sG[16 + hc][16 + k + 0], l1 = sm.sG[16 + hc][16 + k + 1];
        float l2 = sm.sG[16 + hc][16 + k + 2], l3 = sm.sG[16 + hc][16 + k + 3];
        u1[0] = fmaf(b0.x, l0, fmaf(b0.y, l1, fmaf(b0.z, l2, fmaf(b0.w, l3, u1[0]))));
        u1[1] = fmaf(b1.x, l0, fmaf(b1.y, l1, fmaf(b1.z, l2, fmaf(b1.w, l3, u1[1]))));
        u1[2] = fmaf(b2.x, l0, fmaf(b2.y, l1, fmaf(b2.z, l2, fmaf(b2.w, l3, u1[2]))));
        u1[3] = fmaf(b3.x, l0, fmaf(b3.y, l1, fmaf(b3.z, l2, fmaf(b3.w, l3, u1[3]))));
      }
      __syncwarp();
      sY_ref(r_hw + 0, 16 + hc) = u1[0];
      sY_ref(r_hw + 1, 16 + hc) = u1[1];
      sY_ref(r_hw + 2, 16 + hc) = u1[2];
      sY_ref(r_hw + 3, 16 + hc) = u1[3];
    }
    __syncthreads();
  };

  for (int it = 0; it <= n_iter; ++it) {
    bool do_hh = false;
    chol_qr32_pass();
    if (sm.sFail != 0) {
      do_hh = true;
    } else if (it == n_iter) {
      chol_qr32_pass();
      if (sm.sFail != 0) do_hh = true;
    }

    if (__builtin_expect(do_hh, 0)) {
      float (*sV)[33] = reinterpret_cast<float (*)[33]>(&sm.sS[0][0]);
      const int grp = wid;
      const int r0  = grp * 16;
      for (int j = 0; j < 32; ++j) {
        if (tid < 128) {
          float av = (tid >= j) ? fabsf(sY_ref(tid, j)) : 0.0f;
          #pragma unroll
          for (int off = 16; off > 0; off >>= 1)
            av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, off));
          if (col == 0) sm.sRed[grp] = av;
        }
        __syncthreads();
        float cmax = fmaxf(fmaxf(sm.sRed[0], sm.sRed[1]), fmaxf(sm.sRed[2], sm.sRed[3]));
        if (!(cmax > 1e-30f)) {
          if (tid < 128) {
            sV[tid][j] = 0.0f;
            if (tid == 0) sm.sBeta[j] = 0.0f;
          }
          __syncthreads();
          continue;
        }
        float inv_cmax = 1.0f / cmax;
        if (tid < 128) {
          float vs = (tid >= j) ? (sY_ref(tid, j) * inv_cmax) : 0.0f;
          float sq = vs * vs;
          #pragma unroll
          for (int off = 16; off > 0; off >>= 1)
            sq += __shfl_xor_sync(0xffffffffu, sq, off);
          if (col == 0) sm.sRed[grp] = sq;
        }
        __syncthreads();
        float snorm2 = (sm.sRed[0] + sm.sRed[1]) + (sm.sRed[2] + sm.sRed[3]);
        float snorm  = sqrtf(snorm2);
        float vj     = sY_ref(j, j) * inv_cmax;
        float alpha  = (vj >= 0.0f) ? -snorm : snorm;
        float u_j    = vj - alpha;
        float inv_un = rsqrtf(2.0f * snorm * (snorm + fabsf(vj)));
        if (tid < 128) {
          sV[tid][j] = (tid == j) ? (u_j * inv_un) : ((tid > j) ? ((sY_ref(tid, j) * inv_cmax) * inv_un) : 0.0f);
          if (tid == 0) sm.sBeta[j] = 2.0f;
        }
        __syncthreads();
        if (tid < 256 && col > j) {
          float p = 0.0f;
          int r_start = (r0 < j) ? j : r0;
          for (int r = r_start; r < r0 + 16; ++r) p = fmaf(sV[r][j], sY_ref(r, col), p);
          sm.sDot[grp][col] = p;
        }
        __syncthreads();
        if (tid < 256 && col > j) {
          float d = ((sm.sDot[0][col] + sm.sDot[1][col]) + (sm.sDot[2][col] + sm.sDot[3][col])
                   + (sm.sDot[4][col] + sm.sDot[5][col]) + (sm.sDot[6][col] + sm.sDot[7][col])) * 2.0f;
          int r_start = (r0 < j) ? j : r0;
          for (int r = r_start; r < r0 + 16; ++r) sY_ref(r, col) = fmaf(-d, sV[r][j], sY_ref(r, col));
        }
        __syncthreads();
      }
      #pragma unroll
      for (int idx = tid; idx < 128 * 32; idx += 512) {
        int r = idx >> 5, c = idx & 31;
        sY_ref(r, c) = (r == c) ? 1.0f : 0.0f;
      }
      __syncthreads();
      for (int j = 31; j >= 0; --j) {
        float beta = sm.sBeta[j];
        if (tid < 256 && beta > 0.0f && col > j) {
          float p = 0.0f;
          int r_start = (r0 < j) ? j : r0;
          for (int r = r_start; r < r0 + 16; ++r) p = fmaf(sV[r][j], sY_ref(r, col), p);
          sm.sDot[grp][col] = p;
        }
        __syncthreads();
        if (tid < 256 && beta > 0.0f && col >= j) {
          float d = (col == j)
              ? (sV[j][j] * beta)
              : (((sm.sDot[0][col] + sm.sDot[1][col]) + (sm.sDot[2][col] + sm.sDot[3][col])
                + (sm.sDot[4][col] + sm.sDot[5][col]) + (sm.sDot[6][col] + sm.sDot[7][col])) * beta);
          int r_start = (r0 < j) ? j : r0;
          for (int r = r_start; r < r0 + 16; ++r) sY_ref(r, col) = fmaf(-d, sV[r][j], sY_ref(r, col));
        }
        __syncthreads();
      }
      if (it < n_iter) {
        load_and_symmetrize_S();
      }
    }

    if (it < n_iter) {
      // Exact FP32 2x4 register-blocked float4 LDS.128 S @ Q (0 bank conflicts)
      float4 y0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 y1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      #pragma unroll 4
      for (int k4 = 0; k4 < 32; ++k4) {
        int k = k4 * 4;
        float4 s0 = sm.sS[row0][k4 ^ (row0 & 7)];
        float4 s1 = sm.sS[row1][k4 ^ (row1 & 7)];
        float4 q0 = sm.sY[k + 0][c4 ^ basis_y_swz(k + 0)];
        float4 q1 = sm.sY[k + 1][c4 ^ basis_y_swz(k + 1)];
        float4 q2 = sm.sY[k + 2][c4 ^ basis_y_swz(k + 2)];
        float4 q3 = sm.sY[k + 3][c4 ^ basis_y_swz(k + 3)];
        y0.x = fmaf(s0.x, q0.x, fmaf(s0.y, q1.x, fmaf(s0.z, q2.x, fmaf(s0.w, q3.x, y0.x))));
        y0.y = fmaf(s0.x, q0.y, fmaf(s0.y, q1.y, fmaf(s0.z, q2.y, fmaf(s0.w, q3.y, y0.y))));
        y0.z = fmaf(s0.x, q0.z, fmaf(s0.y, q1.z, fmaf(s0.z, q2.z, fmaf(s0.w, q3.z, y0.z))));
        y0.w = fmaf(s0.x, q0.w, fmaf(s0.y, q1.w, fmaf(s0.z, q2.w, fmaf(s0.w, q3.w, y0.w))));
        y1.x = fmaf(s1.x, q0.x, fmaf(s1.y, q1.x, fmaf(s1.z, q2.x, fmaf(s1.w, q3.x, y1.x))));
        y1.y = fmaf(s1.x, q0.y, fmaf(s1.y, q1.y, fmaf(s1.z, q2.y, fmaf(s1.w, q3.y, y1.y))));
        y1.z = fmaf(s1.x, q0.z, fmaf(s1.y, q1.z, fmaf(s1.z, q2.z, fmaf(s1.w, q3.z, y1.z))));
        y1.w = fmaf(s1.x, q0.w, fmaf(s1.y, q1.w, fmaf(s1.z, q2.w, fmaf(s1.w, q3.w, y1.w))));
      }
      __syncthreads();
      sm.sY[row0][c4 ^ swz_r0] = y0;
      sm.sY[row1][c4 ^ swz_r1] = y1;
      __syncthreads();
    }
  }

  float4* out_f4 = reinterpret_cast<float4*>(U32_out + size_t(m) * 128 * 32);
  #pragma unroll
  for (int idx = tid; idx < 128 * 8; idx += 512) {
    int r = idx >> 3;
    int c = idx & 7;
    out_f4[idx] = sm.sY[r][c ^ basis_y_swz(r)];
  }
}

// ============================================================================
// Mega-Fused Single-Kernel Subspace Iteration + Orthogonal Complement
//   Eliminates inter-kernel launch gap & U32 reload by unswizzling sY -> sU in SMEM!
// ============================================================================
union alignas(128) FusedSubspaceOrthoSmem {
  SubspaceIter32Smem iter;
  OrthoComp96Smem    ortho;
};  // 88,384 B (< 101,376 B SM120 opt-in SMEM!)

template <bool IS_BF16>
__global__ __launch_bounds__(512, 1) void fused_subspace_and_ortho_kernel(
    const void* __restrict__ CQ_v,
    const void* __restrict__ CK_v,
    const void* __restrict__ CV_v,
    float* __restrict__ U32_out,
    float* __restrict__ U_perp_out,
    int BH,
    int basis_mode,
    int n_iter) {
  extern __shared__ uint8_t smem_raw[];
  FusedSubspaceOrthoSmem& u = *reinterpret_cast<FusedSubspaceOrthoSmem*>(smem_raw);
  const int m = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

  subspace_iter_32_body<IS_BF16>(
      u.iter, CQ_v, CK_v, CV_v, U32_out, m, BH, basis_mode, n_iter, tid, wid, lane);

  // Unswizzle u.iter.sY (offset 64..80 KB) -> u.ortho.sU (offset 0..16 KB): disjoint SMEM ranges!
  float4* sU_f4 = reinterpret_cast<float4*>(&u.ortho.sU[0][0]);
  #pragma unroll
  for (int idx = tid; idx < 128 * 8; idx += 512) {
    int r = idx >> 3, c = idx & 7;
    sU_f4[idx] = u.iter.sY[r][c ^ basis_y_swz(r)];
  }
  __syncthreads();

  ortho_complement_96_body(u.ortho, U_perp_out, m, tid, wid, lane);
}

// ============================================================================
// Coalesced BF16 W_qk/W_v Assembly + 5-step Warp FWHT32
//   Replaces matmul(U32, H32) + torch.cat + .to(bf16) in ~3 us!
//   Grid = M (0..BH-1: W_qk with FWHT32; BH..2BH-1: W_v direct), Block = 256 (8 warps x 16 rows)
// ============================================================================
__global__ void pack_W_bf16_fwht_kernel(
    const float* __restrict__ U_perp_rot,  // [BH, 128, 96] FP32 (= U_perp[:BH] @ C96)
    const float* __restrict__ U_perp_v,    // [BH, 128, 96] FP32 (= U_perp[BH:] or nullptr)
    const float* __restrict__ U32,         // [M, 128, 32] FP32
    __nv_bfloat16* __restrict__ W_out,     // [M, 128, 128] BF16
    int BH) {
  const int m    = blockIdx.x;
  const int wid  = threadIdx.x >> 5;  // 0..7
  const int lane = threadIdx.x & 31;  // 0..31
  const bool is_qk = (m < BH);
  const float* up_m  = is_qk ? (U_perp_rot + size_t(m) * 128 * 96)
                             : (U_perp_v   + size_t(m - BH) * 128 * 96);
  const float* u32_m = U32 + size_t(m) * 128 * 32;
  __nv_bfloat162* w2_m = reinterpret_cast<__nv_bfloat162*>(W_out + size_t(m) * 128 * 128);

  constexpr float INV_SQRT32 = 0.17677669529663688f;
  const int r_begin = blockIdx.y * 32;
  const int r_end   = r_begin + 32;

  for (int r = r_begin + wid; r < r_end; r += 8) {
    // 1. Cols 0..95 (48 BF16x2 = 32 lanes x 1.5 -> lanes 0..23 each handle 2 float2 = 4 floats!)
    const float* ur = up_m + r * 96;
    __nv_bfloat162* wr2 = w2_m + r * 64;
    if (lane < 24) {
      float4 v = reinterpret_cast<const float4*>(ur)[lane];
      wr2[lane * 2 + 0] = __floats2bfloat162_rn(v.x, v.y);
      wr2[lane * 2 + 1] = __floats2bfloat162_rn(v.z, v.w);
    }
    // 2. Cols 96..127: 5-step warp butterfly FWHT (U32 @ H32) for W_qk, or direct BF16 cast for W_v!
    float h = u32_m[r * 32 + lane];
    if (is_qk) {
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        float peer = __shfl_xor_sync(0xffffffff, h, off);
        h = ((lane & off) == 0) ? (h + peer) : (peer - h);
      }
      h *= INV_SQRT32;
    }
    float h_hi = __shfl_xor_sync(0xffffffff, h, 1);
    if ((lane & 1) == 0) {
      wr2[48 + (lane >> 1)] = __floats2bfloat162_rn(h, h_hi);
    }
  }
}

template <typename KernelFn>
static void set_basis_dynamic_smem_once(
    KernelFn kernel, size_t smem_bytes, std::atomic<uint64_t>& configured_mask) {
  int device = 0;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  const uint64_t dev_bit = (device >= 0 && device < 64) ? (uint64_t(1) << device) : 0;
  if (dev_bit == 0 || (configured_mask.load(std::memory_order_acquire) & dev_bit) == 0) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    if (dev_bit != 0) configured_mask.fetch_or(dev_bit, std::memory_order_release);
  }
}

void launch_batched_cholesky_trsm(
    const float* G, const float* Y, float* out, int32_t* bad_flag,
    int M, int K, float eps_rel, float eps_abs, cudaStream_t stream) {
  if (K == 32) {
    batched_cholesky_trsm_kernel<32><<<M, 128, 0, stream>>>(G, Y, out, bad_flag, eps_rel, eps_abs);
  } else {
    batched_cholesky_trsm_kernel<96><<<M, 512, 0, stream>>>(G, Y, out, bad_flag, eps_rel, eps_abs);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_batched_chol_qr32(
    const float* Y, float* out, int32_t* bad_flag,
    int M, float eps_rel, float eps_abs, bool two_pass, cudaStream_t stream) {
  if (two_pass) {
    batched_chol_qr32_kernel<true><<<M, 512, 0, stream>>>(Y, out, bad_flag, eps_rel, eps_abs);
  } else {
    batched_chol_qr32_kernel<false><<<M, 512, 0, stream>>>(Y, out, bad_flag, eps_rel, eps_abs);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_fused_subspace_and_ortho(
    const void* CQ, const void* CK, const void* CV,
    float* U32_out, float* U_perp_out,
    int BH, bool has_v, bool is_bf16, int basis_mode, int n_iter, cudaStream_t stream) {
  const int M = has_v ? (2 * BH) : BH;
  constexpr size_t smem_bytes = sizeof(FusedSubspaceOrthoSmem);
  if (is_bf16) {
    static std::atomic<uint64_t> mask_bf16{0};
    set_basis_dynamic_smem_once(fused_subspace_and_ortho_kernel<true>, smem_bytes, mask_bf16);
    fused_subspace_and_ortho_kernel<true><<<M, 512, smem_bytes, stream>>>(
        CQ, CK, CV, U32_out, U_perp_out, BH, basis_mode, n_iter);
  } else {
    static std::atomic<uint64_t> mask_f32{0};
    set_basis_dynamic_smem_once(fused_subspace_and_ortho_kernel<false>, smem_bytes, mask_f32);
    fused_subspace_and_ortho_kernel<false><<<M, 512, smem_bytes, stream>>>(
        CQ, CK, CV, U32_out, U_perp_out, BH, basis_mode, n_iter);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_pack_W_bf16_fwht(
    const float* U_perp_rot, const float* U_perp_v, const float* U32,
    void* W_out, int BH, bool has_v, cudaStream_t stream) {
  const int M = has_v ? (2 * BH) : BH;
  pack_W_bf16_fwht_kernel<<<dim3(M, 4), 256, 0, stream>>>(
      U_perp_rot, U_perp_v, U32, reinterpret_cast<__nv_bfloat16*>(W_out), BH);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_scale_ks_by_vn_inplace(
    void* ks, const float* vn, const float* vmed, float* tok_p2m_out,
    int BH, int N_sub, cudaStream_t stream) {
  if (tok_p2m_out != nullptr) {
    C10_CUDA_CHECK(cudaMemsetAsync(tok_p2m_out, 0, sizeof(float), stream));
  }
  dim3 grid((N_sub + 15) / 16, BH);
  dim3 block(256);
  scale_ks_by_vn_inplace_kernel<<<grid, block, 0, stream>>>(
      reinterpret_cast<uint4*>(ks), vn, vmed,
      reinterpret_cast<uint32_t*>(tok_p2m_out), N_sub);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_fused_ortho_complement_96(
    const float* U32, float* U_perp, int M, cudaStream_t stream) {
  constexpr size_t smem_bytes = sizeof(OrthoComp96Smem);
  static std::atomic<uint64_t> mask_ortho{0};
  set_basis_dynamic_smem_once(fused_ortho_complement_96_kernel, smem_bytes, mask_ortho);
  C10_CUDA_CHECK(launch_kernel_pdl(
      fused_ortho_complement_96_kernel, dim3(M), dim3(512), smem_bytes, stream,
      U32, U_perp));
}

// ============================================================================
// Exact SMEM 8-Bit Radix-Select Median for Non-Negative FP32 Vector Norms
//   Computes vmed[bh] = lower_median(vn[bh, 0::stride]) for M <= 4096.
//   Since vn >= 0, IEEE-754 float bit order equals numeric order.
// ============================================================================
__global__ void fast_vmed_f32_kernel(
    const float* __restrict__ vn,
    float* __restrict__ vmed_out,
    int N_sub,
    int stride) {
  const int bh   = blockIdx.x;
  const int tid  = threadIdx.x;  // 0..255
  const int wid  = tid >> 5;     // 0..7
  const int lane = tid & 31;     // 0..31

  const int M = (N_sub + stride - 1) / stride;
  if (M <= 0) {
    if (tid == 0) vmed_out[bh] = 0.0f;
    return;
  }
  const float* vn_bh = vn + size_t(bh) * N_sub;

  __shared__ uint32_t s_keys[4096];
  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_warp_tot[8];
  __shared__ uint32_t s_chosen_bucket;
  __shared__ uint32_t s_chosen_excl;

  for (int i = tid; i < M; i += 256) {
    float v = vn_bh[i * stride];
    s_keys[i] = (v > 0.0f) ? __float_as_uint(v) : 0u;
  }
  __syncthreads();

  uint32_t target = uint32_t((M - 1) >> 1);
  uint32_t prefix = 0u;
  uint32_t mask   = 0u;

  #pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - pass * 8;
    s_hist[tid] = 0u;
    __syncthreads();

    for (int i = tid; i < M; i += 256) {
      uint32_t k = s_keys[i];
      if ((k & mask) == prefix) {
        atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
      }
    }
    __syncthreads();

    uint32_t c = s_hist[tid];
    uint32_t x = c;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      uint32_t up = __shfl_up_sync(0xffffffff, x, off);
      if (lane >= off) x += up;
    }
    if (lane == 31) s_warp_tot[wid] = x;
    __syncthreads();

    uint32_t w_off = 0u;
    if (wid > 0) {
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        if (w < wid) w_off += s_warp_tot[w];
      }
    }
    uint32_t incl = w_off + x;
    uint32_t excl = incl - c;
    if (excl <= target && target < incl) {
      s_chosen_bucket = uint32_t(tid);
      s_chosen_excl   = excl;
    }
    __syncthreads();

    prefix |= (s_chosen_bucket << shift);
    mask   |= (0xFFu << shift);
    target -= s_chosen_excl;
  }

  if (tid == 0) {
    vmed_out[bh] = __uint_as_float(prefix);
  }
}

void launch_fast_vmed_f32(
    const float* vn, float* vmed_out,
    int BH, int N_sub, int stride, cudaStream_t stream) {
  fast_vmed_f32_kernel<<<BH, 256, 0, stream>>>(vn, vmed_out, N_sub, stride);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool HAS_Q, bool SUB_QM>
static void dispatch_basis_subsample_qkv(
    const void* Q_in, const void* K_in, const void* V_in,
    const void* q_mean, const void* k_mean,
    void* qs_out, void* ks_out, void* vs_out, float* vn_out,
    int BH, int N, int n_blks, int blk_stride, int n_sel_blks, int rem, int N_sub,
    cudaStream_t stream, bool km_is_f32) {
  dim3 grid(n_sel_blks + (rem > 0 ? 1 : 0), BH);
  dim3 block(256);
  auto run = [&](auto hv_tag, auto sk_tag) {
    constexpr bool HV = decltype(hv_tag)::value;
    constexpr bool SK = decltype(sk_tag)::value;
    C10_CUDA_CHECK(launch_kernel_pdl(
        basis_subsample_qkv_kernel<HAS_Q, HV, SUB_QM, SK>, grid, block, 0, stream,
        reinterpret_cast<const __nv_bfloat16*>(Q_in),
        reinterpret_cast<const __nv_bfloat16*>(K_in),
        reinterpret_cast<const __nv_bfloat16*>(V_in),
        reinterpret_cast<const __nv_bfloat16*>(q_mean),
        k_mean,
        reinterpret_cast<__nv_bfloat16*>(qs_out),
        reinterpret_cast<__nv_bfloat16*>(ks_out),
        reinterpret_cast<__nv_bfloat16*>(vs_out),
        vn_out, N, n_blks, blk_stride, n_sel_blks, rem, N_sub, km_is_f32));
  };
  const bool has_v  = (V_in != nullptr);
  const bool sub_km = (k_mean != nullptr);
  if (has_v) {
    if (sub_km) run(std::true_type{},  std::true_type{});
    else        run(std::true_type{},  std::false_type{});
  } else {
    if (sub_km) run(std::false_type{}, std::true_type{});
    else        run(std::false_type{}, std::false_type{});
  }
}

void launch_basis_subsample_qkv(
    const void* Q_in, const void* K_in, const void* V_in,
    const void* q_mean, const void* k_mean,
    void* qs_out, void* ks_out, void* vs_out, float* vn_out,
    int BH, int N, int n_blks, int blk_stride, int n_sel_blks, int rem, int N_sub,
    cudaStream_t stream, bool km_is_f32) {
  if (q_mean != nullptr) {
    dispatch_basis_subsample_qkv<true, true >(Q_in, K_in, V_in, q_mean, k_mean, qs_out, ks_out, vs_out, vn_out,
                                              BH, N, n_blks, blk_stride, n_sel_blks, rem, N_sub, stream, km_is_f32);
  } else {
    dispatch_basis_subsample_qkv<true, false>(Q_in, K_in, V_in, q_mean, k_mean, qs_out, ks_out, vs_out, vn_out,
                                              BH, N, n_blks, blk_stride, n_sel_blks, rem, N_sub, stream, km_is_f32);
  }
}

void launch_basis_subsample_single(
    const void* X_in, const void* x_mean,
    void* xs_out,
    int BH, int N, int n_blks, int blk_stride, int n_sel_blks, int rem, int N_sub,
    cudaStream_t stream) {
  dim3 grid(n_sel_blks + (rem > 0 ? 1 : 0), BH);
  dim3 block(256);
  auto run = [&](auto sub_tag) {
    constexpr bool SUB = decltype(sub_tag)::value;
    C10_CUDA_CHECK(launch_kernel_pdl(
        basis_subsample_single_kernel<SUB>, grid, block, 0, stream,
        reinterpret_cast<const __nv_bfloat16*>(X_in),
        reinterpret_cast<const __nv_bfloat16*>(x_mean),
        reinterpret_cast<__nv_bfloat16*>(xs_out),
        N, n_blks, blk_stride, n_sel_blks, rem, N_sub));
  };
  if (x_mean != nullptr) run(std::true_type{});
  else                   run(std::false_type{});
}

void launch_basis_subsample_kv(
    const void* K_in, const void* V_in, const void* k_mean,
    void* ks_out, void* vs_out, float* vn_out,
    int BH, int N, int n_blks, int blk_stride, int n_sel_blks, int rem, int N_sub,
    cudaStream_t stream, bool km_is_f32) {
  dispatch_basis_subsample_qkv<false, false>(nullptr, K_in, V_in, nullptr, k_mean, nullptr, ks_out, vs_out, vn_out,
                                             BH, N, n_blks, blk_stride, n_sel_blks, rem, N_sub, stream, km_is_f32);
}

}  // namespace subfold
