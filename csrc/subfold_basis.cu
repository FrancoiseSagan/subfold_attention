#include "nvfp4_ptx.cuh"
#include "subfold_kernels.cuh"
#include <cuda_bf16.h>
#include <math.h>

namespace subfold {

// ============================================================================
// Fused Basis Subsample + Mean Sub + Block-128 V Centering + L2 Norm
//   Replaces 8 separate PyTorch copy/mean/sub/norm kernels in compute_subfold_bases!
//   Supports Q+K+V (HAS_Q=true, N_q == N_k), K+V only (HAS_Q=false), and single-tensor Q.
// ============================================================================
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
    uint4 v = ld_global_ordered_u32x4(&reinterpret_cast<const uint4*>(x_mean + size_t(bh) * 128)[col_vec]);
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 f = bf16x2_to_f32x2_fast(b[k]);
      xm[2 * k + 0] = f.x; xm[2 * k + 1] = f.y;
    }
  }

  const uint4* X_src = reinterpret_cast<const uint4*>(X_in + (size_t(bh) * N + size_t(src_base)) * 128);
  uint4*       X_dst = reinterpret_cast<uint4*>(xs_out + (size_t(bh) * N_sub + size_t(dst_base)) * 128);

  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int r = row_grp * 8 + i;
    if (!is_tail || r < n_rows) {
      uint4 xv = X_src[r * 16 + col_vec];
      if constexpr (SUB_XM) {
        uint4 xout;
        const __nv_bfloat162* ib = reinterpret_cast<const __nv_bfloat162*>(&xv);
        __nv_bfloat162* ob       = reinterpret_cast<__nv_bfloat162*>(&xout);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          float2 f = __bfloat1622float2(ib[k]);
          ob[k] = __floats2bfloat162_rn(f.x - xm[2 * k + 0], f.y - xm[2 * k + 1]);
        }
        X_dst[r * 16 + col_vec] = xout;
      } else {
        X_dst[r * 16 + col_vec] = xv;
      }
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
    const __nv_bfloat16* __restrict__ k_mean,
    __nv_bfloat16* __restrict__ qs_out,
    __nv_bfloat16* __restrict__ ks_out,
    __nv_bfloat16* __restrict__ vs_out,
    float* __restrict__ vn_out,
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

  float qm[8], km[8];
  if constexpr (HAS_Q && SUB_QM) {
    uint4 v = ld_global_ordered_u32x4(&reinterpret_cast<const uint4*>(q_mean + size_t(bh) * 128)[col_vec]);
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 f = bf16x2_to_f32x2_fast(b[k]);
      qm[2 * k + 0] = f.x; qm[2 * k + 1] = f.y;
    }
  }
  if constexpr (SUB_KM) {
    uint4 v = ld_global_ordered_u32x4(&reinterpret_cast<const uint4*>(k_mean + size_t(bh) * 128)[col_vec]);
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 f = bf16x2_to_f32x2_fast(b[k]);
      km[2 * k + 0] = f.x; km[2 * k + 1] = f.y;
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
      if constexpr (HAS_Q) {
        uint4 qv = Q_src[r * 16 + col_vec];
        if constexpr (SUB_QM) {
          uint4 qout;
          const __nv_bfloat162* ib = reinterpret_cast<const __nv_bfloat162*>(&qv);
          __nv_bfloat162* ob       = reinterpret_cast<__nv_bfloat162*>(&qout);
          #pragma unroll
          for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(ib[k]);
            ob[k] = __floats2bfloat162_rn(f.x - qm[2 * k + 0], f.y - qm[2 * k + 1]);
          }
          Q_dst[r * 16 + col_vec] = qout;
        } else {
          Q_dst[r * 16 + col_vec] = qv;
        }
      }
      uint4 kv = K_src[r * 16 + col_vec];
      if constexpr (SUB_KM) {
        uint4 kout;
        const __nv_bfloat162* ib = reinterpret_cast<const __nv_bfloat162*>(&kv);
        __nv_bfloat162* ob       = reinterpret_cast<__nv_bfloat162*>(&kout);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          float2 f = __bfloat1622float2(ib[k]);
          ob[k] = __floats2bfloat162_rn(f.x - km[2 * k + 0], f.y - km[2 * k + 1]);
        }
        K_dst[r * 16 + col_vec] = kout;
      } else {
        K_dst[r * 16 + col_vec] = kv;
      }
    }
  }

  if constexpr (HAS_V) {
    const uint4* V_src = reinterpret_cast<const uint4*>(V_in + (size_t(bh) * N + size_t(src_base)) * 128);
    uint4*       V_dst = reinterpret_cast<uint4*>(vs_out + (size_t(bh) * N_sub + size_t(dst_base)) * 128);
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
        V_dst[r * 16 + col_vec] = out_v;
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
// All-in-One Fused Orthogonal Complement (U32 -> U_perp)
//   sU96T[32][96] eliminates 555K bank conflicts; float4 LDS.128 on sU; Warp-0 tail Chol!
// ============================================================================
struct alignas(16) OrthoComp96Smem {
  float sU[128][32];     // 16,384 B (16B-aligned -> float4 LDS.128 broadcast!)
  float sU96T[32][96];   // 12,288 B (transposed U96 -> 0 bank conflicts in G_perp & X!)
  float sL[96][97];      // 37,248 B
  float sRn2[128];       //    512 B
  int   sIdx[128];       //    512 B
  float s_inv_d[96];     //    384 B
  int   sFail;           //      4 B (Cholesky ill-conditioned fallback flag)
};  // 67,344 B (< 101,376 B SM120 opt-in SMEM!)

__global__ void fused_ortho_complement_96_kernel(
    const float* __restrict__ U32,    // [M, 128, 32]
    float* __restrict__ U_perp) {     // [M, 128, 96]
  extern __shared__ uint8_t smem_raw[];
  OrthoComp96Smem& sm = *reinterpret_cast<OrthoComp96Smem*>(smem_raw);

  const int m    = blockIdx.x;
  const int tid  = threadIdx.x;  // 0..511
  const int wid  = tid >> 5;     // 0..15
  const int lane = tid & 31;     // 0..31

  // 1. Coalesced ordered load U32[m, 0..127, 0..31] into sU[128][32] (PDL safe!)
  pdl_wait();
  const float* U_m = U32 + size_t(m) * 128 * 32;
  #pragma unroll
  for (int idx = tid; idx < 128 * 32; idx += 512) {
    sm.sU[idx >> 5][idx & 31] = ld_global_ordered_f32(&U_m[idx]);
  }
  __syncthreads();

  // 2. Row squared norms rn2[0..127] (4 threads per row -> 2-step quad reduction!)
  {
    int r = tid >> 2;        // 0..127
    int q = tid & 3;         // 0..3
    float4 v0 = reinterpret_cast<const float4*>(&sm.sU[r][q * 8])[0];
    float4 v1 = reinterpret_cast<const float4*>(&sm.sU[r][q * 8])[1];
    float s = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w,
              fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, v1.w * v1.w)))))));
    s += __shfl_xor_sync(0xffffffff, s, 1);
    s += __shfl_xor_sync(0xffffffff, s, 2);
    if (q == 0) {
      sm.sRn2[r] = s;
      sm.sIdx[r] = r;
    }
  }
  __syncthreads();

  // 3. Exact 128-element ascending Bitonic Sort -> sIdx[0..95] are exact smallest-norm indices!
  for (int k = 2; k <= 128; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      if (tid < 128) {
        int ixj = tid ^ j;
        if (ixj > tid) {
          float a = sm.sRn2[tid], b = sm.sRn2[ixj];
          int ia = sm.sIdx[tid], ib = sm.sIdx[ixj];
          bool asc = ((tid & k) == 0);
          bool do_swap = asc ? (a > b || (a == b && ia > ib))
                             : (a < b || (a == b && ia < ib));
          if (do_swap) {
            sm.sRn2[tid] = b; sm.sRn2[ixj] = a;
            sm.sIdx[tid] = ib; sm.sIdx[ixj] = ia;
          }
        }
      }
      __syncthreads();
    }
  }

  // 3b. Gather transposed U96 ONCE into contiguous sU96T[32][96] (6 floats/thread -> 0 bank conflicts below!)
  #pragma unroll
  for (int idx = tid; idx < 32 * 96; idx += 512) {
    int k = idx / 96;
    int c = idx - k * 96;
    sm.sU96T[k][c] = sm.sU[sm.sIdx[c]][k];
  }
  __syncthreads();

  // 4. Compute lower-triangular G_perp = (1 + 1e-12)*I - U96 @ U96^T directly in sL[96][97]!
  //    Uses contiguous sU96T[k][c] -> 0 bank conflicts!
  for (int y = wid; y < 48; y += 16) {
    for (int x = lane; x < 97; x += 32) {
      int r, c;
      if (x <= y) { r = y;      c = x; }
      else        { r = 95 - y; c = x - y - 1; }
      float dot = 0.0f;
      #pragma unroll 8
      for (int k = 0; k < 32; ++k) {
        dot = fmaf(sm.sU96T[k][r], sm.sU96T[k][c], dot);
      }
      sm.sL[r][c] = (r == c) ? (1.0f + 1e-12f - dot) : (-dot);
    }
  }
  if (tid == 0) sm.sFail = 0;
  __syncthreads();

  // 5. 512-thread 1-sync-per-j Cholesky on sL[96][97] (j=0..79 all 16 warps, j=80..95 Warp 0 __syncwarp!)
  //    If any pivot d <= 1e-4f (ill-conditioned/singular G_perp), abort cleanly to exact Householder QR!
  for (int j = 0; j < 80; ++j) {
    float d = sm.sL[j][j];
    if (!(d > 1e-4f)) {
      if (tid == 0) sm.sFail = 1;
      __syncthreads();
      break;
    }
    float inv_d  = rsqrtf(d);
    float inv_d2 = 1.0f / d;
    if (tid == j) sm.s_inv_d[j] = inv_d;
    int rem = 95 - j;
    int odd = rem & 1;
    int W   = odd ? rem : (rem + 1);
    int H   = odd ? ((rem + 1) >> 1) : (rem >> 1);
    int base_r = odd ? (rem - 2) : (rem - 1);
    for (int y = wid; y < H; y += 16) {
      for (int x = lane; x < W; x += 32) {
        int r_off, c_off;
        if (odd && y == H - 1) { r_off = rem - 1;     c_off = x; }
        else if (x <= y)       { r_off = y;           c_off = x; }
        else                   { r_off = base_r - y;  c_off = x - y - 1; }
        int r = j + 1 + r_off;
        int c = j + 1 + c_off;
        sm.sL[r][c] = fmaf(-(sm.sL[r][j] * inv_d2), sm.sL[c][j], sm.sL[r][c]);
      }
    }
    __syncthreads();
  }
  if (wid == 0 && sm.sFail == 0) {
    for (int j = 80; j < 96; ++j) {
      float d = sm.sL[j][j];
      if (!(d > 1e-4f)) {
        if (lane == 0) sm.sFail = 1;
        __syncwarp();
        break;
      }
      float inv_d  = rsqrtf(d);
      float inv_d2 = 1.0f / d;
      if (lane == 0) sm.s_inv_d[j] = inv_d;
      int rem = 95 - j;
      for (int r_off = 0; r_off < rem; ++r_off) {
        if (lane <= r_off) {
          int r = j + 1 + r_off;
          int c = j + 1 + lane;
          sm.sL[r][c] = fmaf(-(sm.sL[r][j] * inv_d2), sm.sL[c][j], sm.sL[r][c]);
        }
      }
      __syncwarp();
    }
  }
  __syncthreads();

  if (__builtin_expect(sm.sFail != 0, 0)) {
    // Unconditionally exact Householder QR fallback on sm.sU[128][32] -> Q[:, 32..127]!
    // Reuses sm.sL (37 KB) for sV[128][33] (16.9 KB), sm.sU96T for sDot[8][33], sm.sRn2 for sRed[4], sm.s_inv_d for sBeta[32].
    float (*sV)[33]   = reinterpret_cast<float (*)[33]>(&sm.sL[0][0]);
    float (*sDot)[33] = reinterpret_cast<float (*)[33]>(&sm.sU96T[0][0]);
    float* sRed       = sm.sRn2;
    float* sBeta      = sm.s_inv_d;
    const int grp     = wid;       // 0..7 active
    const int r0      = grp * 16;

    // 1. Unit-normalized 32-step Householder QR on sm.sU[128][32]
    for (int j = 0; j < 32; ++j) {
      if (tid < 128) {
        float av = (tid >= j) ? fabsf(sm.sU[tid][j]) : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
          av = fmaxf(av, __shfl_xor_sync(0xffffffff, av, off));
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
          sq += __shfl_xor_sync(0xffffffff, sq, off);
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

    // 2. Reconstruct 96 exact orthonormal complement columns Q[:, 32..127] in 3 chunks of 32
    float* out_m = U_perp + size_t(m) * 128 * 96;
    for (int ch = 0; ch < 3; ++ch) {
      int c_off = ch * 32;
      #pragma unroll
      for (int idx = tid; idx < 128 * 32; idx += 512) {
        int r = idx >> 5;
        int c = idx & 31;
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
        int r = idx >> 5;
        int c = idx & 31;
        out_m[r * 96 + c_off + c] = sm.sU[r][c];
      }
      __syncthreads();
    }
    return;
  }
  for (int y = wid; y < 48; y += 16) {
    for (int x = lane; x < 95; x += 32) {
      int r, c;
      if (y == 47)     { r = 95;     c = x; }
      else if (x <= y) { r = y + 1;  c = x; }
      else             { r = 94 - y; c = x - y - 1; }
      sm.sL[r][c] *= sm.s_inv_d[c];
    }
  }
  __syncthreads();

  // 6. 16-warp 4-row-at-a-time TRSM with ON-THE-FLY X = E96 - U32 @ U96^T
  //    float4 LDS.128 on sU + 0-conflict sU96T[k][lane + 0/32/64]!
  float* out_m = U_perp + size_t(m) * 128 * 96;
  const int ic0 = sm.sIdx[lane];
  const int ic1 = sm.sIdx[lane + 32];
  const int ic2 = sm.sIdx[lane + 64];

  #pragma unroll
  for (int p = 0; p < 2; ++p) {
    int r = wid * 8 + p * 4;
    float d0a = 0.0f, d1a = 0.0f, d2a = 0.0f;
    float d0b = 0.0f, d1b = 0.0f, d2b = 0.0f;
    float d0c = 0.0f, d1c = 0.0f, d2c = 0.0f;
    float d0d = 0.0f, d1d = 0.0f, d2d = 0.0f;
    #pragma unroll 4
    for (int k4 = 0; k4 < 8; ++k4) {
      int k = k4 * 4;
      float4 ua4 = reinterpret_cast<const float4*>(&sm.sU[r + 0][k])[0];
      float4 ub4 = reinterpret_cast<const float4*>(&sm.sU[r + 1][k])[0];
      float4 uc4 = reinterpret_cast<const float4*>(&sm.sU[r + 2][k])[0];
      float4 ud4 = reinterpret_cast<const float4*>(&sm.sU[r + 3][k])[0];
      const float uas[4] = {ua4.x, ua4.y, ua4.z, ua4.w};
      const float ubs[4] = {ub4.x, ub4.y, ub4.z, ub4.w};
      const float ucs[4] = {uc4.x, uc4.y, uc4.z, uc4.w};
      const float uds[4] = {ud4.x, ud4.y, ud4.z, ud4.w};
      #pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        float v0 = sm.sU96T[k + kk][lane];
        float v1 = sm.sU96T[k + kk][lane + 32];
        float v2 = sm.sU96T[k + kk][lane + 64];
        d0a = fmaf(uas[kk], v0, d0a); d1a = fmaf(uas[kk], v1, d1a); d2a = fmaf(uas[kk], v2, d2a);
        d0b = fmaf(ubs[kk], v0, d0b); d1b = fmaf(ubs[kk], v1, d1b); d2b = fmaf(ubs[kk], v2, d2b);
        d0c = fmaf(ucs[kk], v0, d0c); d1c = fmaf(ucs[kk], v1, d1c); d2c = fmaf(ucs[kk], v2, d2c);
        d0d = fmaf(uds[kk], v0, d0d); d1d = fmaf(uds[kk], v1, d1d); d2d = fmaf(uds[kk], v2, d2d);
      }
    }
    float x0a = ((r + 0) == ic0 ? 1.0f : 0.0f) - d0a, x1a = ((r + 0) == ic1 ? 1.0f : 0.0f) - d1a, x2a = ((r + 0) == ic2 ? 1.0f : 0.0f) - d2a;
    float x0b = ((r + 1) == ic0 ? 1.0f : 0.0f) - d0b, x1b = ((r + 1) == ic1 ? 1.0f : 0.0f) - d1b, x2b = ((r + 1) == ic2 ? 1.0f : 0.0f) - d2b;
    float x0c = ((r + 2) == ic0 ? 1.0f : 0.0f) - d0c, x1c = ((r + 2) == ic1 ? 1.0f : 0.0f) - d1c, x2c = ((r + 2) == ic2 ? 1.0f : 0.0f) - d2c;
    float x0d = ((r + 3) == ic0 ? 1.0f : 0.0f) - d0d, x1d = ((r + 3) == ic1 ? 1.0f : 0.0f) - d1d, x2d = ((r + 3) == ic2 ? 1.0f : 0.0f) - d2d;

    #pragma unroll 4
    for (int j = 0; j < 32; ++j) {
      float inv_dj = sm.s_inv_d[j];
      float va = __shfl_sync(0xffffffff, x0a, j) * inv_dj;
      float vb = __shfl_sync(0xffffffff, x0b, j) * inv_dj;
      float vc = __shfl_sync(0xffffffff, x0c, j) * inv_dj;
      float vd = __shfl_sync(0xffffffff, x0d, j) * inv_dj;
      if (lane == j) { x0a = va; x0b = vb; x0c = vc; x0d = vd; }
      if (lane > j) {
        float l0 = sm.sL[lane][j];
        x0a = fmaf(-l0, va, x0a); x0b = fmaf(-l0, vb, x0b);
        x0c = fmaf(-l0, vc, x0c); x0d = fmaf(-l0, vd, x0d);
      }
      float l1 = sm.sL[lane + 32][j];
      float l2 = sm.sL[lane + 64][j];
      x1a = fmaf(-l1, va, x1a); x1b = fmaf(-l1, vb, x1b); x1c = fmaf(-l1, vc, x1c); x1d = fmaf(-l1, vd, x1d);
      x2a = fmaf(-l2, va, x2a); x2b = fmaf(-l2, vb, x2b); x2c = fmaf(-l2, vc, x2c); x2d = fmaf(-l2, vd, x2d);
    }
    #pragma unroll 4
    for (int jl = 0; jl < 32; ++jl) {
      int j = 32 + jl;
      float inv_dj = sm.s_inv_d[j];
      float va = __shfl_sync(0xffffffff, x1a, jl) * inv_dj;
      float vb = __shfl_sync(0xffffffff, x1b, jl) * inv_dj;
      float vc = __shfl_sync(0xffffffff, x1c, jl) * inv_dj;
      float vd = __shfl_sync(0xffffffff, x1d, jl) * inv_dj;
      if (lane == jl) { x1a = va; x1b = vb; x1c = vc; x1d = vd; }
      if (lane > jl) {
        float l1 = sm.sL[lane + 32][j];
        x1a = fmaf(-l1, va, x1a); x1b = fmaf(-l1, vb, x1b);
        x1c = fmaf(-l1, vc, x1c); x1d = fmaf(-l1, vd, x1d);
      }
      float l2 = sm.sL[lane + 64][j];
      x2a = fmaf(-l2, va, x2a); x2b = fmaf(-l2, vb, x2b); x2c = fmaf(-l2, vc, x2c); x2d = fmaf(-l2, vd, x2d);
    }
    #pragma unroll 4
    for (int jl = 0; jl < 32; ++jl) {
      int j = 64 + jl;
      float inv_dj = sm.s_inv_d[j];
      float va = __shfl_sync(0xffffffff, x2a, jl) * inv_dj;
      float vb = __shfl_sync(0xffffffff, x2b, jl) * inv_dj;
      float vc = __shfl_sync(0xffffffff, x2c, jl) * inv_dj;
      float vd = __shfl_sync(0xffffffff, x2d, jl) * inv_dj;
      if (lane == jl) { x2a = va; x2b = vb; x2c = vc; x2d = vd; }
      if (lane > jl) {
        float l2 = sm.sL[lane + 64][j];
        x2a = fmaf(-l2, va, x2a); x2b = fmaf(-l2, vb, x2b);
        x2c = fmaf(-l2, vc, x2c); x2d = fmaf(-l2, vd, x2d);
      }
    }
    float* oa = out_m + (r + 0) * 96;
    float* ob = out_m + (r + 1) * 96;
    float* oc = out_m + (r + 2) * 96;
    float* od = out_m + (r + 3) * 96;
    oa[lane] = x0a; oa[lane + 32] = x1a; oa[lane + 64] = x2a;
    ob[lane] = x0b; ob[lane + 32] = x1b; ob[lane + 64] = x2b;
    oc[lane] = x0c; oc[lane + 32] = x1c; oc[lane + 64] = x2c;
    od[lane] = x0d; od[lane + 32] = x1d; od[lane + 64] = x2d;
  }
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
//   - Swizzled float4 sS[128][32] (0 bank conflicts!) + 16B-aligned float4 sY[128][8]!
//   - 2x4 register-blocked float4 LDS.128 S@Q (2x fewer LDS, 0 bank conflicts!)
//   - 0 bytes stack frame, 0 spills, inline exact Householder fallback!
// ============================================================================
struct alignas(128) SubspaceIter32Smem {
  float4 sS[128][32];   // 65,536 B (swizzle: sS[r][k4 ^ (r & 7)], 0 bank conflicts!)
  float4 sY[128][8];    // 16,384 B (contiguous [128][32] floats, 16B aligned, 0 conflicts!)
  float  sG[32][33];    //  4,224 B (Gram -> Cholesky L)
  float  sBeta[32];     //    128 B
  float  sDiag[128];    //    512 B
  int    sIdx[128];     //    512 B
  float  sDot[8][33];   //  1,056 B (Householder fallback)
  float  sRed[4];       //     16 B
  float  sScaleA;       //      4 B
  float  sScaleB;       //      4 B
  float  sDmax;         //      4 B
  int    sFail;         //      4 B
};  // 88,384 B (86.3 KB < 101,376 B SM120 opt-in SMEM!)

template <bool IS_BF16>
__global__ void fused_subspace_iter_32_kernel(
    const void* __restrict__ CQ_v,  // [BH, 128, 128] BF16 or FP32
    const void* __restrict__ CK_v,  // [BH, 128, 128] BF16 or FP32
    const void* __restrict__ CV_v,  // [BH, 128, 128] BF16 or FP32, or nullptr
    float* __restrict__ U32_out,    // [M, 128, 32] (M = BH or 2*BH)
    int BH,
    int basis_mode,                 // 0: sum_cov, 1: k_pca, 2: raw_concat
    int n_iter) {
  extern __shared__ uint8_t smem_raw[];
  SubspaceIter32Smem& sm = *reinterpret_cast<SubspaceIter32Smem*>(smem_raw);

  const int m   = blockIdx.x;
  const int tid = threadIdx.x;  // 0..511
  const int wid = tid >> 5;     // 0..15
  const int col = tid & 31;     // 0..31

  auto sS_ref = [&](int r, int c) __attribute__((always_inline)) -> float& {
    return reinterpret_cast<float*>(&sm.sS[r][(c >> 2) ^ (r & 7)])[c & 3];
  };
  auto sY_ref = [&](int r, int c) __attribute__((always_inline)) -> float& {
    return reinterpret_cast<float*>(&sm.sY[r][0])[c];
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

  // Helper: vectorized load into swizzled sm.sS[r][k4 ^ (r & 7)] & folded-triangle symmetrize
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
            qd += __shfl_xor_sync(0xffffffff, qd, off);
            kd += __shfl_xor_sync(0xffffffff, kd, off);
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

    // Balanced folded-triangle symmetrize for 0 <= c < r < 128 (swizzled -> near-zero bank conflicts!)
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

  // 1. Load & symmetrize S
  load_and_symmetrize_S();

  // 2. Exact 128-element descending Bitonic Sort on diagonal -> top-32 columns into sY[128][32]
  if (tid < 128) {
    sm.sDiag[tid] = sS_ref(tid, tid);
    sm.sIdx[tid]  = tid;
  }
  __syncthreads();

  for (int k = 2; k <= 128; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      if (tid < 128) {
        int ixj = tid ^ j;
        if (ixj > tid) {
          float a = sm.sDiag[tid], b = sm.sDiag[ixj];
          int ia = sm.sIdx[tid], ib = sm.sIdx[ixj];
          bool desc = ((tid & k) == 0);
          bool do_swap = desc ? (a < b || (a == b && ia > ib))
                              : (a > b || (a == b && ia < ib));
          if (do_swap) {
            sm.sDiag[tid] = b; sm.sDiag[ixj] = a;
            sm.sIdx[tid]  = ib; sm.sIdx[ixj] = ia;
          }
        }
      }
      __syncthreads();
    }
  }

  #pragma unroll
  for (int idx = tid; idx < 128 * 32; idx += 512) {
    int r = idx >> 5;
    int c = idx & 31;
    sY_ref(r, c) = sS_ref(r, sm.sIdx[c]);
  }
  __syncthreads();

  // Helper: in-place Cholesky-QR32 on sm.sY (untouched sm.sY if failed!)
  auto chol_qr32_pass = [&]() __attribute__((always_inline)) {
    const int i0 = wid, i1 = wid + 16;
    float g0 = 0.0f, g1 = 0.0f;
    #pragma unroll 8
    for (int r = 0; r < 128; ++r) {
      float yj = sY_ref(r, col);
      g0 = fmaf(sY_ref(r, i0), yj, g0);
      g1 = fmaf(sY_ref(r, i1), yj, g1);
    }
    sm.sG[i0][col] = g0;
    sm.sG[i1][col] = g1;
    __syncthreads();

    if (tid < 32) {
      float dmax = sm.sG[col][col];
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        dmax = fmaxf(dmax, __shfl_xor_sync(0xffffffff, dmax, off));
      if (tid == 0) {
        sm.sDmax = dmax;
        sm.sFail = !(dmax > 1e-24f);
      }
    }
    __syncthreads();
    if (sm.sFail) return;

    const float thresh = sm.sDmax * 1e-6f;
    for (int j = 0; j < 32; ++j) {
      float d = sm.sG[j][j];
      if (!(d > thresh)) {
        if (tid == 0) sm.sFail = 1;
        __syncthreads();
        return;
      }
      float inv_d  = rsqrtf(d);
      float inv_d2 = 1.0f / d;
      if (tid == j) sm.sBeta[j] = inv_d;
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
          sm.sG[r][c] = fmaf(-(sm.sG[r][j] * inv_d2), sm.sG[c][j], sm.sG[r][c]);
        }
      }
      __syncthreads();
    }
    if (col < 31) {
      int r, c;
      if (wid == 15)       { r = 31;       c = col; }
      else if (col <= wid) { r = wid + 1;  c = col; }
      else                 { r = 30 - wid; c = col - wid - 1; }
      sm.sG[r][c] *= sm.sBeta[c];
    }
    __syncthreads();

    const int r_base = wid * 8;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      int r = r_base + p * 4;
      float x0 = sY_ref(r + 0, col);
      float x1 = sY_ref(r + 1, col);
      float x2 = sY_ref(r + 2, col);
      float x3 = sY_ref(r + 3, col);
      #pragma unroll 4
      for (int j = 0; j < 32; ++j) {
        float inv_dj = sm.sBeta[j];
        float v0 = __shfl_sync(0xffffffff, x0, j) * inv_dj;
        float v1 = __shfl_sync(0xffffffff, x1, j) * inv_dj;
        float v2 = __shfl_sync(0xffffffff, x2, j) * inv_dj;
        float v3 = __shfl_sync(0xffffffff, x3, j) * inv_dj;
        if (col == j) { x0 = v0; x1 = v1; x2 = v2; x3 = v3; }
        if (col > j) {
          float l = sm.sG[col][j];
          x0 = fmaf(-l, v0, x0);
          x1 = fmaf(-l, v1, x1);
          x2 = fmaf(-l, v2, x2);
          x3 = fmaf(-l, v3, x3);
        }
      }
      sY_ref(r + 0, col) = x0;
      sY_ref(r + 1, col) = x1;
      sY_ref(r + 2, col) = x2;
      sY_ref(r + 3, col) = x3;
    }
    __syncthreads();
  };

  // Unified loop: it = 0..n_iter (it < n_iter: 1-pass QR32 + S@Q; it == n_iter: 2-pass exact QR32)
  const int rg   = col >> 3;           // 0..3
  const int c4   = col & 7;            // 0..7
  const int row0 = wid * 8 + rg * 2;   // 0..126 (even)
  const int row1 = row0 + 1;           // 1..127 (odd)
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
      // Exact Unit-Normalized Householder QR32 (column-max scaled -> zero FP32 -ftz=true underflow!)
      float (*sV)[33] = reinterpret_cast<float (*)[33]>(&sm.sS[0][0]);
      const int grp = wid;
      const int r0  = grp * 16;
      for (int j = 0; j < 32; ++j) {
        if (tid < 128) {
          float av = (tid >= j) ? fabsf(sY_ref(tid, j)) : 0.0f;
          #pragma unroll
          for (int off = 16; off > 0; off >>= 1)
            av = fmaxf(av, __shfl_xor_sync(0xffffffff, av, off));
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
            sq += __shfl_xor_sync(0xffffffff, sq, off);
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
          for (int r = r_start; r < r0 + 16; ++r) {
            p = fmaf(sV[r][j], sY_ref(r, col), p);
          }
          sm.sDot[grp][col] = p;
        }
        __syncthreads();
        if (tid < 256 && col > j) {
          float d = ((sm.sDot[0][col] + sm.sDot[1][col]) + (sm.sDot[2][col] + sm.sDot[3][col])
                   + (sm.sDot[4][col] + sm.sDot[5][col]) + (sm.sDot[6][col] + sm.sDot[7][col])) * 2.0f;
          int r_start = (r0 < j) ? j : r0;
          for (int r = r_start; r < r0 + 16; ++r) {
            sY_ref(r, col) = fmaf(-d, sV[r][j], sY_ref(r, col));
          }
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
      // 2x4 register-blocked float4 LDS.128 S@Q (6 LDS.128 per k4, 0 bank conflicts)
      float4 y0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 y1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      #pragma unroll 4
      for (int k4 = 0; k4 < 32; ++k4) {
        int k = k4 * 4;
        float4 s0 = sm.sS[row0][k4 ^ (row0 & 7)];
        float4 s1 = sm.sS[row1][k4 ^ (row1 & 7)];
        float4 q0 = sm.sY[k + 0][c4];
        float4 q1 = sm.sY[k + 1][c4];
        float4 q2 = sm.sY[k + 2][c4];
        float4 q3 = sm.sY[k + 3][c4];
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
      sm.sY[row0][c4] = y0;
      sm.sY[row1][c4] = y1;
      __syncthreads();
    }
  }

  // Coalesced float4 store final exact U32[m, 0..127, 0..31] + PDL trigger!
  float4* out_f4 = reinterpret_cast<float4*>(U32_out + size_t(m) * 128 * 32);
  #pragma unroll
  for (int idx = tid; idx < 128 * 8; idx += 512) {
    out_f4[idx] = sm.sY[idx >> 3][idx & 7];
  }
  pdl_trigger();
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

void launch_batched_cholesky_trsm(
    const float* G, const float* Y, float* out, int32_t* bad_flag,
    int M, int K, float eps_rel, float eps_abs, cudaStream_t stream) {
  if (K == 32) {
    batched_cholesky_trsm_kernel<32><<<M, 128, 0, stream>>>(G, Y, out, bad_flag, eps_rel, eps_abs);
  } else {
    batched_cholesky_trsm_kernel<96><<<M, 512, 0, stream>>>(G, Y, out, bad_flag, eps_rel, eps_abs);
  }
}

void launch_batched_chol_qr32(
    const float* Y, float* out, int32_t* bad_flag,
    int M, float eps_rel, float eps_abs, bool two_pass, cudaStream_t stream) {
  if (two_pass) {
    batched_chol_qr32_kernel<true><<<M, 512, 0, stream>>>(Y, out, bad_flag, eps_rel, eps_abs);
  } else {
    batched_chol_qr32_kernel<false><<<M, 512, 0, stream>>>(Y, out, bad_flag, eps_rel, eps_abs);
  }
}

void launch_fused_subspace_iter_32(
    const void* CQ, const void* CK, const void* CV,
    float* U32_out, int BH, bool has_v, bool is_bf16, int basis_mode, int n_iter, cudaStream_t stream) {
  const int M = has_v ? (2 * BH) : BH;
  constexpr size_t smem_bytes = sizeof(SubspaceIter32Smem);
  if (is_bf16) {
    static bool attr_set_bf16 = false;
    if (!attr_set_bf16) {
      cudaFuncSetAttribute(fused_subspace_iter_32_kernel<true>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
      attr_set_bf16 = true;
    }
    launch_kernel_pdl(
        fused_subspace_iter_32_kernel<true>, dim3(M), dim3(512), smem_bytes, stream,
        CQ, CK, CV, U32_out, BH, basis_mode, n_iter);
  } else {
    static bool attr_set_f32 = false;
    if (!attr_set_f32) {
      cudaFuncSetAttribute(fused_subspace_iter_32_kernel<false>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
      attr_set_f32 = true;
    }
    launch_kernel_pdl(
        fused_subspace_iter_32_kernel<false>, dim3(M), dim3(512), smem_bytes, stream,
        CQ, CK, CV, U32_out, BH, basis_mode, n_iter);
  }
}

void launch_pack_W_bf16_fwht(
    const float* U_perp_rot, const float* U_perp_v, const float* U32,
    void* W_out, int BH, bool has_v, cudaStream_t stream) {
  const int M = has_v ? (2 * BH) : BH;
  pack_W_bf16_fwht_kernel<<<dim3(M, 4), 256, 0, stream>>>(
      U_perp_rot, U_perp_v, U32, reinterpret_cast<__nv_bfloat16*>(W_out), BH);
}

void launch_scale_ks_by_vn_inplace(
    void* ks, const float* vn, const float* vmed, float* tok_p2m_out,
    int BH, int N_sub, cudaStream_t stream) {
  if (tok_p2m_out != nullptr) {
    cudaMemsetAsync(tok_p2m_out, 0, sizeof(float), stream);
  }
  dim3 grid((N_sub + 15) / 16, BH);
  dim3 block(256);
  scale_ks_by_vn_inplace_kernel<<<grid, block, 0, stream>>>(
      reinterpret_cast<uint4*>(ks), vn, vmed,
      reinterpret_cast<uint32_t*>(tok_p2m_out), N_sub);
}

void launch_fused_ortho_complement_96(
    const float* U32, float* U_perp, int M, cudaStream_t stream) {
  constexpr size_t smem_bytes = sizeof(OrthoComp96Smem);
  static bool attr_set = false;
  if (!attr_set) {
    cudaFuncSetAttribute(fused_ortho_complement_96_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    attr_set = true;
  }
  launch_kernel_pdl(
      fused_ortho_complement_96_kernel, dim3(M), dim3(512), smem_bytes, stream,
      U32, U_perp);
}

void launch_basis_subsample_qkv(
    const void* Q_in, const void* K_in, const void* V_in,
    const void* q_mean, const void* k_mean,
    void* qs_out, void* ks_out, void* vs_out, float* vn_out,
    int BH, int N, int n_blks, int blk_stride, int n_sel_blks, int rem, int N_sub,
    cudaStream_t stream) {
  int n_out_blks = n_sel_blks + (rem > 0 ? 1 : 0);
  dim3 grid(n_out_blks, BH);
  dim3 block(256);
  const bool has_v  = (V_in != nullptr);
  const bool sub_qm = (q_mean != nullptr);
  const bool sub_km = (k_mean != nullptr);
#define LAUNCH_BSUB(HV, SQ, SK) \
  launch_kernel_pdl( \
      basis_subsample_qkv_kernel<true, HV, SQ, SK>, grid, block, 0, stream, \
      reinterpret_cast<const __nv_bfloat16*>(Q_in), \
      reinterpret_cast<const __nv_bfloat16*>(K_in), \
      reinterpret_cast<const __nv_bfloat16*>(V_in), \
      reinterpret_cast<const __nv_bfloat16*>(q_mean), \
      reinterpret_cast<const __nv_bfloat16*>(k_mean), \
      reinterpret_cast<__nv_bfloat16*>(qs_out), \
      reinterpret_cast<__nv_bfloat16*>(ks_out), \
      reinterpret_cast<__nv_bfloat16*>(vs_out), \
      vn_out, N, n_blks, blk_stride, n_sel_blks, rem, N_sub)

  if (has_v) {
    if (sub_qm) {
      if (sub_km) LAUNCH_BSUB(true, true,  true);
      else        LAUNCH_BSUB(true, true,  false);
    } else {
      if (sub_km) LAUNCH_BSUB(true, false, true);
      else        LAUNCH_BSUB(true, false, false);
    }
  } else {
    if (sub_qm) {
      if (sub_km) LAUNCH_BSUB(false, true,  true);
      else        LAUNCH_BSUB(false, true,  false);
    } else {
      if (sub_km) LAUNCH_BSUB(false, false, true);
      else        LAUNCH_BSUB(false, false, false);
    }
  }
#undef LAUNCH_BSUB
}

void launch_basis_subsample_single(
    const void* X_in, const void* x_mean,
    void* xs_out,
    int BH, int N, int n_blks, int blk_stride, int n_sel_blks, int rem, int N_sub,
    cudaStream_t stream) {
  int n_out_blks = n_sel_blks + (rem > 0 ? 1 : 0);
  dim3 grid(n_out_blks, BH);
  dim3 block(256);
  if (x_mean != nullptr) {
    launch_kernel_pdl(
        basis_subsample_single_kernel<true>, grid, block, 0, stream,
        reinterpret_cast<const __nv_bfloat16*>(X_in),
        reinterpret_cast<const __nv_bfloat16*>(x_mean),
        reinterpret_cast<__nv_bfloat16*>(xs_out),
        N, n_blks, blk_stride, n_sel_blks, rem, N_sub);
  } else {
    launch_kernel_pdl(
        basis_subsample_single_kernel<false>, grid, block, 0, stream,
        reinterpret_cast<const __nv_bfloat16*>(X_in),
        static_cast<const __nv_bfloat16*>(nullptr),
        reinterpret_cast<__nv_bfloat16*>(xs_out),
        N, n_blks, blk_stride, n_sel_blks, rem, N_sub);
  }
}

void launch_basis_subsample_kv(
    const void* K_in, const void* V_in, const void* k_mean,
    void* ks_out, void* vs_out, float* vn_out,
    int BH, int N, int n_blks, int blk_stride, int n_sel_blks, int rem, int N_sub,
    cudaStream_t stream) {
  int n_out_blks = n_sel_blks + (rem > 0 ? 1 : 0);
  dim3 grid(n_out_blks, BH);
  dim3 block(256);
  const bool has_v  = (V_in != nullptr);
  const bool sub_km = (k_mean != nullptr);
#define LAUNCH_BSUB_KV(HV, SK) \
  launch_kernel_pdl( \
      basis_subsample_qkv_kernel<false, HV, false, SK>, grid, block, 0, stream, \
      static_cast<const __nv_bfloat16*>(nullptr), \
      reinterpret_cast<const __nv_bfloat16*>(K_in), \
      reinterpret_cast<const __nv_bfloat16*>(V_in), \
      static_cast<const __nv_bfloat16*>(nullptr), \
      reinterpret_cast<const __nv_bfloat16*>(k_mean), \
      static_cast<__nv_bfloat16*>(nullptr), \
      reinterpret_cast<__nv_bfloat16*>(ks_out), \
      reinterpret_cast<__nv_bfloat16*>(vs_out), \
      vn_out, N, n_blks, blk_stride, n_sel_blks, rem, N_sub)

  if (has_v) {
    if (sub_km) LAUNCH_BSUB_KV(true, true);
    else        LAUNCH_BSUB_KV(true, false);
  } else {
    if (sub_km) LAUNCH_BSUB_KV(false, true);
    else        LAUNCH_BSUB_KV(false, false);
  }
#undef LAUNCH_BSUB_KV
}

}  // namespace subfold
