#include "nvfp4_ptx.cuh"
#include "subfold_kernels.cuh"
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <math.h>

namespace subfold {

// ============================================================================
// Full-GPU Vectorized 128-bit (uint4) Per-BH Global Scale for Q/K/V
// ============================================================================
__global__ void compute_s_glob_3_amax_kernel(
    const uint4* __restrict__ Q_rot,
    const uint4* __restrict__ K_rot,
    const uint4* __restrict__ V_rot,
    uint32_t* __restrict__ amax_q,
    uint32_t* __restrict__ amax_k,
    uint32_t* __restrict__ amax_v,
    int num_u4_q_per_bh,
    int num_u4_k_per_bh) {
  int which = blockIdx.y;
  int bh    = blockIdx.x;
  int chunk = blockIdx.z;
  int nchunks = gridDim.z;

  int num_u4_per_bh = (which == 0) ? num_u4_q_per_bh : num_u4_k_per_bh;
  const uint4* ptr = (which == 0 ? Q_rot : (which == 1 ? K_rot : V_rot)) + size_t(bh) * num_u4_per_bh;
  uint32_t* out    = (which == 0 ? amax_q : (which == 1 ? amax_k : amax_v));

  int stride = blockDim.x * nchunks;
  int start  = chunk * blockDim.x + threadIdx.x;
  float amax = 0.0f;
  for (int i = start; i < num_u4_per_bh; i += stride) {
    uint4 v = ptr[i];
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 f = __bfloat1622float2(b[k]);
      amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
  __shared__ float smem[32];
  int wid = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) smem[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    int nwarps = blockDim.x >> 5;
    float v = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    if (threadIdx.x == 0) {
      atomicMax(&out[bh], __float_as_uint(v));
    }
  }
}

__global__ void finalize_s_glob_3_kernel(
    float* __restrict__ s_q, float* __restrict__ s_k, float* __restrict__ s_v, int BH) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < BH) {
    s_q[i] = (448.0f * 6.0f) / fmaxf(s_q[i], 1e-6f);
    s_k[i] = (448.0f * 6.0f) / fmaxf(s_k[i], 1e-6f);
    s_v[i] = (448.0f * 6.0f) / fmaxf(s_v[i], 1e-6f);
  }
}

__global__ void finalize_s_glob_1_kernel(float* __restrict__ s, int BH) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < BH) {
    s[i] = (448.0f * 6.0f) / fmaxf(s[i], 1e-6f);
  }
}

__global__ void finalize_s_glob_2_kernel(
    float* __restrict__ s_q, float* __restrict__ s_k, int BH) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < BH) {
    s_q[i] = (448.0f * 6.0f) / fmaxf(s_q[i], 1e-6f);
    s_k[i] = (448.0f * 6.0f) / fmaxf(s_k[i], 1e-6f);
  }
}

// ============================================================================
// Zero-Pad N_orig-Strided Single-Tensor Global Scale (Q)
//   grid = (N_pad / 128, BH) -> X_rot has row stride N_valid (ZERO F.pad copy!)
// ============================================================================
__global__ void single_sglob_amax_kernel(
    const uint4* __restrict__ X_rot,
    uint32_t* __restrict__ amax_out,
    int N_stride,
    int N_valid) {
  int bh       = blockIdx.y;
  int blk      = blockIdx.x;
  int blk_base = blk * 128;
  int col_vec  = threadIdx.x & 15;
  int row_grp  = threadIdx.x >> 4;
  const uint4* X_u4 = X_rot + (size_t(bh) * N_stride + size_t(blk_base)) * 16;
  const bool full_valid = (blk_base + 128 <= N_valid);
  pdl_wait();
  __nv_bfloat162 amax2 = __float2bfloat162_rn(0.0f);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int r = row_grp * 8 + i;
    if (full_valid || (blk_base + r < N_valid)) {
      uint4 v = X_u4[r * 16 + col_vec];
      const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        amax2 = __hmax2(amax2, __habs2(b[k]));
      }
    }
  }
  float2 am_f = bf16x2_to_f32x2_fast(amax2);
  float local_amax = fmaxf(am_f.x, am_f.y);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffff, local_amax, off));
  __shared__ float smem[8];
  int wid = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) smem[wid] = local_amax;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1)
      v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    if (threadIdx.x == 0) atomicMax(&amax_out[bh], __float_as_uint(v));
  }
  pdl_trigger();
}

// 1-Pass Deterministic Zero-Atomic K Global Mean + Channel Min/Max -> Exact s_k
// Writes per-chunk partials [3, BH, nchunks, 128] (L2-resident, zero atomics, 100% bit-deterministic!)
__global__ void k_mean_minmax_partials_kernel(
    const uint4* __restrict__ K_rot,
    float* __restrict__ k_part_sum,
    float* __restrict__ k_part_min,
    float* __restrict__ k_part_max,
    int N_stride,
    int N_valid) {
  int bh      = blockIdx.x;
  int chunk   = blockIdx.y;
  int nchunks = gridDim.y;
  int col_vec = threadIdx.x & 15;
  int row_grp = threadIdx.x >> 4;
  const uint4* K_bh = K_rot + size_t(bh) * N_stride * 16;
  pdl_wait();
  float k_sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const __nv_bfloat162 init_mn = __float2bfloat162_rn(1e30f);
  const __nv_bfloat162 init_mx = __float2bfloat162_rn(-1e30f);
  __nv_bfloat162 k_mn2[4] = {init_mn, init_mn, init_mn, init_mn};
  __nv_bfloat162 k_mx2[4] = {init_mx, init_mx, init_mx, init_mx};
  int stride = nchunks * 16;
  for (int r = chunk * 16 + row_grp; r < N_valid; r += stride) {
    uint4 kv = K_bh[size_t(r) * 16 + col_vec];
    const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 kf = bf16x2_to_f32x2_fast(kb[k]);
      k_sum[2 * k + 0] += kf.x;
      k_sum[2 * k + 1] += kf.y;
      k_mn2[k] = __hmin2(k_mn2[k], kb[k]);
      k_mx2[k] = __hmax2(k_mx2[k], kb[k]);
    }
  }
  #pragma unroll
  for (int c = 0; c < 8; ++c) {
    k_sum[c] += __shfl_xor_sync(0xffffffff, k_sum[c], 16);
  }
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    uint32_t mn_u = *reinterpret_cast<const uint32_t*>(&k_mn2[k]);
    uint32_t mx_u = *reinterpret_cast<const uint32_t*>(&k_mx2[k]);
    uint32_t p_mn = __shfl_xor_sync(0xffffffff, mn_u, 16);
    uint32_t p_mx = __shfl_xor_sync(0xffffffff, mx_u, 16);
    k_mn2[k] = __hmin2(k_mn2[k], *reinterpret_cast<const __nv_bfloat162*>(&p_mn));
    k_mx2[k] = __hmax2(k_mx2[k], *reinterpret_cast<const __nv_bfloat162*>(&p_mx));
  }
  __shared__ float          s_ksum[8][128];
  __shared__ __nv_bfloat162 s_kmn2[8][64];
  __shared__ __nv_bfloat162 s_kmx2[8][64];
  if ((row_grp & 1) == 0) {
    int slot = row_grp >> 1;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
      s_ksum[slot][col_vec * 8 + c] = k_sum[c];
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      s_kmn2[slot][col_vec * 4 + k] = k_mn2[k];
      s_kmx2[slot][col_vec * 4 + k] = k_mx2[k];
    }
  }
  __syncthreads();
  if (row_grp == 0) {
    size_t base = (size_t(bh) * nchunks + chunk) * 128;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      int col2 = col_vec * 4 + k;
      int col0 = col2 * 2;
      float s0 = (s_ksum[0][col0] + s_ksum[1][col0]) + (s_ksum[2][col0] + s_ksum[3][col0])
               + (s_ksum[4][col0] + s_ksum[5][col0]) + (s_ksum[6][col0] + s_ksum[7][col0]);
      float s1 = (s_ksum[0][col0 + 1] + s_ksum[1][col0 + 1]) + (s_ksum[2][col0 + 1] + s_ksum[3][col0 + 1])
               + (s_ksum[4][col0 + 1] + s_ksum[5][col0 + 1]) + (s_ksum[6][col0 + 1] + s_ksum[7][col0 + 1]);
      __nv_bfloat162 mn2 = __hmin2(
          __hmin2(__hmin2(s_kmn2[0][col2], s_kmn2[1][col2]), __hmin2(s_kmn2[2][col2], s_kmn2[3][col2])),
          __hmin2(__hmin2(s_kmn2[4][col2], s_kmn2[5][col2]), __hmin2(s_kmn2[6][col2], s_kmn2[7][col2])));
      __nv_bfloat162 mx2 = __hmax2(
          __hmax2(__hmax2(s_kmx2[0][col2], s_kmx2[1][col2]), __hmax2(s_kmx2[2][col2], s_kmx2[3][col2])),
          __hmax2(__hmax2(s_kmx2[4][col2], s_kmx2[5][col2]), __hmax2(s_kmx2[6][col2], s_kmx2[7][col2])));
      float2 mnf = bf16x2_to_f32x2_fast(mn2);
      float2 mxf = bf16x2_to_f32x2_fast(mx2);
      k_part_sum[base + col0]     = s0;
      k_part_sum[base + col0 + 1] = s1;
      k_part_min[base + col0]     = mnf.x;
      k_part_min[base + col0 + 1] = mnf.y;
      k_part_max[base + col0]     = mxf.x;
      k_part_max[base + col0 + 1] = mxf.y;
    }
  }
  pdl_trigger();
}

__global__ void finalize_k_sglob_from_partials_kernel(
    const float* __restrict__ k_part_sum,
    const float* __restrict__ k_part_min,
    const float* __restrict__ k_part_max,
    float* __restrict__ k_mean_rot,
    float* __restrict__ s_k,
    int nchunks,
    int N_valid) {
  int bh  = blockIdx.x;
  int col = threadIdx.x;  // 0..127
  size_t base = size_t(bh) * nchunks * 128 + col;
  pdl_wait();
  // Early trigger: K_rot is already finalized by bmm_rot128<1> above; lets pack_qk<K> (PDL_PRELOAD=true)
  // preload K_rot into registers on 156+ idle SMs while we reduce partials!
  pdl_trigger();
  float sum = 0.0f;
  float mn  = 1e30f;
  float mx  = -1e30f;
  #pragma unroll 4
  for (int ch = 0; ch < nchunks; ++ch) {
    size_t idx = base + size_t(ch) * 128;
    sum += ld_global_ordered_f32(&k_part_sum[idx]);
    mn   = fminf(mn, ld_global_ordered_f32(&k_part_min[idx]));
    mx   = fmaxf(mx, ld_global_ordered_f32(&k_part_max[idx]));
  }
  float mu = sum / float(N_valid > 0 ? N_valid : 1);
  k_mean_rot[size_t(bh) * 128 + col] = mu;
  float am = fmaxf(mx - mu, mu - mn);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, off));
  __shared__ float smem[4];
  int wid = col >> 5;
  if ((col & 31) == 0) smem[wid] = am;
  __syncthreads();
  if (col == 0) {
    float g = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
    s_k[bh] = (448.0f * 6.0f) / fmaxf(g, 1e-6f);
  }
}

// ============================================================================
// Fused Read-Only Q amax + K Global Mean (Global-K-Only mode)
// ============================================================================
__global__ void q_amax_and_k_mean_kernel(
    const uint4* __restrict__ Q_rot,
    const uint4* __restrict__ K_rot,
    uint32_t* __restrict__ amax_q,
    float* __restrict__ k_mean_rot,
    int N,
    int N_valid) {
  int bh      = blockIdx.x;
  int chunk   = blockIdx.y;
  int nchunks = gridDim.y;

  int col_vec = threadIdx.x & 15;
  int row_grp = threadIdx.x >> 4;

  const uint4* Q_bh = Q_rot + size_t(bh) * N * 16;
  const uint4* K_bh = K_rot + size_t(bh) * N * 16;

  float q_amax = 0.0f;
  float k_sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  int stride = nchunks * 16;
  for (int r = chunk * 16 + row_grp; r < N_valid; r += stride) {
    uint4 qv = Q_bh[size_t(r) * 16 + col_vec];
    uint4 kv = K_bh[size_t(r) * 16 + col_vec];
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 qf = __bfloat1622float2(qb[k]);
      float2 kf = __bfloat1622float2(kb[k]);
      q_amax = fmaxf(q_amax, fmaxf(fabsf(qf.x), fabsf(qf.y)));
      k_sum[2 * k + 0] += kf.x;
      k_sum[2 * k + 1] += kf.y;
    }
  }

  #pragma unroll
  for (int c = 0; c < 8; ++c) {
    k_sum[c] += __shfl_xor_sync(0xffffffff, k_sum[c], 16);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    q_amax = fmaxf(q_amax, __shfl_xor_sync(0xffffffff, q_amax, off));
  }

  __shared__ float s_ksum[8][128];
  __shared__ float s_qmax[8];
  int wid = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) s_qmax[wid] = q_amax;
  if ((row_grp & 1) == 0) {
    int slot = row_grp >> 1;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
      s_ksum[slot][col_vec * 8 + c] = k_sum[c];
    }
  }
  __syncthreads();

  if (row_grp == 0) {
    float inv_n = 1.0f / float(N_valid > 0 ? N_valid : 1);
    float* km_dst = k_mean_rot + size_t(bh) * 128;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
      int col = col_vec * 8 + c;
      float s = (s_ksum[0][col] + s_ksum[1][col]) + (s_ksum[2][col] + s_ksum[3][col])
              + (s_ksum[4][col] + s_ksum[5][col]) + (s_ksum[6][col] + s_ksum[7][col]);
      atomicAdd(&km_dst[col], s * inv_n);
    }
  }
  if (threadIdx.x < 32) {
    float v = (threadIdx.x < 8) ? s_qmax[threadIdx.x] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1)
      v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    if (threadIdx.x == 0) {
      atomicMax(&amax_q[bh], __float_as_uint(v));
    }
  }
}

__global__ void k_centered_sglob_kernel(
    const uint4* __restrict__ K_rot,
    const float* __restrict__ k_mean_rot,
    uint32_t* __restrict__ amax_k,
    int N,
    int N_valid) {
  int bh      = blockIdx.x;
  int chunk   = blockIdx.y;
  int nchunks = gridDim.y;

  int col_vec = threadIdx.x & 15;
  int row_grp = threadIdx.x >> 4;

  const float4* km_f4 = reinterpret_cast<const float4*>(k_mean_rot + size_t(bh) * 128);
  float4 m0 = km_f4[col_vec * 2 + 0];
  float4 m1 = km_f4[col_vec * 2 + 1];
  float km[8] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};

  const uint4* K_bh = K_rot + size_t(bh) * N * 16;
  float amax = 0.0f;
  int stride = nchunks * 16;
  for (int r = chunk * 16 + row_grp; r < N_valid; r += stride) {
    uint4 kv = K_bh[size_t(r) * 16 + col_vec];
    const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 kf = __bfloat1622float2(kb[k]);
      amax = fmaxf(amax, fmaxf(fabsf(kf.x - km[2 * k + 0]), fabsf(kf.y - km[2 * k + 1])));
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
  __shared__ float smem[8];
  int wid = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) smem[wid] = amax;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1)
      v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    if (threadIdx.x == 0) {
      atomicMax(&amax_k[bh], __float_as_uint(v));
    }
  }
}

// ============================================================================
// Global Q + K Smooth + 1D Bias b_K [BH, N]
//   Pass 1: Read-only q_mean_rot & k_mean_rot
//   Pass 2: Read-only centered Q/K amax + 1D b_K[bh, r] = dot(q_mean, K[r] - k_mean)
// ============================================================================
__global__ void qk_means_kernel(
    const uint4* __restrict__ Q_rot,
    const uint4* __restrict__ K_rot,
    float* __restrict__ q_mean_rot,
    float* __restrict__ k_mean_rot,
    int N_q_stride,
    int N_q_valid,
    int N_k_stride,
    int N_k_valid) {
  int bh      = blockIdx.x;
  int chunk   = blockIdx.y;
  int nchunks = gridDim.y;

  int col_vec = threadIdx.x & 15;
  int row_grp = threadIdx.x >> 4;

  const uint4* Q_bh = Q_rot + size_t(bh) * N_q_stride * 16;
  const uint4* K_bh = K_rot + size_t(bh) * N_k_stride * 16;

  float q_sum[8] = {0}, k_sum[8] = {0};
  int stride = nchunks * 16;
  int N_max = (N_q_valid > N_k_valid) ? N_q_valid : N_k_valid;
  for (int r = chunk * 16 + row_grp; r < N_max; r += stride) {
    if (r < N_q_valid) {
      uint4 qv = Q_bh[size_t(r) * 16 + col_vec];
      const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 qf = __bfloat1622float2(qb[k]);
        q_sum[2 * k + 0] += qf.x; q_sum[2 * k + 1] += qf.y;
      }
    }
    if (r < N_k_valid) {
      uint4 kv = K_bh[size_t(r) * 16 + col_vec];
      const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 kf = __bfloat1622float2(kb[k]);
        k_sum[2 * k + 0] += kf.x; k_sum[2 * k + 1] += kf.y;
      }
    }
  }
  #pragma unroll
  for (int c = 0; c < 8; ++c) {
    q_sum[c] += __shfl_xor_sync(0xffffffff, q_sum[c], 16);
    k_sum[c] += __shfl_xor_sync(0xffffffff, k_sum[c], 16);
  }
  __shared__ float s_qsum[8][128];
  __shared__ float s_ksum[8][128];
  if ((row_grp & 1) == 0) {
    int slot = row_grp >> 1;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
      s_qsum[slot][col_vec * 8 + c] = q_sum[c];
      s_ksum[slot][col_vec * 8 + c] = k_sum[c];
    }
  }
  __syncthreads();
  if (row_grp == 0) {
    float inv_nq = 1.0f / float(N_q_valid > 0 ? N_q_valid : 1);
    float inv_nk = 1.0f / float(N_k_valid > 0 ? N_k_valid : 1);
    float* qm_dst = q_mean_rot + size_t(bh) * 128;
    float* km_dst = k_mean_rot + size_t(bh) * 128;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
      int col = col_vec * 8 + c;
      float qs = (s_qsum[0][col] + s_qsum[1][col]) + (s_qsum[2][col] + s_qsum[3][col])
               + (s_qsum[4][col] + s_qsum[5][col]) + (s_qsum[6][col] + s_qsum[7][col]);
      float ks = (s_ksum[0][col] + s_ksum[1][col]) + (s_ksum[2][col] + s_ksum[3][col])
               + (s_ksum[4][col] + s_ksum[5][col]) + (s_ksum[6][col] + s_ksum[7][col]);
      atomicAdd(&qm_dst[col], qs * inv_nq);
      atomicAdd(&km_dst[col], ks * inv_nk);
    }
  }
}

__global__ void qk_centered_sglob_and_bk_kernel(
    const uint4* __restrict__ Q_rot,
    const uint4* __restrict__ K_rot,
    const float* __restrict__ q_mean_rot,
    const float* __restrict__ k_mean_rot,
    uint32_t* __restrict__ amax_q,
    uint32_t* __restrict__ amax_k,
    __nv_bfloat16* __restrict__ b_k,  // [BH, N_k_pad] BF16 (only 1 MiB @ 32K!)
    int N_q_stride,
    int N_q_valid,
    int N_k_stride,
    int N_k_pad,
    int N_k_valid) {
  int bh      = blockIdx.x;
  int chunk   = blockIdx.y;
  int nchunks = gridDim.y;

  int col_vec = threadIdx.x & 15;  // 0..15 (16 lanes cover 1 full row!)
  int row_grp = threadIdx.x >> 4;  // 0..15

  const float4* qm_f4 = reinterpret_cast<const float4*>(q_mean_rot + size_t(bh) * 128);
  const float4* km_f4 = reinterpret_cast<const float4*>(k_mean_rot + size_t(bh) * 128);
  float4 q0 = qm_f4[col_vec * 2 + 0], q1 = qm_f4[col_vec * 2 + 1];
  float4 k0 = km_f4[col_vec * 2 + 0], k1 = km_f4[col_vec * 2 + 1];
  float qm[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
  float km[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};

  const uint4* Q_bh = Q_rot + size_t(bh) * N_q_stride * 16;
  const uint4* K_bh = K_rot + size_t(bh) * N_k_stride * 16;
  __nv_bfloat16* bk_bh = b_k + size_t(bh) * N_k_pad;

  float qa = 0.0f, ka = 0.0f;
  int stride = nchunks * 16;
  // Round up to a multiple of 16 so both row_grp halves of every warp remain
  // convergent through the 16-lane __shfl_xor_sync(0xffffffff, ...) below.
  int N_loop = (((N_q_valid > N_k_pad) ? N_q_valid : N_k_pad) + 15) & ~15;
  for (int r = chunk * 16 + row_grp; r < N_loop; r += stride) {
    if (r < N_q_valid) {
      uint4 qv = Q_bh[size_t(r) * 16 + col_vec];
      const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 qf = __bfloat1622float2(qb[k]);
        float qcx = qf.x - qm[2 * k + 0], qcy = qf.y - qm[2 * k + 1];
        qa = fmaxf(qa, fmaxf(fabsf(qcx), fabsf(qcy)));
      }
    }
    float dot = 0.0f;
    if (r < N_k_valid) {
      uint4 kv = K_bh[size_t(r) * 16 + col_vec];
      const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 kf = __bfloat1622float2(kb[k]);
        float kcx = kf.x - km[2 * k + 0], kcy = kf.y - km[2 * k + 1];
        ka = fmaxf(ka, fmaxf(fabsf(kcx), fabsf(kcy)));
        dot = fmaf(qm[2 * k + 0], kcx, dot);
        dot = fmaf(qm[2 * k + 1], kcy, dot);
      }
    }
    // Unconditional warp-convergent 16-lane reduction (safe for arbitrary odd N_k_valid!)
    dot += __shfl_xor_sync(0xffffffff, dot, 1);
    dot += __shfl_xor_sync(0xffffffff, dot, 2);
    dot += __shfl_xor_sync(0xffffffff, dot, 4);
    dot += __shfl_xor_sync(0xffffffff, dot, 8);
    if (col_vec == 0 && r < N_k_pad) {
      bk_bh[r] = (r < N_k_valid) ? __float2bfloat16_rn(dot) : __float2bfloat16_rn(0.0f);
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    qa = fmaxf(qa, __shfl_xor_sync(0xffffffff, qa, off));
    ka = fmaxf(ka, __shfl_xor_sync(0xffffffff, ka, off));
  }
  __shared__ float s_qa[8], s_ka[8];
  int wid = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) { s_qa[wid] = qa; s_ka[wid] = ka; }
  __syncthreads();
  if (threadIdx.x < 32) {
    float vq = (threadIdx.x < 8) ? s_qa[threadIdx.x] : 0.0f;
    float vk = (threadIdx.x < 8) ? s_ka[threadIdx.x] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      vq = fmaxf(vq, __shfl_xor_sync(0xffffffff, vq, off));
      vk = fmaxf(vk, __shfl_xor_sync(0xffffffff, vk, off));
    }
    if (threadIdx.x == 0) {
      atomicMax(&amax_q[bh], __float_as_uint(vq));
      atomicMax(&amax_k[bh], __float_as_uint(vk));
    }
  }
}

// ============================================================================
// High-Occupancy 1-Pass uint4 (16B) Coalesced Block-128 Centering (BF16)
// ============================================================================
__device__ __forceinline__ void block128_reduce_sum_to_mean(
    float sum[8], float mean[8], float s_sum[8][128], int row_grp, int col_vec) {
  #pragma unroll
  for (int c = 0; c < 8; ++c) {
    sum[c] += __shfl_xor_sync(0xffffffff, sum[c], 16);
  }
  if ((row_grp & 1) == 0) {
    int slot = row_grp >> 1;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
      s_sum[slot][col_vec * 8 + c] = sum[c];
    }
  }
  __syncthreads();
  #pragma unroll
  for (int c = 0; c < 8; ++c) {
    int col = col_vec * 8 + c;
    float s = (s_sum[0][col] + s_sum[1][col]) + (s_sum[2][col] + s_sum[3][col])
            + (s_sum[4][col] + s_sum[5][col]) + (s_sum[6][col] + s_sum[7][col]);
    mean[c] = s * (1.0f / 128.0f);
  }
}

__global__ void block128_center_kernel(
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ X_c,
    __nv_bfloat16* __restrict__ X_bar,
    int N) {
  int bh  = blockIdx.y;
  int blk = blockIdx.x;
  int T   = N >> 7;

  int col_vec = threadIdx.x & 15;
  int row_grp = threadIdx.x >> 4;

  const uint4* X_u4   = reinterpret_cast<const uint4*>(X   + (size_t(bh) * N + size_t(blk) * 128) * 128);
  uint4*       Xc_u4  = reinterpret_cast<uint4*>(      X_c + (size_t(bh) * N + size_t(blk) * 128) * 128);

  uint4 rows_buf[8];
  float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int r = row_grp * 8 + i;
    uint4 v = X_u4[r * 16 + col_vec];
    rows_buf[i] = v;
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 f = __bfloat1622float2(b[k]);
      sum[2 * k + 0] += f.x;
      sum[2 * k + 1] += f.y;
    }
  }

  __shared__ float s_sum[8][128];
  float mean[8];
  block128_reduce_sum_to_mean(sum, mean, s_sum, row_grp, col_vec);

  if (row_grp == 0) {
    uint4 m_u4;
    __nv_bfloat162* mb = reinterpret_cast<__nv_bfloat162*>(&m_u4);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      mb[k] = __floats2bfloat162_rn(mean[2 * k + 0], mean[2 * k + 1]);
    }
    uint4* Xb_u4 = reinterpret_cast<uint4*>(X_bar + (size_t(bh) * T + blk) * 128);
    Xb_u4[col_vec] = m_u4;
  }

  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int r = row_grp * 8 + i;
    uint4 v = rows_buf[i];
    uint4 out_v;
    const __nv_bfloat162* ib = reinterpret_cast<const __nv_bfloat162*>(&v);
    __nv_bfloat162*       ob = reinterpret_cast<__nv_bfloat162*>(&out_v);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 f = __bfloat1622float2(ib[k]);
      ob[k] = __floats2bfloat162_rn(f.x - mean[2 * k + 0], f.y - mean[2 * k + 1]);
    }
    Xc_u4[r * 16 + col_vec] = out_v;
  }
}

// ============================================================================
// Zero-Write, Zero-Pad Block-128 V mu_tilde + s_v_glob
//   V_rot has row stride N_stride (== N_orig, ZERO F.pad copy!).
//   Uses exact 1/128 zero-padded shrinkage mean on partial tail block.
// ============================================================================
template <bool WRITE_VC, bool DO_PDL_WAIT = true>
__global__ void block128_center_f32_sglob_kernel(
    const __nv_bfloat16* __restrict__ V_rot,
    __nv_bfloat16* __restrict__ V_rot_c,
    float* __restrict__ mu_tilde,
    uint32_t* __restrict__ amax_v,
    int N_stride,
    int N_valid,
    int T) {
  int bh  = blockIdx.y;
  int blk = blockIdx.x;
  int blk_base = blk * 128;
  const bool full_valid = (blk_base + 128 <= N_valid);

  int col_vec = threadIdx.x & 15;
  int row_grp = threadIdx.x >> 4;

  const uint4* X_u4  = reinterpret_cast<const uint4*>(V_rot + (size_t(bh) * N_stride + size_t(blk_base)) * 128);
  uint4*       Xc_u4 = WRITE_VC ? reinterpret_cast<uint4*>(V_rot_c + (size_t(bh) * N_stride + size_t(blk_base)) * 128) : nullptr;
  if constexpr (DO_PDL_WAIT) {
    pdl_wait();
  }

  uint4 rows_buf[8];
  float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);

  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int r = row_grp * 8 + i;
    uint4 v = (full_valid || (blk_base + r < N_valid)) ? X_u4[r * 16 + col_vec] : zero_u4;
    rows_buf[i] = v;
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 f = bf16x2_to_f32x2_fast(b[k]);
      sum[2 * k + 0] += f.x;
      sum[2 * k + 1] += f.y;
    }
  }

  __shared__ float s_sum[8][128];
  float mean[8];
  block128_reduce_sum_to_mean(sum, mean, s_sum, row_grp, col_vec);

  if (row_grp == 0) {
    float4* mu_f4 = reinterpret_cast<float4*>(mu_tilde + (size_t(bh) * T + blk) * 128);
    mu_f4[col_vec * 2 + 0] = make_float4(mean[0], mean[1], mean[2], mean[3]);
    mu_f4[col_vec * 2 + 1] = make_float4(mean[4], mean[5], mean[6], mean[7]);
  }
  // Non-thrashing early PDL trigger: all DRAM reads (rows_buf) are done; remaining work is ALU/SMEM amax
  // Transitive PDL safety: ensure overlapped pack_qk<K> has exited before triggering pack_v_transposed!
  if constexpr (!WRITE_VC) {
    if constexpr (!DO_PDL_WAIT) {
      pdl_wait();
    }
    pdl_trigger();
  }

  float local_amax = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int r = row_grp * 8 + i;
    uint4 v = rows_buf[i];
    const __nv_bfloat162* ib = reinterpret_cast<const __nv_bfloat162*>(&v);
    if constexpr (WRITE_VC) {
      if (full_valid || (blk_base + r < N_valid)) {
        uint4 out_v;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_v);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          float2 f = bf16x2_to_f32x2_fast(ib[k]);
          float cx = f.x - mean[2 * k + 0];
          float cy = f.y - mean[2 * k + 1];
          local_amax = fmaxf(local_amax, fmaxf(fabsf(cx), fabsf(cy)));
          ob[k] = __floats2bfloat162_rn(cx, cy);
        }
        Xc_u4[r * 16 + col_vec] = out_v;
      } else {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          local_amax = fmaxf(local_amax, fmaxf(fabsf(mean[2 * k + 0]), fabsf(mean[2 * k + 1])));
        }
      }
    } else {
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 f = bf16x2_to_f32x2_fast(ib[k]);
        local_amax = fmaxf(local_amax, fmaxf(fabsf(f.x - mean[2 * k + 0]), fabsf(f.y - mean[2 * k + 1])));
      }
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffff, local_amax, off));
  __syncthreads();
  int wid = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) s_sum[0][wid] = local_amax;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = (threadIdx.x < 8) ? s_sum[0][threadIdx.x] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1)
      v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    if (threadIdx.x == 0) {
      atomicMax(&amax_v[bh], __float_as_uint(v));
    }
  }
  if constexpr (WRITE_VC) {
    pdl_trigger();
  }
}

// ============================================================================
// Fast PDL Vectorized dim=1 Mean for [BH, N, 128] BF16 -> [BH, 128] BF16
//   Replaces slow PyTorch aten::mean (59 us @ 16K -> ~12 us, 100% deterministic!)
// ============================================================================
__global__ void mean_dim1_partials_kernel(
    const uint4* __restrict__ X,
    float* __restrict__ part_sum,
    int N) {
  int bh      = blockIdx.x;
  int chunk   = blockIdx.y;
  int nchunks = gridDim.y;
  int col_vec = threadIdx.x & 15;
  int row_grp = threadIdx.x >> 4;
  const uint4* X_bh = X + size_t(bh) * N * 16;
  float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int stride = nchunks * 16;
  for (int r = chunk * 16 + row_grp; r < N; r += stride) {
    uint4 v = X_bh[size_t(r) * 16 + col_vec];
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
  if (row_grp == 0) {
    size_t base = (size_t(bh) * nchunks + chunk) * 128;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
      int col = col_vec * 8 + c;
      float s = (s_sum[0][col] + s_sum[1][col]) + (s_sum[2][col] + s_sum[3][col])
              + (s_sum[4][col] + s_sum[5][col]) + (s_sum[6][col] + s_sum[7][col]);
      part_sum[base + col] = s;
    }
  }
  // Transitive PDL safety: wait for prior kernel (e.g. pack_qk reading rot_buf) before triggering finalize -> bmm_rot128<1>
  pdl_wait();
  pdl_trigger();
}

__global__ void finalize_mean_dim1_bf16_kernel(
    const float* __restrict__ part_sum,
    __nv_bfloat16* __restrict__ mean_out,
    int nchunks,
    int N) {
  int bh  = blockIdx.x;
  int col = threadIdx.x;  // 0..127
  size_t base = size_t(bh) * nchunks * 128 + col;
  pdl_wait();
  pdl_trigger();  // Early PDL trigger: lets basis_subsample_qkv copy Q before its pdl_wait()
  float sum = 0.0f;
  for (int ch = 0; ch < nchunks; ++ch) {
    sum += ld_global_ordered_f32(&part_sum[base + size_t(ch) * 128]);
  }
  mean_out[size_t(bh) * 128 + col] = __float2bfloat16_rn(sum / float(N > 0 ? N : 1));
}

__global__ void finalize_mean_dim1_f32_kernel(
    const float* __restrict__ part_sum,
    float* __restrict__ mean_out,
    int nchunks,
    int N) {
  int bh  = blockIdx.x;
  int col = threadIdx.x;  // 0..127
  size_t base = size_t(bh) * nchunks * 128 + col;
  pdl_wait();
  float sum = 0.0f;
  for (int ch = 0; ch < nchunks; ++ch) {
    sum += ld_global_ordered_f32(&part_sum[base + size_t(ch) * 128]);
  }
  mean_out[size_t(bh) * 128 + col] = sum / float(N > 0 ? N : 1);
  pdl_trigger();
}

void launch_fast_mean_dim1_bf16(
    const void* X, void* mean_out, float* part_sum,
    int BH, int N, int nchunks, cudaStream_t stream) {
  C10_CUDA_CHECK(launch_kernel_pdl(
      mean_dim1_partials_kernel, dim3(BH, nchunks), dim3(256), 0, stream,
      reinterpret_cast<const uint4*>(X), part_sum, N));
  C10_CUDA_CHECK(launch_kernel_pdl(
      finalize_mean_dim1_bf16_kernel, dim3(BH), dim3(128), 0, stream,
      part_sum, reinterpret_cast<__nv_bfloat16*>(mean_out), nchunks, N));
}

void launch_fast_mean_dim1_f32(
    const void* X, float* mean_out, float* part_sum,
    int BH, int N, int nchunks, cudaStream_t stream) {
  C10_CUDA_CHECK(launch_kernel_pdl(
      mean_dim1_partials_kernel, dim3(BH, nchunks), dim3(256), 0, stream,
      reinterpret_cast<const uint4*>(X), part_sum, N));
  C10_CUDA_CHECK(launch_kernel_pdl(
      finalize_mean_dim1_f32_kernel, dim3(BH), dim3(128), 0, stream,
      part_sum, mean_out, nchunks, N));
}

void launch_mean_dim1_partials_only(
    const void* X, float* part_sum,
    int BH, int N, int nchunks, cudaStream_t stream) {
  C10_CUDA_CHECK(launch_kernel_pdl(
      mean_dim1_partials_kernel, dim3(BH, nchunks), dim3(256), 0, stream,
      reinterpret_cast<const uint4*>(X), part_sum, N));
}

// ============================================================================
// C++ Launch Wrappers
// ============================================================================
void launch_compute_s_glob_3(
    const void* Q_rot, const void* K_rot, const void* V_rot,
    float* s_q, float* s_k, float* s_v,
    int BH, int N_q, int N_k, cudaStream_t stream) {
  int num_u4_q_per_bh = (N_q * 128) / 8;
  int num_u4_k_per_bh = (N_k * 128) / 8;
  int nchunks = (BH * 3 < 188) ? ((188 + BH * 3 - 1) / (BH * 3)) : 1;
  if (nchunks > 8) nchunks = 8;
  C10_CUDA_CHECK(cudaMemsetAsync(s_q, 0, BH * sizeof(float), stream));
  C10_CUDA_CHECK(cudaMemsetAsync(s_k, 0, BH * sizeof(float), stream));
  C10_CUDA_CHECK(cudaMemsetAsync(s_v, 0, BH * sizeof(float), stream));
  dim3 grid(BH, 3, nchunks);
  dim3 block(256);
  compute_s_glob_3_amax_kernel<<<grid, block, 0, stream>>>(
      reinterpret_cast<const uint4*>(Q_rot),
      reinterpret_cast<const uint4*>(K_rot),
      reinterpret_cast<const uint4*>(V_rot),
      reinterpret_cast<uint32_t*>(s_q),
      reinterpret_cast<uint32_t*>(s_k),
      reinterpret_cast<uint32_t*>(s_v),
      num_u4_q_per_bh, num_u4_k_per_bh);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  finalize_s_glob_3_kernel<<<(BH + 255) / 256, 256, 0, stream>>>(s_q, s_k, s_v, BH);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_single_sglob(
    const void* X_rot, float* s_out, int BH, int N_stride, int N_valid, cudaStream_t stream) {
  int T = (N_valid + 127) / 128;
  C10_CUDA_CHECK(cudaMemsetAsync(s_out, 0, BH * sizeof(float), stream));
  dim3 grid(T, BH);
  dim3 block(256);
  C10_CUDA_CHECK(launch_kernel_pdl(
      single_sglob_amax_kernel, grid, block, 0, stream,
      reinterpret_cast<const uint4*>(X_rot), reinterpret_cast<uint32_t*>(s_out), N_stride, N_valid));
  finalize_s_glob_1_kernel<<<(BH + 255) / 256, 256, 0, stream>>>(s_out, BH);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int k_smooth_stats_l2_nchunks(int BH, int N_valid) {
  if (BH <= 0) BH = 1;
  // Target ~2 waves (376 blocks) across SM120's 188 SMs to minimize finalize_k_sglob serial scan!
  int target = (376 + BH - 1) / BH;
  int max_chunks = (N_valid + 63) / 64;
  if (max_chunks < 1) max_chunks = 1;
  int nc = (target < max_chunks) ? target : max_chunks;
  if (nc < 1) nc = 1;
  if (nc > 32) nc = 32;
  return nc;
}

void launch_k_smooth_stats_l2(
    const void* K_rot, float* s_k, float* k_mean_rot, float* k_partials,
    int BH, int N_stride, int N_valid, int nchunks, cudaStream_t stream) {
  size_t stride_part = size_t(BH) * nchunks * 128;
  float* k_part_sum = k_partials;
  float* k_part_min = k_partials + stride_part;
  float* k_part_max = k_partials + stride_part * 2;
  C10_CUDA_CHECK(launch_kernel_pdl(
      k_mean_minmax_partials_kernel, dim3(BH, nchunks), dim3(256), 0, stream,
      reinterpret_cast<const uint4*>(K_rot), k_part_sum, k_part_min, k_part_max, N_stride, N_valid));
  C10_CUDA_CHECK(launch_kernel_pdl(
      finalize_k_sglob_from_partials_kernel, dim3(BH), dim3(128), 0, stream,
      k_part_sum, k_part_min, k_part_max, k_mean_rot, s_k, nchunks, N_valid));
}

void launch_qk_smooth_stats(
    const void* Q_rot, const void* K_rot,
    float* s_q, float* s_k, float* k_mean_rot,
    int BH, int N, int N_valid, cudaStream_t stream) {
  int nchunks = (BH < 188) ? ((188 + BH - 1) / BH) : 1;
  if (nchunks > 16) nchunks = 16;
  int max_chunks = (N_valid + 15) / 16;
  if (max_chunks < 1) max_chunks = 1;
  if (nchunks > max_chunks) nchunks = max_chunks;

  C10_CUDA_CHECK(cudaMemsetAsync(s_q, 0, BH * sizeof(float), stream));
  C10_CUDA_CHECK(cudaMemsetAsync(s_k, 0, BH * sizeof(float), stream));
  C10_CUDA_CHECK(cudaMemsetAsync(k_mean_rot, 0, size_t(BH) * 128 * sizeof(float), stream));

  dim3 grid(BH, nchunks);
  dim3 block(256);
  q_amax_and_k_mean_kernel<<<grid, block, 0, stream>>>(
      reinterpret_cast<const uint4*>(Q_rot),
      reinterpret_cast<const uint4*>(K_rot),
      reinterpret_cast<uint32_t*>(s_q),
      k_mean_rot, N, N_valid);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  k_centered_sglob_kernel<<<grid, block, 0, stream>>>(
      reinterpret_cast<const uint4*>(K_rot),
      k_mean_rot,
      reinterpret_cast<uint32_t*>(s_k),
      N, N_valid);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  finalize_s_glob_2_kernel<<<(BH + 255) / 256, 256, 0, stream>>>(s_q, s_k, BH);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_qk_global_smooth_bk(
    const void* Q_rot, const void* K_rot,
    float* s_q, float* s_k, float* q_mean_rot, float* k_mean_rot, void* b_k,
    int BH, int N_q_stride, int N_q_valid, int N_k_stride, int N_k_pad, int N_k_valid, cudaStream_t stream) {
  int N_max = (N_q_valid > N_k_valid) ? N_q_valid : N_k_valid;
  int nchunks = (BH < 188) ? ((188 + BH - 1) / BH) : 1;
  if (nchunks > 16) nchunks = 16;
  int max_chunks = (N_max + 15) / 16;
  if (max_chunks < 1) max_chunks = 1;
  if (nchunks > max_chunks) nchunks = max_chunks;

  C10_CUDA_CHECK(cudaMemsetAsync(s_q, 0, BH * sizeof(float), stream));
  C10_CUDA_CHECK(cudaMemsetAsync(s_k, 0, BH * sizeof(float), stream));
  C10_CUDA_CHECK(cudaMemsetAsync(q_mean_rot, 0, size_t(BH) * 128 * sizeof(float), stream));
  C10_CUDA_CHECK(cudaMemsetAsync(k_mean_rot, 0, size_t(BH) * 128 * sizeof(float), stream));

  dim3 grid(BH, nchunks);
  dim3 block(256);
  qk_means_kernel<<<grid, block, 0, stream>>>(
      reinterpret_cast<const uint4*>(Q_rot),
      reinterpret_cast<const uint4*>(K_rot),
      q_mean_rot, k_mean_rot, N_q_stride, N_q_valid, N_k_stride, N_k_valid);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  qk_centered_sglob_and_bk_kernel<<<grid, block, 0, stream>>>(
      reinterpret_cast<const uint4*>(Q_rot),
      reinterpret_cast<const uint4*>(K_rot),
      q_mean_rot, k_mean_rot,
      reinterpret_cast<uint32_t*>(s_q),
      reinterpret_cast<uint32_t*>(s_k),
      reinterpret_cast<__nv_bfloat16*>(b_k),
      N_q_stride, N_q_valid, N_k_stride, N_k_pad, N_k_valid);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  finalize_s_glob_2_kernel<<<(BH + 255) / 256, 256, 0, stream>>>(s_q, s_k, BH);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_block128_center(
    const void* X, void* X_c, void* X_bar, int BH, int N, cudaStream_t stream) {
  dim3 grid(N / 128, BH);
  dim3 block(256);
  block128_center_kernel<<<grid, block, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(X),
      reinterpret_cast<__nv_bfloat16*>(X_c),
      reinterpret_cast<__nv_bfloat16*>(X_bar),
      N);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_block128_mu_amax_only(
    const void* V_rot, float* mu_tilde, float* amax_v,
    int BH, int N_stride, int N_valid, cudaStream_t stream) {
  int T = (N_valid + 127) / 128;
  dim3 grid(T, BH);
  dim3 block(256);
  // V_rot is read-only input (rV=0) and amax_v is pre-zeroed -> DO_PDL_WAIT=false overlaps pack_qk<K>
  C10_CUDA_CHECK(launch_kernel_pdl(
      block128_center_f32_sglob_kernel<false, false>, grid, block, 0, stream,
      reinterpret_cast<const __nv_bfloat16*>(V_rot),
      static_cast<__nv_bfloat16*>(nullptr),
      mu_tilde, reinterpret_cast<uint32_t*>(amax_v), N_stride, N_valid, T));
}

void launch_block128_center_f32_sglob(
    const void* V_rot, void* V_rot_c, float* mu_tilde, float* s_v,
    int BH, int N_stride, int N_valid, cudaStream_t stream) {
  int T = (N_valid + 127) / 128;
  C10_CUDA_CHECK(cudaMemsetAsync(s_v, 0, BH * sizeof(float), stream));
  dim3 grid(T, BH);
  dim3 block(256);
  if (V_rot_c != nullptr) {
    C10_CUDA_CHECK(launch_kernel_pdl(
        block128_center_f32_sglob_kernel<true>, grid, block, 0, stream,
        reinterpret_cast<const __nv_bfloat16*>(V_rot),
        reinterpret_cast<__nv_bfloat16*>(V_rot_c),
        mu_tilde, reinterpret_cast<uint32_t*>(s_v), N_stride, N_valid, T));
  } else {
    C10_CUDA_CHECK(launch_kernel_pdl(
        block128_center_f32_sglob_kernel<false>, grid, block, 0, stream,
        reinterpret_cast<const __nv_bfloat16*>(V_rot),
        static_cast<__nv_bfloat16*>(nullptr),
        mu_tilde, reinterpret_cast<uint32_t*>(s_v), N_stride, N_valid, T));
  }
  finalize_s_glob_1_kernel<<<(BH + 255) / 256, 256, 0, stream>>>(s_v, BH);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace subfold
