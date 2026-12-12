#include "nvfp4_ptx.cuh"
#include "subfold_kernels.cuh"
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <math.h>

namespace subfold {

// ============================================================================
// Helper: quantize 16 consecutive FP32 values (held by 1 thread) to NVFP4
// ============================================================================
template <bool USE_4OVER6, bool NEED_DEQUANT>
__device__ __forceinline__ void quant_group16_thread(
    const float x[16],
    float s_glob,
    uint32_t& packed_lo,
    uint32_t& packed_hi,
    uint8_t& sf_byte,
    float dq_out[16]) {
  float amax = 0.0f;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    amax = fmaxf(amax, fabsf(x[i]));
  }
  if (amax <= 1e-12f) {
    packed_lo = 0;
    packed_hi = 0;
    sf_byte = 0;
    if constexpr (NEED_DEQUANT) {
      #pragma unroll
      for (int i = 0; i < 16; ++i) dq_out[i] = 0.0f;
    }
    return;
  }

  if constexpr (!USE_4OVER6) {
    uint8_t sf6 = cvt_f32_to_ue4m3(amax * (s_glob * (1.0f / 6.0f)));
    float s6_f = cvt_ue4m3_to_f32(sf6);
    float inv6 = (s6_f > 0.0f) ? (s_glob / s6_f) : 0.0f;
    uint32_t lo6 = cvt_f32x8_to_e2m1x8(
        x[0]*inv6, x[1]*inv6, x[2]*inv6, x[3]*inv6,
        x[4]*inv6, x[5]*inv6, x[6]*inv6, x[7]*inv6);
    uint32_t hi6 = cvt_f32x8_to_e2m1x8(
        x[8]*inv6, x[9]*inv6, x[10]*inv6, x[11]*inv6,
        x[12]*inv6, x[13]*inv6, x[14]*inv6, x[15]*inv6);
    packed_lo = lo6;
    packed_hi = hi6;
    sf_byte = sf6;
    if constexpr (NEED_DEQUANT) {
      float sc = s6_f / s_glob;
      float t0[8], t1[8];
      cvt_e2m1x8_to_f32x8(lo6, t0);
      cvt_e2m1x8_to_f32x8(hi6, t1);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        dq_out[i]     = t0[i] * sc;
        dq_out[i + 8] = t1[i] * sc;
      }
    }
    return;
  } else {
    float amax_s = amax * s_glob;
    uint16_t sf64 = cvt_f32x2_to_ue4m3x2_nonneg(amax_s * (1.0f / 6.0f), amax_s * 0.25f);
    uint8_t sf6 = static_cast<uint8_t>(sf64 & 0xffu);
    uint8_t sf4 = static_cast<uint8_t>(sf64 >> 8);
    float s6_f, s4_f;
    cvt_ue4m3x2_to_f32x2(sf64, s6_f, s4_f);
    float inv6 = (s6_f > 0.0f) ? (s_glob / s6_f) : 0.0f;
    float inv4 = (s4_f > 0.0f) ? (s_glob / s4_f) : 0.0f;
    uint32_t lo6 = cvt_f32x8_to_e2m1x8(
        x[0]*inv6, x[1]*inv6, x[2]*inv6, x[3]*inv6,
        x[4]*inv6, x[5]*inv6, x[6]*inv6, x[7]*inv6);
    uint32_t hi6 = cvt_f32x8_to_e2m1x8(
        x[8]*inv6, x[9]*inv6, x[10]*inv6, x[11]*inv6,
        x[12]*inv6, x[13]*inv6, x[14]*inv6, x[15]*inv6);
    uint32_t lo4 = cvt_f32x8_to_e2m1x8(
        x[0]*inv4, x[1]*inv4, x[2]*inv4, x[3]*inv4,
        x[4]*inv4, x[5]*inv4, x[6]*inv4, x[7]*inv4);
    uint32_t hi4 = cvt_f32x8_to_e2m1x8(
        x[8]*inv4, x[9]*inv4, x[10]*inv4, x[11]*inv4,
        x[12]*inv4, x[13]*inv4, x[14]*inv4, x[15]*inv4);

    // Half-at-a-time 4/6 MSE (16 live FP32 regs instead of 32, zero bit-extract shifts)
    float inv_sg = 1.0f / s_glob;
    float sc6 = s6_f * inv_sg;
    float sc4 = s4_f * inv_sg;

    float d6[8], d4[8];
    float e6 = 0.0f, e4 = 0.0f;
    cvt_e2m1x8_to_f32x8(lo6, d6);
    cvt_e2m1x8_to_f32x8(lo4, d4);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float r6 = fmaf(-d6[i], sc6, x[i]);
      float r4 = fmaf(-d4[i], sc4, x[i]);
      e6 = fmaf(r6, r6, e6);
      e4 = fmaf(r4, r4, e4);
    }
    cvt_e2m1x8_to_f32x8(hi6, d6);
    cvt_e2m1x8_to_f32x8(hi4, d4);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float r6 = fmaf(-d6[i], sc6, x[i + 8]);
      float r4 = fmaf(-d4[i], sc4, x[i + 8]);
      e6 = fmaf(r6, r6, e6);
      e4 = fmaf(r4, r4, e4);
    }
    const bool use4 = (e4 < e6);
    packed_lo = use4 ? lo4 : lo6;
    packed_hi = use4 ? hi4 : hi6;
    sf_byte   = use4 ? sf4 : sf6;
    if constexpr (NEED_DEQUANT) {
      float sc = use4 ? sc4 : sc6;
      float t0[8], t1[8];
      cvt_e2m1x8_to_f32x8(packed_lo, t0);
      cvt_e2m1x8_to_f32x8(packed_hi, t1);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        dq_out[i]     = t0[i] * sc;
        dq_out[i + 8] = t1[i] * sc;
      }
    }
  }
}

__device__ __forceinline__ void store_k_group_swizzled(
    uint32_t* tile_fp4, uint8_t* tile_sf,
    int r, int g, uint32_t lo, uint32_t hi, uint8_t sf) {
  int kc      = g >> 2;
  int g_in_kc = g & 3;
  int half    = g_in_kc >> 1;
  int off2    = (g_in_kc & 1) * 2;
  int r_grp   = r >> 2;
  int sub     = r & 3;
  int swz     = (sub * 2 + half) ^ (r_grp & 7);
  uint32_t* dst = tile_fp4 + kc * 1024 + r_grp * 32 + swz * 4 + off2;
  *reinterpret_cast<uint2*>(dst) = make_uint2(lo, hi);
  tile_sf[kc * 512 + r * 4 + g_in_kc] = sf;
}

// ============================================================================
// High-Occupancy Direct Dual-NVFP4 192-dim QK Pack + Early PDL Trigger
//   - Full occupancy (6 CTAs/SM, 40-44 regs) -> peak L2/DRAM throughput across all N!
//   - Fires pdl_trigger() right after loading X_rot/s_mean/s_glob so next kernel overlaps quant ALU tail!
//   - PDL_PRELOAD=true: loads X_rot from L2 BEFORE pdl_wait() to hide finalize_k_sglob!
// ============================================================================
template <bool IS_Q, bool USE_4OVER6, bool SUB_MEAN, bool READ_AMAX = false, bool PDL_PRELOAD = false>
__global__ void pack_qk_192_kernel(
    const __nv_bfloat16* __restrict__ X_rot,
    uint32_t* __restrict__ X_fp4,
    uint8_t* __restrict__ X_sf,
    const float* __restrict__ s_glob_per_bh,
    float* __restrict__ s_glob_out,
    const float* __restrict__ mean_per_bh,
    int N_stride,
    int N_pad,
    int N_valid) {
  int bh   = blockIdx.y;
  int tid  = threadIdx.x;
  int wid  = tid >> 5;
  int lane = tid & 31;
  // Warp-uniform mapping (0 warp divergence on g >= 6 dual-NVFP4 residual pass, 100% sector-coalesced!):
  //   Warps 0..3: g in 0..3 (4 threads/row x 8 rows/warp -> 128B cache-line coalesced, 1x quant)
  //   Warps 4..5: g in 4..5 (2 threads/row x 16 rows/warp -> 64B 2-sector coalesced, 1x quant)
  //   Warps 6..7: g in 6..7 (2 threads/row x 16 rows/warp -> 64B 2-sector coalesced, 2x quant)
  int row_loc, g;
  if (wid < 4) {
    row_loc = wid * 8 + (lane >> 2);
    g       = lane & 3;
  } else if (wid < 6) {
    row_loc = (wid - 4) * 16 + (lane >> 1);
    g       = 4 + (lane & 1);
  } else {
    row_loc = (wid - 6) * 16 + (lane >> 1);
    g       = 6 + (lane & 1);
  }
  int row = blockIdx.x * 32 + row_loc;
  int T   = N_pad >> 7;

  uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (PDL_PRELOAD) {
    if (row < N_valid) {
      const uint4* row_u4 = reinterpret_cast<const uint4*>(
          X_rot + (size_t(bh) * N_stride + size_t(row)) * 128);
      v0 = row_u4[g * 2 + 0];
      v1 = row_u4[g * 2 + 1];
    }
    pdl_wait();
  } else {
    pdl_wait();
    if (row < N_valid) {
      const uint4* row_u4 = reinterpret_cast<const uint4*>(
          X_rot + (size_t(bh) * N_stride + size_t(row)) * 128);
      v0 = ld_global_ordered_u32x4(&row_u4[g * 2 + 0]);
      v1 = ld_global_ordered_u32x4(&row_u4[g * 2 + 1]);
    }
  }

  __shared__ float s_mean[128];
  if constexpr (SUB_MEAN) {
    if (tid < 32) {
      reinterpret_cast<float4*>(s_mean)[tid] = ld_global_ordered_f32x4(
          &reinterpret_cast<const float4*>(mean_per_bh + size_t(bh) * 128)[tid]);
    }
    __syncthreads();
  }

  if (row >= N_pad) {
    pdl_trigger();
    return;
  }

  float s_glob;
  if constexpr (READ_AMAX) {
    s_glob = (448.0f * 6.0f) / fmaxf(ld_global_ordered_f32(&s_glob_per_bh[bh]), 1e-6f);
    if (blockIdx.x == 0 && tid == 0) {
      s_glob_out[bh] = s_glob;
    }
  } else {
    s_glob = ld_global_ordered_f32(&s_glob_per_bh[bh]);
  }
  // Early PDL trigger: all global inputs (X_rot -> v0/v1, s_mean -> SMEM, s_glob -> reg) are loaded
  // Next kernel (bmm_rot128<1/2> W load + Tile-0 MMA, or disjoint V pipeline) overlaps last-wave quant ALU tail!
  pdl_trigger();

  float x[16];
  if (row < N_valid) {
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    if constexpr (SUB_MEAN) {
      const float4* sm4 = reinterpret_cast<const float4*>(s_mean + g * 16);
      float4 ma = sm4[0], mb = sm4[1], mc = sm4[2], md = sm4[3];
      float2 f00 = bf16x2_to_f32x2_fast(b0[0]), f01 = bf16x2_to_f32x2_fast(b0[1]);
      float2 f02 = bf16x2_to_f32x2_fast(b0[2]), f03 = bf16x2_to_f32x2_fast(b0[3]);
      float2 f10 = bf16x2_to_f32x2_fast(b1[0]), f11 = bf16x2_to_f32x2_fast(b1[1]);
      float2 f12 = bf16x2_to_f32x2_fast(b1[2]), f13 = bf16x2_to_f32x2_fast(b1[3]);
      x[0]  = f00.x - ma.x; x[1]  = f00.y - ma.y; x[2]  = f01.x - ma.z; x[3]  = f01.y - ma.w;
      x[4]  = f02.x - mb.x; x[5]  = f02.y - mb.y; x[6]  = f03.x - mb.z; x[7]  = f03.y - mb.w;
      x[8]  = f10.x - mc.x; x[9]  = f10.y - mc.y; x[10] = f11.x - mc.z; x[11] = f11.y - mc.w;
      x[12] = f12.x - md.x; x[13] = f12.y - md.y; x[14] = f13.x - md.z; x[15] = f13.y - md.w;
    } else {
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 f0 = bf16x2_to_f32x2_fast(b0[k]);
        float2 f1 = bf16x2_to_f32x2_fast(b1[k]);
        x[2 * k + 0]     = f0.x;
        x[2 * k + 1]     = f0.y;
        x[8 + 2 * k + 0] = f1.x;
        x[8 + 2 * k + 1] = f1.y;
      }
    }
  } else {
    #pragma unroll
    for (int i = 0; i < 16; ++i) x[i] = 0.0f;
  }

  int t = row >> 7;
  int r = row & 127;
  uint32_t* out_fp4 = IS_Q
      ? (X_fp4 + (size_t(bh) * N_pad + size_t(row)) * 24)
      : (X_fp4 + (size_t(bh) * T + t) * 3072);
  uint8_t* out_sf = IS_Q
      ? (X_sf + (size_t(bh) * N_pad + size_t(row)) * 12)
      : (X_sf + (size_t(bh) * T + t) * 1536);

  uint32_t lo1, hi1;
  uint8_t sf1;
  float dummy[16];
  quant_group16_thread<USE_4OVER6, false>(x, s_glob, lo1, hi1, sf1, dummy);

  if (wid < 6) {
    if constexpr (IS_Q) {
      *reinterpret_cast<uint2*>(&out_fp4[g * 2]) = make_uint2(lo1, hi1);
      out_sf[g] = sf1;
    } else {
      store_k_group_swizzled(out_fp4, out_sf, r, g, lo1, hi1, sf1);
    }
  } else {
    float t0[8], t1[8], res[16];
    cvt_e2m1x8_to_f32x8(lo1, t0);
    cvt_e2m1x8_to_f32x8(hi1, t1);
    float sc = cvt_ue4m3_to_f32(sf1) / s_glob;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      res[i]     = fmaf(-t0[i], sc, x[i]);
      res[i + 8] = fmaf(-t1[i], sc, x[i + 8]);
    }
    uint32_t lo2, hi2;
    uint8_t sf2;
    quant_group16_thread<USE_4OVER6, false>(res, s_glob, lo2, hi2, sf2, dummy);
    int gg = g - 6;  // 0 or 1
    if constexpr (IS_Q) {
      *reinterpret_cast<uint2*>(&out_fp4[(6 + gg) * 2])  = make_uint2(lo1, hi1); out_sf[6 + gg]  = sf1;
      *reinterpret_cast<uint2*>(&out_fp4[(8 + gg) * 2])  = make_uint2(lo1, hi1); out_sf[8 + gg]  = sf1;
      *reinterpret_cast<uint2*>(&out_fp4[(10 + gg) * 2]) = make_uint2(lo2, hi2); out_sf[10 + gg] = sf2;
    } else {
      store_k_group_swizzled(out_fp4, out_sf, r, 6 + gg,  lo1, hi1, sf1);
      store_k_group_swizzled(out_fp4, out_sf, r, 8 + gg,  lo2, hi2, sf2);
      store_k_group_swizzled(out_fp4, out_sf, r, 10 + gg, lo1, hi1, sf1);
    }
  }
}

// ============================================================================
// Zero-Pad Coalesced 64-Row (1 kc) Paired-Row Transposed V Packing + SM120 PDL
//   - Packs adjacent rows (2*p, 2*p+1) via 1 warp-shuffle into uint32_t s_v_pair[32][128] (16,384 B)
//   - Since pi32 preserves bit 0, load_group16 issues 8 LDS.U32 instead of 16 LDS.U16 (-50% MIO ops, 0 bank conflicts!)
//   - Only half=1 writes s_sf16_hi[160] (320 B) -> total SMEM 16,704 B -> 6 CTAs/SM on VF=0!
// ============================================================================
template <bool USE_4OVER6, bool SUB_MU, bool V_FOLD, bool READ_AMAX = false, bool PDL_PRELOAD = false, bool EARLY_TRIGGER = false>
__global__ void pack_v_transposed_kernel(
    const __nv_bfloat16* __restrict__ V_rot,
    uint32_t* __restrict__ V_fp4_t,
    uint8_t* __restrict__ V_sf_t,
    const float* __restrict__ s_glob_per_bh,
    float* __restrict__ s_glob_out,
    const float* __restrict__ mu_tilde,
    int N_stride,
    int N_pad,
    int N_valid) {
  const int bh       = blockIdx.y;
  const int blk64    = blockIdx.x;  // 0 .. N_pad/64 - 1
  const int tid      = threadIdx.x; // 0 .. 255
  const int T        = N_pad >> 7;
  const int t        = blk64 >> 1;
  const int kc       = blk64 & 1;   // 0 or 1
  const int row_base = blk64 * 64;
  const bool full_valid = (row_base + 64 <= N_valid);

  __shared__ uint32_t s_v_pair[32][128]; // 16,384 B (0 bank conflicts on LDS.32 [p][d]!)
  __shared__ uint16_t s_sf16_hi[160];    //    320 B (total 16,704 B <= 16,896 B -> 6 CTAs/SM on VF=0!)

  const uint4* v_u4 = reinterpret_cast<const uint4*>(
      V_rot + (size_t(bh) * N_stride + size_t(row_base)) * 128);
  const int col_vec = tid & 15;
  const int r_base  = tid >> 4;
  const bool is_odd = (r_base & 1) != 0;
  const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);

  auto load_and_pair = [&](int i, bool ordered) __attribute__((always_inline)) {
    int r = r_base + i * 16;
    uint4 v;
    if (full_valid || (row_base + r < N_valid)) {
      v = ordered ? ld_global_ordered_u32x4(&v_u4[r * 16 + col_vec]) : v_u4[r * 16 + col_vec];
    } else {
      v = zero_u4;
    }
    uint32_t a0 = is_odd ? v.z : v.x;
    uint32_t a1 = is_odd ? v.w : v.y;
    uint32_t p0 = __shfl_xor_sync(0xffffffff, is_odd ? v.x : v.z, 16);
    uint32_t p1 = __shfl_xor_sync(0xffffffff, is_odd ? v.y : v.w, 16);
    uint32_t e0 = is_odd ? p0 : a0;
    uint32_t o0 = is_odd ? a0 : p0;
    uint32_t e1 = is_odd ? p1 : a1;
    uint32_t o1 = is_odd ? a1 : p1;
    uint32_t q0 = __byte_perm(e0, o0, 0x5410u);
    uint32_t q1 = __byte_perm(e0, o0, 0x7632u);
    uint32_t q2 = __byte_perm(e1, o1, 0x5410u);
    uint32_t q3 = __byte_perm(e1, o1, 0x7632u);
    int pair_r = r >> 1;
    int col_out = col_vec * 8 + (is_odd ? 4 : 0);
    *reinterpret_cast<uint4*>(&s_v_pair[pair_r][col_out]) = make_uint4(q0, q1, q2, q3);
  };

  if constexpr (!PDL_PRELOAD) {
    pdl_wait();
    #pragma unroll
    for (int i = 0; i < 4; ++i) load_and_pair(i, true);
  } else {
    #pragma unroll
    for (int i = 0; i < 4; ++i) load_and_pair(i, false);
  }
  __syncthreads();
  if constexpr (PDL_PRELOAD) {
    pdl_wait();
  }
  if constexpr (EARLY_TRIGGER) {
    // Disjoint next V chunk's block128_mu_amax or subfold_attn_sm120 can start prefetching DRAM immediately!
    pdl_trigger();
  }

  const int d    = tid & 127;
  const int half = tid >> 7;  // 0 or 1 (sub32 within kc: handles g_kc = 2*half and 2*half+1)

  float s_glob;
  if constexpr (READ_AMAX) {
    s_glob = (448.0f * 6.0f) / fmaxf(ld_global_ordered_f32(&s_glob_per_bh[bh]), 1e-6f);
    if (blk64 == 0 && tid == 0) {
      s_glob_out[bh] = s_glob;
    }
  } else {
    s_glob = ld_global_ordered_f32(&s_glob_per_bh[bh]);
  }
  const float mu_d = SUB_MU ? ld_global_ordered_f32(&mu_tilde[(size_t(bh) * T + t) * 128 + d]) : 0.0f;

  constexpr int TILE_U32 = V_FOLD ? 2560 : 2048;
  constexpr int KC_U32   = V_FOLD ? 1280 : 1024;
  constexpr int TILE_SF  = V_FOLD ? 1280 : 1024;
  constexpr int KC_SF    = V_FOLD ? 640  : 512;

  uint32_t* tile_fp4 = V_fp4_t + (size_t(bh) * T + t) * TILE_U32 + kc * KC_U32;
  uint32_t* tile_sf4 = reinterpret_cast<uint32_t*>(V_sf_t + (size_t(bh) * T + t) * TILE_SF + kc * KC_SF);

  auto store_fp4_u4 = [&](int d_out, uint32_t lo0, uint32_t hi0, uint32_t lo1, uint32_t hi1) {
    int d_grp = d_out >> 2;
    int sub   = d_out & 3;
    int swz   = (sub * 2 + half) ^ (d_grp & 7);
    uint32_t* dst = tile_fp4 + d_grp * 32 + swz * 4;
    *reinterpret_cast<uint4*>(dst) = make_uint4(lo0, hi0, lo1, hi1);
  };

  auto load_group16 = [&](int sub_hg, float x[16]) __attribute__((always_inline)) {
    const int base16 = half * 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      int pair_idx = base16 + (pi32(sub_hg * 16 + i * 2) >> 1);
      float2 f = bf16x2_to_f32x2_fast(s_v_pair[pair_idx][d]);
      x[2 * i + 0] = SUB_MU ? (f.x - mu_d) : f.x;
      x[2 * i + 1] = SUB_MU ? (f.y - mu_d) : f.y;
    }
  };

  uint16_t my_sf_a = 0, my_sf_b = 0;
  if constexpr (!V_FOLD) {
    float x[16], dummy[16];
    uint32_t lo0, hi0, lo1, hi1;
    uint8_t sf0, sf1;
    load_group16(0, x);
    quant_group16_thread<USE_4OVER6, false>(x, s_glob, lo0, hi0, sf0, dummy);
    load_group16(1, x);
    quant_group16_thread<USE_4OVER6, false>(x, s_glob, lo1, hi1, sf1, dummy);
    store_fp4_u4(d, lo0, hi0, lo1, hi1);
    my_sf_a = static_cast<uint16_t>(sf0) | (static_cast<uint16_t>(sf1) << 8);
    if (half == 1) s_sf16_hi[d] = my_sf_a;
  } else {
    if (d < 96) {
      float x[16], dummy[16];
      uint32_t lo0, hi0, lo1, hi1;
      uint8_t sf0, sf1;
      load_group16(0, x);
      quant_group16_thread<USE_4OVER6, false>(x, s_glob, lo0, hi0, sf0, dummy);
      load_group16(1, x);
      quant_group16_thread<USE_4OVER6, false>(x, s_glob, lo1, hi1, sf1, dummy);
      store_fp4_u4(d, lo0, hi0, lo1, hi1);
      my_sf_a = static_cast<uint16_t>(sf0) | (static_cast<uint16_t>(sf1) << 8);
      if (half == 1) s_sf16_hi[d] = my_sf_a;
    } else {
      float x[16], dq[16], res[16], dummy[16];
      uint32_t lo0a, hi0a, lo0b, hi0b, lo1a, hi1a, lo1b, hi1b;
      uint8_t sf0a, sf0b, sf1a, sf1b;
      load_group16(0, x);
      quant_group16_thread<USE_4OVER6, true>(x, s_glob, lo0a, hi0a, sf0a, dq);
      #pragma unroll
      for (int i = 0; i < 16; ++i) res[i] = x[i] - dq[i];
      quant_group16_thread<USE_4OVER6, false>(res, s_glob, lo0b, hi0b, sf0b, dummy);

      load_group16(1, x);
      quant_group16_thread<USE_4OVER6, true>(x, s_glob, lo1a, hi1a, sf1a, dq);
      #pragma unroll
      for (int i = 0; i < 16; ++i) res[i] = x[i] - dq[i];
      quant_group16_thread<USE_4OVER6, false>(res, s_glob, lo1b, hi1b, sf1b, dummy);

      store_fp4_u4(d,      lo0a, hi0a, lo1a, hi1a);
      store_fp4_u4(d + 32, lo0b, hi0b, lo1b, hi1b);
      my_sf_a = static_cast<uint16_t>(sf0a) | (static_cast<uint16_t>(sf1a) << 8);
      my_sf_b = static_cast<uint16_t>(sf0b) | (static_cast<uint16_t>(sf1b) << 8);
      if (half == 1) {
        s_sf16_hi[d]      = my_sf_a;
        s_sf16_hi[d + 32] = my_sf_b;
      }
    }
  }
  __syncthreads();
  if (half == 0) {
    tile_sf4[d] = static_cast<uint32_t>(my_sf_a) | (static_cast<uint32_t>(s_sf16_hi[d]) << 16);
    if constexpr (V_FOLD) {
      if (d >= 96) {
        tile_sf4[d + 32] = static_cast<uint32_t>(my_sf_b) | (static_cast<uint32_t>(s_sf16_hi[d + 32]) << 16);
      }
    }
  }
  if constexpr (!EARLY_TRIGGER) {
    pdl_trigger();
  }
}

template <bool ISQ, bool SUBM, bool RAMAX, bool PREL>
static void dispatch_pack_qk_u46(
    const void* X_rot, void* X_fp4, void* X_sf, const float* s_or_amax, float* s_glob_out,
    const float* mean_per_bh, int BH, int N_stride, int N_pad, int N_valid,
    bool use_4over6, cudaStream_t stream) {
  dim3 grid(N_pad / 32, BH);
  dim3 block(256);
  auto run = [&](auto u46_tag) {
    constexpr bool U46 = decltype(u46_tag)::value;
    C10_CUDA_CHECK(launch_kernel_pdl(
        pack_qk_192_kernel<ISQ, U46, SUBM, RAMAX, PREL>, grid, block, 0, stream,
        reinterpret_cast<const __nv_bfloat16*>(X_rot),
        reinterpret_cast<uint32_t*>(X_fp4),
        reinterpret_cast<uint8_t*>(X_sf), s_or_amax, s_glob_out, mean_per_bh, N_stride, N_pad, N_valid));
  };
  if (use_4over6) run(std::true_type{});
  else            run(std::false_type{});
}

void launch_pack_qk_192(
    const void* X_rot, void* X_fp4, void* X_sf, const float* s_glob,
    const float* mean_per_bh,
    int BH, int N_stride, int N_pad, int N_valid, bool is_q, bool use_4over6, cudaStream_t stream) {
  const bool sub_mean = (mean_per_bh != nullptr);
  if (is_q) {
    if (sub_mean) dispatch_pack_qk_u46<true,  true,  false, false>(X_rot, X_fp4, X_sf, s_glob, nullptr, mean_per_bh, BH, N_stride, N_pad, N_valid, use_4over6, stream);
    else          dispatch_pack_qk_u46<true,  false, false, false>(X_rot, X_fp4, X_sf, s_glob, nullptr, mean_per_bh, BH, N_stride, N_pad, N_valid, use_4over6, stream);
  } else {
    if (sub_mean) dispatch_pack_qk_u46<false, true,  false, false>(X_rot, X_fp4, X_sf, s_glob, nullptr, mean_per_bh, BH, N_stride, N_pad, N_valid, use_4over6, stream);
    else          dispatch_pack_qk_u46<false, false, false, false>(X_rot, X_fp4, X_sf, s_glob, nullptr, mean_per_bh, BH, N_stride, N_pad, N_valid, use_4over6, stream);
  }
}

void launch_pack_qk_192_pdl(
    const void* X_rot, void* X_fp4, void* X_sf, const float* s_or_amax, float* s_glob_out,
    const float* mean_per_bh,
    int BH, int N_stride, int N_pad, int N_valid, bool is_q, bool use_4over6, bool read_amax, bool pdl_preload, cudaStream_t stream) {
  const bool sub_mean = (mean_per_bh != nullptr);
  if (read_amax && !sub_mean) {
    if (is_q) {
      if (pdl_preload) dispatch_pack_qk_u46<true,  false, true, true >(X_rot, X_fp4, X_sf, s_or_amax, s_glob_out, mean_per_bh, BH, N_stride, N_pad, N_valid, use_4over6, stream);
      else             dispatch_pack_qk_u46<true,  false, true, false>(X_rot, X_fp4, X_sf, s_or_amax, s_glob_out, mean_per_bh, BH, N_stride, N_pad, N_valid, use_4over6, stream);
    } else {
      if (pdl_preload) dispatch_pack_qk_u46<false, false, true, true >(X_rot, X_fp4, X_sf, s_or_amax, s_glob_out, mean_per_bh, BH, N_stride, N_pad, N_valid, use_4over6, stream);
      else             dispatch_pack_qk_u46<false, false, true, false>(X_rot, X_fp4, X_sf, s_or_amax, s_glob_out, mean_per_bh, BH, N_stride, N_pad, N_valid, use_4over6, stream);
    }
  } else if (!is_q && !read_amax && sub_mean) {
    dispatch_pack_qk_u46<false, true, false, true>(X_rot, X_fp4, X_sf, s_or_amax, s_glob_out, mean_per_bh, BH, N_stride, N_pad, N_valid, use_4over6, stream);
  } else {
    launch_pack_qk_192(X_rot, X_fp4, X_sf, s_or_amax, mean_per_bh, BH, N_stride, N_pad, N_valid, is_q, use_4over6, stream);
  }
}

template <bool SUBM, bool RAMAX, bool PREL, bool ET>
static void dispatch_pack_v_u46_vf(
    const void* V_rot, void* V_fp4_t, void* V_sf_t, const float* s_or_amax, float* s_v_out,
    const float* mu_tilde, int BH, int N_stride, int N_pad, int N_valid,
    bool use_4over6, bool v_fold, cudaStream_t stream) {
  dim3 grid(N_pad / 64, BH);
  dim3 block(256);
  auto run = [&](auto u46_tag, auto vf_tag) {
    constexpr bool U46 = decltype(u46_tag)::value;
    constexpr bool VF  = decltype(vf_tag)::value;
    C10_CUDA_CHECK(launch_kernel_pdl(
        pack_v_transposed_kernel<U46, SUBM, VF, RAMAX, PREL, ET>, grid, block, 0, stream,
        reinterpret_cast<const __nv_bfloat16*>(V_rot),
        reinterpret_cast<uint32_t*>(V_fp4_t),
        reinterpret_cast<uint8_t*>(V_sf_t), s_or_amax, s_v_out,
        SUBM ? mu_tilde : nullptr, N_stride, N_pad, N_valid));
  };
  if (v_fold) {
    if (use_4over6) run(std::true_type{},  std::true_type{});
    else            run(std::false_type{}, std::true_type{});
  } else {
    if (use_4over6) run(std::true_type{},  std::false_type{});
    else            run(std::false_type{}, std::false_type{});
  }
}

void launch_pack_v_transposed(
    const void* V_rot, void* V_fp4_t, void* V_sf_t, const float* s_glob,
    const float* mu_tilde,
    int BH, int N_stride, int N_pad, int N_valid, bool use_4over6, bool v_fold, cudaStream_t stream) {
  if (mu_tilde != nullptr) {
    dispatch_pack_v_u46_vf<true,  false, false, false>(V_rot, V_fp4_t, V_sf_t, s_glob, nullptr, mu_tilde, BH, N_stride, N_pad, N_valid, use_4over6, v_fold, stream);
  } else {
    dispatch_pack_v_u46_vf<false, false, false, false>(V_rot, V_fp4_t, V_sf_t, s_glob, nullptr, nullptr,  BH, N_stride, N_pad, N_valid, use_4over6, v_fold, stream);
  }
}

void launch_pack_v_transposed_pdl(
    const void* V_rot, void* V_fp4_t, void* V_sf_t, const float* amax_v, float* s_v_out,
    const float* mu_tilde,
    int BH, int N_stride, int N_pad, int N_valid, bool use_4over6, bool v_fold, bool early_trigger, bool pdl_preload,
    cudaStream_t stream) {
  if (!pdl_preload) {
    if (early_trigger) dispatch_pack_v_u46_vf<true, true, false, true >(V_rot, V_fp4_t, V_sf_t, amax_v, s_v_out, mu_tilde, BH, N_stride, N_pad, N_valid, use_4over6, v_fold, stream);
    else               dispatch_pack_v_u46_vf<true, true, false, false>(V_rot, V_fp4_t, V_sf_t, amax_v, s_v_out, mu_tilde, BH, N_stride, N_pad, N_valid, use_4over6, v_fold, stream);
  } else {
    if (early_trigger) dispatch_pack_v_u46_vf<true, true, true,  true >(V_rot, V_fp4_t, V_sf_t, amax_v, s_v_out, mu_tilde, BH, N_stride, N_pad, N_valid, use_4over6, v_fold, stream);
    else               dispatch_pack_v_u46_vf<true, true, true,  false>(V_rot, V_fp4_t, V_sf_t, amax_v, s_v_out, mu_tilde, BH, N_stride, N_pad, N_valid, use_4over6, v_fold, stream);
  }
}

}  // namespace subfold
