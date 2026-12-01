#include "nvfp4_ptx.cuh"
#include "subfold_kernels.cuh"
#include <cuda_bf16.h>
#include <math.h>
#include <type_traits>

namespace subfold {

// ============================================================================
// Pure-NVFP4 native PTX pair dequant from swizzled pi32-permuted VStage SMEM
// ============================================================================
template <int V_DGRP, int V_DIM>
__device__ __forceinline__ void smem_dequant_v128_swz_pair(
    const uint32_t v_fp4[2][V_DGRP][8][4],
    const uint32_t v_sf[2][V_DIM],
    int d0, int kc, int half, int u32_in_chunk, int shift, int sf_shift,
    float& v0, float& v1) {
  int d_grp = d0 >> 2;
  int sub0  = d0 & 3;
  int sub1  = sub0 + 1;
  int swz0  = (sub0 * 2 + half) ^ (d_grp & 7);
  int swz1  = (sub1 * 2 + half) ^ (d_grp & 7);

  uint32_t nib0 = (v_fp4[kc][d_grp][swz0][u32_in_chunk] >> shift) & 0xfu;
  uint32_t nib1 = (v_fp4[kc][d_grp][swz1][u32_in_chunk] >> shift) & 0xfu;
  float q0, q1;
  cvt_e2m1x2_to_f32x2(static_cast<uint8_t>(nib0 | (nib1 << 4)), q0, q1);

  uint2 sf2 = *reinterpret_cast<const uint2*>(&v_sf[kc][d0]);
  uint32_t b0 = (sf2.x >> sf_shift) & 0xffu;
  uint32_t b1 = (sf2.y >> sf_shift) & 0xffu;
  float sf0, sf1;
  cvt_ue4m3x2_to_f32x2(static_cast<uint16_t>(b0 | (b1 << 8)), sf0, sf1);

  v0 = q0 * sf0;
  v1 = q1 * sf1;
}

// ============================================================================
// Standalone Unit-Test Kernel for SM120 NVFP4 m16n8k64 PTX Verification
// ============================================================================
__global__ void test_mma_nvfp4_16x32x64_kernel(
    const uint32_t* __restrict__ A_fp4,
    const uint32_t* __restrict__ A_sf,
    const uint32_t* __restrict__ B_fp4,
    const uint32_t* __restrict__ B_sf,
    float* __restrict__ C_out) {
  int lane = threadIdx.x & 31;
  int g    = lane >> 2;
  int tid  = lane & 3;

  uint32_t a0 = A_fp4[g * 8 + tid];
  uint32_t a1 = A_fp4[(g + 8) * 8 + tid];
  uint32_t a2 = A_fp4[g * 8 + 4 + tid];
  uint32_t a3 = A_fp4[(g + 8) * 8 + 4 + tid];

  int row_sfa = g + 8 * (tid & 1);
  uint32_t sfa = A_sf[row_sfa];

  int col_sfb = 8 * tid + g;
  uint32_t sfb = B_sf[col_sfb];

  float d[4][4] = {{0}};
  #pragma unroll
  for (int sub = 0; sub < 4; ++sub) {
    uint32_t b0 = B_fp4[(sub * 8 + g) * 8 + tid];
    uint32_t b1 = B_fp4[(sub * 8 + g) * 8 + 4 + tid];
    if (sub == 0) mma_nvfp4_m16n8k64<0>(d[0][0], d[0][1], d[0][2], d[0][3], a0, a1, a2, a3, b0, b1, 0,0,0,0, sfa, sfb);
    if (sub == 1) mma_nvfp4_m16n8k64<1>(d[1][0], d[1][1], d[1][2], d[1][3], a0, a1, a2, a3, b0, b1, 0,0,0,0, sfa, sfb);
    if (sub == 2) mma_nvfp4_m16n8k64<2>(d[2][0], d[2][1], d[2][2], d[2][3], a0, a1, a2, a3, b0, b1, 0,0,0,0, sfa, sfb);
    if (sub == 3) mma_nvfp4_m16n8k64<3>(d[3][0], d[3][1], d[3][2], d[3][3], a0, a1, a2, a3, b0, b1, 0,0,0,0, sfa, sfb);
  }
  #pragma unroll
  for (int sub = 0; sub < 4; ++sub) {
    C_out[g * 32 + sub * 8 + 2 * tid + 0]       = d[sub][0];
    C_out[g * 32 + sub * 8 + 2 * tid + 1]       = d[sub][1];
    C_out[(g + 8) * 32 + sub * 8 + 2 * tid + 0] = d[sub][2];
    C_out[(g + 8) * 32 + sub * 8 + 2 * tid + 1] = d[sub][3];
  }
}

void launch_test_mma_nvfp4(
    const void* A_fp4, const void* A_sf, const void* B_fp4, const void* B_sf,
    void* C_out, cudaStream_t stream) {
  test_mma_nvfp4_16x32x64_kernel<<<1, 32, 0, stream>>>(
      reinterpret_cast<const uint32_t*>(A_fp4),
      reinterpret_cast<const uint32_t*>(A_sf),
      reinterpret_cast<const uint32_t*>(B_fp4),
      reinterpret_cast<const uint32_t*>(B_sf),
      reinterpret_cast<float*>(C_out));
}

// ============================================================================
// Decoupled K/V Shared Memory Layout for TMA Warp Specialization
//   BIAS_MODE==0 strips unused dsq/dsk (512B/stage), enabling 4-stage TMA when V_FOLD=false!
// ============================================================================
template <int BIAS_MODE>
struct alignas(128) KStage {
  uint32_t k_fp4[3][32][8][4];  // 12,288 B
  uint32_t k_sf[3][128];        //  1,536 B
  __nv_bfloat16 dsq[128];       //    256 B (BIAS_MODE >= 1)
  __nv_bfloat16 dsk[128];       //    256 B (BIAS_MODE == 2)
};  // 14,336 B

template <>
struct alignas(128) KStage<0> {
  uint32_t k_fp4[3][32][8][4];  // 12,288 B
  uint32_t k_sf[3][128];        //  1,536 B
};  // 13,824 B

template <bool V_FOLD>
struct alignas(128) VStage {
  static constexpr int DGRP = V_FOLD ? 40 : 32;
  static constexpr int DIM  = V_FOLD ? 160 : 128;
  uint32_t v_fp4[2][DGRP][8][4];  // 10,240 B (160) or 8,192 B (128)
  uint32_t v_sf[2][DIM];          //  1,280 B (160) or 1,024 B (128)
  float    mu[128];               //    512 B (FP32)
};  // 12,032 B (V_FOLD=true) or 9,728 B (V_FOLD=false)

template <int BIAS_MODE, bool V_FOLD>
struct alignas(128) SharedStorageWS {
  static constexpr int K_STAGES = 4;
  static constexpr int V_STAGES = V_FOLD ? 3 : 4;
  KStage<BIAS_MODE> k_stages[K_STAGES];
  VStage<V_FOLD>    v_stages[V_STAGES];
  alignas(8) uint64_t mbar_k_full[K_STAGES];
  alignas(8) uint64_t mbar_k_empty[K_STAGES];
  alignas(8) uint64_t mbar_v_full[V_STAGES];
  alignas(8) uint64_t mbar_v_empty[V_STAGES];
};

constexpr uint32_t TX_BYTES_K_NONE = 12288 + 1536;        // 13,824 B (BIAS_MODE == 0)
constexpr uint32_t TX_BYTES_K_1D   = 12288 + 1536 + 256;  // 14,080 B (BIAS_MODE == 1)
constexpr uint32_t TX_BYTES_K_2D   = sizeof(KStage<2>);   // 14,336 B (BIAS_MODE == 2)

// ============================================================================
// Persistent TMA Warp-Specialized SM120 SubFold-FP4 Attention Kernel
//   - Templated KStage<BIAS_MODE> (strips unused dsq/dsk when BIAS_MODE==0)
//   - Merged DELTA_ZERO rescale+peel + warp-uniform any_peel_prev fast-path
//   - Early prefetch.global.L1 + 4x uint4 (LDG.E.128) coalesced BF16 peel read
//   - Branchless FSEL lazy argmax & peak masking (skips dead s[0..3] in hot loop)
// ============================================================================
template <int BIAS_MODE>
__device__ __forceinline__ int v15_phys_tile(int t, int q_tile, int T_full) {
  if constexpr (BIAS_MODE != 0) {
    return t;
  } else {
    if (t == 0 || t >= T_full) return t;
    int diag = (q_tile < T_full) ? q_tile : (T_full - 1);
    if (diag <= 1) return t;
    int off = diag + (t - 1);
    return (off < T_full) ? off : (off - T_full + 1);
  }
}

template <int BIAS_MODE, bool PEEL_ENABLED, bool BF16_PEEL_READ, bool DELTA_ZERO, bool USE_4OVER6_P, bool V_FOLD>
__global__ void __launch_bounds__(384, 1) subfold_attn_sm120_ws_kernel(
    const uint32_t* __restrict__ Q_fp4,          // [BH, N_q_pad, 24] u32
    const uint32_t* __restrict__ Q_sf,           // [BH, N_q_pad, 3]  u32
    const uint32_t* __restrict__ K_fp4,          // [BH, T_k, 3072] u32
    const uint32_t* __restrict__ K_sf,           // [BH, T_k, 384]  u32
    const uint32_t* __restrict__ V_fp4_t,        // [BH, T_k, 2560 or 2048] u32
    const uint32_t* __restrict__ V_sf_t,         // [BH, T_k, 320 or 256]   u32
    const __nv_bfloat16* __restrict__ V_rot_bf16,// [BH, N_k_bf16_stride, 128] BF16
    const __nv_bfloat16* __restrict__ dS_q,      // [BH, N_k_pad] if BIAS_MODE==1, [BH, T_q, N_k_pad] if BIAS_MODE==2
    const __nv_bfloat16* __restrict__ dS_k,      // [BH, T_k, N_q_pad] if BIAS_MODE==2
    const float* __restrict__ mu_tilde,          // [BH, T_k, 128] FP32
    const float* __restrict__ s_q_glob,          // [BH] f32
    const float* __restrict__ s_k_glob,          // [BH] f32
    const float* __restrict__ s_v_glob,          // [BH] f32
    __nv_bfloat16* __restrict__ O_128,           // [BH, N_q_out_stride, 128] BF16
    int BH,
    int N_q_pad,
    int N_q_valid,
    int N_q_out_stride,
    int N_k_pad,
    int N_k_valid,
    int N_k_bf16_stride,
    float inv_sqrt_d,
    float peel_delta) {

  constexpr float LOG2E         = 1.4426950408889634074f;
  constexpr float LOG2_6        = 2.5849625007211561815f;
  constexpr float LOG2_448      = 8.8073549220576041074f;
  constexpr float LOG2_2688     = 11.392317422778760289f;
  constexpr uint32_t TX_BYTES_K = (BIAS_MODE == 0) ? TX_BYTES_K_NONE
                                : (BIAS_MODE == 1) ? TX_BYTES_K_1D : TX_BYTES_K_2D;
  constexpr uint32_t TX_BYTES_V = sizeof(VStage<V_FOLD>);
  constexpr int V_DGRP          = VStage<V_FOLD>::DGRP;
  constexpr int V_DIM           = VStage<V_FOLD>::DIM;
  constexpr int TILE_V_U32      = V_FOLD ? 2560 : 2048;
  constexpr int TILE_V_BYTES    = V_FOLD ? 10240 : 8192;
  constexpr int TILE_VSF_U32    = V_FOLD ? 320 : 256;
  constexpr int TILE_VSF_BYTES  = V_FOLD ? 1280 : 1024;
  constexpr int OD              = V_FOLD ? 20 : 16;
  constexpr int PV_STEPS        = V_FOLD ? 10 : 8;
  constexpr int NDQ             = V_FOLD ? 5 : 4;
  constexpr bool RAW_V_PEEL     = (BIAS_MODE < 2) && PEEL_ENABLED && BF16_PEEL_READ;

  constexpr int kKStages        = SharedStorageWS<BIAS_MODE, V_FOLD>::K_STAGES;
  constexpr int kVStages        = SharedStorageWS<BIAS_MODE, V_FOLD>::V_STAGES;
  extern __shared__ uint8_t smem_raw[];
  SharedStorageWS<BIAS_MODE, V_FOLD>& smem = *reinterpret_cast<SharedStorageWS<BIAS_MODE, V_FOLD>*>(smem_raw);

  const int T_q         = N_q_pad >> 7;
  const int T_k         = N_k_pad >> 7;
  const int T_k_full    = (N_k_valid < N_k_pad) ? (T_k - 1) : T_k;
  const int total_tiles = BH * T_q;
  const int tid_cta     = threadIdx.x;
  const int wg_id       = tid_cta >> 7;

  if (tid_cta == 0) {
    #pragma unroll
    for (int s = 0; s < kKStages; ++s) {
      mbarrier_init(&smem.mbar_k_full[s],  1);
      mbarrier_init(&smem.mbar_k_empty[s], 8);
    }
    #pragma unroll
    for (int s = 0; s < kVStages; ++s) {
      mbarrier_init(&smem.mbar_v_full[s],  1);
      mbarrier_init(&smem.mbar_v_empty[s], 8);
    }
  }
  __syncthreads();

  if (wg_id == 0) {
    warpgroup_reg_dealloc<24>();

    const int p_warp = tid_cta >> 5;
    if (p_warp == 0 && (tid_cta & 31) == 0) {
      // PDL: Q and K are already globally visible before pack_v_transposed starts
      // NO pdl_wait() on K producer -> prefetches K_fp4/K_sf during pack_v_transposed quantization!
      int k_stage = 0;
      uint32_t k_phase = 1;
      for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
        int bh       = tile_idx / T_q;
        int q_tile   = tile_idx - bh * T_q;
        int q_base   = q_tile * 128;
        size_t bh_Tk = size_t(bh) * T_k;
        size_t bh_Tq = size_t(bh) * T_q;

        for (int t = 0; t < T_k; ++t) {
          int tp = v15_phys_tile<BIAS_MODE>(t, q_tile, T_k_full);
          mbarrier_wait(&smem.mbar_k_empty[k_stage], k_phase);
          uint64_t* mk = &smem.mbar_k_full[k_stage];
          mbarrier_arrive_expect_tx(mk, TX_BYTES_K);
          KStage<BIAS_MODE>& ks = smem.k_stages[k_stage];
          tma_load_1d(ks.k_fp4, K_fp4 + (bh_Tk + tp) * 3072, mk, 12288);
          tma_load_1d(ks.k_sf,  K_sf  + (bh_Tk + tp) * 384,  mk, 1536);
          if constexpr (BIAS_MODE == 1) {
            tma_load_1d(ks.dsq, dS_q + size_t(bh) * N_k_pad + size_t(tp) * 128, mk, 256);
          } else if constexpr (BIAS_MODE == 2) {
            tma_load_1d(ks.dsq, dS_q + (bh_Tq + q_tile) * N_k_pad + size_t(tp) * 128, mk, 256);
            tma_load_1d(ks.dsk, dS_k + (bh_Tk + tp) * N_q_pad + q_base, mk, 256);
          }
          if (++k_stage == kKStages) { k_stage = 0; k_phase ^= 1; }
        }
      }
    } else if (p_warp == 1 && (tid_cta & 31) == 0) {
      pdl_wait();
      int v_stage = 0;
      uint32_t v_phase = 1;
      for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
        int bh       = tile_idx / T_q;
        int q_tile   = tile_idx - bh * T_q;
        size_t bh_Tk = size_t(bh) * T_k;

        for (int t = 0; t < T_k; ++t) {
          int tp = v15_phys_tile<BIAS_MODE>(t, q_tile, T_k_full);
          mbarrier_wait(&smem.mbar_v_empty[v_stage], v_phase);
          uint64_t* mv = &smem.mbar_v_full[v_stage];
          mbarrier_arrive_expect_tx(mv, TX_BYTES_V);
          VStage<V_FOLD>& vs = smem.v_stages[v_stage];
          tma_load_1d(vs.v_fp4, V_fp4_t  + (bh_Tk + tp) * TILE_V_U32,   mv, TILE_V_BYTES);
          tma_load_1d(vs.v_sf,  V_sf_t   + (bh_Tk + tp) * TILE_VSF_U32, mv, TILE_VSF_BYTES);
          tma_load_1d(vs.mu,    mu_tilde + (bh_Tk + tp) * 128,          mv, 512);
          if (++v_stage == kVStages) { v_stage = 0; v_phase ^= 1; }
        }
      }
    }
    return;
  }

  warpgroup_reg_alloc<240>();
  // PDL: Compute warps do not wait at entry; Q, K, s_q, s_k are ready -> execute QK(0) + Softmax(0)
  // in parallel with pack_v_transposed, then call pdl_wait() once right before loading s_v_glob!

  const int c_tid     = tid_cta - 128;
  const int c_warp_id = c_tid >> 5;
  const int lane      = c_tid & 31;
  const int g         = lane >> 2;
  const int tid       = lane & 3;
  const int sf_off    = 8 * tid + g;

  const int ldm_r_off     = ((lane >> 4) << 3) + (lane & 7);
  const int ldm_half      = (lane >> 3) & 1;
  const int ldm_sub2_half = ((ldm_r_off & 3) << 1) | ldm_half;
  const int ldm_rgrp_off  = ldm_r_off >> 2;

  const int row0_l = c_warp_id * 16 + g;
  const int row1_l = c_warp_id * 16 + g + 8;

  int k_stage = 0, v_stage = 0;
  uint32_t k_phase = 0, v_phase = 0;

  #pragma unroll 1
  for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
    const int bh     = tile_idx / T_q;
    const int q_tile = tile_idx - bh * T_q;
    const int q_base = q_tile * 128;
    const int row0   = q_base + row0_l;
    const int row1   = q_base + row1_l;

    const float sq = ld_global_ordered_f32(&s_q_glob[bh]);
    const float sk = ld_global_ordered_f32(&s_k_glob[bh]);
    float sv = 0.0f;  // PDL: loaded after t=0 QK+Softmax + pdl_wait()
    const float qk_inv_glob    = sq * sk;
    const float qk_scale_log2  = (inv_sqrt_d * LOG2E) / qk_inv_glob;
    const float peel_delta_raw = (PEEL_ENABLED && !DELTA_ZERO) ? (peel_delta * (qk_inv_glob / inv_sqrt_d)) : 0.0f;
    const __nv_bfloat16* const V_rot_bh = (PEEL_ENABLED && BF16_PEEL_READ)
        ? (V_rot_bf16 + size_t(bh) * N_k_bf16_stride * 128) : nullptr;

    uint32_t q_a[3][4];
    uint32_t q_sfa[3];
    {
      const uint32_t* Q_fp4_bh = Q_fp4 + size_t(bh) * N_q_pad * 24;
      const uint32_t* Q_sf_bh  = Q_sf  + size_t(bh) * N_q_pad * 3;
      const int row_sfa = q_base + c_warp_id * 16 + g + 8 * (tid & 1);
      #pragma unroll
      for (int kc = 0; kc < 3; ++kc) {
        q_a[kc][0] = __ldcs(&Q_fp4_bh[size_t(row0) * 24 + kc * 8 + tid]);
        q_a[kc][1] = __ldcs(&Q_fp4_bh[size_t(row1) * 24 + kc * 8 + tid]);
        q_a[kc][2] = __ldcs(&Q_fp4_bh[size_t(row0) * 24 + kc * 8 + 4 + tid]);
        q_a[kc][3] = __ldcs(&Q_fp4_bh[size_t(row1) * 24 + kc * 8 + 4 + tid]);
        q_sfa[kc]  = __ldcs(&Q_sf_bh[size_t(row_sfa) * 3 + kc]);
      }
    }

    float2 o_hi[OD];
    float2 o_lo[OD];
    #pragma unroll
    for (int dt = 0; dt < OD; ++dt) {
      o_hi[dt] = make_float2(0.0f, 0.0f);
      o_lo[dt] = make_float2(0.0f, 0.0f);
    }
    float m_run_hi = -1e30f, l_run_hi = 0.0f;
    float m_run_lo = -1e30f, l_run_lo = 0.0f;

    uint32_t p_prev_a[2][4];
    uint32_t p_prev_sfa[2];
    float    w_prev_hi = 0.0f, w_prev_lo = 0.0f;
    uint32_t peel_prev_packed = 0u;
    float    p_peak_prev_hi = 0.0f, p_peak_prev_lo = 0.0f;

    // 4-way batched __ldg BF16 peel accumulate (2-inst bit-exact BF16x2 unpack)
    auto bf16_peel_accum = [&](const __nv_bfloat16* v_ptr, float2 vp, float2 o_acc[OD]) __attribute__((always_inline)) {
      if constexpr (USE_4OVER6_P) {
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
          float2 v2 = bf16x2_to_f32x2_fast(__ldg(reinterpret_cast<const uint32_t*>(&v_ptr[dt * 8 + 2 * tid])));
          o_acc[dt] = fma_f32x2(vp, v2, o_acc[dt]);
        }
      } else {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(&v_ptr[(c * 4 + 0) * 8 + 2 * tid]));
          uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(&v_ptr[(c * 4 + 1) * 8 + 2 * tid]));
          uint32_t b2 = __ldg(reinterpret_cast<const uint32_t*>(&v_ptr[(c * 4 + 2) * 8 + 2 * tid]));
          uint32_t b3 = __ldg(reinterpret_cast<const uint32_t*>(&v_ptr[(c * 4 + 3) * 8 + 2 * tid]));
          o_acc[c * 4 + 0] = fma_f32x2(vp, bf16x2_to_f32x2_fast(b0), o_acc[c * 4 + 0]);
          o_acc[c * 4 + 1] = fma_f32x2(vp, bf16x2_to_f32x2_fast(b1), o_acc[c * 4 + 1]);
          o_acc[c * 4 + 2] = fma_f32x2(vp, bf16x2_to_f32x2_fast(b2), o_acc[c * 4 + 2]);
          o_acc[c * 4 + 3] = fma_f32x2(vp, bf16x2_to_f32x2_fast(b3), o_acc[c * 4 + 3]);
        }
      }
    };

    // Helper: Flattened 12-step QK(t) with ping-pong regs, speculative nq=0 (& nq=1 for V_FOLD),
    // and zero-pressure split-phase BF16 peel(t-1) with forced BRA.U + 2-inst BF16x2 unpack
    auto run_qk_core = [&](auto mask_tail_tag,
                           auto peel_ovl_tag,
                           int k_base_prev_ovl,
                           uint32_t any_peel_prev_flags_ovl,
                           float2 s_hi[16], float2 s_lo[16],
                           float gmax_hi[4], float gmax_lo[4],
                           float& mt_hi, float& mt_lo,
                           uint32_t& p0_hi_out, uint32_t& p0_lo_out,
                           float& sum0_hi_out, float& sum0_lo_out,
                           uint32_t& p1_hi_out, uint32_t& p1_lo_out,
                           float& sum1_hi_out, float& sum1_lo_out) __attribute__((always_inline)) {
      constexpr bool MASK_TAIL = decltype(mask_tail_tag)::value;
      constexpr bool PEEL_OVL  = decltype(peel_ovl_tag)::value && PEEL_ENABLED && BF16_PEEL_READ && !USE_4OVER6_P;

      [[maybe_unused]] uint32_t peel_buf[16];
      if constexpr (PEEL_OVL && !V_FOLD) {
        // Pre-load phase (!V_FOLD): Issue 16 o_hi LDGs BEFORE mbar_k_full wait (overlaps TMA wait + step 0/1 OMMAs,
        // and all 64 s_hi/s_lo regs are dead -> ZERO register pressure!).
        // __syncwarp() prevents ptxas from if-converting the 16 LDGs on the 80% non-peel path!
        if (__builtin_expect(any_peel_prev_flags_ovl & 1u, 0)) {
          __syncwarp();
          if (peel_prev_packed & 0x0080u) {
            const __nv_bfloat16* v_ptr = V_rot_bh + size_t(k_base_prev_ovl + int(peel_prev_packed & 127u)) * 128;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
              peel_buf[dt] = __ldg(reinterpret_cast<const uint32_t*>(&v_ptr[dt * 8 + 2 * tid]));
            }
          }
        }
      }

      mbarrier_wait(&smem.mbar_k_full[k_stage], k_phase);
      const KStage<BIAS_MODE>& ks = smem.k_stages[k_stage];

      [[maybe_unused]] float dsk0 = 0.0f, dsk1 = 0.0f;
      if constexpr (BIAS_MODE == 2) {
        dsk0 = __bfloat162float(ks.dsk[row0_l]) * qk_inv_glob;
        dsk1 = __bfloat162float(ks.dsk[row1_l]) * qk_inv_glob;
      }

      uint32_t sfb_cur = ks.k_sf[0][sf_off];
      uint32_t c0, c1, c2, c3, c4, c5, c6, c7;
      {
        int rg0 = ldm_rgrp_off;
        int rg1 = 4 + ldm_rgrp_off;
        ldmatrix_x4(c0, c1, c2, c3, &ks.k_fp4[0][rg0][ldm_sub2_half ^ (rg0 & 7)][0]);
        ldmatrix_x4(c4, c5, c6, c7, &ks.k_fp4[0][rg1][ldm_sub2_half ^ (rg1 & 7)][0]);
      }
      if constexpr (BIAS_MODE == 1) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          float2 dsq2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ks.dsq[q * 8 + 2 * tid]));
          float2 b2 = make_float2(dsq2.x * qk_inv_glob, dsq2.y * qk_inv_glob);
          s_hi[q] = b2;
          s_lo[q] = b2;
        }
      } else if constexpr (BIAS_MODE == 2) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          float2 dsq2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ks.dsq[q * 8 + 2 * tid]));
          s_hi[q] = make_float2(fmaf(dsq2.x, qk_inv_glob, dsk0), fmaf(dsq2.y, qk_inv_glob, dsk0));
          s_lo[q] = make_float2(fmaf(dsq2.x, qk_inv_glob, dsk1), fmaf(dsq2.y, qk_inv_glob, dsk1));
        }
      }

      [[maybe_unused]] float ph0[8], pl0[8];
      [[maybe_unused]] float b0_h = 0.0f, b0_l = 0.0f;

      constexpr int VF_KC[12] = {0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2};
      constexpr int VF_NQ[12] = {0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3};

      #pragma unroll
      for (int step = 0; step < 12; ++step) {
        const int kc = V_FOLD ? VF_KC[step] : (step >> 2);
        const int nq = V_FOLD ? VF_NQ[step] : (step & 3);

        uint32_t sfb_nxt;
        uint32_t n0, n1, n2, n3, n4, n5, n6, n7;
        if (step < 11) {
          const int nxt_kc = V_FOLD ? VF_KC[step + 1] : ((step + 1) >> 2);
          const int nxt_nq = V_FOLD ? VF_NQ[step + 1] : ((step + 1) & 3);
          const int rg0 = nxt_nq * 8 + ldm_rgrp_off;
          const int rg1 = rg0 + 4;
          sfb_nxt = ks.k_sf[nxt_kc][nxt_nq * 32 + sf_off];
          ldmatrix_x4(n0, n1, n2, n3, &ks.k_fp4[nxt_kc][rg0][ldm_sub2_half ^ (rg0 & 7)][0]);
          ldmatrix_x4(n4, n5, n6, n7, &ks.k_fp4[nxt_kc][rg1][ldm_sub2_half ^ (rg1 & 7)][0]);
        }

        if constexpr (BIAS_MODE == 1) {
          if constexpr (V_FOLD) {
            if (step == 0 || step == 5 || step == 6) {
              const int p_nq = (step == 0) ? 1 : (step == 5) ? 2 : 3;
              #pragma unroll
              for (int q = 0; q < 4; ++q) {
                int nt = p_nq * 4 + q;
                float2 dsq2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ks.dsq[nt * 8 + 2 * tid]));
                float2 b2 = make_float2(dsq2.x * qk_inv_glob, dsq2.y * qk_inv_glob);
                s_hi[nt] = b2;
                s_lo[nt] = b2;
              }
            }
          } else {
            if (step < 3) {
              const int p_nq = step + 1;
              #pragma unroll
              for (int q = 0; q < 4; ++q) {
                int nt = p_nq * 4 + q;
                float2 dsq2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ks.dsq[nt * 8 + 2 * tid]));
                float2 b2 = make_float2(dsq2.x * qk_inv_glob, dsq2.y * qk_inv_glob);
                s_hi[nt] = b2;
                s_lo[nt] = b2;
              }
            }
          }
        } else if constexpr (BIAS_MODE == 2) {
          if constexpr (V_FOLD) {
            if (step == 0 || step == 5 || step == 6) {
              const int p_nq = (step == 0) ? 1 : (step == 5) ? 2 : 3;
              #pragma unroll
              for (int q = 0; q < 4; ++q) {
                int nt = p_nq * 4 + q;
                float2 dsq2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ks.dsq[nt * 8 + 2 * tid]));
                s_hi[nt] = make_float2(fmaf(dsq2.x, qk_inv_glob, dsk0), fmaf(dsq2.y, qk_inv_glob, dsk0));
                s_lo[nt] = make_float2(fmaf(dsq2.x, qk_inv_glob, dsk1), fmaf(dsq2.y, qk_inv_glob, dsk1));
              }
            }
          } else {
            if (step < 3) {
              const int p_nq = step + 1;
              #pragma unroll
              for (int q = 0; q < 4; ++q) {
                int nt = p_nq * 4 + q;
                float2 dsq2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ks.dsq[nt * 8 + 2 * tid]));
                s_hi[nt] = make_float2(fmaf(dsq2.x, qk_inv_glob, dsk0), fmaf(dsq2.y, qk_inv_glob, dsk0));
                s_lo[nt] = make_float2(fmaf(dsq2.x, qk_inv_glob, dsk1), fmaf(dsq2.y, qk_inv_glob, dsk1));
              }
            }
          }
        }

        const uint32_t qa0 = q_a[kc][0], qa1 = q_a[kc][1], qa2 = q_a[kc][2], qa3 = q_a[kc][3];
        const uint32_t qsfa = q_sfa[kc];
        if (BIAS_MODE == 0 && kc == 0) {
          mma_nvfp4_m16n8k64<0>(
              s_hi[nq*4+0].x, s_hi[nq*4+0].y, s_lo[nq*4+0].x, s_lo[nq*4+0].y,
              qa0, qa1, qa2, qa3, c0, c1, 0.0f, 0.0f, 0.0f, 0.0f, qsfa, sfb_cur);
          mma_nvfp4_m16n8k64<1>(
              s_hi[nq*4+1].x, s_hi[nq*4+1].y, s_lo[nq*4+1].x, s_lo[nq*4+1].y,
              qa0, qa1, qa2, qa3, c2, c3, 0.0f, 0.0f, 0.0f, 0.0f, qsfa, sfb_cur);
          mma_nvfp4_m16n8k64<2>(
              s_hi[nq*4+2].x, s_hi[nq*4+2].y, s_lo[nq*4+2].x, s_lo[nq*4+2].y,
              qa0, qa1, qa2, qa3, c4, c5, 0.0f, 0.0f, 0.0f, 0.0f, qsfa, sfb_cur);
          mma_nvfp4_m16n8k64<3>(
              s_hi[nq*4+3].x, s_hi[nq*4+3].y, s_lo[nq*4+3].x, s_lo[nq*4+3].y,
              qa0, qa1, qa2, qa3, c6, c7, 0.0f, 0.0f, 0.0f, 0.0f, qsfa, sfb_cur);
        } else {
          mma_nvfp4_m16n8k64<0>(
              s_hi[nq*4+0].x, s_hi[nq*4+0].y, s_lo[nq*4+0].x, s_lo[nq*4+0].y,
              qa0, qa1, qa2, qa3, c0, c1,
              s_hi[nq*4+0].x, s_hi[nq*4+0].y, s_lo[nq*4+0].x, s_lo[nq*4+0].y,
              qsfa, sfb_cur);
          mma_nvfp4_m16n8k64<1>(
              s_hi[nq*4+1].x, s_hi[nq*4+1].y, s_lo[nq*4+1].x, s_lo[nq*4+1].y,
              qa0, qa1, qa2, qa3, c2, c3,
              s_hi[nq*4+1].x, s_hi[nq*4+1].y, s_lo[nq*4+1].x, s_lo[nq*4+1].y,
              qsfa, sfb_cur);
          mma_nvfp4_m16n8k64<2>(
              s_hi[nq*4+2].x, s_hi[nq*4+2].y, s_lo[nq*4+2].x, s_lo[nq*4+2].y,
              qa0, qa1, qa2, qa3, c4, c5,
              s_hi[nq*4+2].x, s_hi[nq*4+2].y, s_lo[nq*4+2].x, s_lo[nq*4+2].y,
              qsfa, sfb_cur);
          mma_nvfp4_m16n8k64<3>(
              s_hi[nq*4+3].x, s_hi[nq*4+3].y, s_lo[nq*4+3].x, s_lo[nq*4+3].y,
              qa0, qa1, qa2, qa3, c6, c7,
              s_hi[nq*4+3].x, s_hi[nq*4+3].y, s_lo[nq*4+3].x, s_lo[nq*4+3].y,
              qsfa, sfb_cur);
        }

        if constexpr (PEEL_OVL) {
          if constexpr (!V_FOLD) {
            // Zero-Pressure Split-Phase BF16 Peel (!V_FOLD):
            //   pre-step0: 16 o_hi LDGs (overlaps mbar_k_full + steps 0,1 OMMAs; 48+ s-regs dead!)
            //   step 1:    FMA o_hi (0 stalls!) + 16 o_lo LDGs (32+ s-regs dead!)
            //   step 2:    FMA o_lo (0 stalls!) -> peel_buf[16] dies completely BEFORE step 3!
            if (step == 1) {
              if (__builtin_expect(any_peel_prev_flags_ovl != 0u, 0)) {
                __syncwarp();
                if (any_peel_prev_flags_ovl & 1u) {
                  if (peel_prev_packed & 0x0080u) {
                    float pp = (DELTA_ZERO ? 2688.0f : p_peak_prev_hi) * sv;
                    float2 vp = make_float2(pp, pp);
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                      o_hi[dt] = fma_f32x2(vp, bf16x2_to_f32x2_fast(peel_buf[dt]), o_hi[dt]);
                    }
                  }
                }
                if (any_peel_prev_flags_ovl & 2u) {
                  if (peel_prev_packed & 0x8000u) {
                    const __nv_bfloat16* v_ptr = V_rot_bh + size_t(k_base_prev_ovl + int((peel_prev_packed >> 8) & 127u)) * 128;
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                      peel_buf[dt] = __ldg(reinterpret_cast<const uint32_t*>(&v_ptr[dt * 8 + 2 * tid]));
                    }
                  }
                }
              }
            } else if (step == 2) {
              if (__builtin_expect(any_peel_prev_flags_ovl & 2u, 0)) {
                __syncwarp();
                if (peel_prev_packed & 0x8000u) {
                  float pp = (DELTA_ZERO ? 2688.0f : p_peak_prev_lo) * sv;
                  float2 vp = make_float2(pp, pp);
                  #pragma unroll
                  for (int dt = 0; dt < 16; ++dt) {
                    o_lo[dt] = fma_f32x2(vp, bf16x2_to_f32x2_fast(peel_buf[dt]), o_lo[dt]);
                  }
                }
              }
            }
          } else {
            // V_FOLD=true (160-dim has 16 extra accum regs): lean 4-way batched __ldg + 2-inst unpack + carried k_base
            if (step == 3) {
              if (__builtin_expect(any_peel_prev_flags_ovl & 1u, 0)) {
                if (peel_prev_packed & 0x0080u) {
                  float pp = (DELTA_ZERO ? 2688.0f : p_peak_prev_hi) * sv;
                  float2 vp = make_float2(pp, pp);
                  const __nv_bfloat16* v_ptr = V_rot_bh + size_t(k_base_prev_ovl + int(peel_prev_packed & 127u)) * 128;
                  bf16_peel_accum(v_ptr, vp, o_hi);
                }
              }
            } else if (step == 5) {
              if (__builtin_expect(any_peel_prev_flags_ovl & 2u, 0)) {
                if (peel_prev_packed & 0x8000u) {
                  float pp = (DELTA_ZERO ? 2688.0f : p_peak_prev_lo) * sv;
                  float2 vp = make_float2(pp, pp);
                  const __nv_bfloat16* v_ptr = V_rot_bh + size_t(k_base_prev_ovl + int((peel_prev_packed >> 8) & 127u)) * 128;
                  bf16_peel_accum(v_ptr, vp, o_lo);
                }
              }
            }
          }
        }

        if constexpr (!MASK_TAIL) {
          if constexpr (V_FOLD) {
            if (step == 6) {
              float mh = fmaxf(fmaxf(fmaxf(s_hi[0].x, s_hi[0].y), fmaxf(s_hi[1].x, s_hi[1].y)),
                               fmaxf(fmaxf(s_hi[2].x, s_hi[2].y), fmaxf(s_hi[3].x, s_hi[3].y)));
              float ml = fmaxf(fmaxf(fmaxf(s_lo[0].x, s_lo[0].y), fmaxf(s_lo[1].x, s_lo[1].y)),
                               fmaxf(fmaxf(s_lo[2].x, s_lo[2].y), fmaxf(s_lo[3].x, s_lo[3].y)));
              gmax_hi[0] = fmaxf(mh, __shfl_xor_sync(0xffffffff, mh, 1));
              gmax_lo[0] = fmaxf(ml, __shfl_xor_sync(0xffffffff, ml, 1));
              if constexpr (!USE_4OVER6_P) {
                b0_h = fmaf(-gmax_hi[0], qk_scale_log2, LOG2_6);
                b0_l = fmaf(-gmax_lo[0], qk_scale_log2, LOG2_6);
                ph0[0] = ptx_exp2(fmaf(s_hi[0].x, qk_scale_log2, b0_h));
                ph0[1] = ptx_exp2(fmaf(s_hi[0].y, qk_scale_log2, b0_h));
                pl0[0] = ptx_exp2(fmaf(s_lo[0].x, qk_scale_log2, b0_l));
                pl0[1] = ptx_exp2(fmaf(s_lo[0].y, qk_scale_log2, b0_l));
              }
            } else if (step == 7) {
              float mh = fmaxf(fmaxf(fmaxf(s_hi[4].x, s_hi[4].y), fmaxf(s_hi[5].x, s_hi[5].y)),
                               fmaxf(fmaxf(s_hi[6].x, s_hi[6].y), fmaxf(s_hi[7].x, s_hi[7].y)));
              float ml = fmaxf(fmaxf(fmaxf(s_lo[4].x, s_lo[4].y), fmaxf(s_lo[5].x, s_lo[5].y)),
                               fmaxf(fmaxf(s_lo[6].x, s_lo[6].y), fmaxf(s_lo[7].x, s_lo[7].y)));
              gmax_hi[1] = fmaxf(mh, __shfl_xor_sync(0xffffffff, mh, 1));
              gmax_lo[1] = fmaxf(ml, __shfl_xor_sync(0xffffffff, ml, 1));
              if constexpr (!USE_4OVER6_P) {
                ph0[2] = ptx_exp2(fmaf(s_hi[1].x, qk_scale_log2, b0_h));
                ph0[3] = ptx_exp2(fmaf(s_hi[1].y, qk_scale_log2, b0_h));
                ph0[4] = ptx_exp2(fmaf(s_hi[2].x, qk_scale_log2, b0_h));
                pl0[2] = ptx_exp2(fmaf(s_lo[1].x, qk_scale_log2, b0_l));
                pl0[3] = ptx_exp2(fmaf(s_lo[1].y, qk_scale_log2, b0_l));
                pl0[4] = ptx_exp2(fmaf(s_lo[2].x, qk_scale_log2, b0_l));
              }
            } else if (step == 8) {
              if constexpr (!USE_4OVER6_P) {
                ph0[5] = ptx_exp2(fmaf(s_hi[2].y, qk_scale_log2, b0_h));
                ph0[6] = ptx_exp2(fmaf(s_hi[3].x, qk_scale_log2, b0_h));
                ph0[7] = ptx_exp2(fmaf(s_hi[3].y, qk_scale_log2, b0_h));
                pl0[5] = ptx_exp2(fmaf(s_lo[2].y, qk_scale_log2, b0_l));
                pl0[6] = ptx_exp2(fmaf(s_lo[3].x, qk_scale_log2, b0_l));
                pl0[7] = ptx_exp2(fmaf(s_lo[3].y, qk_scale_log2, b0_l));
              }
            } else if (step == 9) {
              if constexpr (!USE_4OVER6_P) {
                sum0_hi_out = ((ph0[0] + ph0[1]) + (ph0[2] + ph0[3])) + ((ph0[4] + ph0[5]) + (ph0[6] + ph0[7]));
                sum0_lo_out = ((pl0[0] + pl0[1]) + (pl0[2] + pl0[3])) + ((pl0[4] + pl0[5]) + (pl0[6] + pl0[7]));
                p0_hi_out = cvt_f32x8_to_e2m1x8(ph0[0], ph0[1], ph0[2], ph0[3], ph0[4], ph0[5], ph0[6], ph0[7]);
                p0_lo_out = cvt_f32x8_to_e2m1x8(pl0[0], pl0[1], pl0[2], pl0[3], pl0[4], pl0[5], pl0[6], pl0[7]);
                b0_h = fmaf(-gmax_hi[1], qk_scale_log2, LOG2_6);
                b0_l = fmaf(-gmax_lo[1], qk_scale_log2, LOG2_6);
                ph0[0] = ptx_exp2(fmaf(s_hi[4].x, qk_scale_log2, b0_h));
                ph0[1] = ptx_exp2(fmaf(s_hi[4].y, qk_scale_log2, b0_h));
                pl0[0] = ptx_exp2(fmaf(s_lo[4].x, qk_scale_log2, b0_l));
                pl0[1] = ptx_exp2(fmaf(s_lo[4].y, qk_scale_log2, b0_l));
              }
            } else if (step == 10) {
              if constexpr (!USE_4OVER6_P) {
                ph0[2] = ptx_exp2(fmaf(s_hi[5].x, qk_scale_log2, b0_h));
                ph0[3] = ptx_exp2(fmaf(s_hi[5].y, qk_scale_log2, b0_h));
                ph0[4] = ptx_exp2(fmaf(s_hi[6].x, qk_scale_log2, b0_h));
                pl0[2] = ptx_exp2(fmaf(s_lo[5].x, qk_scale_log2, b0_l));
                pl0[3] = ptx_exp2(fmaf(s_lo[5].y, qk_scale_log2, b0_l));
                pl0[4] = ptx_exp2(fmaf(s_lo[6].x, qk_scale_log2, b0_l));
              }
            } else if (step == 11) {
              if constexpr (!USE_4OVER6_P) {
                ph0[5] = ptx_exp2(fmaf(s_hi[6].y, qk_scale_log2, b0_h));
                ph0[6] = ptx_exp2(fmaf(s_hi[7].x, qk_scale_log2, b0_h));
                ph0[7] = ptx_exp2(fmaf(s_hi[7].y, qk_scale_log2, b0_h));
                pl0[5] = ptx_exp2(fmaf(s_lo[6].y, qk_scale_log2, b0_l));
                pl0[6] = ptx_exp2(fmaf(s_lo[7].x, qk_scale_log2, b0_l));
                pl0[7] = ptx_exp2(fmaf(s_lo[7].y, qk_scale_log2, b0_l));
              }
            }
          } else {
            if (step >= 9) {
              const int g_nq = step - 9;
              float mh = fmaxf(fmaxf(fmaxf(s_hi[g_nq*4+0].x, s_hi[g_nq*4+0].y),
                                     fmaxf(s_hi[g_nq*4+1].x, s_hi[g_nq*4+1].y)),
                               fmaxf(fmaxf(s_hi[g_nq*4+2].x, s_hi[g_nq*4+2].y),
                                     fmaxf(s_hi[g_nq*4+3].x, s_hi[g_nq*4+3].y)));
              float ml = fmaxf(fmaxf(fmaxf(s_lo[g_nq*4+0].x, s_lo[g_nq*4+0].y),
                                     fmaxf(s_lo[g_nq*4+1].x, s_lo[g_nq*4+1].y)),
                               fmaxf(fmaxf(s_lo[g_nq*4+2].x, s_lo[g_nq*4+2].y),
                                     fmaxf(s_lo[g_nq*4+3].x, s_lo[g_nq*4+3].y)));
              gmax_hi[g_nq] = fmaxf(mh, __shfl_xor_sync(0xffffffff, mh, 1));
              gmax_lo[g_nq] = fmaxf(ml, __shfl_xor_sync(0xffffffff, ml, 1));
              if constexpr (!USE_4OVER6_P) {
                if (step == 10) {
                  b0_h = fmaf(-gmax_hi[0], qk_scale_log2, LOG2_6);
                  b0_l = fmaf(-gmax_lo[0], qk_scale_log2, LOG2_6);
                  ph0[0] = ptx_exp2(fmaf(s_hi[0].x, qk_scale_log2, b0_h));
                  ph0[1] = ptx_exp2(fmaf(s_hi[0].y, qk_scale_log2, b0_h));
                  ph0[2] = ptx_exp2(fmaf(s_hi[1].x, qk_scale_log2, b0_h));
                  ph0[3] = ptx_exp2(fmaf(s_hi[1].y, qk_scale_log2, b0_h));
                  pl0[0] = ptx_exp2(fmaf(s_lo[0].x, qk_scale_log2, b0_l));
                  pl0[1] = ptx_exp2(fmaf(s_lo[0].y, qk_scale_log2, b0_l));
                  pl0[2] = ptx_exp2(fmaf(s_lo[1].x, qk_scale_log2, b0_l));
                  pl0[3] = ptx_exp2(fmaf(s_lo[1].y, qk_scale_log2, b0_l));
                } else if (step == 11) {
                  ph0[4] = ptx_exp2(fmaf(s_hi[2].x, qk_scale_log2, b0_h));
                  ph0[5] = ptx_exp2(fmaf(s_hi[2].y, qk_scale_log2, b0_h));
                  ph0[6] = ptx_exp2(fmaf(s_hi[3].x, qk_scale_log2, b0_h));
                  ph0[7] = ptx_exp2(fmaf(s_hi[3].y, qk_scale_log2, b0_h));
                  pl0[4] = ptx_exp2(fmaf(s_lo[2].x, qk_scale_log2, b0_l));
                  pl0[5] = ptx_exp2(fmaf(s_lo[2].y, qk_scale_log2, b0_l));
                  pl0[6] = ptx_exp2(fmaf(s_lo[3].x, qk_scale_log2, b0_l));
                  pl0[7] = ptx_exp2(fmaf(s_lo[3].y, qk_scale_log2, b0_l));
                }
              }
            }
          }
        }

        if (step < 11) {
          sfb_cur = sfb_nxt;
          c0 = n0; c1 = n1; c2 = n2; c3 = n3;
          c4 = n4; c5 = n5; c6 = n6; c7 = n7;
        }
      }

      __syncwarp();
      if (lane == 0) mbarrier_arrive(&smem.mbar_k_empty[k_stage]);
      if (++k_stage == kKStages) { k_stage = 0; k_phase ^= 1; }

      if constexpr (MASK_TAIL) {
        const int n_tail = N_k_valid - (T_k - 1) * 128;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
          int col0 = nt * 8 + 2 * tid;
          if (col0 >= n_tail)     { s_hi[nt].x = -1e30f; s_lo[nt].x = -1e30f; }
          if (col0 + 1 >= n_tail) { s_hi[nt].y = -1e30f; s_lo[nt].y = -1e30f; }
        }
        #pragma unroll
        for (int nq = 0; nq < 4; ++nq) {
          float mh = fmaxf(fmaxf(fmaxf(s_hi[nq*4+0].x, s_hi[nq*4+0].y),
                                 fmaxf(s_hi[nq*4+1].x, s_hi[nq*4+1].y)),
                           fmaxf(fmaxf(s_hi[nq*4+2].x, s_hi[nq*4+2].y),
                                 fmaxf(s_hi[nq*4+3].x, s_hi[nq*4+3].y)));
          float ml = fmaxf(fmaxf(fmaxf(s_lo[nq*4+0].x, s_lo[nq*4+0].y),
                                 fmaxf(s_lo[nq*4+1].x, s_lo[nq*4+1].y)),
                           fmaxf(fmaxf(s_lo[nq*4+2].x, s_lo[nq*4+2].y),
                                 fmaxf(s_lo[nq*4+3].x, s_lo[nq*4+3].y)));
          gmax_hi[nq] = fmaxf(mh, __shfl_xor_sync(0xffffffff, mh, 1));
          gmax_lo[nq] = fmaxf(ml, __shfl_xor_sync(0xffffffff, ml, 1));
        }
        mt_hi = fmaxf(fmaxf(gmax_hi[0], gmax_hi[1]), fmaxf(gmax_hi[2], gmax_hi[3]));
        mt_lo = fmaxf(fmaxf(gmax_lo[0], gmax_lo[1]), fmaxf(gmax_lo[2], gmax_lo[3]));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffff, mt_hi, 2));
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffff, mt_lo, 2));
        #pragma unroll
        for (int nq = 0; nq < 4; ++nq) {
          if (gmax_hi[nq] <= -1e29f) gmax_hi[nq] = mt_hi;
          if (gmax_lo[nq] <= -1e29f) gmax_lo[nq] = mt_lo;
        }
      } else {
        if constexpr (V_FOLD) {
          {
            float mh = fmaxf(fmaxf(fmaxf(s_hi[8].x, s_hi[8].y),  fmaxf(s_hi[9].x, s_hi[9].y)),
                             fmaxf(fmaxf(s_hi[10].x, s_hi[10].y), fmaxf(s_hi[11].x, s_hi[11].y)));
            float ml = fmaxf(fmaxf(fmaxf(s_lo[8].x, s_lo[8].y),  fmaxf(s_lo[9].x, s_lo[9].y)),
                             fmaxf(fmaxf(s_lo[10].x, s_lo[10].y), fmaxf(s_lo[11].x, s_lo[11].y)));
            gmax_hi[2] = fmaxf(mh, __shfl_xor_sync(0xffffffff, mh, 1));
            gmax_lo[2] = fmaxf(ml, __shfl_xor_sync(0xffffffff, ml, 1));
          }
          if constexpr (!USE_4OVER6_P) {
            sum1_hi_out = ((ph0[0] + ph0[1]) + (ph0[2] + ph0[3])) + ((ph0[4] + ph0[5]) + (ph0[6] + ph0[7]));
            sum1_lo_out = ((pl0[0] + pl0[1]) + (pl0[2] + pl0[3])) + ((pl0[4] + pl0[5]) + (pl0[6] + pl0[7]));
            p1_hi_out = cvt_f32x8_to_e2m1x8(ph0[0], ph0[1], ph0[2], ph0[3], ph0[4], ph0[5], ph0[6], ph0[7]);
            p1_lo_out = cvt_f32x8_to_e2m1x8(pl0[0], pl0[1], pl0[2], pl0[3], pl0[4], pl0[5], pl0[6], pl0[7]);
          }
        } else {
          if constexpr (!USE_4OVER6_P) {
            sum0_hi_out = ((ph0[0] + ph0[1]) + (ph0[2] + ph0[3])) + ((ph0[4] + ph0[5]) + (ph0[6] + ph0[7]));
            sum0_lo_out = ((pl0[0] + pl0[1]) + (pl0[2] + pl0[3])) + ((pl0[4] + pl0[5]) + (pl0[6] + pl0[7]));
            p0_hi_out = cvt_f32x8_to_e2m1x8(ph0[0], ph0[1], ph0[2], ph0[3], ph0[4], ph0[5], ph0[6], ph0[7]);
            p0_lo_out = cvt_f32x8_to_e2m1x8(pl0[0], pl0[1], pl0[2], pl0[3], pl0[4], pl0[5], pl0[6], pl0[7]);
          }
        }
        {
          float mh = fmaxf(fmaxf(fmaxf(s_hi[12].x, s_hi[12].y), fmaxf(s_hi[13].x, s_hi[13].y)),
                           fmaxf(fmaxf(s_hi[14].x, s_hi[14].y), fmaxf(s_hi[15].x, s_hi[15].y)));
          float ml = fmaxf(fmaxf(fmaxf(s_lo[12].x, s_lo[12].y), fmaxf(s_lo[13].x, s_lo[13].y)),
                           fmaxf(fmaxf(s_lo[14].x, s_lo[14].y), fmaxf(s_lo[15].x, s_lo[15].y)));
          gmax_hi[3] = fmaxf(mh, __shfl_xor_sync(0xffffffff, mh, 1));
          gmax_lo[3] = fmaxf(ml, __shfl_xor_sync(0xffffffff, ml, 1));
        }
        mt_hi = fmaxf(fmaxf(gmax_hi[0], gmax_hi[1]), fmaxf(gmax_hi[2], gmax_hi[3]));
        mt_lo = fmaxf(fmaxf(gmax_lo[0], gmax_lo[1]), fmaxf(gmax_lo[2], gmax_lo[3]));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffff, mt_hi, 2));
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffff, mt_lo, 2));
      }
    };

    // Branchless FSEL Lazy Argmax + Peak Masking (handles speculative p0 AND p1 -> skips dead s[0..7])
    auto run_lazy_peel_mask_body = [&](auto recompute_p01_tag,
                                       float2 s_hi[16], float2 s_lo[16],
                                       float gmax_hi[4], float gmax_lo[4],
                                       float mt_hi, float mt_lo,
                                       bool peel_hi, bool peel_lo,
                                       bool is_new_max_hi, bool is_new_max_lo,
                                       uint32_t& peel_packed_out,
                                       uint32_t& any_peel_flags_out,
                                       float& p_peak_hi_out, float& p_peak_lo_out,
                                       uint32_t& p0_hi_out, uint32_t& p0_lo_out,
                                       float& sum0_hi_out, float& sum0_lo_out,
                                       uint32_t& p1_hi_out, uint32_t& p1_lo_out,
                                       float& sum1_hi_out, float& sum1_lo_out) __attribute__((always_inline)) {
      constexpr bool RECOMPUTE_P01 = decltype(recompute_p01_tag)::value;
      constexpr int NT_START = (RECOMPUTE_P01 && !USE_4OVER6_P) ? (V_FOLD ? 8 : 4) : 0;
      uint32_t packed = 0u;
      uint32_t flags = 0u;
      const int c_base = 2 * tid;
      if (__any_sync(0xffffffff, peel_hi)) {
        flags |= 1u;
        int win_nq = (gmax_hi[0] == mt_hi) ? 0 : (gmax_hi[1] == mt_hi) ? 1 : (gmax_hi[2] == mt_hi) ? 2 : (gmax_hi[3] == mt_hi) ? 3 : 4;
        win_nq = min(win_nq, __shfl_xor_sync(0xffffffff, win_nq, 2));
        int p_nq = win_nq & 3;
        float2 a0 = (p_nq == 0) ? s_hi[0] : (p_nq == 1) ? s_hi[4] : (p_nq == 2) ? s_hi[8]  : s_hi[12];
        float2 a1 = (p_nq == 0) ? s_hi[1] : (p_nq == 1) ? s_hi[5] : (p_nq == 2) ? s_hi[9]  : s_hi[13];
        float2 a2 = (p_nq == 0) ? s_hi[2] : (p_nq == 1) ? s_hi[6] : (p_nq == 2) ? s_hi[10] : s_hi[14];
        float2 a3 = (p_nq == 0) ? s_hi[3] : (p_nq == 1) ? s_hi[7] : (p_nq == 2) ? s_hi[11] : s_hi[15];
        int cand = 32;
        cand = (a3.y == mt_hi) ? (24 + c_base + 1) : cand;
        cand = (a3.x == mt_hi) ? (24 + c_base)     : cand;
        cand = (a2.y == mt_hi) ? (16 + c_base + 1) : cand;
        cand = (a2.x == mt_hi) ? (16 + c_base)     : cand;
        cand = (a1.y == mt_hi) ? (8  + c_base + 1) : cand;
        cand = (a1.x == mt_hi) ? (8  + c_base)     : cand;
        cand = (a0.y == mt_hi) ? (c_base + 1)      : cand;
        cand = (a0.x == mt_hi) ? (c_base)          : cand;
        cand = min(cand, __shfl_xor_sync(0xffffffff, cand, 1));
        cand = min(cand, __shfl_xor_sync(0xffffffff, cand, 2));
        int j_in = cand & 31;
        int j_hi = (p_nq << 5) | j_in;
        if (peel_hi) {
          packed |= uint32_t(j_hi) | 0x80u;
          if constexpr (!DELTA_ZERO) {
            p_peak_hi_out = is_new_max_hi ? 2688.0f : ptx_exp2(fmaf(mt_hi - m_run_hi, qk_scale_log2, LOG2_2688));
          }
        }
        const bool lane_owns = peel_hi && (((j_in & 7) >> 1) == tid);
        const int local_slot = lane_owns ? (((j_in >> 3) << 1) | (j_in & 1)) : -1;
        a0.x = (local_slot == 0) ? -1e30f : a0.x;
        a0.y = (local_slot == 1) ? -1e30f : a0.y;
        a1.x = (local_slot == 2) ? -1e30f : a1.x;
        a1.y = (local_slot == 3) ? -1e30f : a1.y;
        a2.x = (local_slot == 4) ? -1e30f : a2.x;
        a2.y = (local_slot == 5) ? -1e30f : a2.y;
        a3.x = (local_slot == 6) ? -1e30f : a3.x;
        a3.y = (local_slot == 7) ? -1e30f : a3.y;
        if constexpr (NT_START == 0) {
          const bool m0 = lane_owns && (p_nq == 0);
          s_hi[0].x = m0 ? a0.x : s_hi[0].x; s_hi[0].y = m0 ? a0.y : s_hi[0].y;
          s_hi[1].x = m0 ? a1.x : s_hi[1].x; s_hi[1].y = m0 ? a1.y : s_hi[1].y;
          s_hi[2].x = m0 ? a2.x : s_hi[2].x; s_hi[2].y = m0 ? a2.y : s_hi[2].y;
          s_hi[3].x = m0 ? a3.x : s_hi[3].x; s_hi[3].y = m0 ? a3.y : s_hi[3].y;
        }
        if constexpr (NT_START <= 4) {
          const bool m1 = lane_owns && (p_nq == 1);
          s_hi[4].x = m1 ? a0.x : s_hi[4].x; s_hi[4].y = m1 ? a0.y : s_hi[4].y;
          s_hi[5].x = m1 ? a1.x : s_hi[5].x; s_hi[5].y = m1 ? a1.y : s_hi[5].y;
          s_hi[6].x = m1 ? a2.x : s_hi[6].x; s_hi[6].y = m1 ? a2.y : s_hi[6].y;
          s_hi[7].x = m1 ? a3.x : s_hi[7].x; s_hi[7].y = m1 ? a3.y : s_hi[7].y;
        }
        {
          const bool m2 = lane_owns && (p_nq == 2);
          s_hi[8].x  = m2 ? a0.x : s_hi[8].x;  s_hi[8].y  = m2 ? a0.y : s_hi[8].y;
          s_hi[9].x  = m2 ? a1.x : s_hi[9].x;  s_hi[9].y  = m2 ? a1.y : s_hi[9].y;
          s_hi[10].x = m2 ? a2.x : s_hi[10].x; s_hi[10].y = m2 ? a2.y : s_hi[10].y;
          s_hi[11].x = m2 ? a3.x : s_hi[11].x; s_hi[11].y = m2 ? a3.y : s_hi[11].y;
          const bool m3 = lane_owns && (p_nq == 3);
          s_hi[12].x = m3 ? a0.x : s_hi[12].x; s_hi[12].y = m3 ? a0.y : s_hi[12].y;
          s_hi[13].x = m3 ? a1.x : s_hi[13].x; s_hi[13].y = m3 ? a1.y : s_hi[13].y;
          s_hi[14].x = m3 ? a2.x : s_hi[14].x; s_hi[14].y = m3 ? a2.y : s_hi[14].y;
          s_hi[15].x = m3 ? a3.x : s_hi[15].x; s_hi[15].y = m3 ? a3.y : s_hi[15].y;
        }
        float mh = fmaxf(fmaxf(fmaxf(a0.x, a0.y), fmaxf(a1.x, a1.y)),
                         fmaxf(fmaxf(a2.x, a2.y), fmaxf(a3.x, a3.y)));
        mh = fmaxf(mh, __shfl_xor_sync(0xffffffff, mh, 1));
        if (mh <= -1e29f) mh = mt_hi;
        if (peel_hi) {
          gmax_hi[0] = (p_nq == 0) ? mh : gmax_hi[0];
          gmax_hi[1] = (p_nq == 1) ? mh : gmax_hi[1];
          gmax_hi[2] = (p_nq == 2) ? mh : gmax_hi[2];
          gmax_hi[3] = (p_nq == 3) ? mh : gmax_hi[3];
          if constexpr (RECOMPUTE_P01 && !USE_4OVER6_P) {
            if (V_FOLD ? (p_nq <= 1) : (p_nq == 0)) {
              float b0 = fmaf(-mh, qk_scale_log2, LOG2_6);
              float p0 = ptx_exp2(fmaf(a0.x, qk_scale_log2, b0));
              float p1 = ptx_exp2(fmaf(a0.y, qk_scale_log2, b0));
              float p2 = ptx_exp2(fmaf(a1.x, qk_scale_log2, b0));
              float p3 = ptx_exp2(fmaf(a1.y, qk_scale_log2, b0));
              float p4 = ptx_exp2(fmaf(a2.x, qk_scale_log2, b0));
              float p5 = ptx_exp2(fmaf(a2.y, qk_scale_log2, b0));
              float p6 = ptx_exp2(fmaf(a3.x, qk_scale_log2, b0));
              float p7 = ptx_exp2(fmaf(a3.y, qk_scale_log2, b0));
              float s_new    = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
              uint32_t q_new = cvt_f32x8_to_e2m1x8(p0, p1, p2, p3, p4, p5, p6, p7);
              if (!V_FOLD || p_nq == 0) { sum0_hi_out = s_new; p0_hi_out = q_new; }
              else                      { sum1_hi_out = s_new; p1_hi_out = q_new; }
            }
          }
        }
      }
      if (__any_sync(0xffffffff, peel_lo)) {
        flags |= 2u;
        int win_nq = (gmax_lo[0] == mt_lo) ? 0 : (gmax_lo[1] == mt_lo) ? 1 : (gmax_lo[2] == mt_lo) ? 2 : (gmax_lo[3] == mt_lo) ? 3 : 4;
        win_nq = min(win_nq, __shfl_xor_sync(0xffffffff, win_nq, 2));
        int p_nq = win_nq & 3;
        float2 a0 = (p_nq == 0) ? s_lo[0] : (p_nq == 1) ? s_lo[4] : (p_nq == 2) ? s_lo[8]  : s_lo[12];
        float2 a1 = (p_nq == 0) ? s_lo[1] : (p_nq == 1) ? s_lo[5] : (p_nq == 2) ? s_lo[9]  : s_lo[13];
        float2 a2 = (p_nq == 0) ? s_lo[2] : (p_nq == 1) ? s_lo[6] : (p_nq == 2) ? s_lo[10] : s_lo[14];
        float2 a3 = (p_nq == 0) ? s_lo[3] : (p_nq == 1) ? s_lo[7] : (p_nq == 2) ? s_lo[11] : s_lo[15];
        int cand = 32;
        cand = (a3.y == mt_lo) ? (24 + c_base + 1) : cand;
        cand = (a3.x == mt_lo) ? (24 + c_base)     : cand;
        cand = (a2.y == mt_lo) ? (16 + c_base + 1) : cand;
        cand = (a2.x == mt_lo) ? (16 + c_base)     : cand;
        cand = (a1.y == mt_lo) ? (8  + c_base + 1) : cand;
        cand = (a1.x == mt_lo) ? (8  + c_base)     : cand;
        cand = (a0.y == mt_lo) ? (c_base + 1)      : cand;
        cand = (a0.x == mt_lo) ? (c_base)          : cand;
        cand = min(cand, __shfl_xor_sync(0xffffffff, cand, 1));
        cand = min(cand, __shfl_xor_sync(0xffffffff, cand, 2));
        int j_in = cand & 31;
        int j_lo = (p_nq << 5) | j_in;
        if (peel_lo) {
          packed |= (uint32_t(j_lo) | 0x80u) << 8;
          if constexpr (!DELTA_ZERO) {
            p_peak_lo_out = is_new_max_lo ? 2688.0f : ptx_exp2(fmaf(mt_lo - m_run_lo, qk_scale_log2, LOG2_2688));
          }
        }
        const bool lane_owns = peel_lo && (((j_in & 7) >> 1) == tid);
        const int local_slot = lane_owns ? (((j_in >> 3) << 1) | (j_in & 1)) : -1;
        a0.x = (local_slot == 0) ? -1e30f : a0.x;
        a0.y = (local_slot == 1) ? -1e30f : a0.y;
        a1.x = (local_slot == 2) ? -1e30f : a1.x;
        a1.y = (local_slot == 3) ? -1e30f : a1.y;
        a2.x = (local_slot == 4) ? -1e30f : a2.x;
        a2.y = (local_slot == 5) ? -1e30f : a2.y;
        a3.x = (local_slot == 6) ? -1e30f : a3.x;
        a3.y = (local_slot == 7) ? -1e30f : a3.y;
        if constexpr (NT_START == 0) {
          const bool m0 = lane_owns && (p_nq == 0);
          s_lo[0].x = m0 ? a0.x : s_lo[0].x; s_lo[0].y = m0 ? a0.y : s_lo[0].y;
          s_lo[1].x = m0 ? a1.x : s_lo[1].x; s_lo[1].y = m0 ? a1.y : s_lo[1].y;
          s_lo[2].x = m0 ? a2.x : s_lo[2].x; s_lo[2].y = m0 ? a2.y : s_lo[2].y;
          s_lo[3].x = m0 ? a3.x : s_lo[3].x; s_lo[3].y = m0 ? a3.y : s_lo[3].y;
        }
        if constexpr (NT_START <= 4) {
          const bool m1 = lane_owns && (p_nq == 1);
          s_lo[4].x = m1 ? a0.x : s_lo[4].x; s_lo[4].y = m1 ? a0.y : s_lo[4].y;
          s_lo[5].x = m1 ? a1.x : s_lo[5].x; s_lo[5].y = m1 ? a1.y : s_lo[5].y;
          s_lo[6].x = m1 ? a2.x : s_lo[6].x; s_lo[6].y = m1 ? a2.y : s_lo[6].y;
          s_lo[7].x = m1 ? a3.x : s_lo[7].x; s_lo[7].y = m1 ? a3.y : s_lo[7].y;
        }
        {
          const bool m2 = lane_owns && (p_nq == 2);
          s_lo[8].x  = m2 ? a0.x : s_lo[8].x;  s_lo[8].y  = m2 ? a0.y : s_lo[8].y;
          s_lo[9].x  = m2 ? a1.x : s_lo[9].x;  s_lo[9].y  = m2 ? a1.y : s_lo[9].y;
          s_lo[10].x = m2 ? a2.x : s_lo[10].x; s_lo[10].y = m2 ? a2.y : s_lo[10].y;
          s_lo[11].x = m2 ? a3.x : s_lo[11].x; s_lo[11].y = m2 ? a3.y : s_lo[11].y;
          const bool m3 = lane_owns && (p_nq == 3);
          s_lo[12].x = m3 ? a0.x : s_lo[12].x; s_lo[12].y = m3 ? a0.y : s_lo[12].y;
          s_lo[13].x = m3 ? a1.x : s_lo[13].x; s_lo[13].y = m3 ? a1.y : s_lo[13].y;
          s_lo[14].x = m3 ? a2.x : s_lo[14].x; s_lo[14].y = m3 ? a2.y : s_lo[14].y;
          s_lo[15].x = m3 ? a3.x : s_lo[15].x; s_lo[15].y = m3 ? a3.y : s_lo[15].y;
        }
        float ml = fmaxf(fmaxf(fmaxf(a0.x, a0.y), fmaxf(a1.x, a1.y)),
                         fmaxf(fmaxf(a2.x, a2.y), fmaxf(a3.x, a3.y)));
        ml = fmaxf(ml, __shfl_xor_sync(0xffffffff, ml, 1));
        if (ml <= -1e29f) ml = mt_lo;
        if (peel_lo) {
          gmax_lo[0] = (p_nq == 0) ? ml : gmax_lo[0];
          gmax_lo[1] = (p_nq == 1) ? ml : gmax_lo[1];
          gmax_lo[2] = (p_nq == 2) ? ml : gmax_lo[2];
          gmax_lo[3] = (p_nq == 3) ? ml : gmax_lo[3];
          if constexpr (RECOMPUTE_P01 && !USE_4OVER6_P) {
            if (V_FOLD ? (p_nq <= 1) : (p_nq == 0)) {
              float b0 = fmaf(-ml, qk_scale_log2, LOG2_6);
              float p0 = ptx_exp2(fmaf(a0.x, qk_scale_log2, b0));
              float p1 = ptx_exp2(fmaf(a0.y, qk_scale_log2, b0));
              float p2 = ptx_exp2(fmaf(a1.x, qk_scale_log2, b0));
              float p3 = ptx_exp2(fmaf(a1.y, qk_scale_log2, b0));
              float p4 = ptx_exp2(fmaf(a2.x, qk_scale_log2, b0));
              float p5 = ptx_exp2(fmaf(a2.y, qk_scale_log2, b0));
              float p6 = ptx_exp2(fmaf(a3.x, qk_scale_log2, b0));
              float p7 = ptx_exp2(fmaf(a3.y, qk_scale_log2, b0));
              float s_new    = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
              uint32_t q_new = cvt_f32x8_to_e2m1x8(p0, p1, p2, p3, p4, p5, p6, p7);
              if (!V_FOLD || p_nq == 0) { sum0_lo_out = s_new; p0_lo_out = q_new; }
              else                      { sum1_lo_out = s_new; p1_lo_out = q_new; }
            }
          }
        }
      }
      peel_packed_out = packed;
      any_peel_flags_out = flags;
    };

    auto run_lazy_peel_mask = [&](auto recompute_p01_tag,
                                  float2 s_hi[16], float2 s_lo[16],
                                  float gmax_hi[4], float gmax_lo[4],
                                  float mt_hi, float mt_lo,
                                  bool peel_hi, bool peel_lo,
                                  bool is_new_max_hi, bool is_new_max_lo,
                                  uint32_t& peel_packed_out,
                                  uint32_t& any_peel_flags_out,
                                  float& p_peak_hi_out, float& p_peak_lo_out,
                                  uint32_t& p0_hi_out, uint32_t& p0_lo_out,
                                  float& sum0_hi_out, float& sum0_lo_out,
                                  uint32_t& p1_hi_out, uint32_t& p1_lo_out,
                                  float& sum1_hi_out, float& sum1_lo_out) __attribute__((always_inline)) {
      peel_packed_out = 0u;
      any_peel_flags_out = 0u;
      p_peak_hi_out = 0.0f;
      p_peak_lo_out = 0.0f;
      if constexpr (PEEL_ENABLED) {
        if (__builtin_expect(__any_sync(0xffffffff, peel_hi | peel_lo), 0)) {
          run_lazy_peel_mask_body(recompute_p01_tag, s_hi, s_lo, gmax_hi, gmax_lo, mt_hi, mt_lo,
                                  peel_hi, peel_lo, is_new_max_hi, is_new_max_lo,
                                  peel_packed_out, any_peel_flags_out, p_peak_hi_out, p_peak_lo_out,
                                  p0_hi_out, p0_lo_out, sum0_hi_out, sum0_lo_out,
                                  p1_hi_out, p1_lo_out, sum1_hi_out, sum1_lo_out);
        }
      }
    };

    // Helper: Standalone Softmax (used in t=0 prologue, partial tail tile, and USE_4OVER6_P)
    auto run_softmax_standalone = [&](float2 s_hi[16], float2 s_lo[16],
                                      const float gmax_hi[4], const float gmax_lo[4],
                                      uint32_t peel_packed,
                                      float p_peak_hi, float p_peak_lo,
                                      uint32_t p_out_a[2][4], uint32_t p_out_sfa[2],
                                      float& w_hi, float& w_lo) __attribute__((always_inline)) {
      w_hi = 0.0f; w_lo = 0.0f;
      if constexpr (!USE_4OVER6_P) {
        const float m_run_h_l2 = fmaf(m_run_hi, qk_scale_log2, -LOG2_448);
        const float m_run_l_l2 = fmaf(m_run_lo, qk_scale_log2, -LOG2_448);
        uint16_t sf_xy[4];
        #pragma unroll
        for (int nq = 0; nq < 4; ++nq) {
          const float sf_h = ptx_exp2(fmaf(gmax_hi[nq], qk_scale_log2, -m_run_h_l2));
          const float sf_l = ptx_exp2(fmaf(gmax_lo[nq], qk_scale_log2, -m_run_l_l2));
          sf_xy[nq] = cvt_f32x2_to_ue4m3x2_nonneg(sf_h, sf_l);
          const float bias_h = fmaf(-gmax_hi[nq], qk_scale_log2, LOG2_6);
          const float bias_l = fmaf(-gmax_lo[nq], qk_scale_log2, LOG2_6);
          float ph[8], pl[8];
          float sum_h = 0.0f, sum_l = 0.0f;
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            int nt = nq * 4 + q;
            float p0 = ptx_exp2(fmaf(s_hi[nt].x, qk_scale_log2, bias_h));
            float p1 = ptx_exp2(fmaf(s_hi[nt].y, qk_scale_log2, bias_h));
            ph[2*q] = p0; ph[2*q+1] = p1; sum_h += p0 + p1;
            float q0 = ptx_exp2(fmaf(s_lo[nt].x, qk_scale_log2, bias_l));
            float q1 = ptx_exp2(fmaf(s_lo[nt].y, qk_scale_log2, bias_l));
            pl[2*q] = q0; pl[2*q+1] = q1; sum_l += q0 + q1;
          }
          w_hi = fmaf(sf_h, sum_h, w_hi);
          w_lo = fmaf(sf_l, sum_l, w_lo);
          int kc = nq >> 1, slot = (nq & 1) * 2;
          p_out_a[kc][slot + 0] = cvt_f32x8_to_e2m1x8(ph[0], ph[1], ph[2], ph[3], ph[4], ph[5], ph[6], ph[7]);
          p_out_a[kc][slot + 1] = cvt_f32x8_to_e2m1x8(pl[0], pl[1], pl[2], pl[3], pl[4], pl[5], pl[6], pl[7]);
        }
        #pragma unroll
        for (int kc = 0; kc < 2; ++kc) {
          int nq0 = kc * 2, nq1 = nq0 + 1;
          uint32_t loc_sf = ((tid & 1) == 0)
              ? (uint32_t(sf_xy[nq0] & 0xffu) | (uint32_t(sf_xy[nq1] & 0xffu) << 8))
              : (uint32_t(sf_xy[nq0] >> 8)    | (uint32_t(sf_xy[nq1] >> 8)    << 8));
          uint32_t peer_sf = __shfl_xor_sync(0xffffffff, loc_sf, 2);
          p_out_sfa[kc] = __byte_perm(loc_sf, peer_sf, 0x5140u);
        }
      } else {
        const float max_sc_h = fmaf(m_run_hi, qk_scale_log2, -LOG2_2688);
        const float max_sc_l = fmaf(m_run_lo, qk_scale_log2, -LOG2_2688);
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
          float p0 = ptx_exp2(fmaf(s_hi[nt].x, qk_scale_log2, -max_sc_h));
          float p1 = ptx_exp2(fmaf(s_hi[nt].y, qk_scale_log2, -max_sc_h));
          w_hi += p0 + p1;
          s_hi[nt] = make_float2(p0, p1);
          float q0 = ptx_exp2(fmaf(s_lo[nt].x, qk_scale_log2, -max_sc_l));
          float q1 = ptx_exp2(fmaf(s_lo[nt].y, qk_scale_log2, -max_sc_l));
          w_lo += q0 + q1;
          s_lo[nt] = make_float2(q0, q1);
        }
        #pragma unroll
        for (int kc = 0; kc < 2; ++kc) {
          int nq0 = kc * 2, nq1 = nq0 + 1;
          float ah0 = ptx_exp2(fmaf(gmax_hi[nq0], qk_scale_log2, -max_sc_h));
          float al0 = ptx_exp2(fmaf(gmax_lo[nq0], qk_scale_log2, -max_sc_l));
          float ah1 = ptx_exp2(fmaf(gmax_hi[nq1], qk_scale_log2, -max_sc_h));
          float al1 = ptx_exp2(fmaf(gmax_lo[nq1], qk_scale_log2, -max_sc_l));
          uint8_t sf0_h, sf0_l, sf1_h, sf1_l;
          quant_pair16_direct_e2m1<true>(&s_hi[nq0*4], &s_lo[nq0*4], ah0, al0, sf0_h, p_out_a[kc][0], sf0_l, p_out_a[kc][1]);
          quant_pair16_direct_e2m1<true>(&s_hi[nq1*4], &s_lo[nq1*4], ah1, al1, sf1_h, p_out_a[kc][2], sf1_l, p_out_a[kc][3]);
          uint32_t loc_sf = ((tid & 1) == 0)
              ? (uint32_t(sf0_h) | (uint32_t(sf1_h) << 8))
              : (uint32_t(sf0_l) | (uint32_t(sf1_l) << 8));
          uint32_t peer_sf = __shfl_xor_sync(0xffffffff, loc_sf, 2);
          p_out_sfa[kc] = __byte_perm(loc_sf, peer_sf, 0x5140u);
        }
      }
      w_hi = quad_reduce_sum(w_hi);
      w_lo = quad_reduce_sum(w_lo);
      float pk_h = 0.0f, pk_l = 0.0f;
      if constexpr (PEEL_ENABLED) {
        if constexpr (DELTA_ZERO) {
          if (peel_packed & 0x0080u) pk_h = 2688.0f;
          if (peel_packed & 0x8000u) pk_l = 2688.0f;
        } else {
          pk_h = p_peak_hi;
          pk_l = p_peak_lo;
        }
      }
      l_run_hi += w_hi + pk_h;
      l_run_lo += w_lo + pk_l;
      // When RAW_V_PEEL, V_rot_bf16 already contains mu_tilde -> w_hi for BlockMean MUST exclude pk_h!
      if constexpr (!RAW_V_PEEL) {
        w_hi += pk_h;
        w_lo += pk_l;
      }
    };

    // Helper: Standalone PV + BlockMean + Peel
    auto run_pv_standalone = [&](int k_base_v) __attribute__((always_inline)) {
      mbarrier_wait(&smem.mbar_v_full[v_stage], v_phase);
      const VStage<V_FOLD>& vs = smem.v_stages[v_stage];

      uint32_t sfb_cur = vs.v_sf[0][sf_off];
      uint32_t c0, c1, c2, c3, c4, c5, c6, c7;
      {
        int rg0 = ldm_rgrp_off;
        int rg1 = 4 + ldm_rgrp_off;
        ldmatrix_x4(c0, c1, c2, c3, &vs.v_fp4[0][rg0][ldm_sub2_half ^ (rg0 & 7)][0]);
        ldmatrix_x4(c4, c5, c6, c7, &vs.v_fp4[0][rg1][ldm_sub2_half ^ (rg1 & 7)][0]);
      }

      #pragma unroll
      for (int step = 0; step < PV_STEPS; ++step) {
        const int kc = (step >= NDQ) ? 1 : 0;
        const int dq = (step >= NDQ) ? (step - NDQ) : step;
        uint32_t sfb_nxt;
        uint32_t n0, n1, n2, n3, n4, n5, n6, n7;
        if (step < PV_STEPS - 1) {
          const int nxt_kc = ((step + 1) >= NDQ) ? 1 : 0;
          const int nxt_dq = ((step + 1) >= NDQ) ? (step + 1 - NDQ) : (step + 1);
          const int rg0 = nxt_dq * 8 + ldm_rgrp_off;
          const int rg1 = rg0 + 4;
          sfb_nxt = vs.v_sf[nxt_kc][nxt_dq * 32 + sf_off];
          ldmatrix_x4(n0, n1, n2, n3, &vs.v_fp4[nxt_kc][rg0][ldm_sub2_half ^ (rg0 & 7)][0]);
          ldmatrix_x4(n4, n5, n6, n7, &vs.v_fp4[nxt_kc][rg1][ldm_sub2_half ^ (rg1 & 7)][0]);
        }
        const uint32_t pa0 = p_prev_a[kc][0], pa1 = p_prev_a[kc][1];
        const uint32_t pa2 = p_prev_a[kc][2], pa3 = p_prev_a[kc][3];
        const uint32_t psfa = p_prev_sfa[kc];
        mma_nvfp4_m16n8k64<0>(
            o_hi[dq*4+0].x, o_hi[dq*4+0].y, o_lo[dq*4+0].x, o_lo[dq*4+0].y,
            pa0, pa1, pa2, pa3, c0, c1,
            o_hi[dq*4+0].x, o_hi[dq*4+0].y, o_lo[dq*4+0].x, o_lo[dq*4+0].y,
            psfa, sfb_cur);
        mma_nvfp4_m16n8k64<1>(
            o_hi[dq*4+1].x, o_hi[dq*4+1].y, o_lo[dq*4+1].x, o_lo[dq*4+1].y,
            pa0, pa1, pa2, pa3, c2, c3,
            o_hi[dq*4+1].x, o_hi[dq*4+1].y, o_lo[dq*4+1].x, o_lo[dq*4+1].y,
            psfa, sfb_cur);
        mma_nvfp4_m16n8k64<2>(
            o_hi[dq*4+2].x, o_hi[dq*4+2].y, o_lo[dq*4+2].x, o_lo[dq*4+2].y,
            pa0, pa1, pa2, pa3, c4, c5,
            o_hi[dq*4+2].x, o_hi[dq*4+2].y, o_lo[dq*4+2].x, o_lo[dq*4+2].y,
            psfa, sfb_cur);
        mma_nvfp4_m16n8k64<3>(
            o_hi[dq*4+3].x, o_hi[dq*4+3].y, o_lo[dq*4+3].x, o_lo[dq*4+3].y,
            pa0, pa1, pa2, pa3, c6, c7,
            o_hi[dq*4+3].x, o_hi[dq*4+3].y, o_lo[dq*4+3].x, o_lo[dq*4+3].y,
            psfa, sfb_cur);
        if (step < PV_STEPS - 1) {
          sfb_cur = sfb_nxt;
          c0 = n0; c1 = n1; c2 = n2; c3 = n3;
          c4 = n4; c5 = n5; c6 = n6; c7 = n7;
        }
      }

      const float2 vw_hi = make_float2(w_prev_hi * sv, w_prev_hi * sv);
      const float2 vw_lo = make_float2(w_prev_lo * sv, w_prev_lo * sv);
      #pragma unroll
      for (int dt = 0; dt < 16; ++dt) {
        float2 mu2 = *reinterpret_cast<const float2*>(&vs.mu[dt * 8 + 2 * tid]);
        o_hi[dt] = fma_f32x2(vw_hi, mu2, o_hi[dt]);
        o_lo[dt] = fma_f32x2(vw_lo, mu2, o_lo[dt]);
      }

      if constexpr (PEEL_ENABLED && !BF16_PEEL_READ) {
        if (__any_sync(0xffffffff, peel_prev_packed & 0x8080u)) {
          if (peel_prev_packed & 0x0080u) {
            float pp = DELTA_ZERO ? 2688.0f : p_peak_prev_hi;
            float2 vp = make_float2(pp, pp);
            int j_p = pi32(int(peel_prev_packed & 127u));
            int vkc = j_p >> 6, j_kc = j_p & 63, col_u32 = j_kc >> 3;
            int vhalf = col_u32 >> 2, u32_c = col_u32 & 3;
            int vshift = (j_kc & 7) * 4, sf_shift = (j_kc >> 4) * 8;
            #pragma unroll
            for (int dt = 0; dt < OD; ++dt) {
              float v0, v1;
              smem_dequant_v128_swz_pair<V_DGRP, V_DIM>(vs.v_fp4, vs.v_sf, dt * 8 + 2 * tid, vkc, vhalf, u32_c, vshift, sf_shift, v0, v1);
              o_hi[dt] = fma_f32x2(vp, make_float2(v0, v1), o_hi[dt]);
            }
          }
          if (peel_prev_packed & 0x8000u) {
            float pp = DELTA_ZERO ? 2688.0f : p_peak_prev_lo;
            float2 vp = make_float2(pp, pp);
            int j_p = pi32(int((peel_prev_packed >> 8) & 127u));
            int vkc = j_p >> 6, j_kc = j_p & 63, col_u32 = j_kc >> 3;
            int vhalf = col_u32 >> 2, u32_c = col_u32 & 3;
            int vshift = (j_kc & 7) * 4, sf_shift = (j_kc >> 4) * 8;
            #pragma unroll
            for (int dt = 0; dt < OD; ++dt) {
              float v0, v1;
              smem_dequant_v128_swz_pair<V_DGRP, V_DIM>(vs.v_fp4, vs.v_sf, dt * 8 + 2 * tid, vkc, vhalf, u32_c, vshift, sf_shift, v0, v1);
              o_lo[dt] = fma_f32x2(vp, make_float2(v0, v1), o_lo[dt]);
            }
          }
        }
      }

      __syncwarp();
      if (lane == 0) mbarrier_arrive(&smem.mbar_v_empty[v_stage]);
      if (++v_stage == kVStages) { v_stage = 0; v_phase ^= 1; }

      if constexpr (PEEL_ENABLED && BF16_PEEL_READ) {
        if (__builtin_expect(__any_sync(0xffffffff, peel_prev_packed & 0x8080u), 0)) {
          const __nv_bfloat16* V_rot_bh = V_rot_bf16 + size_t(bh) * N_k_bf16_stride * 128;
          if (peel_prev_packed & 0x0080u) {
            float pp = (DELTA_ZERO ? 2688.0f : p_peak_prev_hi) * sv;
            float2 vp = make_float2(pp, pp);
            const __nv_bfloat16* v_ptr = V_rot_bh + size_t(k_base_v + int(peel_prev_packed & 127u)) * 128;
            bf16_peel_accum(v_ptr, vp, o_hi);
          }
          if (peel_prev_packed & 0x8000u) {
            float pp = (DELTA_ZERO ? 2688.0f : p_peak_prev_lo) * sv;
            float2 vp = make_float2(pp, pp);
            const __nv_bfloat16* v_ptr = V_rot_bh + size_t(k_base_v + int((peel_prev_packed >> 8) & 127u)) * 128;
            bf16_peel_accum(v_ptr, vp, o_lo);
          }
        }
      }
    };

    // ========================================================================
    // PROLOGUE: Tile t = 0
    // ========================================================================
    uint32_t any_peel_prev_flags = 0u;
    int k_base_prev = 0;
    {
      float2 s_hi[16], s_lo[16];
      float gmax_hi[4], gmax_lo[4];
      float mt_hi, mt_lo;
      uint32_t p0_hi = 0, p0_lo = 0, p1_hi = 0, p1_lo = 0;
      float sum0_hi = 0.0f, sum0_lo = 0.0f, sum1_hi = 0.0f, sum1_lo = 0.0f;
      if (T_k == 1 && N_k_valid < 128) {
        run_qk_core(std::true_type{}, std::false_type{}, 0, 0u,
                    s_hi, s_lo, gmax_hi, gmax_lo, mt_hi, mt_lo,
                    p0_hi, p0_lo, sum0_hi, sum0_lo, p1_hi, p1_lo, sum1_hi, sum1_lo);
      } else {
        run_qk_core(std::false_type{}, std::false_type{}, 0, 0u,
                    s_hi, s_lo, gmax_hi, gmax_lo, mt_hi, mt_lo,
                    p0_hi, p0_lo, sum0_hi, sum0_lo, p1_hi, p1_lo, sum1_hi, sum1_lo);
      }

      const bool peel0_hi = PEEL_ENABLED && (DELTA_ZERO ? (mt_hi > m_run_hi) : (mt_hi > m_run_hi - peel_delta_raw));
      const bool peel0_lo = PEEL_ENABLED && (DELTA_ZERO ? (mt_lo > m_run_lo) : (mt_lo > m_run_lo - peel_delta_raw));
      m_run_hi = mt_hi;
      m_run_lo = mt_lo;
      run_lazy_peel_mask(std::false_type{}, s_hi, s_lo, gmax_hi, gmax_lo, mt_hi, mt_lo,
                         peel0_hi, peel0_lo, true, true,
                         peel_prev_packed, any_peel_prev_flags, p_peak_prev_hi, p_peak_prev_lo,
                         p0_hi, p0_lo, sum0_hi, sum0_lo, p1_hi, p1_lo, sum1_hi, sum1_lo);
      if constexpr (PEEL_ENABLED && BF16_PEEL_READ) {
        if (__builtin_expect(any_peel_prev_flags != 0u, 0)) {
          k_base_prev = v15_phys_tile<BIAS_MODE>(0, q_tile, T_k_full) * 128;
          if ((any_peel_prev_flags & 1u) && (peel_prev_packed & 0x0080u)) {
            const char* p = reinterpret_cast<const char*>(V_rot_bh + size_t(k_base_prev + int(peel_prev_packed & 127u)) * 128);
            if (tid < 2) asm volatile("prefetch.global.L1 [%0];\n" :: "l"(p + tid * 128));
          }
          if ((any_peel_prev_flags & 2u) && (peel_prev_packed & 0x8000u)) {
            const char* p = reinterpret_cast<const char*>(V_rot_bh + size_t(k_base_prev + int((peel_prev_packed >> 8) & 127u)) * 128);
            if (tid < 2) asm volatile("prefetch.global.L1 [%0];\n" :: "l"(p + tid * 128));
          }
        }
      }
      run_softmax_standalone(s_hi, s_lo, gmax_hi, gmax_lo,
                             peel_prev_packed, p_peak_prev_hi, p_peak_prev_lo,
                             p_prev_a, p_prev_sfa, w_prev_hi, w_prev_lo);
    }
    // PDL: Wait once (first tile only) for pack_v_transposed to finish before reading s_v_glob
    if (tile_idx == blockIdx.x) {
      pdl_wait();
    }
    sv = ld_global_ordered_f32(&s_v_glob[bh]);

    // ========================================================================
    // HOT MAINLOOP (t = 1 .. T_k_full - 1): Zero-Pressure Split-Phase Peel + Carried k_base
    // ========================================================================
    #pragma unroll 1
    for (int t = 1; t < T_k_full; ++t) {
      float2 s_hi[16], s_lo[16];
      float gmax_hi[4], gmax_lo[4];
      float mt_hi, mt_lo;
      uint32_t p0_hi = 0, p0_lo = 0, p1_hi = 0, p1_lo = 0;
      float sum0_hi = 0.0f, sum0_lo = 0.0f, sum1_hi = 0.0f, sum1_lo = 0.0f;
      run_qk_core(std::false_type{}, std::true_type{},
                  k_base_prev,
                  any_peel_prev_flags,
                  s_hi, s_lo, gmax_hi, gmax_lo, mt_hi, mt_lo,
                  p0_hi, p0_lo, sum0_hi, sum0_lo, p1_hi, p1_lo, sum1_hi, sum1_lo);

      const bool rescale_hi  = (mt_hi > m_run_hi);
      const bool rescale_lo  = (mt_lo > m_run_lo);
      const bool any_rescale = __any_sync(0xffffffff, rescale_hi | rescale_lo);
      float alpha_hi = 1.0f, alpha_lo = 1.0f;
      uint32_t peel_new_packed = 0u;
      uint32_t any_peel_new_flags = 0u;
      int k_base_new = 0;
      float p_peak_new_hi = 0.0f, p_peak_new_lo = 0.0f;

      if constexpr (PEEL_ENABLED && DELTA_ZERO) {
        if (__builtin_expect(any_rescale, 0)) {
          if (rescale_hi) {
            alpha_hi = ptx_exp2((m_run_hi - mt_hi) * qk_scale_log2);
            m_run_hi = mt_hi;
            if constexpr (RAW_V_PEEL && !USE_4OVER6_P) {
              l_run_hi = fmaf(l_run_hi, alpha_hi, 2688.0f);
            } else {
              l_run_hi *= alpha_hi;
            }
          }
          if (rescale_lo) {
            alpha_lo = ptx_exp2((m_run_lo - mt_lo) * qk_scale_log2);
            m_run_lo = mt_lo;
            if constexpr (RAW_V_PEEL && !USE_4OVER6_P) {
              l_run_lo = fmaf(l_run_lo, alpha_lo, 2688.0f);
            } else {
              l_run_lo *= alpha_lo;
            }
          }
          run_lazy_peel_mask_body(std::true_type{}, s_hi, s_lo, gmax_hi, gmax_lo, mt_hi, mt_lo,
                                  rescale_hi, rescale_lo, rescale_hi, rescale_lo,
                                  peel_new_packed, any_peel_new_flags, p_peak_new_hi, p_peak_new_lo,
                                  p0_hi, p0_lo, sum0_hi, sum0_lo, p1_hi, p1_lo, sum1_hi, sum1_lo);
          if constexpr (BF16_PEEL_READ) {
            k_base_new = v15_phys_tile<BIAS_MODE>(t, q_tile, T_k_full) * 128;
            if ((any_peel_new_flags & 1u) && (peel_new_packed & 0x0080u)) {
              const char* p = reinterpret_cast<const char*>(V_rot_bh + size_t(k_base_new + int(peel_new_packed & 127u)) * 128);
              if (tid < 2) asm volatile("prefetch.global.L1 [%0];\n" :: "l"(p + tid * 128));
            }
            if ((any_peel_new_flags & 2u) && (peel_new_packed & 0x8000u)) {
              const char* p = reinterpret_cast<const char*>(V_rot_bh + size_t(k_base_new + int((peel_new_packed >> 8) & 127u)) * 128);
              if (tid < 2) asm volatile("prefetch.global.L1 [%0];\n" :: "l"(p + tid * 128));
            }
          }
        }
      } else {
        const bool peel_new_hi = PEEL_ENABLED && (mt_hi > m_run_hi - peel_delta_raw);
        const bool peel_new_lo = PEEL_ENABLED && (mt_lo > m_run_lo - peel_delta_raw);
        if (__builtin_expect(any_rescale, 0)) {
          if (rescale_hi) {
            alpha_hi = ptx_exp2((m_run_hi - mt_hi) * qk_scale_log2);
            m_run_hi = mt_hi;
            l_run_hi *= alpha_hi;
          }
          if (rescale_lo) {
            alpha_lo = ptx_exp2((m_run_lo - mt_lo) * qk_scale_log2);
            m_run_lo = mt_lo;
            l_run_lo *= alpha_lo;
          }
        }
        if constexpr (PEEL_ENABLED) {
          if (__builtin_expect(__any_sync(0xffffffff, peel_new_hi | peel_new_lo), 0)) {
            run_lazy_peel_mask_body(std::true_type{}, s_hi, s_lo, gmax_hi, gmax_lo, mt_hi, mt_lo,
                                    peel_new_hi, peel_new_lo, rescale_hi, rescale_lo,
                                    peel_new_packed, any_peel_new_flags, p_peak_new_hi, p_peak_new_lo,
                                    p0_hi, p0_lo, sum0_hi, sum0_lo, p1_hi, p1_lo, sum1_hi, sum1_lo);
            if constexpr (BF16_PEEL_READ) {
              k_base_new = v15_phys_tile<BIAS_MODE>(t, q_tile, T_k_full) * 128;
              if ((any_peel_new_flags & 1u) && (peel_new_packed & 0x0080u)) {
                const char* p = reinterpret_cast<const char*>(V_rot_bh + size_t(k_base_new + int(peel_new_packed & 127u)) * 128);
                if (tid < 2) asm volatile("prefetch.global.L1 [%0];\n" :: "l"(p + tid * 128));
              }
              if ((any_peel_new_flags & 2u) && (peel_new_packed & 0x8000u)) {
                const char* p = reinterpret_cast<const char*>(V_rot_bh + size_t(k_base_new + int((peel_new_packed >> 8) & 127u)) * 128);
                if (tid < 2) asm volatile("prefetch.global.L1 [%0];\n" :: "l"(p + tid * 128));
              }
            }
          }
        }
      }

      uint32_t p_next_a[2][4];
      uint32_t p_next_sfa[2];
      float w_new_hi = 0.0f, w_new_lo = 0.0f;

      if constexpr (!USE_4OVER6_P) {
        p_next_a[0][0] = p0_hi;
        p_next_a[0][1] = p0_lo;
        if constexpr (V_FOLD) {
          p_next_a[0][2] = p1_hi;
          p_next_a[0][3] = p1_lo;
        }

        mbarrier_wait(&smem.mbar_v_full[v_stage], v_phase);
        const VStage<V_FOLD>& vs = smem.v_stages[v_stage];

        uint32_t sfb_cur = vs.v_sf[0][sf_off];
        uint32_t c0, c1, c2, c3, c4, c5, c6, c7;
        {
          int rg0 = ldm_rgrp_off;
          int rg1 = 4 + ldm_rgrp_off;
          ldmatrix_x4(c0, c1, c2, c3, &vs.v_fp4[0][rg0][ldm_sub2_half ^ (rg0 & 7)][0]);
          ldmatrix_x4(c4, c5, c6, c7, &vs.v_fp4[0][rg1][ldm_sub2_half ^ (rg1 & 7)][0]);
        }

        const float m_run_h_l2 = fmaf(m_run_hi, qk_scale_log2, -LOG2_448);
        const float m_run_l_l2 = fmaf(m_run_lo, qk_scale_log2, -LOG2_448);
        const float2 vw_hi = make_float2(w_prev_hi * sv, w_prev_hi * sv);
        const float2 vw_lo = make_float2(w_prev_lo * sv, w_prev_lo * sv);

        // Lean BlockMean-only inside PV loop (zero branches, zero live peel regs in PV)
        auto apply_bm_and_peel = [&](int dt0) __attribute__((always_inline)) {
          #pragma unroll
          for (int k = 0; k < 4; ++k) {
            int dt = dt0 + k;
            float2 mu2 = *reinterpret_cast<const float2*>(&vs.mu[dt * 8 + 2 * tid]);
            o_hi[dt] = fma_f32x2(vw_hi, mu2, o_hi[dt]);
            o_lo[dt] = fma_f32x2(vw_lo, mu2, o_lo[dt]);
          }
        };

        float sf_h_arr[4], sf_l_arr[4];

        float ph_a[8], pl_a[8];
        float bias_h_cur = 0.0f, bias_l_cur = 0.0f;

        #pragma unroll
        for (int step = 0; step < PV_STEPS; ++step) {
          const int kc = (step >= NDQ) ? 1 : 0;
          const int dq = (step >= NDQ) ? (step - NDQ) : step;

          uint32_t sfb_nxt;
          uint32_t n0, n1, n2, n3, n4, n5, n6, n7;
          if (step < PV_STEPS - 1) {
            const int nxt_kc = ((step + 1) >= NDQ) ? 1 : 0;
            const int nxt_dq = ((step + 1) >= NDQ) ? (step + 1 - NDQ) : (step + 1);
            const int rg0 = nxt_dq * 8 + ldm_rgrp_off;
            const int rg1 = rg0 + 4;
            sfb_nxt = vs.v_sf[nxt_kc][nxt_dq * 32 + sf_off];
            ldmatrix_x4(n0, n1, n2, n3, &vs.v_fp4[nxt_kc][rg0][ldm_sub2_half ^ (rg0 & 7)][0]);
            ldmatrix_x4(n4, n5, n6, n7, &vs.v_fp4[nxt_kc][rg1][ldm_sub2_half ^ (rg1 & 7)][0]);
          }

          const uint32_t pa0 = p_prev_a[kc][0], pa1 = p_prev_a[kc][1];
          const uint32_t pa2 = p_prev_a[kc][2], pa3 = p_prev_a[kc][3];
          const uint32_t psfa = p_prev_sfa[kc];
          mma_nvfp4_m16n8k64<0>(
              o_hi[dq*4+0].x, o_hi[dq*4+0].y, o_lo[dq*4+0].x, o_lo[dq*4+0].y,
              pa0, pa1, pa2, pa3, c0, c1,
              o_hi[dq*4+0].x, o_hi[dq*4+0].y, o_lo[dq*4+0].x, o_lo[dq*4+0].y,
              psfa, sfb_cur);
          mma_nvfp4_m16n8k64<1>(
              o_hi[dq*4+1].x, o_hi[dq*4+1].y, o_lo[dq*4+1].x, o_lo[dq*4+1].y,
              pa0, pa1, pa2, pa3, c2, c3,
              o_hi[dq*4+1].x, o_hi[dq*4+1].y, o_lo[dq*4+1].x, o_lo[dq*4+1].y,
              psfa, sfb_cur);
          mma_nvfp4_m16n8k64<2>(
              o_hi[dq*4+2].x, o_hi[dq*4+2].y, o_lo[dq*4+2].x, o_lo[dq*4+2].y,
              pa0, pa1, pa2, pa3, c4, c5,
              o_hi[dq*4+2].x, o_hi[dq*4+2].y, o_lo[dq*4+2].x, o_lo[dq*4+2].y,
              psfa, sfb_cur);
          mma_nvfp4_m16n8k64<3>(
              o_hi[dq*4+3].x, o_hi[dq*4+3].y, o_lo[dq*4+3].x, o_lo[dq*4+3].y,
              pa0, pa1, pa2, pa3, c6, c7,
              o_hi[dq*4+3].x, o_hi[dq*4+3].y, o_lo[dq*4+3].x, o_lo[dq*4+3].y,
              psfa, sfb_cur);

          if constexpr (V_FOLD) {
            // 10-Step 1:1 TC:SFU Schedule (192/160): 4 MUFUs on every step 0..9
            if (step == 0) {
              sf_h_arr[0] = ptx_exp2(fmaf(gmax_hi[0], qk_scale_log2, -m_run_h_l2));
              sf_l_arr[0] = ptx_exp2(fmaf(gmax_lo[0], qk_scale_log2, -m_run_l_l2));
              sf_h_arr[1] = ptx_exp2(fmaf(gmax_hi[1], qk_scale_log2, -m_run_h_l2));
              sf_l_arr[1] = ptx_exp2(fmaf(gmax_lo[1], qk_scale_log2, -m_run_l_l2));
            } else if (step == 1) {
              sf_h_arr[2] = ptx_exp2(fmaf(gmax_hi[2], qk_scale_log2, -m_run_h_l2));
              sf_l_arr[2] = ptx_exp2(fmaf(gmax_lo[2], qk_scale_log2, -m_run_l_l2));
              sf_h_arr[3] = ptx_exp2(fmaf(gmax_hi[3], qk_scale_log2, -m_run_h_l2));
              sf_l_arr[3] = ptx_exp2(fmaf(gmax_lo[3], qk_scale_log2, -m_run_l_l2));
              w_new_hi = sf_h_arr[0] * sum0_hi;
              w_new_lo = sf_l_arr[0] * sum0_lo;
            } else if (step == 2) {
              w_new_hi = fmaf(sf_h_arr[1], sum1_hi, w_new_hi);
              w_new_lo = fmaf(sf_l_arr[1], sum1_lo, w_new_lo);
              uint16_t sf_xy[4];
              #pragma unroll
              for (int nq = 0; nq < 4; ++nq) {
                sf_xy[nq] = cvt_f32x2_to_ue4m3x2_nonneg(sf_h_arr[nq], sf_l_arr[nq]);
              }
              #pragma unroll
              for (int pkc = 0; pkc < 2; ++pkc) {
                int nq0 = pkc * 2, nq1 = nq0 + 1;
                uint32_t loc_sf = ((tid & 1) == 0)
                    ? (uint32_t(sf_xy[nq0] & 0xffu) | (uint32_t(sf_xy[nq1] & 0xffu) << 8))
                    : (uint32_t(sf_xy[nq0] >> 8)    | (uint32_t(sf_xy[nq1] >> 8)    << 8));
                uint32_t peer_sf = __shfl_xor_sync(0xffffffff, loc_sf, 2);
                p_next_sfa[pkc] = __byte_perm(loc_sf, peer_sf, 0x5140u);
              }
              bias_h_cur = fmaf(-gmax_hi[2], qk_scale_log2, LOG2_6);
              bias_l_cur = fmaf(-gmax_lo[2], qk_scale_log2, LOG2_6);
              ph_a[0] = ptx_exp2(fmaf(s_hi[8].x, qk_scale_log2, bias_h_cur));
              ph_a[1] = ptx_exp2(fmaf(s_hi[8].y, qk_scale_log2, bias_h_cur));
              pl_a[0] = ptx_exp2(fmaf(s_lo[8].x, qk_scale_log2, bias_l_cur));
              pl_a[1] = ptx_exp2(fmaf(s_lo[8].y, qk_scale_log2, bias_l_cur));
            } else if (step == 3) {
              ph_a[2] = ptx_exp2(fmaf(s_hi[9].x, qk_scale_log2, bias_h_cur));
              ph_a[3] = ptx_exp2(fmaf(s_hi[9].y, qk_scale_log2, bias_h_cur));
              pl_a[2] = ptx_exp2(fmaf(s_lo[9].x, qk_scale_log2, bias_l_cur));
              pl_a[3] = ptx_exp2(fmaf(s_lo[9].y, qk_scale_log2, bias_l_cur));
            } else if (step == 4) {
              ph_a[4] = ptx_exp2(fmaf(s_hi[10].x, qk_scale_log2, bias_h_cur));
              ph_a[5] = ptx_exp2(fmaf(s_hi[10].y, qk_scale_log2, bias_h_cur));
              pl_a[4] = ptx_exp2(fmaf(s_lo[10].x, qk_scale_log2, bias_l_cur));
              pl_a[5] = ptx_exp2(fmaf(s_lo[10].y, qk_scale_log2, bias_l_cur));
            } else if (step == 5) {
              ph_a[6] = ptx_exp2(fmaf(s_hi[11].x, qk_scale_log2, bias_h_cur));
              ph_a[7] = ptx_exp2(fmaf(s_hi[11].y, qk_scale_log2, bias_h_cur));
              pl_a[6] = ptx_exp2(fmaf(s_lo[11].x, qk_scale_log2, bias_l_cur));
              pl_a[7] = ptx_exp2(fmaf(s_lo[11].y, qk_scale_log2, bias_l_cur));
            } else if (step == 6) {
              float sh = ((ph_a[0]+ph_a[1]) + (ph_a[2]+ph_a[3])) + ((ph_a[4]+ph_a[5]) + (ph_a[6]+ph_a[7]));
              float sl = ((pl_a[0]+pl_a[1]) + (pl_a[2]+pl_a[3])) + ((pl_a[4]+pl_a[5]) + (pl_a[6]+pl_a[7]));
              w_new_hi = fmaf(sf_h_arr[2], sh, w_new_hi);
              w_new_lo = fmaf(sf_l_arr[2], sl, w_new_lo);
              p_next_a[1][0] = cvt_f32x8_to_e2m1x8(ph_a[0],ph_a[1],ph_a[2],ph_a[3],ph_a[4],ph_a[5],ph_a[6],ph_a[7]);
              p_next_a[1][1] = cvt_f32x8_to_e2m1x8(pl_a[0],pl_a[1],pl_a[2],pl_a[3],pl_a[4],pl_a[5],pl_a[6],pl_a[7]);
              bias_h_cur = fmaf(-gmax_hi[3], qk_scale_log2, LOG2_6);
              bias_l_cur = fmaf(-gmax_lo[3], qk_scale_log2, LOG2_6);
              ph_a[0] = ptx_exp2(fmaf(s_hi[12].x, qk_scale_log2, bias_h_cur));
              ph_a[1] = ptx_exp2(fmaf(s_hi[12].y, qk_scale_log2, bias_h_cur));
              pl_a[0] = ptx_exp2(fmaf(s_lo[12].x, qk_scale_log2, bias_l_cur));
              pl_a[1] = ptx_exp2(fmaf(s_lo[12].y, qk_scale_log2, bias_l_cur));
              apply_bm_and_peel(0);
            } else if (step == 7) {
              ph_a[2] = ptx_exp2(fmaf(s_hi[13].x, qk_scale_log2, bias_h_cur));
              ph_a[3] = ptx_exp2(fmaf(s_hi[13].y, qk_scale_log2, bias_h_cur));
              pl_a[2] = ptx_exp2(fmaf(s_lo[13].x, qk_scale_log2, bias_l_cur));
              pl_a[3] = ptx_exp2(fmaf(s_lo[13].y, qk_scale_log2, bias_l_cur));
              apply_bm_and_peel(4);
            } else if (step == 8) {
              ph_a[4] = ptx_exp2(fmaf(s_hi[14].x, qk_scale_log2, bias_h_cur));
              ph_a[5] = ptx_exp2(fmaf(s_hi[14].y, qk_scale_log2, bias_h_cur));
              pl_a[4] = ptx_exp2(fmaf(s_lo[14].x, qk_scale_log2, bias_l_cur));
              pl_a[5] = ptx_exp2(fmaf(s_lo[14].y, qk_scale_log2, bias_l_cur));
              apply_bm_and_peel(8);
            } else {
              ph_a[6] = ptx_exp2(fmaf(s_hi[15].x, qk_scale_log2, bias_h_cur));
              ph_a[7] = ptx_exp2(fmaf(s_hi[15].y, qk_scale_log2, bias_h_cur));
              pl_a[6] = ptx_exp2(fmaf(s_lo[15].x, qk_scale_log2, bias_l_cur));
              pl_a[7] = ptx_exp2(fmaf(s_lo[15].y, qk_scale_log2, bias_l_cur));
              apply_bm_and_peel(12);  // Hide last 4 MUFU latencies behind BlockMean!
              float sh = ((ph_a[0]+ph_a[1]) + (ph_a[2]+ph_a[3])) + ((ph_a[4]+ph_a[5]) + (ph_a[6]+ph_a[7]));
              float sl = ((pl_a[0]+pl_a[1]) + (pl_a[2]+pl_a[3])) + ((pl_a[4]+pl_a[5]) + (pl_a[6]+pl_a[7]));
              w_new_hi = fmaf(sf_h_arr[3], sh, w_new_hi);
              w_new_lo = fmaf(sf_l_arr[3], sl, w_new_lo);
              p_next_a[1][2] = cvt_f32x8_to_e2m1x8(ph_a[0],ph_a[1],ph_a[2],ph_a[3],ph_a[4],ph_a[5],ph_a[6],ph_a[7]);
              p_next_a[1][3] = cvt_f32x8_to_e2m1x8(pl_a[0],pl_a[1],pl_a[2],pl_a[3],pl_a[4],pl_a[5],pl_a[6],pl_a[7]);
              w_new_hi = quad_reduce_sum(w_new_hi);
              w_new_lo = quad_reduce_sum(w_new_lo);
              if constexpr (PEEL_ENABLED && !(DELTA_ZERO && RAW_V_PEEL)) {
                float pk_h = 0.0f, pk_l = 0.0f;
                if constexpr (DELTA_ZERO) {
                  pk_h = (peel_new_packed & 0x0080u) ? 2688.0f : 0.0f;
                  pk_l = (peel_new_packed & 0x8000u) ? 2688.0f : 0.0f;
                } else {
                  pk_h = p_peak_new_hi;
                  pk_l = p_peak_new_lo;
                }
                l_run_hi += w_new_hi + pk_h;
                l_run_lo += w_new_lo + pk_l;
                if constexpr (!RAW_V_PEEL) {
                  w_new_hi += pk_h;
                  w_new_lo += pk_l;
                }
              } else {
                l_run_hi += w_new_hi;
                l_run_lo += w_new_lo;
              }
            }
          } else {
            // 8-Step Dual-Pipe Schedule (192/128, kc-outer QK): clean OMMA chaining, zero hazards
            if (step == 0) {
              #pragma unroll
              for (int nq = 0; nq < 4; ++nq) {
                sf_h_arr[nq] = ptx_exp2(fmaf(gmax_hi[nq], qk_scale_log2, -m_run_h_l2));
                sf_l_arr[nq] = ptx_exp2(fmaf(gmax_lo[nq], qk_scale_log2, -m_run_l_l2));
              }
            } else if (step == 1) {
              w_new_hi = sf_h_arr[0] * sum0_hi;
              w_new_lo = sf_l_arr[0] * sum0_lo;
              uint16_t sf_xy[4];
              #pragma unroll
              for (int nq = 0; nq < 4; ++nq) {
                sf_xy[nq] = cvt_f32x2_to_ue4m3x2_nonneg(sf_h_arr[nq], sf_l_arr[nq]);
              }
              #pragma unroll
              for (int pkc = 0; pkc < 2; ++pkc) {
                int nq0 = pkc * 2, nq1 = nq0 + 1;
                uint32_t loc_sf = ((tid & 1) == 0)
                    ? (uint32_t(sf_xy[nq0] & 0xffu) | (uint32_t(sf_xy[nq1] & 0xffu) << 8))
                    : (uint32_t(sf_xy[nq0] >> 8)    | (uint32_t(sf_xy[nq1] >> 8)    << 8));
                uint32_t peer_sf = __shfl_xor_sync(0xffffffff, loc_sf, 2);
                p_next_sfa[pkc] = __byte_perm(loc_sf, peer_sf, 0x5140u);
              }
              bias_h_cur = fmaf(-gmax_hi[1], qk_scale_log2, LOG2_6);
              bias_l_cur = fmaf(-gmax_lo[1], qk_scale_log2, LOG2_6);
              ph_a[0] = ptx_exp2(fmaf(s_hi[4].x, qk_scale_log2, bias_h_cur));
              ph_a[1] = ptx_exp2(fmaf(s_hi[4].y, qk_scale_log2, bias_h_cur));
              ph_a[2] = ptx_exp2(fmaf(s_hi[5].x, qk_scale_log2, bias_h_cur));
              ph_a[3] = ptx_exp2(fmaf(s_hi[5].y, qk_scale_log2, bias_h_cur));
              pl_a[0] = ptx_exp2(fmaf(s_lo[4].x, qk_scale_log2, bias_l_cur));
              pl_a[1] = ptx_exp2(fmaf(s_lo[4].y, qk_scale_log2, bias_l_cur));
              pl_a[2] = ptx_exp2(fmaf(s_lo[5].x, qk_scale_log2, bias_l_cur));
              pl_a[3] = ptx_exp2(fmaf(s_lo[5].y, qk_scale_log2, bias_l_cur));
            } else if (step == 2) {
              ph_a[4] = ptx_exp2(fmaf(s_hi[6].x, qk_scale_log2, bias_h_cur));
              ph_a[5] = ptx_exp2(fmaf(s_hi[6].y, qk_scale_log2, bias_h_cur));
              ph_a[6] = ptx_exp2(fmaf(s_hi[7].x, qk_scale_log2, bias_h_cur));
              ph_a[7] = ptx_exp2(fmaf(s_hi[7].y, qk_scale_log2, bias_h_cur));
              pl_a[4] = ptx_exp2(fmaf(s_lo[6].x, qk_scale_log2, bias_l_cur));
              pl_a[5] = ptx_exp2(fmaf(s_lo[6].y, qk_scale_log2, bias_l_cur));
              pl_a[6] = ptx_exp2(fmaf(s_lo[7].x, qk_scale_log2, bias_l_cur));
              pl_a[7] = ptx_exp2(fmaf(s_lo[7].y, qk_scale_log2, bias_l_cur));
            } else if (step == 3) {
              float sh = ((ph_a[0]+ph_a[1]) + (ph_a[2]+ph_a[3])) + ((ph_a[4]+ph_a[5]) + (ph_a[6]+ph_a[7]));
              float sl = ((pl_a[0]+pl_a[1]) + (pl_a[2]+pl_a[3])) + ((pl_a[4]+pl_a[5]) + (pl_a[6]+pl_a[7]));
              w_new_hi = fmaf(sf_h_arr[1], sh, w_new_hi);
              w_new_lo = fmaf(sf_l_arr[1], sl, w_new_lo);
              p_next_a[0][2] = cvt_f32x8_to_e2m1x8(ph_a[0],ph_a[1],ph_a[2],ph_a[3],ph_a[4],ph_a[5],ph_a[6],ph_a[7]);
              p_next_a[0][3] = cvt_f32x8_to_e2m1x8(pl_a[0],pl_a[1],pl_a[2],pl_a[3],pl_a[4],pl_a[5],pl_a[6],pl_a[7]);
              bias_h_cur = fmaf(-gmax_hi[2], qk_scale_log2, LOG2_6);
              bias_l_cur = fmaf(-gmax_lo[2], qk_scale_log2, LOG2_6);
              ph_a[0] = ptx_exp2(fmaf(s_hi[8].x, qk_scale_log2, bias_h_cur));
              ph_a[1] = ptx_exp2(fmaf(s_hi[8].y, qk_scale_log2, bias_h_cur));
              ph_a[2] = ptx_exp2(fmaf(s_hi[9].x, qk_scale_log2, bias_h_cur));
              ph_a[3] = ptx_exp2(fmaf(s_hi[9].y, qk_scale_log2, bias_h_cur));
              pl_a[0] = ptx_exp2(fmaf(s_lo[8].x, qk_scale_log2, bias_l_cur));
              pl_a[1] = ptx_exp2(fmaf(s_lo[8].y, qk_scale_log2, bias_l_cur));
              pl_a[2] = ptx_exp2(fmaf(s_lo[9].x, qk_scale_log2, bias_l_cur));
              pl_a[3] = ptx_exp2(fmaf(s_lo[9].y, qk_scale_log2, bias_l_cur));
            } else if (step == 4) {
              ph_a[4] = ptx_exp2(fmaf(s_hi[10].x, qk_scale_log2, bias_h_cur));
              ph_a[5] = ptx_exp2(fmaf(s_hi[10].y, qk_scale_log2, bias_h_cur));
              ph_a[6] = ptx_exp2(fmaf(s_hi[11].x, qk_scale_log2, bias_h_cur));
              ph_a[7] = ptx_exp2(fmaf(s_hi[11].y, qk_scale_log2, bias_h_cur));
              pl_a[4] = ptx_exp2(fmaf(s_lo[10].x, qk_scale_log2, bias_l_cur));
              pl_a[5] = ptx_exp2(fmaf(s_lo[10].y, qk_scale_log2, bias_l_cur));
              pl_a[6] = ptx_exp2(fmaf(s_lo[11].x, qk_scale_log2, bias_l_cur));
              pl_a[7] = ptx_exp2(fmaf(s_lo[11].y, qk_scale_log2, bias_l_cur));
            } else if (step == 5) {
              float sh = ((ph_a[0]+ph_a[1]) + (ph_a[2]+ph_a[3])) + ((ph_a[4]+ph_a[5]) + (ph_a[6]+ph_a[7]));
              float sl = ((pl_a[0]+pl_a[1]) + (pl_a[2]+pl_a[3])) + ((pl_a[4]+pl_a[5]) + (pl_a[6]+pl_a[7]));
              w_new_hi = fmaf(sf_h_arr[2], sh, w_new_hi);
              w_new_lo = fmaf(sf_l_arr[2], sl, w_new_lo);
              p_next_a[1][0] = cvt_f32x8_to_e2m1x8(ph_a[0],ph_a[1],ph_a[2],ph_a[3],ph_a[4],ph_a[5],ph_a[6],ph_a[7]);
              p_next_a[1][1] = cvt_f32x8_to_e2m1x8(pl_a[0],pl_a[1],pl_a[2],pl_a[3],pl_a[4],pl_a[5],pl_a[6],pl_a[7]);
              bias_h_cur = fmaf(-gmax_hi[3], qk_scale_log2, LOG2_6);
              bias_l_cur = fmaf(-gmax_lo[3], qk_scale_log2, LOG2_6);
              ph_a[0] = ptx_exp2(fmaf(s_hi[12].x, qk_scale_log2, bias_h_cur));
              ph_a[1] = ptx_exp2(fmaf(s_hi[12].y, qk_scale_log2, bias_h_cur));
              ph_a[2] = ptx_exp2(fmaf(s_hi[13].x, qk_scale_log2, bias_h_cur));
              ph_a[3] = ptx_exp2(fmaf(s_hi[13].y, qk_scale_log2, bias_h_cur));
              pl_a[0] = ptx_exp2(fmaf(s_lo[12].x, qk_scale_log2, bias_l_cur));
              pl_a[1] = ptx_exp2(fmaf(s_lo[12].y, qk_scale_log2, bias_l_cur));
              pl_a[2] = ptx_exp2(fmaf(s_lo[13].x, qk_scale_log2, bias_l_cur));
              pl_a[3] = ptx_exp2(fmaf(s_lo[13].y, qk_scale_log2, bias_l_cur));
              apply_bm_and_peel(0);  // o[0..3] finished kc=1 in step 4!
            } else if (step == 6) {
              ph_a[4] = ptx_exp2(fmaf(s_hi[14].x, qk_scale_log2, bias_h_cur));
              ph_a[5] = ptx_exp2(fmaf(s_hi[14].y, qk_scale_log2, bias_h_cur));
              ph_a[6] = ptx_exp2(fmaf(s_hi[15].x, qk_scale_log2, bias_h_cur));
              ph_a[7] = ptx_exp2(fmaf(s_hi[15].y, qk_scale_log2, bias_h_cur));
              pl_a[4] = ptx_exp2(fmaf(s_lo[14].x, qk_scale_log2, bias_l_cur));
              pl_a[5] = ptx_exp2(fmaf(s_lo[14].y, qk_scale_log2, bias_l_cur));
              pl_a[6] = ptx_exp2(fmaf(s_lo[15].x, qk_scale_log2, bias_l_cur));
              pl_a[7] = ptx_exp2(fmaf(s_lo[15].y, qk_scale_log2, bias_l_cur));
              apply_bm_and_peel(4);  // o[4..7] finished kc=1 in step 5!
            } else {
              float sh = ((ph_a[0]+ph_a[1]) + (ph_a[2]+ph_a[3])) + ((ph_a[4]+ph_a[5]) + (ph_a[6]+ph_a[7]));
              float sl = ((pl_a[0]+pl_a[1]) + (pl_a[2]+pl_a[3])) + ((pl_a[4]+pl_a[5]) + (pl_a[6]+pl_a[7]));
              w_new_hi = fmaf(sf_h_arr[3], sh, w_new_hi);
              w_new_lo = fmaf(sf_l_arr[3], sl, w_new_lo);
              p_next_a[1][2] = cvt_f32x8_to_e2m1x8(ph_a[0],ph_a[1],ph_a[2],ph_a[3],ph_a[4],ph_a[5],ph_a[6],ph_a[7]);
              p_next_a[1][3] = cvt_f32x8_to_e2m1x8(pl_a[0],pl_a[1],pl_a[2],pl_a[3],pl_a[4],pl_a[5],pl_a[6],pl_a[7]);
              w_new_hi = quad_reduce_sum(w_new_hi);
              w_new_lo = quad_reduce_sum(w_new_lo);
              if constexpr (PEEL_ENABLED && !(DELTA_ZERO && RAW_V_PEEL)) {
                float pk_h = 0.0f, pk_l = 0.0f;
                if constexpr (DELTA_ZERO) {
                  pk_h = (peel_new_packed & 0x0080u) ? 2688.0f : 0.0f;
                  pk_l = (peel_new_packed & 0x8000u) ? 2688.0f : 0.0f;
                } else {
                  pk_h = p_peak_new_hi;
                  pk_l = p_peak_new_lo;
                }
                l_run_hi += w_new_hi + pk_h;
                l_run_lo += w_new_lo + pk_l;
                if constexpr (!RAW_V_PEEL) {
                  w_new_hi += pk_h;
                  w_new_lo += pk_l;
                }
              } else {
                l_run_hi += w_new_hi;
                l_run_lo += w_new_lo;
              }
              apply_bm_and_peel(8);  // o[8..11] finished kc=1 in step 6!
            }
          }

          if (step < PV_STEPS - 1) {
            sfb_cur = sfb_nxt;
            c0 = n0; c1 = n1; c2 = n2; c3 = n3;
            c4 = n4; c5 = n5; c6 = n6; c7 = n7;
          }
        }
        if constexpr (!V_FOLD) {
          apply_bm_and_peel(12);  // o[12..15] finished kc=1 in step 7!
        }

        if constexpr (PEEL_ENABLED && !BF16_PEEL_READ) {
          if (__builtin_expect(any_peel_prev_flags != 0u, 0)) {
            if (peel_prev_packed & 0x0080u) {
              float pp = DELTA_ZERO ? 2688.0f : p_peak_prev_hi;
              float2 vp = make_float2(pp, pp);
              int j_p = pi32(int(peel_prev_packed & 127u));
              int vkc = j_p >> 6, j_kc = j_p & 63, col_u32 = j_kc >> 3;
              int vhalf = col_u32 >> 2, u32_c = col_u32 & 3;
              int vshift = (j_kc & 7) * 4, sf_shift = (j_kc >> 4) * 8;
              #pragma unroll
              for (int dt = 0; dt < OD; ++dt) {
                float v0, v1;
                smem_dequant_v128_swz_pair<V_DGRP, V_DIM>(vs.v_fp4, vs.v_sf, dt * 8 + 2 * tid, vkc, vhalf, u32_c, vshift, sf_shift, v0, v1);
                o_hi[dt] = fma_f32x2(vp, make_float2(v0, v1), o_hi[dt]);
              }
            }
            if (peel_prev_packed & 0x8000u) {
              float pp = DELTA_ZERO ? 2688.0f : p_peak_prev_lo;
              float2 vp = make_float2(pp, pp);
              int j_p = pi32(int((peel_prev_packed >> 8) & 127u));
              int vkc = j_p >> 6, j_kc = j_p & 63, col_u32 = j_kc >> 3;
              int vhalf = col_u32 >> 2, u32_c = col_u32 & 3;
              int vshift = (j_kc & 7) * 4, sf_shift = (j_kc >> 4) * 8;
              #pragma unroll
              for (int dt = 0; dt < OD; ++dt) {
                float v0, v1;
                smem_dequant_v128_swz_pair<V_DGRP, V_DIM>(vs.v_fp4, vs.v_sf, dt * 8 + 2 * tid, vkc, vhalf, u32_c, vshift, sf_shift, v0, v1);
                o_lo[dt] = fma_f32x2(vp, make_float2(v0, v1), o_lo[dt]);
              }
            }
          }
        }

        __syncwarp();
        if (lane == 0) mbarrier_arrive(&smem.mbar_v_empty[v_stage]);
        if (++v_stage == kVStages) { v_stage = 0; v_phase ^= 1; }
      } else {
        run_pv_standalone(v15_phys_tile<BIAS_MODE>(t - 1, q_tile, T_k_full) * 128);
        run_softmax_standalone(s_hi, s_lo, gmax_hi, gmax_lo,
                               peel_new_packed, p_peak_new_hi, p_peak_new_lo,
                               p_next_a, p_next_sfa, w_new_hi, w_new_lo);
      }

      if (__builtin_expect(any_rescale, 0)) {
        if (rescale_hi) {
          float2 va = make_float2(alpha_hi, alpha_hi);
          #pragma unroll
          for (int dt = 0; dt < OD; ++dt) o_hi[dt] = mul_f32x2(o_hi[dt], va);
        }
        if (rescale_lo) {
          float2 va = make_float2(alpha_lo, alpha_lo);
          #pragma unroll
          for (int dt = 0; dt < OD; ++dt) o_lo[dt] = mul_f32x2(o_lo[dt], va);
        }
      }

      #pragma unroll
      for (int kc = 0; kc < 2; ++kc) {
        p_prev_a[kc][0] = p_next_a[kc][0];
        p_prev_a[kc][1] = p_next_a[kc][1];
        p_prev_a[kc][2] = p_next_a[kc][2];
        p_prev_a[kc][3] = p_next_a[kc][3];
        p_prev_sfa[kc]  = p_next_sfa[kc];
      }
      w_prev_hi        = w_new_hi;
      w_prev_lo        = w_new_lo;
      if constexpr (PEEL_ENABLED) {
        peel_prev_packed    = peel_new_packed;
        any_peel_prev_flags = any_peel_new_flags;
        if constexpr (BF16_PEEL_READ) {
          k_base_prev = k_base_new;
        }
        if constexpr (!DELTA_ZERO) {
          p_peak_prev_hi = p_peak_new_hi;
          p_peak_prev_lo = p_peak_new_lo;
        }
      }
    }

    // ========================================================================
    // COLD PARTIAL LAST TILE (ONLY executes once when N_k_valid % 128 != 0 && T_k > 1!)
    // ========================================================================
    if (T_k > 1 && T_k_full < T_k) {
      float2 s_hi[16], s_lo[16];
      float gmax_hi[4], gmax_lo[4];
      float mt_hi, mt_lo;
      uint32_t p0_hi = 0, p0_lo = 0, p1_hi = 0, p1_lo = 0;
      float sum0_hi = 0.0f, sum0_lo = 0.0f, sum1_hi = 0.0f, sum1_lo = 0.0f;
      run_qk_core(std::true_type{}, std::false_type{}, 0, 0u,
                  s_hi, s_lo, gmax_hi, gmax_lo, mt_hi, mt_lo,
                  p0_hi, p0_lo, sum0_hi, sum0_lo, p1_hi, p1_lo, sum1_hi, sum1_lo);

      const bool rescale_hi  = (mt_hi > m_run_hi);
      const bool rescale_lo  = (mt_lo > m_run_lo);
      const bool peel_new_hi = PEEL_ENABLED && (DELTA_ZERO ? rescale_hi : (mt_hi > m_run_hi - peel_delta_raw));
      const bool peel_new_lo = PEEL_ENABLED && (DELTA_ZERO ? rescale_lo : (mt_lo > m_run_lo - peel_delta_raw));

      const bool any_rescale = __any_sync(0xffffffff, rescale_hi | rescale_lo);
      float alpha_hi = 1.0f, alpha_lo = 1.0f;
      if (__builtin_expect(any_rescale, 0)) {
        if (rescale_hi) {
          alpha_hi = ptx_exp2((m_run_hi - mt_hi) * qk_scale_log2);
          m_run_hi = mt_hi;
          l_run_hi *= alpha_hi;
        }
        if (rescale_lo) {
          alpha_lo = ptx_exp2((m_run_lo - mt_lo) * qk_scale_log2);
          m_run_lo = mt_lo;
          l_run_lo *= alpha_lo;
        }
      }

      uint32_t peel_new_packed = 0u;
      uint32_t dummy_peel_flags = 0u;
      float p_peak_new_hi = 0.0f, p_peak_new_lo = 0.0f;
      run_lazy_peel_mask(std::false_type{}, s_hi, s_lo, gmax_hi, gmax_lo, mt_hi, mt_lo,
                         peel_new_hi, peel_new_lo, rescale_hi, rescale_lo,
                         peel_new_packed, dummy_peel_flags, p_peak_new_hi, p_peak_new_lo,
                         p0_hi, p0_lo, sum0_hi, sum0_lo, p1_hi, p1_lo, sum1_hi, sum1_lo);

      run_pv_standalone(v15_phys_tile<BIAS_MODE>(T_k - 2, q_tile, T_k_full) * 128);
      if (__any_sync(0xffffffff, rescale_hi | rescale_lo)) {
        if (rescale_hi) {
          float2 va = make_float2(alpha_hi, alpha_hi);
          #pragma unroll
          for (int dt = 0; dt < OD; ++dt) o_hi[dt] = mul_f32x2(o_hi[dt], va);
        }
        if (rescale_lo) {
          float2 va = make_float2(alpha_lo, alpha_lo);
          #pragma unroll
          for (int dt = 0; dt < OD; ++dt) o_lo[dt] = mul_f32x2(o_lo[dt], va);
        }
      }
      run_softmax_standalone(s_hi, s_lo, gmax_hi, gmax_lo,
                             peel_new_packed, p_peak_new_hi, p_peak_new_lo,
                             p_prev_a, p_prev_sfa, w_prev_hi, w_prev_lo);
      peel_prev_packed = peel_new_packed;
      if constexpr (PEEL_ENABLED && !DELTA_ZERO) {
        p_peak_prev_hi = p_peak_new_hi;
        p_peak_prev_lo = p_peak_new_lo;
      }
    }

    // ========================================================================
    // EPILOGUE: Drain final PV(T_k-1) + BlockMean(T_k-1) + Peel(T_k-1) -> Zero-Pad Store!
    // ========================================================================
    run_pv_standalone(v15_phys_tile<BIAS_MODE>(T_k - 1, q_tile, T_k_full) * 128);

    const float inv_l_hi = 1.0f / (sv * fmaxf(l_run_hi, 1e-20f));
    const float inv_l_lo = 1.0f / (sv * fmaxf(l_run_lo, 1e-20f));
    const float2 vi_hi = make_float2(inv_l_hi, inv_l_hi);
    const float2 vi_lo = make_float2(inv_l_lo, inv_l_lo);
    if constexpr (V_FOLD) {
      if (tile_idx + gridDim.x >= total_tiles) {
        // Early PDL trigger: lets bmm_rot128_wt launch CTAs & load W_v during last tile's O_128 store
        pdl_trigger();
      }
    }

    auto st_out_bf16x2 = [](__nv_bfloat16* dst, float2 v) __attribute__((always_inline)) {
      __nv_bfloat162 b = __floats2bfloat162_rn(v.x, v.y);
      uint32_t bits = *reinterpret_cast<const uint32_t*>(&b);
      if constexpr (V_FOLD) {
        // Keep O_128 warm in L2 for immediate bmm_rot128_wt(O_128, W_v)!
        *reinterpret_cast<uint32_t*>(dst) = bits;
      } else {
        __stcs(reinterpret_cast<uint32_t*>(dst), bits);
      }
    };

    if (row0 < N_q_valid) {
      __nv_bfloat16* out0 = O_128 + (size_t(bh) * N_q_out_stride + row0) * 128;
      if constexpr (V_FOLD) {
        #pragma unroll
        for (int dt = 0; dt < 12; ++dt) {
          int d0 = dt * 8 + 2 * tid;
          st_out_bf16x2(&out0[d0], mul_f32x2(o_hi[dt], vi_hi));
        }
        #pragma unroll
        for (int dt = 12; dt < 16; ++dt) {
          int d0 = dt * 8 + 2 * tid;
          st_out_bf16x2(&out0[d0], mul_f32x2(add_f32x2(o_hi[dt], o_hi[dt + 4]), vi_hi));
        }
      } else {
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
          int d0 = dt * 8 + 2 * tid;
          st_out_bf16x2(&out0[d0], mul_f32x2(o_hi[dt], vi_hi));
        }
      }
    }
    if (row1 < N_q_valid) {
      __nv_bfloat16* out1 = O_128 + (size_t(bh) * N_q_out_stride + row1) * 128;
      if constexpr (V_FOLD) {
        #pragma unroll
        for (int dt = 0; dt < 12; ++dt) {
          int d0 = dt * 8 + 2 * tid;
          st_out_bf16x2(&out1[d0], mul_f32x2(o_lo[dt], vi_lo));
        }
        #pragma unroll
        for (int dt = 12; dt < 16; ++dt) {
          int d0 = dt * 8 + 2 * tid;
          st_out_bf16x2(&out1[d0], mul_f32x2(add_f32x2(o_lo[dt], o_lo[dt + 4]), vi_lo));
        }
      } else {
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
          int d0 = dt * 8 + 2 * tid;
          st_out_bf16x2(&out1[d0], mul_f32x2(o_lo[dt], vi_lo));
        }
      }
    }
  }
}

void launch_subfold_attn_sm120(
    const void* Q_fp4, const void* Q_sf,
    const void* K_fp4, const void* K_sf,
    const void* V_fp4_t, const void* V_sf_t,
    const void* V_rot_bf16,
    const void* dS_q_bf16, const void* dS_k_bf16, const float* mu_tilde,
    const float* s_q_glob, const float* s_k_glob, const float* s_v_glob,
    void* O_128,
    int BH, int N_q_pad, int N_q_valid, int N_q_out_stride,
    int N_k_pad, int N_k_valid, int N_k_bf16_stride,
    float inv_sqrt_d, float peel_delta,
    int bias_mode, bool peel_enabled, bool bf16_peel_read, bool use_4over6_p, bool v_fold,
    cudaStream_t stream) {
  static int num_sms = 0;
  if (num_sms == 0) {
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0);
  }
  const int total_tiles = BH * (N_q_pad / 128);
  dim3 grid(total_tiles < num_sms ? total_tiles : num_sms, 1, 1);
  dim3 block(384, 1, 1);
  const bool delta_zero = (peel_delta == 0.0f);

#define LAUNCH_CFG(BM, PEEL, BF16V, DZERO, Q46, VF) do { \
    constexpr size_t smem_bytes = sizeof(SharedStorageWS<BM, VF>); \
    static bool attr_set = false; \
    if (!attr_set) { \
      cudaFuncSetAttribute(subfold_attn_sm120_ws_kernel<BM, PEEL, BF16V, DZERO, Q46, VF>, \
                           cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes); \
      attr_set = true; \
    } \
    launch_kernel_pdl( \
        subfold_attn_sm120_ws_kernel<BM, PEEL, BF16V, DZERO, Q46, VF>, \
        grid, block, smem_bytes, stream, \
        reinterpret_cast<const uint32_t*>(Q_fp4), \
        reinterpret_cast<const uint32_t*>(Q_sf), \
        reinterpret_cast<const uint32_t*>(K_fp4), \
        reinterpret_cast<const uint32_t*>(K_sf), \
        reinterpret_cast<const uint32_t*>(V_fp4_t), \
        reinterpret_cast<const uint32_t*>(V_sf_t), \
        reinterpret_cast<const __nv_bfloat16*>(V_rot_bf16), \
        reinterpret_cast<const __nv_bfloat16*>(dS_q_bf16), \
        reinterpret_cast<const __nv_bfloat16*>(dS_k_bf16), \
        mu_tilde, \
        s_q_glob, s_k_glob, s_v_glob, \
        reinterpret_cast<__nv_bfloat16*>(O_128), \
        BH, N_q_pad, N_q_valid, N_q_out_stride, \
        N_k_pad, N_k_valid, N_k_bf16_stride, inv_sqrt_d, peel_delta); \
  } while (0)

  if (!v_fold) {
    // Fast 192/128 path (BIAS_MODE == 0)
    if (!peel_enabled) {
      LAUNCH_CFG(0, false, false, false, false, false);
    } else if (bf16_peel_read) {
      if (delta_zero) LAUNCH_CFG(0, true, true, true,  false, false);
      else            LAUNCH_CFG(0, true, true, false, false, false);
    } else {
      if (delta_zero) LAUNCH_CFG(0, true, false, true,  false, false);
      else            LAUNCH_CFG(0, true, false, false, false, false);
    }
    return;
  }

  if (bias_mode == 0) {
    if (!peel_enabled) {
      LAUNCH_CFG(0, false, false, false, false, true);
    } else if (bf16_peel_read) {
      if (delta_zero) LAUNCH_CFG(0, true, true, true,  false, true);
      else            LAUNCH_CFG(0, true, true, false, false, true);
    } else {
      if (delta_zero) LAUNCH_CFG(0, true, false, true,  false, true);
      else            LAUNCH_CFG(0, true, false, false, false, true);
    }
  } else if (bias_mode == 1) {
    if (!peel_enabled) {
      LAUNCH_CFG(1, false, false, false, false, true);
    } else if (bf16_peel_read) {
      if (delta_zero) LAUNCH_CFG(1, true, true, true,  false, true);
      else            LAUNCH_CFG(1, true, true, false, false, true);
    } else {
      if (delta_zero) LAUNCH_CFG(1, true, false, true,  false, true);
      else            LAUNCH_CFG(1, true, false, false, false, true);
    }
  } else {
    if (!peel_enabled) {
      if (use_4over6_p) LAUNCH_CFG(2, false, false, false, true,  true);
      else              LAUNCH_CFG(2, false, false, false, false, true);
    } else if (bf16_peel_read) {
      if (use_4over6_p)    LAUNCH_CFG(2, true, true, false, true,  true);
      else if (delta_zero) LAUNCH_CFG(2, true, true, true,  false, true);
      else                 LAUNCH_CFG(2, true, true, false, false, true);
    } else {
      if (use_4over6_p)    LAUNCH_CFG(2, true, false, false, true,  true);
      else if (delta_zero) LAUNCH_CFG(2, true, false, true,  false, true);
      else                 LAUNCH_CFG(2, true, false, false, false, true);
    }
  }
#undef LAUNCH_CFG
}

}  // namespace subfold
