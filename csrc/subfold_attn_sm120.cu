#include "nvfp4_ptx.cuh"
#include "subfold_kernels.cuh"
#include <atomic>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <math.h>
#include <type_traits>

namespace subfold {

// Pack [BH, T_k, 128] FP32 mu_tilde -> coalesced superblock BF16 [BH, n_sb, 16(dt), 32(lane)] of uint2
//   lane = 4*g + tid (g in 0..7, tid in 0..3); each uint2 holds 4 BF16s for k = (2*tid, 2*tid+1, 8+2*tid, 8+2*tid+1).
__global__ void pack_mu_bf16_sb_kernel(
    const float* __restrict__ mu_tilde,
    uint2* __restrict__ mu_sb,
    int T_k,
    int n_sb) {
  // PDL can start this grid before a previous attention grid has finished
  // reading a workspace recycled on this stream. Wait before the first access.
  pdl_wait();
  const int sb = blockIdx.x;
  const int bh = blockIdx.y;
  const float* src = mu_tilde + size_t(bh) * T_k * 128;
  uint2* dst = mu_sb + (size_t(bh) * n_sb + sb) * (16 * 32);
  const int t_base = sb * 16;
  #pragma unroll
  for (int iter = 0; iter < 2; ++iter) {
    const int idx  = iter * 256 + threadIdx.x;  // 0..511
    const int dt   = idx >> 5;                  // 0..15
    const int lane = idx & 31;                  // 0..31
    const int g    = lane >> 2;                 // 0..7
    const int tid  = lane & 3;                  // 0..3
    const int d    = dt * 8 + g;                // 0..127
    const int t0   = t_base + 2 * tid;
    const int t1   = t0 + 1;
    const int t2   = t_base + 8 + 2 * tid;
    const int t3   = t2 + 1;
    float v0 = (t0 < T_k) ? __ldg(&src[size_t(t0) * 128 + d]) : 0.0f;
    float v1 = (t1 < T_k) ? __ldg(&src[size_t(t1) * 128 + d]) : 0.0f;
    float v2 = (t2 < T_k) ? __ldg(&src[size_t(t2) * 128 + d]) : 0.0f;
    float v3 = (t3 < T_k) ? __ldg(&src[size_t(t3) * 128 + d]) : 0.0f;
    __nv_bfloat162 b0 = __floats2bfloat162_rn(v0, v1);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(v2, v3);
    dst[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&b0),
                          *reinterpret_cast<const uint32_t*>(&b1));
  }
  pdl_trigger();
}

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

template <bool V_FOLD, bool HAS_MU = true>
struct alignas(128) VStage {
  static constexpr int DGRP = V_FOLD ? 40 : 32;
  static constexpr int DIM  = V_FOLD ? 160 : 128;
  uint32_t v_fp4[2][DGRP][8][4];  // 10,240 B (160) or 8,192 B (128)
  uint32_t v_sf[2][DIM];          //  1,280 B (160) or 1,024 B (128)
  float    mu[128];               //    512 B (FP32)
};  // 12,032 B (V_FOLD=true) or 9,728 B (V_FOLD=false)

template <bool V_FOLD>
struct alignas(128) VStage<V_FOLD, false> {
  static constexpr int DGRP = V_FOLD ? 40 : 32;
  static constexpr int DIM  = V_FOLD ? 160 : 128;
  uint32_t v_fp4[2][DGRP][8][4];  // 10,240 B (BF16_BM16 loads packed mu_sb via __ldg every 16 tiles)
  uint32_t v_sf[2][DIM];          //  1,280 B
};  // 11,520 B (saves 512 B/tile TMA traffic!)

template <int BIAS_MODE, bool V_FOLD, bool HAS_MU = true>
struct alignas(128) SharedStorageWS {
  static constexpr int K_STAGES = 4;
  static constexpr int V_STAGES = V_FOLD ? 3 : 4;
  KStage<BIAS_MODE>     k_stages[K_STAGES];
  VStage<V_FOLD, HAS_MU> v_stages[V_STAGES];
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
__device__ __forceinline__ int phys_k_tile(int t, int q_tile, int T_full) {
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

template <int BIAS_MODE, bool PEEL_ENABLED, bool BF16_PEEL_READ, bool DELTA_ZERO, bool USE_4OVER6_P, bool V_FOLD, bool SPLITK = false>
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
    float peel_delta,
    int tile_limit = 0,
    int split_base_tile = 0,
    int num_splits = 1,
    float* __restrict__ partial_O = nullptr,
    float* __restrict__ partial_ml = nullptr) {

  constexpr float LOG2E         = 1.4426950408889634074f;
  constexpr float LOG2_6        = 2.5849625007211561815f;
  constexpr float LOG2_448      = 8.8073549220576041074f;
  constexpr float LOG2_56       = 5.8073549220576041074f;
  constexpr float LOG2_2688     = 11.392317422778760289f;
  constexpr uint32_t TX_BYTES_K = (BIAS_MODE == 0) ? TX_BYTES_K_NONE
                                : (BIAS_MODE == 1) ? TX_BYTES_K_1D : TX_BYTES_K_2D;
  constexpr bool BF16_BM16      = (BIAS_MODE == 0) && !USE_4OVER6_P && (DELTA_ZERO || !PEEL_ENABLED);
  constexpr bool USE_PINGPONG   = BF16_BM16 && (!PEEL_ENABLED || BF16_PEEL_READ);
  constexpr bool LAZY_RESCALE   = BF16_BM16;
  constexpr float LOG2_ANCHOR   = LAZY_RESCALE ? LOG2_56 : LOG2_448;
  constexpr float P_PEAK_D0     = LAZY_RESCALE ? 336.0f : 2688.0f;
  constexpr bool HAS_V_MU       = !BF16_BM16;
  constexpr uint32_t TX_BYTES_V = sizeof(VStage<V_FOLD, HAS_V_MU>);
  constexpr int V_DGRP          = VStage<V_FOLD, HAS_V_MU>::DGRP;
  constexpr int V_DIM           = VStage<V_FOLD, HAS_V_MU>::DIM;
  constexpr int TILE_V_U32      = V_FOLD ? 2560 : 2048;
  constexpr int TILE_V_BYTES    = V_FOLD ? 10240 : 8192;
  constexpr int TILE_VSF_U32    = V_FOLD ? 320 : 256;
  constexpr int TILE_VSF_BYTES  = V_FOLD ? 1280 : 1024;
  constexpr int OD              = V_FOLD ? 20 : 16;
  constexpr int PV_STEPS        = V_FOLD ? 10 : 8;
  constexpr int NDQ             = V_FOLD ? 5 : 4;
  constexpr bool RAW_V_PEEL     = (BIAS_MODE < 2) && PEEL_ENABLED && BF16_PEEL_READ;

  constexpr int kKStages        = SharedStorageWS<BIAS_MODE, V_FOLD, HAS_V_MU>::K_STAGES;
  constexpr int kVStages        = SharedStorageWS<BIAS_MODE, V_FOLD, HAS_V_MU>::V_STAGES;
  extern __shared__ uint8_t smem_raw[];
  SharedStorageWS<BIAS_MODE, V_FOLD, HAS_V_MU>& smem =
      *reinterpret_cast<SharedStorageWS<BIAS_MODE, V_FOLD, HAS_V_MU>*>(smem_raw);

  const int T_q         = N_q_pad >> 7;
  const int T_k         = N_k_pad >> 7;
  const int T_k_full    = (N_k_valid < N_k_pad) ? (T_k - 1) : T_k;
  const int total_tiles = (tile_limit > 0) ? tile_limit : (BH * T_q);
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
      // PDL: Q and K are already globally visible before pack_v_transposed starts;
      // NO pdl_wait() on K producer -> prefetches K_fp4/K_sf during pack_v_transposed quantization!
      int k_stage = 0;
      uint32_t k_phase = 1;
      const int p_loop_start = SPLITK ? 0 : int(blockIdx.x);
      const int p_loop_end   = SPLITK ? 1 : total_tiles;
      const int p_loop_step  = SPLITK ? 1 : int(gridDim.x);
      for (int p_i = p_loop_start; p_i < p_loop_end; p_i += p_loop_step) {
        const int sk_sp  = SPLITK ? (int(blockIdx.x) % num_splits) : 0;
        const int sk_beg = SPLITK ? ((sk_sp * T_k_full) / num_splits) : 0;
        const int sk_end = SPLITK ? ((sk_sp == num_splits - 1) ? T_k : (((sk_sp + 1) * T_k_full) / num_splits)) : T_k;
        const int tile_idx = SPLITK ? (split_base_tile + int(blockIdx.x) / num_splits) : p_i;
        int bh       = tile_idx / T_q;
        int q_tile   = tile_idx - bh * T_q;
        int q_base   = q_tile * 128;
        size_t bh_Tk = size_t(bh) * T_k;
        size_t bh_Tq = size_t(bh) * T_q;

        #pragma unroll 1
        for (int t = sk_beg; t < sk_end; ++t) {
          int tp = phys_k_tile<BIAS_MODE>(t, q_tile, T_k_full);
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
      if constexpr (!SPLITK) pdl_wait();
      int v_stage = 0;
      uint32_t v_phase = 1;
      const int p_loop_start = SPLITK ? 0 : int(blockIdx.x);
      const int p_loop_end   = SPLITK ? 1 : total_tiles;
      const int p_loop_step  = SPLITK ? 1 : int(gridDim.x);
      for (int p_i = p_loop_start; p_i < p_loop_end; p_i += p_loop_step) {
        const int sk_sp  = SPLITK ? (int(blockIdx.x) % num_splits) : 0;
        const int sk_beg = SPLITK ? ((sk_sp * T_k_full) / num_splits) : 0;
        const int sk_end = SPLITK ? ((sk_sp == num_splits - 1) ? T_k : (((sk_sp + 1) * T_k_full) / num_splits)) : T_k;
        const int tile_idx = SPLITK ? (split_base_tile + int(blockIdx.x) / num_splits) : p_i;
        int bh       = tile_idx / T_q;
        int q_tile   = tile_idx - bh * T_q;
        size_t bh_Tk = size_t(bh) * T_k;

        #pragma unroll 1
        for (int t = sk_beg; t < sk_end; ++t) {
          int tp = phys_k_tile<BIAS_MODE>(t, q_tile, T_k_full);
          mbarrier_wait(&smem.mbar_v_empty[v_stage], v_phase);
          uint64_t* mv = &smem.mbar_v_full[v_stage];
          mbarrier_arrive_expect_tx(mv, TX_BYTES_V);
          VStage<V_FOLD, HAS_V_MU>& vs = smem.v_stages[v_stage];
          tma_load_1d(vs.v_fp4, V_fp4_t  + (bh_Tk + tp) * TILE_V_U32,   mv, TILE_V_BYTES);
          tma_load_1d(vs.v_sf,  V_sf_t   + (bh_Tk + tp) * TILE_VSF_U32, mv, TILE_VSF_BYTES);
          if constexpr (HAS_V_MU) {
            tma_load_1d(vs.mu,  mu_tilde + (bh_Tk + tp) * 128,          mv, 512);
          }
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
  // Precomputed SMEM base addresses & PRMT selector for !V_FOLD hot-loop optimization
  // (gated by !V_FOLD so V_FOLD=true preserves 0 spills under its +16 accumulator registers)
  const uint32_t sf_perm   = (tid & 1) ? 0x0051u : 0x0040u;
  const uint32_t k_fp4_s0  = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.k_stages[0].k_fp4[0][ldm_rgrp_off][ldm_sub2_half ^ (ldm_rgrp_off & 7)][0]));
  const uint32_t k_fp4_s1  = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.k_stages[0].k_fp4[0][4 + ldm_rgrp_off][ldm_sub2_half ^ ((4 + ldm_rgrp_off) & 7)][0]));
  const uint32_t k_sf_s0   = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.k_stages[0].k_sf[0][sf_off]));
  const uint32_t v_fp4_s0  = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.v_stages[0].v_fp4[0][ldm_rgrp_off][ldm_sub2_half ^ (ldm_rgrp_off & 7)][0]));
  const uint32_t v_fp4_s1  = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.v_stages[0].v_fp4[0][4 + ldm_rgrp_off][ldm_sub2_half ^ ((4 + ldm_rgrp_off) & 7)][0]));
  const uint32_t v_sf_s0   = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.v_stages[0].v_sf[0][sf_off]));
  constexpr uint32_t K_STAGE_BYTES = uint32_t(sizeof(KStage<BIAS_MODE>));
  constexpr uint32_t V_STAGE_BYTES = uint32_t(sizeof(VStage<V_FOLD, HAS_V_MU>));
  constexpr int V_KC_BYTES  = V_DGRP * 8 * 4 * 4;
  constexpr int V_SF_KC_B   = V_DIM * 4;

  const int row0_l = c_warp_id * 16 + g;
  const int row1_l = c_warp_id * 16 + g + 8;

  int k_stage = 0, v_stage = 0;
  uint32_t k_phase = 0, v_phase = 0;

  const int c_loop_start = SPLITK ? 0 : int(blockIdx.x);
  const int c_loop_end   = SPLITK ? 1 : total_tiles;
  const int c_loop_step  = SPLITK ? 1 : int(gridDim.x);

  #pragma unroll 1
  for (int loop_i = c_loop_start; loop_i < c_loop_end; loop_i += c_loop_step) {
    const int tile_idx = SPLITK ? (split_base_tile + int(blockIdx.x) / num_splits) : loop_i;
    const int bh     = tile_idx / T_q;
    const int q_tile = tile_idx - bh * T_q;
    const int q_base = q_tile * 128;
    const int row0   = q_base + row0_l;
    const int row1   = q_base + row1_l;
    const int c_sk_sp_init = SPLITK ? (int(blockIdx.x) % num_splits) : 0;
    const int c_t_beg      = SPLITK ? ((c_sk_sp_init * T_k_full) / num_splits) : 0;
    const int c_t_end_full = SPLITK ? (((c_sk_sp_init + 1) * T_k_full) / num_splits) : T_k_full;

    const float sq = ld_global_ordered_f32(&s_q_glob[bh]);
    const float sk = ld_global_ordered_f32(&s_k_glob[bh]);
    float sv = 0.0f;  // PDL: loaded after t=0 QK+Softmax + pdl_wait()
    const float qk_inv_glob    = sq * sk;
    const float qk_scale_log2  = (inv_sqrt_d * LOG2E) / qk_inv_glob;
    const float lazy_tau       = LAZY_RESCALE ? (3.0f / qk_scale_log2) : 0.0f;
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

    // Shared BF16 peel & BlockMean helpers used by both Ping-Pong and general paths
    const int n_sb = (T_k + 15) >> 4;
    auto prefetch_peel_v = [&](int k_base, uint32_t packed, uint32_t flags) __attribute__((always_inline)) {
      if ((flags & 1u) && (packed & 0x0080u)) {
        const char* p = reinterpret_cast<const char*>(V_rot_bh + size_t(k_base + int(packed & 127u)) * 128);
        if (tid < 2) asm volatile("prefetch.global.L1 [%0];\n" :: "l"(p + tid * 128));
      }
      if ((flags & 2u) && (packed & 0x8000u)) {
        const char* p = reinterpret_cast<const char*>(V_rot_bh + size_t(k_base + int((packed >> 8) & 127u)) * 128);
        if (tid < 2) asm volatile("prefetch.global.L1 [%0];\n" :: "l"(p + tid * 128));
      }
    };

    auto apply_bf16_peel_d0 = [&](int k_base, uint32_t packed, uint32_t flags) __attribute__((always_inline)) {
      if ((flags & 1u) && (packed & 0x0080u)) {
        float2 vp = make_float2(P_PEAK_D0 * sv, P_PEAK_D0 * sv);
        bf16_peel_accum(V_rot_bh + size_t(k_base + int(packed & 127u)) * 128, vp, o_hi);
      }
      if ((flags & 2u) && (packed & 0x8000u)) {
        float2 vp = make_float2(P_PEAK_D0 * sv, P_PEAK_D0 * sv);
        bf16_peel_accum(V_rot_bh + size_t(k_base + int((packed >> 8) & 127u)) * 128, vp, o_lo);
      }
    };

    auto flush_bm_bf16_impl = [&](int sb_idx, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) __attribute__((always_inline)) {
      const uint2* mp = reinterpret_cast<const uint2*>(mu_tilde) + (size_t(bh) * n_sb + sb_idx) * (16 * 32) + lane;
      uint2 b0 = __ldg(&mp[0 * 32]);
      uint2 b1 = __ldg(&mp[1 * 32]);
      uint2 b2 = __ldg(&mp[2 * 32]);
      uint2 b3 = __ldg(&mp[3 * 32]);
      #pragma unroll
      for (int grp = 0; grp < 4; ++grp) {
        uint2 n0, n1, n2, n3;
        if (grp < 3) {
          int base = (grp + 1) * 4;
          n0 = __ldg(&mp[(base + 0) * 32]);
          n1 = __ldg(&mp[(base + 1) * 32]);
          n2 = __ldg(&mp[(base + 2) * 32]);
          n3 = __ldg(&mp[(base + 3) * 32]);
        }
        int d0 = grp * 4;
        mma_bf16_m16n8k16(o_hi[d0+0].x, o_hi[d0+0].y, o_lo[d0+0].x, o_lo[d0+0].y, a0, a1, a2, a3, b0.x, b0.y, o_hi[d0+0].x, o_hi[d0+0].y, o_lo[d0+0].x, o_lo[d0+0].y);
        mma_bf16_m16n8k16(o_hi[d0+1].x, o_hi[d0+1].y, o_lo[d0+1].x, o_lo[d0+1].y, a0, a1, a2, a3, b1.x, b1.y, o_hi[d0+1].x, o_hi[d0+1].y, o_lo[d0+1].x, o_lo[d0+1].y);
        mma_bf16_m16n8k16(o_hi[d0+2].x, o_hi[d0+2].y, o_lo[d0+2].x, o_lo[d0+2].y, a0, a1, a2, a3, b2.x, b2.y, o_hi[d0+2].x, o_hi[d0+2].y, o_lo[d0+2].x, o_lo[d0+2].y);
        mma_bf16_m16n8k16(o_hi[d0+3].x, o_hi[d0+3].y, o_lo[d0+3].x, o_lo[d0+3].y, a0, a1, a2, a3, b3.x, b3.y, o_hi[d0+3].x, o_hi[d0+3].y, o_lo[d0+3].x, o_lo[d0+3].y);
        if (grp < 3) { b0 = n0; b1 = n1; b2 = n2; b3 = n3; }
      }
      a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u;
    };

    auto accum_bm_slot_bf16 = [&](int tp_prev, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) __attribute__((always_inline)) {
      const int k_slot = tp_prev & 15;
      const uint16_t wh16 = __bfloat16_as_ushort(__float2bfloat16_rn(w_prev_hi * sv));
      const uint16_t wl16 = __bfloat16_as_ushort(__float2bfloat16_rn(w_prev_lo * sv));
      if (k_slot == (2 * tid))         { a0 = (a0 & 0xffff0000u) | uint32_t(wh16); a1 = (a1 & 0xffff0000u) | uint32_t(wl16); }
      if (k_slot == (2 * tid + 1))     { a0 = (a0 & 0x0000ffffu) | (uint32_t(wh16) << 16); a1 = (a1 & 0x0000ffffu) | (uint32_t(wl16) << 16); }
      if (k_slot == (8 + 2 * tid))     { a2 = (a2 & 0xffff0000u) | uint32_t(wh16); a3 = (a3 & 0xffff0000u) | uint32_t(wl16); }
      if (k_slot == (8 + 2 * tid + 1)) { a2 = (a2 & 0x0000ffffu) | (uint32_t(wh16) << 16); a3 = (a3 & 0x0000ffffu) | (uint32_t(wl16) << 16); }
      if (k_slot == 15 || tp_prev == T_k_full - 1 || (tp_prev == 0 && q_tile >= 2 && T_k_full > 2)) {
        flush_bm_bf16_impl(tp_prev >> 4, a0, a1, a2, a3);
      }
    };

    auto bm_accum_single_tile = [&](int tp_tile) __attribute__((always_inline)) {
      const int sb_sa = tp_tile >> 4;
      const int ks_sa = tp_tile & 15;
      const uint16_t* mp16 = reinterpret_cast<const uint16_t*>(
          reinterpret_cast<const uint2*>(mu_tilde) + (size_t(bh) * n_sb + sb_sa) * (16 * 32));
      const int k_tid = (ks_sa & 7) >> 1;
      const int k_sub = ((ks_sa >> 3) << 1) | (ks_sa & 1);
      const float2 vw_hi = make_float2(w_prev_hi * sv, w_prev_hi * sv);
      const float2 vw_lo = make_float2(w_prev_lo * sv, w_prev_lo * sv);
      #pragma unroll
      for (int dt = 0; dt < 16; ++dt) {
        int l0 = (2 * tid) * 4 + k_tid;
        int l1 = (2 * tid + 1) * 4 + k_tid;
        uint16_t h0 = __ldg(&mp16[(dt * 32 + l0) * 4 + k_sub]);
        uint16_t h1 = __ldg(&mp16[(dt * 32 + l1) * 4 + k_sub]);
        float2 mu2 = make_float2(__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&h0)),
                                 __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&h1)));
        o_hi[dt] = fma_f32x2(vw_hi, mu2, o_hi[dt]);
        o_lo[dt] = fma_f32x2(vw_lo, mu2, o_lo[dt]);
      }
    };

    if constexpr (USE_PINGPONG) {
      // ======================================================================
      // SAME-TILE 2-WARP (w, w+4) DUAL-BARRIER ZERO-BUBBLE PING-PONG FAST PATH
      //   - Partner warps (c_warp_id = p, p+4) share SM120 subpartition p.
      //   - Non-blocking dual-barrier handoff (bar_id = 2*p + 2 + role, peer = bar_id ^ 1):
      //     overlaps 100% of Softmax + Peel + Rescale + BM behind partner warp's 80/88-OMMA burst!
      //   - Pre-waits mbar_v_full + mbar_k_full + PV step-0 LDSM before mma_acquire();
      //     releases mbar_v_empty safely at QK step==2 (after all PV LDSMs & OMMAs complete).
      // ======================================================================
      const uint32_t pair_id = uint32_t(c_warp_id & 3);
      const int      role    = c_warp_id >> 2;
      const uint32_t bar_id  = (pair_id << 1) + 2u + uint32_t(role);
      uint32_t any_peel_prev_flags = 0u;
      int      k_base_prev = 0;
      uint32_t bm_a0 = 0u, bm_a1 = 0u, bm_a2 = 0u, bm_a3 = 0u;

      auto mma_acquire = [&]() __attribute__((always_inline)) { bar_sync_64(bar_id); };
      auto mma_release = [&]() __attribute__((always_inline)) { bar_arrive_64(bar_id ^ 1u); };
      auto flush_bm_bf16_pp = [&](int sb_idx) __attribute__((always_inline)) {
        flush_bm_bf16_impl(sb_idx, bm_a0, bm_a1, bm_a2, bm_a3);
      };

      auto run_pv_qk_fused = [&](uint32_t sfb_cur,
                                 uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
                                 uint32_t c4, uint32_t c5, uint32_t c6, uint32_t c7,
                                 float2 s_hi[16], float2 s_lo[16]) __attribute__((always_inline)) {
        const VStage<V_FOLD, HAS_V_MU>& vs = smem.v_stages[v_stage];
        const KStage<BIAS_MODE>& ks = smem.k_stages[k_stage];
        const uint32_t v_off_b = uint32_t(v_stage) * V_STAGE_BYTES;
        const uint32_t k_off_b = uint32_t(k_stage) * K_STAGE_BYTES;
        const uint32_t vp0 = v_fp4_s0 + v_off_b;
        const uint32_t vp1 = v_fp4_s1 + v_off_b;
        const uint32_t vsf = v_sf_s0  + v_off_b;
        const uint32_t kp0 = k_fp4_s0 + k_off_b;
        const uint32_t kp1 = k_fp4_s1 + k_off_b;
        const uint32_t ksf = k_sf_s0  + k_off_b;

        #pragma unroll
        for (int step = 0; step < PV_STEPS; ++step) {
          const int kc = (step >= NDQ) ? 1 : 0;
          const int dq = (step >= NDQ) ? (step - NDQ) : step;
          uint32_t sfb_nxt;
          uint32_t n0, n1, n2, n3, n4, n5, n6, n7;
          if (step < PV_STEPS - 1) {
            const int nxt_kc = ((step + 1) >= NDQ) ? 1 : 0;
            const int nxt_dq = ((step + 1) >= NDQ) ? (step + 1 - NDQ) : (step + 1);
            if constexpr (!V_FOLD) {
              const uint32_t off_v  = uint32_t(nxt_kc * V_KC_BYTES + nxt_dq * 1024);
              const uint32_t off_sf = uint32_t(nxt_kc * V_SF_KC_B + nxt_dq * 128);
              sfb_nxt = lds_u32_raw(vsf + off_sf);
              ldmatrix_x4_raw(n0, n1, n2, n3, vp0 + off_v);
              ldmatrix_x4_raw(n4, n5, n6, n7, vp1 + off_v);
            } else {
              const int rg0 = nxt_dq * 8 + ldm_rgrp_off;
              const int rg1 = rg0 + 4;
              sfb_nxt = vs.v_sf[nxt_kc][nxt_dq * 32 + sf_off];
              ldmatrix_x4(n0, n1, n2, n3, &vs.v_fp4[nxt_kc][rg0][ldm_sub2_half ^ (rg0 & 7)][0]);
              ldmatrix_x4(n4, n5, n6, n7, &vs.v_fp4[nxt_kc][rg1][ldm_sub2_half ^ (rg1 & 7)][0]);
            }
          } else {
            if constexpr (!V_FOLD) {
              sfb_nxt = lds_u32_raw(ksf);
              ldmatrix_x4_raw(n0, n1, n2, n3, kp0);
              ldmatrix_x4_raw(n4, n5, n6, n7, kp1);
            } else {
              const int rg0 = ldm_rgrp_off;
              const int rg1 = 4 + ldm_rgrp_off;
              sfb_nxt = ks.k_sf[0][sf_off];
              ldmatrix_x4(n0, n1, n2, n3, &ks.k_fp4[0][rg0][ldm_sub2_half ^ (rg0 & 7)][0]);
              ldmatrix_x4(n4, n5, n6, n7, &ks.k_fp4[0][rg1][ldm_sub2_half ^ (rg1 & 7)][0]);
            }
          }
          mma_nvfp4_4x<false>(&o_hi[dq*4], &o_lo[dq*4],
                              p_prev_a[kc][0], p_prev_a[kc][1], p_prev_a[kc][2], p_prev_a[kc][3],
                              c0, c1, c2, c3, c4, c5, c6, c7, p_prev_sfa[kc], sfb_cur);
          sfb_cur = sfb_nxt;
          c0 = n0; c1 = n1; c2 = n2; c3 = n3;
          c4 = n4; c5 = n5; c6 = n6; c7 = n7;
        }

        #pragma unroll
        for (int step = 0; step < 12; ++step) {
          const int kc = step >> 2;
          const int nq = step & 3;
          uint32_t sfb_nxt;
          uint32_t n0, n1, n2, n3, n4, n5, n6, n7;
          if (step < 11) {
            const int nxt_kc = (step + 1) >> 2;
            const int nxt_nq = (step + 1) & 3;
            if constexpr (!V_FOLD) {
              const uint32_t off_k  = uint32_t(nxt_kc * 4096 + nxt_nq * 1024);
              const uint32_t off_sf = uint32_t(nxt_kc * 512 + nxt_nq * 128);
              sfb_nxt = lds_u32_raw(ksf + off_sf);
              ldmatrix_x4_raw(n0, n1, n2, n3, kp0 + off_k);
              ldmatrix_x4_raw(n4, n5, n6, n7, kp1 + off_k);
            } else {
              const int rg0 = nxt_nq * 8 + ldm_rgrp_off;
              const int rg1 = rg0 + 4;
              sfb_nxt = ks.k_sf[nxt_kc][nxt_nq * 32 + sf_off];
              ldmatrix_x4(n0, n1, n2, n3, &ks.k_fp4[nxt_kc][rg0][ldm_sub2_half ^ (rg0 & 7)][0]);
              ldmatrix_x4(n4, n5, n6, n7, &ks.k_fp4[nxt_kc][rg1][ldm_sub2_half ^ (rg1 & 7)][0]);
            }
          }
          if (kc == 0) {
            mma_nvfp4_4x<true>(&s_hi[nq*4], &s_lo[nq*4],
                               q_a[kc][0], q_a[kc][1], q_a[kc][2], q_a[kc][3],
                               c0, c1, c2, c3, c4, c5, c6, c7, q_sfa[kc], sfb_cur);
          } else {
            mma_nvfp4_4x<false>(&s_hi[nq*4], &s_lo[nq*4],
                                q_a[kc][0], q_a[kc][1], q_a[kc][2], q_a[kc][3],
                                c0, c1, c2, c3, c4, c5, c6, c7, q_sfa[kc], sfb_cur);
          }
          if (step == 2) {
            if (lane == 0) mbarrier_arrive(&smem.mbar_v_empty[v_stage]);
            if (++v_stage == kVStages) { v_stage = 0; v_phase ^= 1; }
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
      };

      auto run_qk_pure = [&](float2 s_hi[16], float2 s_lo[16]) __attribute__((always_inline)) {
        const KStage<BIAS_MODE>& ks = smem.k_stages[k_stage];
        uint32_t sfb_cur = ks.k_sf[0][sf_off];
        uint32_t c0, c1, c2, c3, c4, c5, c6, c7;
        {
          int rg0 = ldm_rgrp_off;
          int rg1 = 4 + ldm_rgrp_off;
          ldmatrix_x4(c0, c1, c2, c3, &ks.k_fp4[0][rg0][ldm_sub2_half ^ (rg0 & 7)][0]);
          ldmatrix_x4(c4, c5, c6, c7, &ks.k_fp4[0][rg1][ldm_sub2_half ^ (rg1 & 7)][0]);
        }
        #pragma unroll
        for (int step = 0; step < 12; ++step) {
          const int kc = step >> 2;
          const int nq = step & 3;
          uint32_t sfb_nxt;
          uint32_t n0, n1, n2, n3, n4, n5, n6, n7;
          if (step < 11) {
            const int nxt_kc = (step + 1) >> 2;
            const int nxt_nq = (step + 1) & 3;
            const int rg0 = nxt_nq * 8 + ldm_rgrp_off;
            const int rg1 = rg0 + 4;
            sfb_nxt = ks.k_sf[nxt_kc][nxt_nq * 32 + sf_off];
            ldmatrix_x4(n0, n1, n2, n3, &ks.k_fp4[nxt_kc][rg0][ldm_sub2_half ^ (rg0 & 7)][0]);
            ldmatrix_x4(n4, n5, n6, n7, &ks.k_fp4[nxt_kc][rg1][ldm_sub2_half ^ (rg1 & 7)][0]);
          }
          if (kc == 0) {
            mma_nvfp4_4x<true>(&s_hi[nq*4], &s_lo[nq*4],
                               q_a[kc][0], q_a[kc][1], q_a[kc][2], q_a[kc][3],
                               c0, c1, c2, c3, c4, c5, c6, c7, q_sfa[kc], sfb_cur);
          } else {
            mma_nvfp4_4x<false>(&s_hi[nq*4], &s_lo[nq*4],
                                q_a[kc][0], q_a[kc][1], q_a[kc][2], q_a[kc][3],
                                c0, c1, c2, c3, c4, c5, c6, c7, q_sfa[kc], sfb_cur);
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
      };

      auto run_pv_pure = [&]() __attribute__((always_inline)) {
        const VStage<V_FOLD, HAS_V_MU>& vs = smem.v_stages[v_stage];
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
          mma_nvfp4_4x<false>(&o_hi[dq*4], &o_lo[dq*4],
                              p_prev_a[kc][0], p_prev_a[kc][1], p_prev_a[kc][2], p_prev_a[kc][3],
                              c0, c1, c2, c3, c4, c5, c6, c7, p_prev_sfa[kc], sfb_cur);
          if (step < PV_STEPS - 1) {
            sfb_cur = sfb_nxt;
            c0 = n0; c1 = n1; c2 = n2; c3 = n3;
            c4 = n4; c5 = n5; c6 = n6; c7 = n7;
          }
        }
        __syncwarp();
        if (lane == 0) mbarrier_arrive(&smem.mbar_v_empty[v_stage]);
        if (++v_stage == kVStages) { v_stage = 0; v_phase ^= 1; }
      };

      auto run_peel_mask_pp = [&](float2 s_hi[16], float2 s_lo[16],
                                  float gmax_hi[4], float gmax_lo[4],
                                  float mt_hi, float mt_lo,
                                  bool peel_hi, bool peel_lo,
                                  uint32_t& peel_packed_out,
                                  uint32_t& any_peel_flags_out) __attribute__((always_inline)) {
        uint32_t packed = 0u;
        uint32_t flags = 0u;
        const int c_base = 2 * tid;
        auto mask_half = [&](float2 s[16], float gmax[4], float mt, bool peel,
                             uint32_t flag_bit, int pack_shift) __attribute__((always_inline)) {
          if (!__any_sync(0xffffffff, peel)) return;
          flags |= flag_bit;
          int win_nq = (gmax[0] == mt) ? 0 : (gmax[1] == mt) ? 1 : (gmax[2] == mt) ? 2 : (gmax[3] == mt) ? 3 : 4;
          win_nq = min(win_nq, __shfl_xor_sync(0xffffffff, win_nq, 2));
          int p_nq = win_nq & 3;
          float2 a0 = (p_nq == 0) ? s[0] : (p_nq == 1) ? s[4] : (p_nq == 2) ? s[8]  : s[12];
          float2 a1 = (p_nq == 0) ? s[1] : (p_nq == 1) ? s[5] : (p_nq == 2) ? s[9]  : s[13];
          float2 a2 = (p_nq == 0) ? s[2] : (p_nq == 1) ? s[6] : (p_nq == 2) ? s[10] : s[14];
          float2 a3 = (p_nq == 0) ? s[3] : (p_nq == 1) ? s[7] : (p_nq == 2) ? s[11] : s[15];
          int cand = 32;
          cand = (a3.y == mt) ? (24 + c_base + 1) : cand;
          cand = (a3.x == mt) ? (24 + c_base)     : cand;
          cand = (a2.y == mt) ? (16 + c_base + 1) : cand;
          cand = (a2.x == mt) ? (16 + c_base)     : cand;
          cand = (a1.y == mt) ? (8  + c_base + 1) : cand;
          cand = (a1.x == mt) ? (8  + c_base)     : cand;
          cand = (a0.y == mt) ? (c_base + 1)      : cand;
          cand = (a0.x == mt) ? (c_base)          : cand;
          cand = min(cand, __shfl_xor_sync(0xffffffff, cand, 1));
          cand = min(cand, __shfl_xor_sync(0xffffffff, cand, 2));
          int j_in = cand & 31;
          int j_idx = (p_nq << 5) | j_in;
          if (peel) packed |= (uint32_t(j_idx) | 0x80u) << pack_shift;
          const bool lane_owns = peel && (((j_in & 7) >> 1) == tid);
          const int local_slot = lane_owns ? (((j_in >> 3) << 1) | (j_in & 1)) : -1;
          a0.x = (local_slot == 0) ? -1e30f : a0.x;
          a0.y = (local_slot == 1) ? -1e30f : a0.y;
          a1.x = (local_slot == 2) ? -1e30f : a1.x;
          a1.y = (local_slot == 3) ? -1e30f : a1.y;
          a2.x = (local_slot == 4) ? -1e30f : a2.x;
          a2.y = (local_slot == 5) ? -1e30f : a2.y;
          a3.x = (local_slot == 6) ? -1e30f : a3.x;
          a3.y = (local_slot == 7) ? -1e30f : a3.y;
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            const bool mq = lane_owns && (p_nq == q);
            s[q*4+0].x = mq ? a0.x : s[q*4+0].x; s[q*4+0].y = mq ? a0.y : s[q*4+0].y;
            s[q*4+1].x = mq ? a1.x : s[q*4+1].x; s[q*4+1].y = mq ? a1.y : s[q*4+1].y;
            s[q*4+2].x = mq ? a2.x : s[q*4+2].x; s[q*4+2].y = mq ? a2.y : s[q*4+2].y;
            s[q*4+3].x = mq ? a3.x : s[q*4+3].x; s[q*4+3].y = mq ? a3.y : s[q*4+3].y;
          }
          float m_new = fmaxf(fmaxf(fmaxf(a0.x, a0.y), fmaxf(a1.x, a1.y)),
                              fmaxf(fmaxf(a2.x, a2.y), fmaxf(a3.x, a3.y)));
          m_new = fmaxf(m_new, __shfl_xor_sync(0xffffffff, m_new, 1));
          if (m_new <= -1e29f) m_new = mt;
          if (peel) {
            gmax[0] = (p_nq == 0) ? m_new : gmax[0];
            gmax[1] = (p_nq == 1) ? m_new : gmax[1];
            gmax[2] = (p_nq == 2) ? m_new : gmax[2];
            gmax[3] = (p_nq == 3) ? m_new : gmax[3];
          }
        };
        mask_half(s_hi, gmax_hi, mt_hi, peel_hi, 1u, 0);
        mask_half(s_lo, gmax_lo, mt_lo, peel_lo, 2u, 8);
        peel_packed_out = packed;
        any_peel_flags_out = flags;
      };

      auto run_softmax_quant_pp = [&](float2 s_hi[16], float2 s_lo[16],
                                      const float gmax_hi[4], const float gmax_lo[4]) __attribute__((always_inline)) {
        const float m_run_h_l2 = fmaf(m_run_hi, qk_scale_log2, -LOG2_ANCHOR);
        const float m_run_l_l2 = fmaf(m_run_lo, qk_scale_log2, -LOG2_ANCHOR);
        float sf_h_arr[4], sf_l_arr[4];
        uint16_t sf_xy[4];
        #pragma unroll
        for (int nq = 0; nq < 4; ++nq) {
          sf_h_arr[nq] = ptx_exp2(fmaf(gmax_hi[nq], qk_scale_log2, -m_run_h_l2));
          sf_l_arr[nq] = ptx_exp2(fmaf(gmax_lo[nq], qk_scale_log2, -m_run_l_l2));
        }
        #pragma unroll
        for (int nq = 0; nq < 4; ++nq) {
          sf_xy[nq] = cvt_f32x2_to_ue4m3x2_nonneg(sf_h_arr[nq], sf_l_arr[nq]);
        }
        if constexpr (!V_FOLD) {
          uint32_t loc0   = __byte_perm(uint32_t(sf_xy[0]), uint32_t(sf_xy[1]), sf_perm);
          uint32_t loc1   = __byte_perm(uint32_t(sf_xy[2]), uint32_t(sf_xy[3]), sf_perm);
          uint32_t loc01  = __byte_perm(loc0, loc1, 0x5410u);
          uint32_t peer01 = __shfl_xor_sync(0xffffffff, loc01, 2);
          p_prev_sfa[0]   = __byte_perm(loc01, peer01, 0x5140u);
          p_prev_sfa[1]   = __byte_perm(loc01, peer01, 0x7362u);
        } else {
          uint32_t loc0 = ((tid & 1) == 0)
              ? (uint32_t(sf_xy[0] & 0xffu) | (uint32_t(sf_xy[1] & 0xffu) << 8))
              : (uint32_t(sf_xy[0] >> 8)    | (uint32_t(sf_xy[1] >> 8)    << 8));
          uint32_t loc1 = ((tid & 1) == 0)
              ? (uint32_t(sf_xy[2] & 0xffu) | (uint32_t(sf_xy[3] & 0xffu) << 8))
              : (uint32_t(sf_xy[2] >> 8)    | (uint32_t(sf_xy[3] >> 8)    << 8));
          uint32_t loc01  = loc0 | (loc1 << 16);
          uint32_t peer01 = __shfl_xor_sync(0xffffffff, loc01, 2);
          p_prev_sfa[0] = __byte_perm(loc01, peer01, 0x5140u);
          p_prev_sfa[1] = __byte_perm(loc01, peer01, 0x7362u);
        }
        float w_h = 0.0f, w_l = 0.0f;
        #pragma unroll
        for (int nq = 0; nq < 4; ++nq) {
          const float bias_h = fmaf(-gmax_hi[nq], qk_scale_log2, LOG2_6);
          const float bias_l = fmaf(-gmax_lo[nq], qk_scale_log2, LOG2_6);
          float ph[8], pl[8];
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            int nt = nq * 4 + q;
            ph[2*q+0] = ptx_exp2(fmaf(s_hi[nt].x, qk_scale_log2, bias_h));
            ph[2*q+1] = ptx_exp2(fmaf(s_hi[nt].y, qk_scale_log2, bias_h));
            pl[2*q+0] = ptx_exp2(fmaf(s_lo[nt].x, qk_scale_log2, bias_l));
            pl[2*q+1] = ptx_exp2(fmaf(s_lo[nt].y, qk_scale_log2, bias_l));
          }
          float sh = ((ph[0] + ph[1]) + (ph[2] + ph[3])) + ((ph[4] + ph[5]) + (ph[6] + ph[7]));
          float sl = ((pl[0] + pl[1]) + (pl[2] + pl[3])) + ((pl[4] + pl[5]) + (pl[6] + pl[7]));
          w_h = fmaf(sf_h_arr[nq], sh, w_h);
          w_l = fmaf(sf_l_arr[nq], sl, w_l);
          int kc = nq >> 1, slot = (nq & 1) * 2;
          p_prev_a[kc][slot + 0] = cvt_f32x8_to_e2m1x8(ph[0], ph[1], ph[2], ph[3], ph[4], ph[5], ph[6], ph[7]);
          p_prev_a[kc][slot + 1] = cvt_f32x8_to_e2m1x8(pl[0], pl[1], pl[2], pl[3], pl[4], pl[5], pl[6], pl[7]);
        }
        w_prev_hi = quad_reduce_sum(w_h);
        w_prev_lo = quad_reduce_sum(w_l);
        l_run_hi += w_prev_hi;
        l_run_lo += w_prev_lo;
      };

      auto compute_row_max_pp = [&](auto mask_tail_tag, float2 s_hi[16], float2 s_lo[16],
                                    float gmax_hi[4], float gmax_lo[4],
                                    float& mt_hi, float& mt_lo) __attribute__((always_inline)) {
        if constexpr (decltype(mask_tail_tag)::value) {
          const int n_tail = N_k_valid - (T_k - 1) * 128;
          #pragma unroll
          for (int nt = 0; nt < 16; ++nt) {
            int col0 = nt * 8 + 2 * tid;
            if (col0 >= n_tail)     { s_hi[nt].x = -1e30f; s_lo[nt].x = -1e30f; }
            if (col0 + 1 >= n_tail) { s_hi[nt].y = -1e30f; s_lo[nt].y = -1e30f; }
          }
        }
        if constexpr (V_FOLD) {
          float lh[4], ll[4];
          #pragma unroll
          for (int nq = 0; nq < 4; ++nq) {
            lh[nq] = fmaxf(fmaxf(fmaxf(s_hi[nq*4+0].x, s_hi[nq*4+0].y),
                                 fmaxf(s_hi[nq*4+1].x, s_hi[nq*4+1].y)),
                           fmaxf(fmaxf(s_hi[nq*4+2].x, s_hi[nq*4+2].y),
                                 fmaxf(s_hi[nq*4+3].x, s_hi[nq*4+3].y)));
            ll[nq] = fmaxf(fmaxf(fmaxf(s_lo[nq*4+0].x, s_lo[nq*4+0].y),
                                 fmaxf(s_lo[nq*4+1].x, s_lo[nq*4+1].y)),
                           fmaxf(fmaxf(s_lo[nq*4+2].x, s_lo[nq*4+2].y),
                                 fmaxf(s_lo[nq*4+3].x, s_lo[nq*4+3].y)));
          }
          float rh = fmaxf(fmaxf(lh[0], lh[1]), fmaxf(lh[2], lh[3]));
          float rl = fmaxf(fmaxf(ll[0], ll[1]), fmaxf(ll[2], ll[3]));
          rh = fmaxf(rh, __shfl_xor_sync(0xffffffff, rh, 2));
          rl = fmaxf(rl, __shfl_xor_sync(0xffffffff, rl, 2));
          #pragma unroll
          for (int nq = 0; nq < 4; ++nq) {
            gmax_hi[nq] = fmaxf(lh[nq], __shfl_xor_sync(0xffffffff, lh[nq], 1));
            gmax_lo[nq] = fmaxf(ll[nq], __shfl_xor_sync(0xffffffff, ll[nq], 1));
          }
          mt_hi = fmaxf(rh, __shfl_xor_sync(0xffffffff, rh, 1));
          mt_lo = fmaxf(rl, __shfl_xor_sync(0xffffffff, rl, 1));
        } else {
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
        }
        if constexpr (decltype(mask_tail_tag)::value) {
          #pragma unroll
          for (int nq = 0; nq < 4; ++nq) {
            if (gmax_hi[nq] <= -1e29f) gmax_hi[nq] = mt_hi;
            if (gmax_lo[nq] <= -1e29f) gmax_lo[nq] = mt_lo;
          }
        }
      };

      // ---- PROLOGUE: Tile t = c_t_beg ----
      mbarrier_wait(&smem.mbar_k_full[k_stage], k_phase);
      if (role == 1 || loop_i != c_loop_start) mma_acquire();

      {
        float2 s_hi[16], s_lo[16];
        run_qk_pure(s_hi, s_lo);
        mma_release();

        float gmax_hi[4], gmax_lo[4];
        float mt_hi, mt_lo;
        if (!SPLITK && T_k == 1 && N_k_valid < 128) {
          compute_row_max_pp(std::true_type{}, s_hi, s_lo, gmax_hi, gmax_lo, mt_hi, mt_lo);
        } else {
          compute_row_max_pp(std::false_type{}, s_hi, s_lo, gmax_hi, gmax_lo, mt_hi, mt_lo);
        }
        const bool peel0_hi = PEEL_ENABLED && (mt_hi > m_run_hi);
        const bool peel0_lo = PEEL_ENABLED && (mt_lo > m_run_lo);
        m_run_hi = mt_hi;
        m_run_lo = mt_lo;
        if constexpr (PEEL_ENABLED) {
          if (__builtin_expect(__any_sync(0xffffffff, peel0_hi | peel0_lo), 0)) {
            run_peel_mask_pp(s_hi, s_lo, gmax_hi, gmax_lo, mt_hi, mt_lo,
                             peel0_hi, peel0_lo, peel_prev_packed, any_peel_prev_flags);
            k_base_prev = phys_k_tile<BIAS_MODE>(c_t_beg, q_tile, T_k_full) * 128;
            if ((any_peel_prev_flags & 1u) && (peel_prev_packed & 0x0080u)) l_run_hi += P_PEAK_D0;
            if ((any_peel_prev_flags & 2u) && (peel_prev_packed & 0x8000u)) l_run_lo += P_PEAK_D0;
            prefetch_peel_v(k_base_prev, peel_prev_packed, any_peel_prev_flags);
          }
        }
        run_softmax_quant_pp(s_hi, s_lo, gmax_hi, gmax_lo);
      }

      if constexpr (!SPLITK) {
        if (tile_idx == int(blockIdx.x)) {
          pdl_wait();
        }
      }
      sv = ld_global_ordered_f32(&s_v_glob[bh]);

      auto rescale_half_pp = [&](auto scale_bm_tag, float& m_run, float& l_run, float mt,
                                 float2 o_acc[OD], uint32_t& bm_lo, uint32_t& bm_hi) __attribute__((always_inline)) {
        float alpha = ptx_exp2((m_run - mt) * qk_scale_log2);
        m_run = mt;
        if constexpr (PEEL_ENABLED) l_run = fmaf(l_run, alpha, P_PEAK_D0);
        else                        l_run *= alpha;
        float2 va = make_float2(alpha, alpha);
        #pragma unroll
        for (int dt = 0; dt < OD; ++dt) o_acc[dt] = mul_f32x2(o_acc[dt], va);
        if constexpr (decltype(scale_bm_tag)::value) {
          __nv_bfloat162 a2 = __float2bfloat162_rn(alpha);
          __nv_bfloat162 h0 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&bm_lo), a2);
          __nv_bfloat162 h1 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&bm_hi), a2);
          bm_lo = *reinterpret_cast<uint32_t*>(&h0);
          bm_hi = *reinterpret_cast<uint32_t*>(&h1);
        }
      };

      // ---- HOT MAINLOOP (t = c_t_beg + 1 .. c_t_end_full - 1) ----
      const bool need_flush0 = (q_tile >= 2 && T_k_full > 2);
      const int  diag_start  = (q_tile < T_k_full) ? q_tile : (T_k_full - 1);
      const int  tp_after0   = (diag_start <= 1) ? 1 : diag_start;
      int tp_prev_inc = phys_k_tile<BIAS_MODE>(c_t_beg, q_tile, T_k_full);

      #pragma unroll 1
      for (int t = c_t_beg + 1; t < c_t_end_full; ++t) {
        if constexpr (V_FOLD) {
          mbarrier_wait_2(&smem.mbar_v_full[v_stage], v_phase, &smem.mbar_k_full[k_stage], k_phase);
        } else {
          mbarrier_wait(&smem.mbar_v_full[v_stage], v_phase);
          mbarrier_wait(&smem.mbar_k_full[k_stage], k_phase);
        }
        uint32_t pv_sfb0;
        uint32_t pv_c0, pv_c1, pv_c2, pv_c3, pv_c4, pv_c5, pv_c6, pv_c7;
        if constexpr (!V_FOLD) {
          const uint32_t v_off_b = uint32_t(v_stage) * V_STAGE_BYTES;
          pv_sfb0 = lds_u32_raw(v_sf_s0 + v_off_b);
          ldmatrix_x4_raw(pv_c0, pv_c1, pv_c2, pv_c3, v_fp4_s0 + v_off_b);
          ldmatrix_x4_raw(pv_c4, pv_c5, pv_c6, pv_c7, v_fp4_s1 + v_off_b);
        } else {
          const VStage<V_FOLD, HAS_V_MU>& vs0 = smem.v_stages[v_stage];
          pv_sfb0 = vs0.v_sf[0][sf_off];
          int rg0 = ldm_rgrp_off;
          int rg1 = 4 + ldm_rgrp_off;
          ldmatrix_x4(pv_c0, pv_c1, pv_c2, pv_c3, &vs0.v_fp4[0][rg0][ldm_sub2_half ^ (rg0 & 7)][0]);
          ldmatrix_x4(pv_c4, pv_c5, pv_c6, pv_c7, &vs0.v_fp4[0][rg1][ldm_sub2_half ^ (rg1 & 7)][0]);
        }

        mma_acquire();

        float2 s_hi[16], s_lo[16];
        run_pv_qk_fused(pv_sfb0, pv_c0, pv_c1, pv_c2, pv_c3, pv_c4, pv_c5, pv_c6, pv_c7, s_hi, s_lo);

        mma_release();

        // PHASE B: BM(t-1) + PEEL(t-1) + MAX + RESCALE + SOFTMAX(t)
        if constexpr (!V_FOLD) {
          const int tp_prev = tp_prev_inc;
          tp_prev_inc = (tp_prev == 0) ? tp_after0 : ((tp_prev + 1 == T_k_full) ? 1 : (tp_prev + 1));
          const int k_slot = tp_prev & 15;
          if (((k_slot >> 1) & 3) == tid) {
            const uint32_t wh16 = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(w_prev_hi * sv)));
            const uint32_t wl16 = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(w_prev_lo * sv)));
            const uint32_t sel  = (k_slot & 1) ? 0x5410u : 0x3254u;
            if ((k_slot & 8) == 0) {
              bm_a0 = __byte_perm(bm_a0, wh16, sel);
              bm_a1 = __byte_perm(bm_a1, wl16, sel);
            } else {
              bm_a2 = __byte_perm(bm_a2, wh16, sel);
              bm_a3 = __byte_perm(bm_a3, wl16, sel);
            }
          }
          const bool do_flush = (k_slot == 15 || tp_prev == T_k_full - 1 || (tp_prev == 0 && need_flush0));
          if constexpr (PEEL_ENABLED) {
            if (__builtin_expect(do_flush || (any_peel_prev_flags != 0u), 0)) {
              if (do_flush) flush_bm_bf16_pp(tp_prev >> 4);
              if (any_peel_prev_flags != 0u) apply_bf16_peel_d0(k_base_prev, peel_prev_packed, any_peel_prev_flags);
            }
          } else {
            if (__builtin_expect(do_flush, 0)) {
              flush_bm_bf16_pp(tp_prev >> 4);
            }
          }
        } else {
          accum_bm_slot_bf16(phys_k_tile<BIAS_MODE>(t - 1, q_tile, T_k_full), bm_a0, bm_a1, bm_a2, bm_a3);
          if constexpr (PEEL_ENABLED) {
            if (__builtin_expect(any_peel_prev_flags != 0u, 0)) {
              apply_bf16_peel_d0(k_base_prev, peel_prev_packed, any_peel_prev_flags);
            }
          }
        }

        float gmax_hi[4], gmax_lo[4];
        float mt_hi, mt_lo;
        compute_row_max_pp(std::false_type{}, s_hi, s_lo, gmax_hi, gmax_lo, mt_hi, mt_lo);

        const bool rescale_hi  = (mt_hi > m_run_hi + lazy_tau);
        const bool rescale_lo  = (mt_lo > m_run_lo + lazy_tau);
        const bool any_rescale = __any_sync(0xffffffff, rescale_hi | rescale_lo);
        peel_prev_packed = 0u;
        any_peel_prev_flags = 0u;

        if (__builtin_expect(any_rescale, 0)) {
          if (rescale_hi) rescale_half_pp(std::true_type{}, m_run_hi, l_run_hi, mt_hi, o_hi, bm_a0, bm_a2);
          if (rescale_lo) rescale_half_pp(std::true_type{}, m_run_lo, l_run_lo, mt_lo, o_lo, bm_a1, bm_a3);
          if constexpr (PEEL_ENABLED) {
            run_peel_mask_pp(s_hi, s_lo, gmax_hi, gmax_lo, mt_hi, mt_lo,
                             rescale_hi, rescale_lo, peel_prev_packed, any_peel_prev_flags);
            k_base_prev = phys_k_tile<BIAS_MODE>(t, q_tile, T_k_full) * 128;
            prefetch_peel_v(k_base_prev, peel_prev_packed, any_peel_prev_flags);
          }
        }

        run_softmax_quant_pp(s_hi, s_lo, gmax_hi, gmax_lo);
      }

      if (SPLITK || T_k_full >= 2) {
        int tp_last = phys_k_tile<BIAS_MODE>(c_t_end_full - 2, q_tile, T_k_full);
        if ((tp_last & 15) != 15 && tp_last != T_k_full - 1 && !(tp_last == 0 && q_tile >= 2 && T_k_full > 2)) {
          flush_bm_bf16_pp(tp_last >> 4);
        }
      }

      // ---- COLD PARTIAL LAST TILE ----
      const bool has_partial_last_pp = SPLITK
          ? ((int(blockIdx.x) % num_splits == num_splits - 1) && (T_k_full < T_k))
          : (T_k > 1 && T_k_full < T_k);
      if (has_partial_last_pp) {
        if constexpr (V_FOLD) {
          mbarrier_wait_2(&smem.mbar_v_full[v_stage], v_phase, &smem.mbar_k_full[k_stage], k_phase);
        } else {
          mbarrier_wait(&smem.mbar_v_full[v_stage], v_phase);
          mbarrier_wait(&smem.mbar_k_full[k_stage], k_phase);
        }
        const VStage<V_FOLD, HAS_V_MU>& vs0 = smem.v_stages[v_stage];
        uint32_t pv_sfb0 = vs0.v_sf[0][sf_off];
        uint32_t pv_c0, pv_c1, pv_c2, pv_c3, pv_c4, pv_c5, pv_c6, pv_c7;
        {
          int rg0 = ldm_rgrp_off;
          int rg1 = 4 + ldm_rgrp_off;
          ldmatrix_x4(pv_c0, pv_c1, pv_c2, pv_c3, &vs0.v_fp4[0][rg0][ldm_sub2_half ^ (rg0 & 7)][0]);
          ldmatrix_x4(pv_c4, pv_c5, pv_c6, pv_c7, &vs0.v_fp4[0][rg1][ldm_sub2_half ^ (rg1 & 7)][0]);
        }
        mma_acquire();
        float2 s_hi[16], s_lo[16];
        run_pv_qk_fused(pv_sfb0, pv_c0, pv_c1, pv_c2, pv_c3, pv_c4, pv_c5, pv_c6, pv_c7, s_hi, s_lo);
        mma_release();

        bm_accum_single_tile(phys_k_tile<BIAS_MODE>(T_k - 2, q_tile, T_k_full));
        if constexpr (PEEL_ENABLED) {
          if (__builtin_expect(any_peel_prev_flags != 0u, 0)) {
            apply_bf16_peel_d0(k_base_prev, peel_prev_packed, any_peel_prev_flags);
          }
        }
        float gmax_hi[4], gmax_lo[4];
        float mt_hi, mt_lo;
        compute_row_max_pp(std::true_type{}, s_hi, s_lo, gmax_hi, gmax_lo, mt_hi, mt_lo);
        const bool rescale_hi = (mt_hi > m_run_hi + lazy_tau);
        const bool rescale_lo = (mt_lo > m_run_lo + lazy_tau);
        peel_prev_packed = 0u;
        any_peel_prev_flags = 0u;
        if (__any_sync(0xffffffff, rescale_hi | rescale_lo)) {
          if (rescale_hi) rescale_half_pp(std::false_type{}, m_run_hi, l_run_hi, mt_hi, o_hi, bm_a0, bm_a2);
          if (rescale_lo) rescale_half_pp(std::false_type{}, m_run_lo, l_run_lo, mt_lo, o_lo, bm_a1, bm_a3);
          if constexpr (PEEL_ENABLED) {
            run_peel_mask_pp(s_hi, s_lo, gmax_hi, gmax_lo, mt_hi, mt_lo,
                             rescale_hi, rescale_lo, peel_prev_packed, any_peel_prev_flags);
            k_base_prev = phys_k_tile<BIAS_MODE>(T_k - 1, q_tile, T_k_full) * 128;
          }
        }
        run_softmax_quant_pp(s_hi, s_lo, gmax_hi, gmax_lo);
      }

      // ---- DRAIN FINAL PV(final_t) + BlockMean(final_t) + Peel(final_t) ----
      const int final_t_pp = SPLITK ? (has_partial_last_pp ? (T_k - 1) : (c_t_end_full - 1)) : (T_k - 1);
      mbarrier_wait(&smem.mbar_v_full[v_stage], v_phase);
      mma_acquire();
      run_pv_pure();
      if (role == 0 || (loop_i + c_loop_step < c_loop_end)) mma_release();

      bm_accum_single_tile(phys_k_tile<BIAS_MODE>(final_t_pp, q_tile, T_k_full));
      if constexpr (PEEL_ENABLED) {
        if (__builtin_expect(any_peel_prev_flags != 0u, 0)) {
          apply_bf16_peel_d0(k_base_prev, peel_prev_packed, any_peel_prev_flags);
        }
      }
    } else {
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
        constexpr bool PEEL_OVL  = !LAZY_RESCALE && decltype(peel_ovl_tag)::value && PEEL_ENABLED && BF16_PEEL_READ && !USE_4OVER6_P;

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

          if constexpr (BIAS_MODE != 0) {
            const bool do_preload = V_FOLD ? (step == 0 || step == 5 || step == 6) : (step < 3);
            if (do_preload) {
              const int p_nq = V_FOLD ? ((step == 0) ? 1 : (step == 5) ? 2 : 3) : (step + 1);
              #pragma unroll
              for (int q = 0; q < 4; ++q) {
                int nt = p_nq * 4 + q;
                float2 dsq2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ks.dsq[nt * 8 + 2 * tid]));
                if constexpr (BIAS_MODE == 1) {
                  float2 b2 = make_float2(dsq2.x * qk_inv_glob, dsq2.y * qk_inv_glob);
                  s_hi[nt] = b2;
                  s_lo[nt] = b2;
                } else {
                  s_hi[nt] = make_float2(fmaf(dsq2.x, qk_inv_glob, dsk0), fmaf(dsq2.y, qk_inv_glob, dsk0));
                  s_lo[nt] = make_float2(fmaf(dsq2.x, qk_inv_glob, dsk1), fmaf(dsq2.y, qk_inv_glob, dsk1));
                }
              }
            }
          }

          if (BIAS_MODE == 0 && kc == 0) {
            mma_nvfp4_4x<true>(&s_hi[nq*4], &s_lo[nq*4],
                               q_a[kc][0], q_a[kc][1], q_a[kc][2], q_a[kc][3],
                               c0, c1, c2, c3, c4, c5, c6, c7, q_sfa[kc], sfb_cur);
          } else {
            mma_nvfp4_4x<false>(&s_hi[nq*4], &s_lo[nq*4],
                                q_a[kc][0], q_a[kc][1], q_a[kc][2], q_a[kc][3],
                                c0, c1, c2, c3, c4, c5, c6, c7, q_sfa[kc], sfb_cur);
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
          if constexpr (V_FOLD) {
            float lh[4], ll[4];
            #pragma unroll
            for (int nq = 0; nq < 4; ++nq) {
              lh[nq] = fmaxf(fmaxf(fmaxf(s_hi[nq*4+0].x, s_hi[nq*4+0].y),
                                   fmaxf(s_hi[nq*4+1].x, s_hi[nq*4+1].y)),
                             fmaxf(fmaxf(s_hi[nq*4+2].x, s_hi[nq*4+2].y),
                                   fmaxf(s_hi[nq*4+3].x, s_hi[nq*4+3].y)));
              ll[nq] = fmaxf(fmaxf(fmaxf(s_lo[nq*4+0].x, s_lo[nq*4+0].y),
                                   fmaxf(s_lo[nq*4+1].x, s_lo[nq*4+1].y)),
                             fmaxf(fmaxf(s_lo[nq*4+2].x, s_lo[nq*4+2].y),
                                   fmaxf(s_lo[nq*4+3].x, s_lo[nq*4+3].y)));
            }
            float rh = fmaxf(fmaxf(lh[0], lh[1]), fmaxf(lh[2], lh[3]));
            float rl = fmaxf(fmaxf(ll[0], ll[1]), fmaxf(ll[2], ll[3]));
            rh = fmaxf(rh, __shfl_xor_sync(0xffffffff, rh, 2));
            rl = fmaxf(rl, __shfl_xor_sync(0xffffffff, rl, 2));
            #pragma unroll
            for (int nq = 0; nq < 4; ++nq) {
              gmax_hi[nq] = fmaxf(lh[nq], __shfl_xor_sync(0xffffffff, lh[nq], 1));
              gmax_lo[nq] = fmaxf(ll[nq], __shfl_xor_sync(0xffffffff, ll[nq], 1));
            }
            mt_hi = fmaxf(rh, __shfl_xor_sync(0xffffffff, rh, 1));
            mt_lo = fmaxf(rl, __shfl_xor_sync(0xffffffff, rl, 1));
          } else {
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
          }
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
        auto mask_lazy_half = [&](float2 s[16], float gmax[4], float mt, float m_run,
                                  bool peel, bool is_new_max, uint32_t flag_bit, int pack_shift,
                                  float& p_peak_out, uint32_t& p0_out, float& sum0_out,
                                  uint32_t& p1_out, float& sum1_out) __attribute__((always_inline)) {
          if (!__any_sync(0xffffffff, peel)) return;
          flags |= flag_bit;
          int win_nq = (gmax[0] == mt) ? 0 : (gmax[1] == mt) ? 1 : (gmax[2] == mt) ? 2 : (gmax[3] == mt) ? 3 : 4;
          win_nq = min(win_nq, __shfl_xor_sync(0xffffffff, win_nq, 2));
          int p_nq = win_nq & 3;
          float2 a0 = (p_nq == 0) ? s[0] : (p_nq == 1) ? s[4] : (p_nq == 2) ? s[8]  : s[12];
          float2 a1 = (p_nq == 0) ? s[1] : (p_nq == 1) ? s[5] : (p_nq == 2) ? s[9]  : s[13];
          float2 a2 = (p_nq == 0) ? s[2] : (p_nq == 1) ? s[6] : (p_nq == 2) ? s[10] : s[14];
          float2 a3 = (p_nq == 0) ? s[3] : (p_nq == 1) ? s[7] : (p_nq == 2) ? s[11] : s[15];
          int cand = 32;
          cand = (a3.y == mt) ? (24 + c_base + 1) : cand;
          cand = (a3.x == mt) ? (24 + c_base)     : cand;
          cand = (a2.y == mt) ? (16 + c_base + 1) : cand;
          cand = (a2.x == mt) ? (16 + c_base)     : cand;
          cand = (a1.y == mt) ? (8  + c_base + 1) : cand;
          cand = (a1.x == mt) ? (8  + c_base)     : cand;
          cand = (a0.y == mt) ? (c_base + 1)      : cand;
          cand = (a0.x == mt) ? (c_base)          : cand;
          cand = min(cand, __shfl_xor_sync(0xffffffff, cand, 1));
          cand = min(cand, __shfl_xor_sync(0xffffffff, cand, 2));
          int j_in = cand & 31;
          int j_idx = (p_nq << 5) | j_in;
          if (peel) {
            packed |= (uint32_t(j_idx) | 0x80u) << pack_shift;
            if constexpr (!DELTA_ZERO) {
              p_peak_out = is_new_max ? 2688.0f : ptx_exp2(fmaf(mt - m_run, qk_scale_log2, LOG2_2688));
            }
          }
          const bool lane_owns = peel && (((j_in & 7) >> 1) == tid);
          const int local_slot = lane_owns ? (((j_in >> 3) << 1) | (j_in & 1)) : -1;
          a0.x = (local_slot == 0) ? -1e30f : a0.x;
          a0.y = (local_slot == 1) ? -1e30f : a0.y;
          a1.x = (local_slot == 2) ? -1e30f : a1.x;
          a1.y = (local_slot == 3) ? -1e30f : a1.y;
          a2.x = (local_slot == 4) ? -1e30f : a2.x;
          a2.y = (local_slot == 5) ? -1e30f : a2.y;
          a3.x = (local_slot == 6) ? -1e30f : a3.x;
          a3.y = (local_slot == 7) ? -1e30f : a3.y;
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            if constexpr (NT_START <= 0) {
              const bool mq = lane_owns && (p_nq == q);
              s[q*4+0].x = mq ? a0.x : s[q*4+0].x; s[q*4+0].y = mq ? a0.y : s[q*4+0].y;
              s[q*4+1].x = mq ? a1.x : s[q*4+1].x; s[q*4+1].y = mq ? a1.y : s[q*4+1].y;
              s[q*4+2].x = mq ? a2.x : s[q*4+2].x; s[q*4+2].y = mq ? a2.y : s[q*4+2].y;
              s[q*4+3].x = mq ? a3.x : s[q*4+3].x; s[q*4+3].y = mq ? a3.y : s[q*4+3].y;
            } else {
              if (q * 4 >= NT_START) {
                const bool mq = lane_owns && (p_nq == q);
                s[q*4+0].x = mq ? a0.x : s[q*4+0].x; s[q*4+0].y = mq ? a0.y : s[q*4+0].y;
                s[q*4+1].x = mq ? a1.x : s[q*4+1].x; s[q*4+1].y = mq ? a1.y : s[q*4+1].y;
                s[q*4+2].x = mq ? a2.x : s[q*4+2].x; s[q*4+2].y = mq ? a2.y : s[q*4+2].y;
                s[q*4+3].x = mq ? a3.x : s[q*4+3].x; s[q*4+3].y = mq ? a3.y : s[q*4+3].y;
              }
            }
          }
          float m_new = fmaxf(fmaxf(fmaxf(a0.x, a0.y), fmaxf(a1.x, a1.y)),
                              fmaxf(fmaxf(a2.x, a2.y), fmaxf(a3.x, a3.y)));
          m_new = fmaxf(m_new, __shfl_xor_sync(0xffffffff, m_new, 1));
          if (m_new <= -1e29f) m_new = mt;
          if (peel) {
            gmax[0] = (p_nq == 0) ? m_new : gmax[0];
            gmax[1] = (p_nq == 1) ? m_new : gmax[1];
            gmax[2] = (p_nq == 2) ? m_new : gmax[2];
            gmax[3] = (p_nq == 3) ? m_new : gmax[3];
            if constexpr (RECOMPUTE_P01 && !USE_4OVER6_P) {
              if (V_FOLD ? (p_nq <= 1) : (p_nq == 0)) {
                float b0 = fmaf(-m_new, qk_scale_log2, LOG2_6);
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
                if (!V_FOLD || p_nq == 0) { sum0_out = s_new; p0_out = q_new; }
                else                      { sum1_out = s_new; p1_out = q_new; }
              }
            }
          }
        };
        mask_lazy_half(s_hi, gmax_hi, mt_hi, m_run_hi, peel_hi, is_new_max_hi, 1u, 0,
                       p_peak_hi_out, p0_hi_out, sum0_hi_out, p1_hi_out, sum1_hi_out);
        mask_lazy_half(s_lo, gmax_lo, mt_lo, m_run_lo, peel_lo, is_new_max_lo, 2u, 8,
                       p_peak_lo_out, p0_lo_out, sum0_lo_out, p1_lo_out, sum1_lo_out);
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
          const float m_run_h_l2 = fmaf(m_run_hi, qk_scale_log2, -LOG2_ANCHOR);
          const float m_run_l_l2 = fmaf(m_run_lo, qk_scale_log2, -LOG2_ANCHOR);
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
            if (peel_packed & 0x0080u) pk_h = P_PEAK_D0;
            if (peel_packed & 0x8000u) pk_l = P_PEAK_D0;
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
        const VStage<V_FOLD, HAS_V_MU>& vs = smem.v_stages[v_stage];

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
          mma_nvfp4_4x<false>(&o_hi[dq*4], &o_lo[dq*4],
                              p_prev_a[kc][0], p_prev_a[kc][1], p_prev_a[kc][2], p_prev_a[kc][3],
                              c0, c1, c2, c3, c4, c5, c6, c7, p_prev_sfa[kc], sfb_cur);
          if (step < PV_STEPS - 1) {
            sfb_cur = sfb_nxt;
            c0 = n0; c1 = n1; c2 = n2; c3 = n3;
            c4 = n4; c5 = n5; c6 = n6; c7 = n7;
          }
        }

        const float2 vw_hi = make_float2(w_prev_hi * sv, w_prev_hi * sv);
        const float2 vw_lo = make_float2(w_prev_lo * sv, w_prev_lo * sv);
        if constexpr (!HAS_V_MU) {
          const int tp_sa = k_base_v >> 7;
          const int sb_sa = tp_sa >> 4;
          const int ks_sa = tp_sa & 15;
          const int n_sb_sa = (T_k + 15) >> 4;
          const uint16_t* mp16 = reinterpret_cast<const uint16_t*>(
              reinterpret_cast<const uint2*>(mu_tilde) + (size_t(bh) * n_sb_sa + sb_sa) * (16 * 32));
          const int k_tid = (ks_sa & 7) >> 1;
          const int k_sub = ((ks_sa >> 3) << 1) | (ks_sa & 1);
          #pragma unroll
          for (int dt = 0; dt < 16; ++dt) {
            int l0 = (2 * tid) * 4 + k_tid;
            int l1 = (2 * tid + 1) * 4 + k_tid;
            uint16_t h0 = __ldg(&mp16[(dt * 32 + l0) * 4 + k_sub]);
            uint16_t h1 = __ldg(&mp16[(dt * 32 + l1) * 4 + k_sub]);
            float2 mu2 = make_float2(__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&h0)),
                                     __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&h1)));
            o_hi[dt] = fma_f32x2(vw_hi, mu2, o_hi[dt]);
            o_lo[dt] = fma_f32x2(vw_lo, mu2, o_lo[dt]);
          }
        } else {
          #pragma unroll
          for (int dt = 0; dt < 16; ++dt) {
            float2 mu2 = *reinterpret_cast<const float2*>(&vs.mu[dt * 8 + 2 * tid]);
            o_hi[dt] = fma_f32x2(vw_hi, mu2, o_hi[dt]);
            o_lo[dt] = fma_f32x2(vw_lo, mu2, o_lo[dt]);
          }
        }

        if constexpr (PEEL_ENABLED && !BF16_PEEL_READ) {
          if (__any_sync(0xffffffff, peel_prev_packed & 0x8080u)) {
            if (peel_prev_packed & 0x0080u) {
              float pp = DELTA_ZERO ? P_PEAK_D0 : p_peak_prev_hi;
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
              float pp = DELTA_ZERO ? P_PEAK_D0 : p_peak_prev_lo;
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
              float pp = (DELTA_ZERO ? P_PEAK_D0 : p_peak_prev_hi) * sv;
              float2 vp = make_float2(pp, pp);
              const __nv_bfloat16* v_ptr = V_rot_bh + size_t(k_base_v + int(peel_prev_packed & 127u)) * 128;
              bf16_peel_accum(v_ptr, vp, o_hi);
            }
            if (peel_prev_packed & 0x8000u) {
              float pp = (DELTA_ZERO ? P_PEAK_D0 : p_peak_prev_lo) * sv;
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
            k_base_prev = phys_k_tile<BIAS_MODE>(c_t_beg, q_tile, T_k_full) * 128;
            prefetch_peel_v(k_base_prev, peel_prev_packed, any_peel_prev_flags);
          }
        }
        run_softmax_standalone(s_hi, s_lo, gmax_hi, gmax_lo,
                               peel_prev_packed, p_peak_prev_hi, p_peak_prev_lo,
                               p_prev_a, p_prev_sfa, w_prev_hi, w_prev_lo);
      }
      // PDL: Wait once (first tile only) for pack_v_transposed to finish before reading s_v_glob
      if constexpr (!SPLITK) {
        if (tile_idx == blockIdx.x) {
          pdl_wait();
        }
      }
      sv = ld_global_ordered_f32(&s_v_glob[bh]);

      // Blocked-16 Coalesced BF16 TensorCore BlockMean (BIAS_MODE==0 && !USE_4OVER6_P && (DELTA_ZERO || !PEEL)):
      //   Replaces 64 FP32 FFMA + 16 LDS.64 per tile with 16 coalesced BF16 m16n8k16 MMAs every 16 tiles (0 spills!)
      [[maybe_unused]] uint32_t bm_a0 = 0u, bm_a1 = 0u, bm_a2 = 0u, bm_a3 = 0u;
      auto flush_bm_bf16 = [&](int sb_idx) __attribute__((always_inline)) {
        if constexpr (BF16_BM16) {
          flush_bm_bf16_impl(sb_idx, bm_a0, bm_a1, bm_a2, bm_a3);
        }
      };

      // ========================================================================
      // HOT MAINLOOP (t = 1 .. T_k_full - 1): Lazy Rescale + Blocked-16 BF16 BlockMean
      // ========================================================================
      #pragma unroll 1
      for (int t = c_t_beg + 1; t < c_t_end_full; ++t) {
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

        const bool rescale_hi  = LAZY_RESCALE ? (mt_hi > m_run_hi + lazy_tau) : (mt_hi > m_run_hi);
        const bool rescale_lo  = LAZY_RESCALE ? (mt_lo > m_run_lo + lazy_tau) : (mt_lo > m_run_lo);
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
                l_run_hi = fmaf(l_run_hi, alpha_hi, P_PEAK_D0);
              } else {
                l_run_hi *= alpha_hi;
              }
            }
            if (rescale_lo) {
              alpha_lo = ptx_exp2((m_run_lo - mt_lo) * qk_scale_log2);
              m_run_lo = mt_lo;
              if constexpr (RAW_V_PEEL && !USE_4OVER6_P) {
                l_run_lo = fmaf(l_run_lo, alpha_lo, P_PEAK_D0);
              } else {
                l_run_lo *= alpha_lo;
              }
            }
            run_lazy_peel_mask_body(std::true_type{}, s_hi, s_lo, gmax_hi, gmax_lo, mt_hi, mt_lo,
                                    rescale_hi, rescale_lo, rescale_hi, rescale_lo,
                                    peel_new_packed, any_peel_new_flags, p_peak_new_hi, p_peak_new_lo,
                                    p0_hi, p0_lo, sum0_hi, sum0_lo, p1_hi, p1_lo, sum1_hi, sum1_lo);
            if constexpr (BF16_PEEL_READ) {
              k_base_new = phys_k_tile<BIAS_MODE>(t, q_tile, T_k_full) * 128;
              prefetch_peel_v(k_base_new, peel_new_packed, any_peel_new_flags);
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
                k_base_new = phys_k_tile<BIAS_MODE>(t, q_tile, T_k_full) * 128;
                prefetch_peel_v(k_base_new, peel_new_packed, any_peel_new_flags);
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
          const VStage<V_FOLD, HAS_V_MU>& vs = smem.v_stages[v_stage];

          uint32_t sfb_cur = vs.v_sf[0][sf_off];
          uint32_t c0, c1, c2, c3, c4, c5, c6, c7;
          {
            int rg0 = ldm_rgrp_off;
            int rg1 = 4 + ldm_rgrp_off;
            ldmatrix_x4(c0, c1, c2, c3, &vs.v_fp4[0][rg0][ldm_sub2_half ^ (rg0 & 7)][0]);
            ldmatrix_x4(c4, c5, c6, c7, &vs.v_fp4[0][rg1][ldm_sub2_half ^ (rg1 & 7)][0]);
          }

          const float m_run_h_l2 = fmaf(m_run_hi, qk_scale_log2, -LOG2_ANCHOR);
          const float m_run_l_l2 = fmaf(m_run_lo, qk_scale_log2, -LOG2_ANCHOR);
          const float2 vw_hi = make_float2(w_prev_hi * sv, w_prev_hi * sv);
          const float2 vw_lo = make_float2(w_prev_lo * sv, w_prev_lo * sv);

          // Lean BlockMean-only inside PV loop (BF16_BM16 defers BlockMean to Blocked-16 BF16 TensorCore MMA)
          auto apply_bm_and_peel = [&](int dt0) __attribute__((always_inline)) {
            if constexpr (!BF16_BM16) {
              #pragma unroll
              for (int k = 0; k < 4; ++k) {
                int dt = dt0 + k;
                float2 mu2 = *reinterpret_cast<const float2*>(&vs.mu[dt * 8 + 2 * tid]);
                o_hi[dt] = fma_f32x2(vw_hi, mu2, o_hi[dt]);
                o_lo[dt] = fma_f32x2(vw_lo, mu2, o_lo[dt]);
              }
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

            mma_nvfp4_4x<false>(&o_hi[dq*4], &o_lo[dq*4],
                                p_prev_a[kc][0], p_prev_a[kc][1], p_prev_a[kc][2], p_prev_a[kc][3],
                                c0, c1, c2, c3, c4, c5, c6, c7, p_prev_sfa[kc], sfb_cur);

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
                    pk_h = (peel_new_packed & 0x0080u) ? P_PEAK_D0 : 0.0f;
                    pk_l = (peel_new_packed & 0x8000u) ? P_PEAK_D0 : 0.0f;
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
                    pk_h = (peel_new_packed & 0x0080u) ? P_PEAK_D0 : 0.0f;
                    pk_l = (peel_new_packed & 0x8000u) ? P_PEAK_D0 : 0.0f;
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
                float pp = DELTA_ZERO ? P_PEAK_D0 : p_peak_prev_hi;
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
                float pp = DELTA_ZERO ? P_PEAK_D0 : p_peak_prev_lo;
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
          if constexpr (LAZY_RESCALE && PEEL_ENABLED && BF16_PEEL_READ) {
            if (__builtin_expect(any_peel_prev_flags != 0u, 0)) {
              if ((any_peel_prev_flags & 1u) && (peel_prev_packed & 0x0080u)) {
                float pp = (DELTA_ZERO ? P_PEAK_D0 : p_peak_prev_hi) * sv;
                float2 vp = make_float2(pp, pp);
                const __nv_bfloat16* v_ptr = V_rot_bh + size_t(k_base_prev + int(peel_prev_packed & 127u)) * 128;
                bf16_peel_accum(v_ptr, vp, o_hi);
              }
              if ((any_peel_prev_flags & 2u) && (peel_prev_packed & 0x8000u)) {
                float pp = (DELTA_ZERO ? P_PEAK_D0 : p_peak_prev_lo) * sv;
                float2 vp = make_float2(pp, pp);
                const __nv_bfloat16* v_ptr = V_rot_bh + size_t(k_base_prev + int((peel_prev_packed >> 8) & 127u)) * 128;
                bf16_peel_accum(v_ptr, vp, o_lo);
              }
            }
          }
          if constexpr (BF16_BM16) {
            accum_bm_slot_bf16(phys_k_tile<BIAS_MODE>(t - 1, q_tile, T_k_full), bm_a0, bm_a1, bm_a2, bm_a3);
          }
        } else {
          run_pv_standalone(phys_k_tile<BIAS_MODE>(t - 1, q_tile, T_k_full) * 128);
          run_softmax_standalone(s_hi, s_lo, gmax_hi, gmax_lo,
                                 peel_new_packed, p_peak_new_hi, p_peak_new_lo,
                                 p_next_a, p_next_sfa, w_new_hi, w_new_lo);
        }

        if (__builtin_expect(any_rescale, 0)) {
          if (rescale_hi) {
            float2 va = make_float2(alpha_hi, alpha_hi);
            #pragma unroll
            for (int dt = 0; dt < OD; ++dt) o_hi[dt] = mul_f32x2(o_hi[dt], va);
            if constexpr (BF16_BM16) {
              __nv_bfloat162 ah = __float2bfloat162_rn(alpha_hi);
              __nv_bfloat162 h0 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&bm_a0), ah);
              __nv_bfloat162 h2 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&bm_a2), ah);
              bm_a0 = *reinterpret_cast<uint32_t*>(&h0);
              bm_a2 = *reinterpret_cast<uint32_t*>(&h2);
            }
          }
          if (rescale_lo) {
            float2 va = make_float2(alpha_lo, alpha_lo);
            #pragma unroll
            for (int dt = 0; dt < OD; ++dt) o_lo[dt] = mul_f32x2(o_lo[dt], va);
            if constexpr (BF16_BM16) {
              __nv_bfloat162 al = __float2bfloat162_rn(alpha_lo);
              __nv_bfloat162 h1 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&bm_a1), al);
              __nv_bfloat162 h3 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&bm_a3), al);
              bm_a1 = *reinterpret_cast<uint32_t*>(&h1);
              bm_a3 = *reinterpret_cast<uint32_t*>(&h3);
            }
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

      if constexpr (BF16_BM16) {
        // SPLITK guarantees >= 8 full tiles per split (c_t_end_full - c_t_beg >= 8 >= 2)
        if (SPLITK || T_k_full >= 2) {
          int tp_last = phys_k_tile<BIAS_MODE>(c_t_end_full - 2, q_tile, T_k_full);
          if ((tp_last & 15) != 15 && tp_last != T_k_full - 1 && !(tp_last == 0 && q_tile >= 2 && T_k_full > 2)) {
            flush_bm_bf16(tp_last >> 4);
          }
        }
      }

      // ========================================================================
      // COLD PARTIAL LAST TILE (ONLY executes once when N_k_valid % 128 != 0 && T_k > 1!)
      // ========================================================================
      const bool has_partial_last = SPLITK
          ? ((int(blockIdx.x) % num_splits == num_splits - 1) && (T_k_full < T_k))
          : (T_k > 1 && T_k_full < T_k);
      if (has_partial_last) {
        float2 s_hi[16], s_lo[16];
        float gmax_hi[4], gmax_lo[4];
        float mt_hi, mt_lo;
        uint32_t p0_hi = 0, p0_lo = 0, p1_hi = 0, p1_lo = 0;
        float sum0_hi = 0.0f, sum0_lo = 0.0f, sum1_hi = 0.0f, sum1_lo = 0.0f;
        run_qk_core(std::true_type{}, std::false_type{}, 0, 0u,
                    s_hi, s_lo, gmax_hi, gmax_lo, mt_hi, mt_lo,
                    p0_hi, p0_lo, sum0_hi, sum0_lo, p1_hi, p1_lo, sum1_hi, sum1_lo);

        const bool rescale_hi  = LAZY_RESCALE ? (mt_hi > m_run_hi + lazy_tau) : (mt_hi > m_run_hi);
        const bool rescale_lo  = LAZY_RESCALE ? (mt_lo > m_run_lo + lazy_tau) : (mt_lo > m_run_lo);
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

        run_pv_standalone(phys_k_tile<BIAS_MODE>(T_k - 2, q_tile, T_k_full) * 128);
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
      const int final_t = SPLITK ? (has_partial_last ? (T_k - 1) : (c_t_end_full - 1)) : (T_k - 1);
      run_pv_standalone(phys_k_tile<BIAS_MODE>(final_t, q_tile, T_k_full) * 128);
    }  // end else (!USE_PINGPONG)

    if constexpr (SPLITK) {
      const size_t part_idx = size_t(blockIdx.x);
      float* pO = partial_O + part_idx * (128 * 128);
      float* pML = partial_ml + part_idx * (128 * 2);
      if (tid == 0) {
        pML[row0_l * 2 + 0] = m_run_hi;
        pML[row0_l * 2 + 1] = l_run_hi;
        pML[row1_l * 2 + 0] = m_run_lo;
        pML[row1_l * 2 + 1] = l_run_lo;
      }
      #pragma unroll
      for (int dt = 0; dt < 12; ++dt) {
        int d0 = dt * 8 + 2 * tid;
        *reinterpret_cast<float2*>(&pO[row0_l * 128 + d0]) = o_hi[dt];
        *reinterpret_cast<float2*>(&pO[row1_l * 128 + d0]) = o_lo[dt];
      }
      #pragma unroll
      for (int dt = 12; dt < 16; ++dt) {
        int d0 = dt * 8 + 2 * tid;
        float2 vh = V_FOLD ? add_f32x2(o_hi[dt], o_hi[dt + 4]) : o_hi[dt];
        float2 vl = V_FOLD ? add_f32x2(o_lo[dt], o_lo[dt + 4]) : o_lo[dt];
        *reinterpret_cast<float2*>(&pO[row0_l * 128 + d0]) = vh;
        *reinterpret_cast<float2*>(&pO[row1_l * 128 + d0]) = vl;
      }
      continue;
    }

    const float inv_l_hi = 1.0f / (sv * fmaxf(l_run_hi, 1e-20f));
    const float inv_l_lo = 1.0f / (sv * fmaxf(l_run_lo, 1e-20f));
    const float2 vi_hi = make_float2(inv_l_hi, inv_l_hi);
    const float2 vi_lo = make_float2(inv_l_lo, inv_l_lo);
    if (tile_idx + gridDim.x >= total_tiles) {
      // Early PDL trigger: overlaps last-wave epilogue with tail Split-K kernel or bmm_rot128_wt
      pdl_trigger();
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

    auto store_out_row = [&](int row, const float2* o_vec, float2 vi) __attribute__((always_inline)) {
      if (row >= N_q_valid) return;
      __nv_bfloat16* out = O_128 + (size_t(bh) * N_q_out_stride + row) * 128;
      if constexpr (V_FOLD) {
        #pragma unroll
        for (int dt = 0; dt < 12; ++dt) {
          st_out_bf16x2(&out[dt * 8 + 2 * tid], mul_f32x2(o_vec[dt], vi));
        }
        #pragma unroll
        for (int dt = 12; dt < 16; ++dt) {
          st_out_bf16x2(&out[dt * 8 + 2 * tid], mul_f32x2(add_f32x2(o_vec[dt], o_vec[dt + 4]), vi));
        }
      } else {
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
          st_out_bf16x2(&out[dt * 8 + 2 * tid], mul_f32x2(o_vec[dt], vi));
        }
      }
    };
    store_out_row(row0, o_hi, vi_hi);
    store_out_row(row1, o_lo, vi_lo);
  }
}

__global__ void splitk_merge_kernel(
    const float* __restrict__ partial_O,   // [tail_tiles, S, 128, 128]
    const float* __restrict__ partial_ml,  // [tail_tiles, S, 128, 2]
    const float* __restrict__ s_q_glob,
    const float* __restrict__ s_k_glob,
    const float* __restrict__ s_v_glob,
    __nv_bfloat16* __restrict__ O_128,
    int split_base_tile,
    int num_splits,
    int T_q,
    int N_q_valid,
    int N_q_out_stride,
    float inv_sqrt_d) {
  const int local_tile = blockIdx.x;
  const int row_in_tile = blockIdx.y * 8 + (threadIdx.x >> 5);
  const int col4 = threadIdx.x & 31;
  const int tile_idx = split_base_tile + local_tile;
  const int bh = tile_idx / T_q;
  const int q_tile = tile_idx - bh * T_q;
  const int row_g = q_tile * 128 + row_in_tile;
  if (row_g >= N_q_valid) return;

  constexpr float LOG2E = 1.4426950408889634074f;
  const float scale_l2 = (inv_sqrt_d * LOG2E) / (s_q_glob[bh] * s_k_glob[bh]);
  const float sv = s_v_glob[bh];

  float m_max = -1e30f;
  float ms[8], ls[8];
  #pragma unroll
  for (int sp = 0; sp < 8; ++sp) {
    if (sp < num_splits) {
      const float* pML = partial_ml + (size_t(local_tile) * num_splits + sp) * 256 + row_in_tile * 2;
      ms[sp] = __ldg(&pML[0]);
      ls[sp] = __ldg(&pML[1]);
      m_max = fmaxf(m_max, ms[sp]);
    }
  }
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  float l_tot = 0.f;
  #pragma unroll
  for (int sp = 0; sp < 8; ++sp) {
    if (sp < num_splits) {
      float w = ptx_exp2((ms[sp] - m_max) * scale_l2);
      l_tot = fmaf(w, ls[sp], l_tot);
      const float4* pO4 = reinterpret_cast<const float4*>(
          partial_O + (size_t(local_tile) * num_splits + sp) * (128 * 128) + row_in_tile * 128);
      float4 v = __ldg(&pO4[col4]);
      acc.x = fmaf(w, v.x, acc.x);
      acc.y = fmaf(w, v.y, acc.y);
      acc.z = fmaf(w, v.z, acc.z);
      acc.w = fmaf(w, v.w, acc.w);
    }
  }
  float inv_l = 1.0f / (sv * fmaxf(l_tot, 1e-20f));
  __nv_bfloat162 b0 = __floats2bfloat162_rn(acc.x * inv_l, acc.y * inv_l);
  __nv_bfloat162 b1 = __floats2bfloat162_rn(acc.z * inv_l, acc.w * inv_l);
  __nv_bfloat16* dst = O_128 + (size_t(bh) * N_q_out_stride + row_g) * 128 + col4 * 4;
  *reinterpret_cast<uint2*>(dst) = make_uint2(*reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1));
  pdl_trigger();
}

static int select_tail_splitk(int full_waves, int tail_tiles, int num_sms, int T_k_full) {
  if (full_waves < 1 || tail_tiles <= 0 || T_k_full < 16) return 1;
  int max_s = T_k_full / 8;
  if (max_s > 8) max_s = 8;
  int best_s = 1;
  if (tail_tiles <= (num_sms / 2)) {
    // 1-wave Split-K baseline, then check if multi-wave S <= 8 improves wave efficiency
    int s1 = num_sms / tail_tiles;
    if (s1 > max_s) s1 = max_s;
    if (s1 >= 2) best_s = s1;
    float best_cost = (best_s >= 2)
        ? (1.0f / float(best_s) + 1.8f / float(T_k_full) + 0.008f * float(best_s))
        : 1.0f;
    for (int s = 2; s <= max_s; ++s) {
      if ((T_k_full / s) < 16) continue;
      int w_s = (tail_tiles * s + num_sms - 1) / num_sms;
      float eff = float(w_s) / float(s) + float(w_s) * (1.8f / float(T_k_full)) + 0.008f * float(s);
      if (eff < best_cost - 0.03f) {
        best_cost = eff;
        best_s = s;
      }
    }
  } else {
    // Multi-wave Split-K for medium tails (e.g. ZImg 110 tail tiles -> S=5, 3/5 = 0.60 waves)
    float best_cost = 1.0f;
    for (int s = 2; s <= max_s; ++s) {
      if ((T_k_full / s) < 16) continue;
      int w_s = (tail_tiles * s + num_sms - 1) / num_sms;
      if (float(w_s) / float(s) > 0.67f) continue;
      float eff = float(w_s) / float(s) + float(w_s) * (1.8f / float(T_k_full)) + 0.008f * float(s);
      if (eff < best_cost - 0.05f) {
        best_cost = eff;
        best_s = s;
      }
    }
  }
  return best_s;
}

template <int BM, bool PEEL, bool BF16V, bool DZERO, bool Q46, bool VF, bool USE_BM16>
struct SplitKLauncher {
  static void set_attr(size_t) {}
  static void run_tail(
      const void*, const void*, const void*, const void*,
      const void*, const void*, const void*, const void*, const void*,
      const float*, const float*, const float*, const float*, void*,
      int, int, int, int, int, int, int, float, float,
      int, int, int, int, float*, float*, size_t, cudaStream_t) {}
};

template <int BM, bool PEEL, bool BF16V, bool DZERO, bool Q46, bool VF>
struct SplitKLauncher<BM, PEEL, BF16V, DZERO, Q46, VF, true> {
  static void set_attr(size_t smem_bytes) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        subfold_attn_sm120_ws_kernel<BM, PEEL, BF16V, DZERO, Q46, VF, true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
  }
  static void run_tail(
      const void* Q_fp4, const void* Q_sf, const void* K_fp4, const void* K_sf,
      const void* V_fp4_t, const void* V_sf_t, const void* V_rot_bf16,
      const void* dS_q_bf16, const void* dS_k_bf16,
      const float* mu_arg, const float* s_q_glob, const float* s_k_glob, const float* s_v_glob,
      void* O_128,
      int BH, int N_q_pad, int N_q_valid, int N_q_out_stride,
      int N_k_pad, int N_k_valid, int N_k_bf16_stride, float inv_sqrt_d, float peel_delta,
      int tail_tiles, int sk_S, int k1_limit, int T_q_l,
      float* pO, float* pML, size_t smem_bytes, cudaStream_t stream) {
    C10_CUDA_CHECK(launch_kernel_pdl(
        subfold_attn_sm120_ws_kernel<BM, PEEL, BF16V, DZERO, Q46, VF, true>,
        dim3(tail_tiles * sk_S, 1, 1), dim3(384, 1, 1), smem_bytes, stream,
        reinterpret_cast<const uint32_t*>(Q_fp4),
        reinterpret_cast<const uint32_t*>(Q_sf),
        reinterpret_cast<const uint32_t*>(K_fp4),
        reinterpret_cast<const uint32_t*>(K_sf),
        reinterpret_cast<const uint32_t*>(V_fp4_t),
        reinterpret_cast<const uint32_t*>(V_sf_t),
        reinterpret_cast<const __nv_bfloat16*>(V_rot_bf16),
        reinterpret_cast<const __nv_bfloat16*>(dS_q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(dS_k_bf16),
        mu_arg, s_q_glob, s_k_glob, s_v_glob,
        reinterpret_cast<__nv_bfloat16*>(O_128),
        BH, N_q_pad, N_q_valid, N_q_out_stride,
        N_k_pad, N_k_valid, N_k_bf16_stride, inv_sqrt_d, peel_delta,
        0, k1_limit, sk_S, pO, pML));
    C10_CUDA_CHECK(launch_kernel_pdl(
        splitk_merge_kernel, dim3(tail_tiles, 16, 1), dim3(256), 0, stream,
        pO, pML, s_q_glob, s_k_glob, s_v_glob,
        reinterpret_cast<__nv_bfloat16*>(O_128),
        k1_limit, sk_S, T_q_l, N_q_valid, N_q_out_stride, inv_sqrt_d));
  }
};

template <int BM, bool PEEL, bool BF16V, bool DZERO, bool Q46, bool VF>
static void launch_attn_cfg(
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
    int device, int num_sms, int T_q_l, int T_k_l, int T_k_full_l,
    int full_waves, int tail_tiles, dim3 grid,
    cudaStream_t stream) {
  constexpr bool use_bm16 = (BM == 0) && !Q46 && (DZERO || !PEEL);
  constexpr bool has_mu = !use_bm16;
  const float* mu_arg = mu_tilde;
  int k1_limit = 0;
  int sk_S = 1;
  float *pO = nullptr, *pML = nullptr;
  // The binding launches on the current PyTorch stream. Keep this allocation
  // alive through the last launch, including the optional Split-K merge.
  c10::DataPtr workspace;
  if constexpr (use_bm16) {
    TORCH_CHECK(
        stream == c10::cuda::getCurrentCUDAStream(device).stream(),
        "launch_subfold_attn_sm120 requires stream to match the current PyTorch CUDA stream");
    const int n_sb_l = (T_k_l + 15) >> 4;
    sk_S = select_tail_splitk(full_waves, tail_tiles, num_sms, T_k_full_l);
    const size_t mu_bytes = size_t(BH) * n_sb_l * 16 * 32 * sizeof(uint2);
    const size_t split_rows = sk_S >= 2 ? size_t(tail_tiles) * sk_S * 128 : 0;
    const size_t split_bytes = split_rows * (128 + 2) * sizeof(float);
    workspace = c10::cuda::CUDACachingAllocator::get()->allocate(mu_bytes + split_bytes);
    auto* mu_sb_ptr = static_cast<uint2*>(workspace.get());
    if (sk_S >= 2) {
      k1_limit = full_waves * num_sms;
      pO = reinterpret_cast<float*>(static_cast<char*>(workspace.get()) + mu_bytes);
      pML = pO + split_rows * 128;
    }
    C10_CUDA_CHECK(launch_kernel_pdl(
        pack_mu_bf16_sb_kernel, dim3(n_sb_l, BH, 1), dim3(256), 0, stream,
        mu_tilde, mu_sb_ptr, T_k_l, n_sb_l));
    mu_arg = reinterpret_cast<const float*>(mu_sb_ptr);
  }

  constexpr size_t smem_bytes = sizeof(SharedStorageWS<BM, VF, has_mu>);
  using SplitK = SplitKLauncher<BM, PEEL, BF16V, DZERO, Q46, VF, use_bm16>;
  static std::atomic<uint64_t> configured_mask{0};
  const uint64_t dev_bit = (device >= 0 && device < 64) ? (uint64_t(1) << device) : 0;
  if (dev_bit == 0 || (configured_mask.load(std::memory_order_acquire) & dev_bit) == 0) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        subfold_attn_sm120_ws_kernel<BM, PEEL, BF16V, DZERO, Q46, VF, false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    SplitK::set_attr(smem_bytes);
    if (dev_bit != 0) configured_mask.fetch_or(dev_bit, std::memory_order_release);
  }

  C10_CUDA_CHECK(launch_kernel_pdl(
      subfold_attn_sm120_ws_kernel<BM, PEEL, BF16V, DZERO, Q46, VF, false>,
      grid, dim3(384, 1, 1), smem_bytes, stream,
      reinterpret_cast<const uint32_t*>(Q_fp4),
      reinterpret_cast<const uint32_t*>(Q_sf),
      reinterpret_cast<const uint32_t*>(K_fp4),
      reinterpret_cast<const uint32_t*>(K_sf),
      reinterpret_cast<const uint32_t*>(V_fp4_t),
      reinterpret_cast<const uint32_t*>(V_sf_t),
      reinterpret_cast<const __nv_bfloat16*>(V_rot_bf16),
      reinterpret_cast<const __nv_bfloat16*>(dS_q_bf16),
      reinterpret_cast<const __nv_bfloat16*>(dS_k_bf16),
      mu_arg, s_q_glob, s_k_glob, s_v_glob,
      reinterpret_cast<__nv_bfloat16*>(O_128),
      BH, N_q_pad, N_q_valid, N_q_out_stride,
      N_k_pad, N_k_valid, N_k_bf16_stride, inv_sqrt_d, peel_delta,
      k1_limit, 0, 1, static_cast<float*>(nullptr), static_cast<float*>(nullptr)));

  if (k1_limit > 0) {
    SplitK::run_tail(
        Q_fp4, Q_sf, K_fp4, K_sf, V_fp4_t, V_sf_t, V_rot_bf16,
        dS_q_bf16, dS_k_bf16, mu_arg, s_q_glob, s_k_glob, s_v_glob, O_128,
        BH, N_q_pad, N_q_valid, N_q_out_stride,
        N_k_pad, N_k_valid, N_k_bf16_stride, inv_sqrt_d, peel_delta,
        tail_tiles, sk_S, k1_limit, T_q_l, pO, pML, smem_bytes, stream);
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
  int device = 0, num_sms = 0;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device));
  const int T_q_l = N_q_pad >> 7;
  const int T_k_l = N_k_pad >> 7;
  const int T_k_full_l = (N_k_valid < N_k_pad) ? (T_k_l - 1) : T_k_l;
  const int total_tiles = BH * T_q_l;
  const int full_waves = total_tiles / num_sms;
  const int tail_tiles = total_tiles - full_waves * num_sms;
  const dim3 grid(total_tiles < num_sms ? total_tiles : num_sms, 1, 1);
  const bool delta_zero = (peel_delta == 0.0f);

  // All bias modes support the same probability quantization and peel options.
  auto dispatch = [&]<int BM, bool VF>() {
    auto launch = [&]<bool Peel, bool Bf16V, bool DeltaZero, bool Q46>() {
      launch_attn_cfg<BM, Peel, Bf16V, DeltaZero, Q46, VF>(
          Q_fp4, Q_sf, K_fp4, K_sf, V_fp4_t, V_sf_t, V_rot_bf16,
          dS_q_bf16, dS_k_bf16, mu_tilde, s_q_glob, s_k_glob, s_v_glob, O_128,
          BH, N_q_pad, N_q_valid, N_q_out_stride,
          N_k_pad, N_k_valid, N_k_bf16_stride, inv_sqrt_d, peel_delta,
          device, num_sms, T_q_l, T_k_l, T_k_full_l, full_waves, tail_tiles, grid, stream);
    };

    // The 4/6 quantizer handles both zero and nonzero margins in its general path.
    if (!peel_enabled) {
      if (use_4over6_p) return launch.template operator()<false, false, false, true>();
      return launch.template operator()<false, false, false, false>();
    }
    if (bf16_peel_read) {
      if (use_4over6_p) return launch.template operator()<true, true, false, true>();
      if (delta_zero) return launch.template operator()<true, true, true, false>();
      return launch.template operator()<true, true, false, false>();
    }
    if (use_4over6_p) return launch.template operator()<true, false, false, true>();
    if (delta_zero) return launch.template operator()<true, false, true, false>();
    return launch.template operator()<true, false, false, false>();
  };

  if (!v_fold) return dispatch.operator()<0, false>();
  if (bias_mode == 0) return dispatch.operator()<0, true>();
  if (bias_mode == 1) return dispatch.operator()<1, true>();
  return dispatch.operator()<2, true>();
}

}  // namespace subfold
