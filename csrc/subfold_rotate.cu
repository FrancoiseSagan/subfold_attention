#include "nvfp4_ptx.cuh"
#include "subfold_kernels.cuh"
#include <atomic>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <math.h>

namespace subfold {

// ============================================================================
// Fused SM120 BF16 TensorCore [BH, N, 128] @ [BH, 128, 128] + Stats
//   Eliminates entire sQ / sK_part / sV (rV=32) L2/DRAM passes & unlocks direct PDL!
//   - MODE 0 (Q):  Y = X @ W                  + atomicMax(&amax_q[bh]) -> PDL into pack_qk_192_pdl
//   - MODE 1 (K):  Y = (X - k_mean) @ W (FP32) + atomicMax(&amax_k[bh]) -> PDL into pack_qk_192_pdl
//   - MODE 2 (V):  Y = X @ W                  + exact block-128 mu_tilde + atomicMax(&amax_v[bh]) -> PDL into pack_v_pdl
//   - MODE 3 (O):  Y = X @ W^T (rV=32 attention epilogue! ldmatrix_x4 no-trans, PDL wait from attn)
//   W[128, 128] (32 KB) is loaded ONCE per CTA and reused across all BM=128 tiles in its chunk!
//   Total SMEM = 49.0 KB -> 2 CTAs/SM (512 threads/SM, 100% zero bank conflicts)!
// ============================================================================
struct alignas(128) BmmRot128Smem {
  uint4 sW[128][16];           // 32,768 B (swizzle: c ^ (k & 7))
  union {
    uint4 sA[2][128][4];       // 16,384 B (sA[0]=8KB free at end of ks==3! sA[1]=8KB)
    struct {
      float          w_sum[8][128];   // 4,096 B (fits inside sA[0] = 8,192 B!)
      __nv_bfloat162 w_mn2[8][64];    // 2,048 B
      __nv_bfloat162 w_mx2[8][64];    // 2,048 B
    } red;
  };
  float          cta_sum[128]; //    512 B (MODE 1: -k_mean_rot[128] in FP32; epilogue reduction scratch)
  __nv_bfloat162 cta_mn2[64];  //    256 B
  __nv_bfloat162 cta_mx2[64];  //    256 B
};  // 50,176 B (49.0 KB -> 2 CTAs/SM fit inside SM120's 101,376 B SMEM!)

template <int MODE>
__global__ void __launch_bounds__(256, 2) bmm_rot128_stats_kernel(
    const __nv_bfloat16* __restrict__ X,          // [BH, N_valid, 128] BF16
    const __nv_bfloat16* __restrict__ W,          // [BH, 128, 128] BF16
    __nv_bfloat16* __restrict__ Y,                // [BH, N_valid, 128] BF16
    uint32_t* __restrict__ amax_out,              // [BH] (MODE 0, 1, 2)
    const float* __restrict__ k_mean_raw,         // [BH, 128] FP32 (MODE 1)
    float* __restrict__ mu_tilde,                 // [BH, T, 128] (MODE 2)
    int N_valid,
    int T,
    int wait_prior_pdl,
    int k_mean_nchunks = 0) {
  extern __shared__ uint8_t smem_raw[];
  BmmRot128Smem& sm = *reinterpret_cast<BmmRot128Smem*>(smem_raw);
  static_assert(sizeof(sm.red) <= sizeof(sm.sA[0]), "sm.red must fit inside sA[0]!");

  const int bh      = blockIdx.x;
  const int chunk   = blockIdx.y;
  const int nchunks = gridDim.y;
  const int tid     = threadIdx.x;   // 0..255
  const int wid     = tid >> 5;      // 0..7 (warp owns rows wid*16 .. wid*16+15)
  const int lane    = tid & 31;      // 0..31
  const int g       = lane >> 2;     // 0..7
  const int qid     = lane & 3;      // 0..3

  // 1. Load W[bh, 0..127, 0..127] ONCE into swizzled sW[128][16] via cp.async (8 uint4/thread!)
  //    (For MODE 3, W_v is read-only & pre-computed, so this overlaps cleanly with attention's epilogue!)
  const uint4* W_u4 = reinterpret_cast<const uint4*>(W + size_t(bh) * 128 * 128);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int idx = i * 256 + tid;
    int k   = idx >> 4;   // 0..127
    int c   = idx & 15;   // 0..15
    cp_async_cg_16_z(&sm.sW[k][c ^ (k & 7)], &W_u4[idx], 16);
  }
  cp_async_commit();

  // Initialize CTA-level persistent stats
  __nv_bfloat162 q_amax2 = __float2bfloat162_rn(0.0f);
  float v_cta_amax = 0.0f;

  const uint4* X_bh = reinterpret_cast<const uint4*>(X + size_t(bh) * N_valid * 128);
  uint4*       Y_bh = reinterpret_cast<uint4*>(Y + size_t(bh) * N_valid * 128);

  // Wait for W once before tile loop
  cp_async_wait<0>();
  __syncthreads();
  if constexpr (MODE == 1) {
    // wait_prior_pdl == 2: wait for per-chunk mean_dim1_partials_kernel (after W_qk load overlaps!)
    if (wait_prior_pdl == 2) {
      pdl_wait();
    }
    // Compute exact FP32 -k_mean_rot = -(k_mean_raw @ W) once per CTA before tile loop!
    // When k_mean_nchunks > 0, k_mean_raw points directly to mean_dim1_partials [BH, k_mean_nchunks, 128]
    // (eliminating finalize_mean_dim1_f32_kernel launch and extra PDL hop!).
    if (tid < 128) {
      if (k_mean_nchunks > 0) {
        const float* p_bh = k_mean_raw + size_t(bh) * k_mean_nchunks * 128 + tid;
        float sum = 0.0f;
        #pragma unroll 4
        for (int ch = 0; ch < k_mean_nchunks; ++ch) {
          sum += ld_global_ordered_f32(&p_bh[size_t(ch) * 128]);
        }
        sm.red.w_sum[0][tid] = sum / float(N_valid > 0 ? N_valid : 1);
      } else {
        sm.red.w_sum[0][tid] = ld_global_ordered_f32(&k_mean_raw[size_t(bh) * 128 + tid]);
      }
    }
    __syncthreads();
    if (tid < 128) {
      int col_u4  = tid >> 3;  // 0..15
      int col_sub = tid & 7;   // 0..7
      float acc_m = 0.0f;
      #pragma unroll 8
      for (int k = 0; k < 128; ++k) {
        const __nv_bfloat16* w_row = reinterpret_cast<const __nv_bfloat16*>(&sm.sW[k][col_u4 ^ (k & 7)]);
        acc_m = fmaf(sm.red.w_sum[0][k], __bfloat162float(w_row[col_sub]), acc_m);
      }
      sm.cta_sum[tid] = -acc_m;
    }
    __syncthreads();
  }
  if constexpr (MODE == 3) {
    // Wait for prior PDL attention kernel to finish writing O_128 before reading X!
    pdl_wait();
  }

  // Warp-private sA load: warp `wid` loads its OWN 16 rows (wid*16 .. wid*16+15) ->
  // ZERO cross-warp dependency on sA -> eliminates ALL 7-8 __syncthreads() per tile!
  // For MODE 0/1, cross-tile cp.async pipeline overlaps next tile's ks=0 with ks=3 MMA + epilogue.
  constexpr bool XPIPE = (MODE == 0 || MODE == 1);
  auto load_a_stage = [&](int blk_base, int stage_k, int buf) __attribute__((always_inline)) {
    const int c   = tid & 3;               // 0..3
    const int r0  = wid * 16 + (lane >> 2);// warp-private rows 0..7
    const int r1  = r0 + 8;                // warp-private rows 8..15
    const int k_c = stage_k * 4 + c;       // 0..15 uint4 col in X
    const int g0  = blk_base + r0;
    const int g1  = blk_base + r1;
    cp_async_cg_16_z(&sm.sA[buf][r0][c ^ ((r0 >> 1) & 3)],
                     &X_bh[size_t(g0 < N_valid ? g0 : 0) * 16 + k_c],
                     (g0 < N_valid) ? 16 : 0);
    cp_async_cg_16_z(&sm.sA[buf][r1][c ^ ((r1 >> 1) & 3)],
                     &X_bh[size_t(g1 < N_valid ? g1 : 0) * 16 + k_c],
                     (g1 < N_valid) ? 16 : 0);
    cp_async_commit();
  };

  // Precompute lane addresses for ldmatrix_x4 on sA and sW
  const int a_r   = wid * 16 + ((lane & 8) ? 8 : 0) + (lane & 7);
  const int a_c0  = ((lane >> 4) & 1);
  const int a_swz_lo = a_c0 ^ ((a_r >> 1) & 3);
  const int a_swz_hi = (a_c0 + 2) ^ ((a_r >> 1) & 3);
  const int w_k_off  = ((lane & 8) ? 8 : 0) + (lane & 7);
  const int w_c_off  = (lane >> 4) & 1;
  const int wt_n_off = ((lane >> 4) & 1) * 8 + (lane & 7);
  const int wt_c_off = (lane >> 3) & 1;

  if constexpr (XPIPE) {
    if (chunk < T) load_a_stage(chunk * 128, 0, 0);
  }

  for (int blk = chunk; blk < T; blk += nchunks) {
    const int blk_base = blk * 128;

    // Prologue: load K stage 0 into buf 0 (already in flight when XPIPE)
    if constexpr (!XPIPE) {
      load_a_stage(blk_base, 0, 0);
    }

    float acc[16][4];
    if constexpr (MODE == 1) {
      #pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        float2 neg_yb = reinterpret_cast<const float2*>(&sm.cta_sum[0])[nt * 4 + qid];
        acc[nt][0] = neg_yb.x; acc[nt][1] = neg_yb.y;
        acc[nt][2] = neg_yb.x; acc[nt][3] = neg_yb.y;
      }
    } else {
      #pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
      }
    }

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      int cur_buf = ks & 1;
      int nxt_buf = cur_buf ^ 1;
      if (ks + 1 < 4) {
        load_a_stage(blk_base, ks + 1, nxt_buf);
        cp_async_wait<1>();
      } else {
        if constexpr (XPIPE) {
          if (blk + nchunks < T) {
            load_a_stage((blk + nchunks) * 128, 0, 0);
            cp_async_wait<1>();
          } else {
            cp_async_wait<0>();
          }
        } else {
          cp_async_wait<0>();
        }
      }
      __syncwarp();

      // 2 K-substeps of 16 per 32-col stage
      #pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        uint32_t a0, a1, a2, a3;
        int swz_a = (kh == 0) ? a_swz_lo : a_swz_hi;
        ldmatrix_x4(a0, a1, a2, a3, &sm.sA[cur_buf][a_r][swz_a]);

        if constexpr (MODE == 3) {
          // Y = X @ W^T: sW is row-major [N=128, K=128] -> ldmatrix_x4 (NO .trans!)
          const int wc = ks * 4 + kh * 2 + wt_c_off;
          uint32_t b0, b1, b2, b3;
          ldmatrix_x4(b0, b1, b2, b3, &sm.sW[wt_n_off][wc ^ (wt_n_off & 7)]);
          #pragma unroll
          for (int np = 0; np < 8; ++np) {
            uint32_t nb0, nb1, nb2, nb3;
            if (np + 1 < 8) {
              int nwn = (np + 1) * 16 + wt_n_off;
              ldmatrix_x4(nb0, nb1, nb2, nb3, &sm.sW[nwn][wc ^ (nwn & 7)]);
            }
            int nt0 = np * 2;
            int nt1 = np * 2 + 1;
            mma_bf16_m16n8k16(
                acc[nt0][0], acc[nt0][1], acc[nt0][2], acc[nt0][3],
                a0, a1, a2, a3, b0, b1,
                acc[nt0][0], acc[nt0][1], acc[nt0][2], acc[nt0][3]);
            mma_bf16_m16n8k16(
                acc[nt1][0], acc[nt1][1], acc[nt1][2], acc[nt1][3],
                a0, a1, a2, a3, b2, b3,
                acc[nt1][0], acc[nt1][1], acc[nt1][2], acc[nt1][3]);
            b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
          }
        } else {
          const int k_base = ks * 32 + kh * 16;
          const int wk     = k_base + w_k_off;

          uint32_t b0, b1, b2, b3;
          ldmatrix_x4_trans(b0, b1, b2, b3, &sm.sW[wk][w_c_off ^ (wk & 7)]);

          #pragma unroll
          for (int np = 0; np < 8; ++np) {
            uint32_t nb0, nb1, nb2, nb3;
            if (np + 1 < 8) {
              int nc = (np + 1) * 2 + w_c_off;
              ldmatrix_x4_trans(nb0, nb1, nb2, nb3, &sm.sW[wk][nc ^ (wk & 7)]);
            }
            int nt0 = np * 2;
            int nt1 = np * 2 + 1;
            mma_bf16_m16n8k16(
                acc[nt0][0], acc[nt0][1], acc[nt0][2], acc[nt0][3],
                a0, a1, a2, a3, b0, b1,
                acc[nt0][0], acc[nt0][1], acc[nt0][2], acc[nt0][3]);
            mma_bf16_m16n8k16(
                acc[nt1][0], acc[nt1][1], acc[nt1][2], acc[nt1][3],
                a0, a1, a2, a3, b2, b3,
                acc[nt1][0], acc[nt1][1], acc[nt1][2], acc[nt1][3]);
            b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
          }
        }
      }
      if (ks + 1 < 4) __syncwarp();
    }

    // Epilogue: convert acc[16][4] -> BF16x2, store Y coalesced (uint4 via 4-lane SHFL), update stats!
    const int r0 = blk_base + wid * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = (r0 < N_valid);
    const bool v1 = (r1 < N_valid);

    __nv_bfloat162 b0_arr[16], b1_arr[16];
    const __nv_bfloat162 zero2 = __float2bfloat162_rn(0.0f);
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      b0_arr[nt] = v0 ? __floats2bfloat162_rn(acc[nt][0], acc[nt][1]) : zero2;
      b1_arr[nt] = v1 ? __floats2bfloat162_rn(acc[nt][2], acc[nt][3]) : zero2;
    }

    // Wait for prior PDL kernel (e.g. previous chunk's pack_qk reading rot_buf) before writing Y!
    // Allows W_qk + first K-tile MMA to overlap completely with prior pack kernel's quantization!
    // When wait_prior_pdl == 0 (e.g. MODE 2 writing disjoint V_rot_alloc), zero stall!
    if constexpr (MODE != 3) {
      if (wait_prior_pdl == 1 && blk == chunk) {
        pdl_wait();
      }
    }

    // Clean exact 4x4 quad transpose via 3 XOR shuffles -> 100% coalesced 128-bit (uint4) stores, 0 stack frame!
    auto store_row_u4 = [&](int row_idx, bool valid, const __nv_bfloat162 b[16]) __attribute__((always_inline)) {
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        uint32_t x0 = *reinterpret_cast<const uint32_t*>(&b[q * 4 + 0]);
        uint32_t x1 = *reinterpret_cast<const uint32_t*>(&b[q * 4 + 1]);
        uint32_t x2 = *reinterpret_cast<const uint32_t*>(&b[q * 4 + 2]);
        uint32_t x3 = *reinterpret_cast<const uint32_t*>(&b[q * 4 + 3]);
        uint32_t s0 = (qid == 0) ? x0 : ((qid == 1) ? x1 : ((qid == 2) ? x2 : x3));
        uint32_t s1 = (qid == 0) ? x1 : ((qid == 1) ? x0 : ((qid == 2) ? x3 : x2));
        uint32_t s2 = (qid == 0) ? x2 : ((qid == 1) ? x3 : ((qid == 2) ? x0 : x1));
        uint32_t s3 = (qid == 0) ? x3 : ((qid == 1) ? x2 : ((qid == 2) ? x1 : x0));
        uint32_t t0 = s0;
        uint32_t t1 = __shfl_xor_sync(0xffffffff, s1, 1);
        uint32_t t2 = __shfl_xor_sync(0xffffffff, s2, 2);
        uint32_t t3 = __shfl_xor_sync(0xffffffff, s3, 3);
        uint32_t w0 = (qid == 0) ? t0 : ((qid == 1) ? t1 : ((qid == 2) ? t2 : t3));
        uint32_t w1 = (qid == 0) ? t1 : ((qid == 1) ? t0 : ((qid == 2) ? t3 : t2));
        uint32_t w2 = (qid == 0) ? t2 : ((qid == 1) ? t3 : ((qid == 2) ? t0 : t1));
        uint32_t w3 = (qid == 0) ? t3 : ((qid == 1) ? t2 : ((qid == 2) ? t1 : t0));
        if (valid) {
          uint4* dst_u4 = &Y_bh[size_t(row_idx) * 16 + q * 4 + qid];
          if constexpr (MODE == 3) {
            // MODE 3 writes final attention output: streaming store (evict-first) keeps O_128 hot in L2!
            asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                         :: "l"(dst_u4), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
          } else {
            *dst_u4 = make_uint4(w0, w1, w2, w3);
          }
        }
      }
    };
    store_row_u4(r0, v0, b0_arr);
    store_row_u4(r1, v1, b1_arr);

    if constexpr (MODE == 3) {
      // Warp-private sA: zero inter-tile __syncthreads()!
    } else if constexpr (MODE == 0 || MODE == 1) {
      #pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        q_amax2 = __hmax2(q_amax2, __habs2(b0_arr[nt]));
        q_amax2 = __hmax2(q_amax2, __habs2(b1_arr[nt]));
      }
    } else {
      // MODE == 2 (V_BLOCK128_MU_AMAX):
      // Warps finished ks==3 independently -> 1 CTA sync before reusing sA[0] as sm.red!
      __syncthreads();
      #pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        float2 f0 = bf16x2_to_f32x2_fast(b0_arr[nt]);
        float2 f1 = bf16x2_to_f32x2_fast(b1_arr[nt]);
        float ws0 = f0.x + f1.x;
        float ws1 = f0.y + f1.y;
        __nv_bfloat162 wmn = __hmin2(b0_arr[nt], b1_arr[nt]);
        __nv_bfloat162 wmx = __hmax2(b0_arr[nt], b1_arr[nt]);
        #pragma unroll
        for (int off = 4; off <= 16; off <<= 1) {
          ws0 += __shfl_xor_sync(0xffffffff, ws0, off);
          ws1 += __shfl_xor_sync(0xffffffff, ws1, off);
          uint32_t pm = __shfl_xor_sync(0xffffffff, *reinterpret_cast<const uint32_t*>(&wmn), off);
          uint32_t px = __shfl_xor_sync(0xffffffff, *reinterpret_cast<const uint32_t*>(&wmx), off);
          wmn = __hmin2(wmn, *reinterpret_cast<const __nv_bfloat162*>(&pm));
          wmx = __hmax2(wmx, *reinterpret_cast<const __nv_bfloat162*>(&px));
        }
        if (g == 0) {
          int col2 = nt * 4 + qid;  // 0..63
          sm.red.w_sum[wid][col2 * 2 + 0] = ws0;
          sm.red.w_sum[wid][col2 * 2 + 1] = ws1;
          sm.red.w_mn2[wid][col2]         = wmn;
          sm.red.w_mx2[wid][col2]         = wmx;
        }
      }
      __syncthreads();
      // MODE == 2: LDS.64 float2 loads on w_sum -> 0 bank conflicts!
      if (tid < 64) {
        int col2 = tid;
        auto ld_s2 = [&](int w) __attribute__((always_inline)) {
          return reinterpret_cast<const float2*>(&sm.red.w_sum[w][0])[col2];
        };
        float2 a0 = ld_s2(0), a1 = ld_s2(1), a2 = ld_s2(2), a3 = ld_s2(3);
        float2 a4 = ld_s2(4), a5 = ld_s2(5), a6 = ld_s2(6), a7 = ld_s2(7);
        float mu0 = ((a0.x + a1.x) + (a2.x + a3.x) + (a4.x + a5.x) + (a6.x + a7.x)) * (1.0f / 128.0f);
        float mu1 = ((a0.y + a1.y) + (a2.y + a3.y) + (a4.y + a5.y) + (a6.y + a7.y)) * (1.0f / 128.0f);
        __nv_bfloat162 mn2 = __hmin2(
            __hmin2(__hmin2(sm.red.w_mn2[0][col2], sm.red.w_mn2[1][col2]), __hmin2(sm.red.w_mn2[2][col2], sm.red.w_mn2[3][col2])),
            __hmin2(__hmin2(sm.red.w_mn2[4][col2], sm.red.w_mn2[5][col2]), __hmin2(sm.red.w_mn2[6][col2], sm.red.w_mn2[7][col2])));
        __nv_bfloat162 mx2 = __hmax2(
            __hmax2(__hmax2(sm.red.w_mx2[0][col2], sm.red.w_mx2[1][col2]), __hmax2(sm.red.w_mx2[2][col2], sm.red.w_mx2[3][col2])),
            __hmax2(__hmax2(sm.red.w_mx2[4][col2], sm.red.w_mx2[5][col2]), __hmax2(sm.red.w_mx2[6][col2], sm.red.w_mx2[7][col2])));
        float2* mu_f2 = reinterpret_cast<float2*>(mu_tilde + (size_t(bh) * T + blk) * 128);
        mu_f2[col2] = make_float2(mu0, mu1);
        float2 mnf = bf16x2_to_f32x2_fast(mn2);
        float2 mxf = bf16x2_to_f32x2_fast(mx2);
        float am = fmaxf(fmaxf(mxf.x - mu0, mu0 - mnf.x), fmaxf(mxf.y - mu1, mu1 - mnf.y));
        v_cta_amax = fmaxf(v_cta_amax, am);
      }
      if (blk + nchunks < T) __syncthreads();  // ensure sm.red reads finish before next tile reuses sA[0]
    }
  }

  // Final CTA-level stats output (early pdl_trigger lets next kernel launch CTAs during stats tail!)
  if constexpr (MODE == 3) {
    return;
  } else if constexpr (MODE == 0 || MODE == 1) {
    pdl_trigger();
    float2 am_f = bf16x2_to_f32x2_fast(q_amax2);
    float local_amax = fmaxf(am_f.x, am_f.y);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffff, local_amax, off));
    __syncthreads();
    if (lane == 0) sm.cta_sum[wid] = local_amax;
    __syncthreads();
    if (tid < 32) {
      float v = (tid < 8) ? sm.cta_sum[tid] : 0.0f;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
      if (tid == 0) atomicMax(&amax_out[bh], __float_as_uint(v));
    }
  } else {
    // Transitive PDL safety: if we overlapped pack_qk<K> (wait_prior_pdl==0), ensure pack_qk<K>
    // has completely exited BEFORE triggering pack_v_transposed -> subfold_attn_sm120!
    if (!wait_prior_pdl) {
      pdl_wait();
    }
    pdl_trigger();
    // MODE == 2: reduce v_cta_amax across tid < 64 (2 warps) -> 1 atomicMax per CTA!
    if (tid < 64) {
      float am = v_cta_amax;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, off));
      if (lane == 0) sm.cta_sum[wid] = am;
    }
    __syncthreads();
    if (tid == 0) {
      float g_am = fmaxf(sm.cta_sum[0], sm.cta_sum[1]);
      atomicMax(&amax_out[bh], __float_as_uint(g_am));
    }
  }
}

static int default_rot128_nchunks(int BH, int T) {
  if (BH <= 0) BH = 1;
  // Exact 1-wave fit (2 CTAs/SM x 188 SMs = 376 CTAs -> floor(376/BH) avoids 8-CTA wave tail!)
  int nchunks = 376 / BH;
  if (nchunks > T) nchunks = T;
  if (nchunks < 1) nchunks = 1;
  return nchunks;
}

template <int MODE>
static void launch_bmm_rot128_impl(
    const void* X, const void* W, void* Y,
    float* amax_out, const float* k_mean_raw, float* mu_tilde,
    int BH, int N_valid, int T, int nchunks, int wait_prior_pdl, int k_mean_nchunks,
    cudaStream_t stream) {
  constexpr size_t smem_bytes = sizeof(BmmRot128Smem);
  int device = 0;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  static std::atomic<uint64_t> configured_mask{0};
  const uint64_t dev_bit = (device >= 0 && device < 64) ? (uint64_t(1) << device) : 0;
  if (dev_bit == 0 || (configured_mask.load(std::memory_order_acquire) & dev_bit) == 0) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        bmm_rot128_stats_kernel<MODE>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    if (dev_bit != 0) configured_mask.fetch_or(dev_bit, std::memory_order_release);
  }
  C10_CUDA_CHECK(launch_kernel_pdl(
      bmm_rot128_stats_kernel<MODE>, dim3(BH, nchunks), dim3(256), smem_bytes, stream,
      reinterpret_cast<const __nv_bfloat16*>(X),
      reinterpret_cast<const __nv_bfloat16*>(W),
      reinterpret_cast<__nv_bfloat16*>(Y),
      reinterpret_cast<uint32_t*>(amax_out),
      k_mean_raw, mu_tilde, N_valid, T, wait_prior_pdl, k_mean_nchunks));
}

void launch_bmm_rot128_q_amax(
    const void* X, const void* W, void* Y, float* amax_q,
    int BH, int N_valid, int wait_prior_pdl, cudaStream_t stream) {
  int T = (N_valid + 127) / 128;
  launch_bmm_rot128_impl<0>(X, W, Y, amax_q, nullptr, nullptr,
                            BH, N_valid, T, default_rot128_nchunks(BH, T), wait_prior_pdl, 0, stream);
}

void launch_bmm_rot128_k_centered_amax(
    const void* X, const void* W, void* Y,
    float* amax_k, const float* k_mean_raw,
    int BH, int N_valid, int wait_prior_pdl, cudaStream_t stream,
    int k_mean_nchunks) {
  int T = (N_valid + 127) / 128;
  launch_bmm_rot128_impl<1>(X, W, Y, amax_k, k_mean_raw, nullptr,
                            BH, N_valid, T, default_rot128_nchunks(BH, T), wait_prior_pdl, k_mean_nchunks, stream);
}

void launch_bmm_rot128_v_stats(
    const void* X, const void* W, void* Y, float* mu_tilde, float* amax_v,
    int BH, int N_valid, int wait_prior_pdl, cudaStream_t stream) {
  int T = (N_valid + 127) / 128;
  launch_bmm_rot128_impl<2>(X, W, Y, amax_v, nullptr, mu_tilde,
                            BH, N_valid, T, default_rot128_nchunks(BH, T), wait_prior_pdl, 0, stream);
}

void launch_bmm_rot128_wt(
    const void* X, const void* W, void* Y,
    int BH, int N_valid, cudaStream_t stream) {
  int T = (N_valid + 127) / 128;
  // For medium-T, multi-head L2-hot OutRot (e.g. Flux3/ZImg/H3Img rV=32: BH>=20, 64<=T<=256),
  // 4 full waves (376*4/BH) eliminates single-wave per-CTA tile tail overhang while keeping >=2 tiles/CTA.
  // Otherwise pick wave count w in 1..4 maximizing SM utilization with >=8 tiles/CTA.
  int best_nc = default_rot128_nchunks(BH, T);
  int nc4 = (376 * 4) / BH;
  if (BH >= 20 && T >= 64 && T <= 256 && nc4 <= T && nc4 >= 1 && (T / nc4) >= 2) {
    best_nc = nc4;
  } else {
    float best_eff = float(BH * best_nc) / float(((BH * best_nc + 375) / 376) * 376);
    for (int w = 2; w <= 4; ++w) {
      int nc = (376 * w) / BH;
      if (nc > T) nc = T;
      if (nc < 1 || (T / nc) < 8) continue;
      int total_ctas = BH * nc;
      int waves = (total_ctas + 375) / 376;
      float eff = float(total_ctas) / float(waves * 376);
      if (eff > best_eff + 0.03f) {
        best_eff = eff;
        best_nc = nc;
      }
    }
  }
  launch_bmm_rot128_impl<3>(X, W, Y, nullptr, nullptr, nullptr,
                            BH, N_valid, T, best_nc, 1, 0, stream);
}

}  // namespace subfold
