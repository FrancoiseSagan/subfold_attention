#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace subfold {

// ============================================================================
// SM120 NVFP4 + TMA + Warp-Specialization Low-Level PTX Primitives
// Target: sm_120a (Blackwell RTX PRO 6000 / RTX 5090, CUDA 12.8+ / 13.x)
// ============================================================================

// Involution pi32 within every 32-token KV block:
// Maps logical column (8*q + 2*tid + b) <-> packed V^T column (8*tid + 2*q + b).
// Eliminates ALL cross-lane quad_transpose_bytes shuffles for online P quantization!
__device__ __forceinline__ int pi32(int j) {
  return (j & ~31) | ((j & 6) << 2) | ((j & 24) >> 2) | (j & 1);
}

// Fast bit-exact BF16x2 -> FP32x2 unpack (2 SASS insts: SHF.L + LOP3, vs CUDA's 3-inst IMAD+PRMT+IMAD!)
__device__ __forceinline__ float2 bf16x2_to_f32x2_fast(uint32_t raw) {
  return make_float2(__uint_as_float(raw << 16), __uint_as_float(raw & 0xFFFF0000u));
}

__device__ __forceinline__ float2 bf16x2_to_f32x2_fast(__nv_bfloat162 b) {
  uint32_t raw = *reinterpret_cast<const uint32_t*>(&b);
  return make_float2(__uint_as_float(raw << 16), __uint_as_float(raw & 0xFFFF0000u));
}

// Convert 4 FP32 values (f0..f3) to 4 packed E2M1 (4-bit) nibbles in uint16_t.
__device__ __forceinline__ uint16_t cvt_f32x4_to_e2m1x4(
    float f0, float f1, float f2, float f3) {
  uint16_t out;
  asm(
      "{\n"
      ".reg .b8 byte0, byte1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 byte1, %4, %3;\n"
      "mov.b16 %0, {byte0, byte1};\n"
      "}\n"
      : "=h"(out)
      : "f"(f0), "f"(f1), "f"(f2), "f"(f3));
  return out;
}

// Convert 8 FP32 values (f0..f7) to 8 packed E2M1 (4-bit) nibbles in uint32_t.
__device__ __forceinline__ uint32_t cvt_f32x8_to_e2m1x8(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7) {
  uint32_t out;
  asm(
      "{\n"
      ".reg .b8 byte0, byte1, byte2, byte3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 byte1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 byte2, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32 byte3, %8, %7;\n"
      "mov.b32 %0, {byte0, byte1, byte2, byte3};\n"
      "}\n"
      : "=r"(out)
      : "f"(f0), "f"(f1), "f"(f2), "f"(f3),
        "f"(f4), "f"(f5), "f"(f6), "f"(f7));
  return out;
}

// Convert 2 E2M1 nibbles in low byte (lo -> f0, hi -> f1) to 2 FP32 values via native SM120 PTX.
__device__ __forceinline__ void cvt_e2m1x2_to_f32x2(uint8_t byte_val, float& f0, float& f1) {
  uint32_t h2;
  asm(
      "{\n"
      ".reg .b8 b0;\n"
      "cvt.u8.u32 b0, %1;\n"
      "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "}\n"
      : "=r"(h2)
      : "r"(uint32_t(byte_val)));
  float2 res = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  f0 = res.x;
  f1 = res.y;
}

// Convert 4 packed E2M1x2 bytes (8 FP4 values) to 8 FP32 values via E2M1->FP16x2 PTX.
__device__ __forceinline__ void cvt_e2m1x8_to_f32x8(uint32_t packed, float out[8]) {
  uint32_t h0, h1, h2, h3;
  asm(
      "{\n"
      ".reg .b8 b0, b1, b2, b3;\n"
      "mov.b32 {b0, b1, b2, b3}, %4;\n"
      "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
      "}\n"
      : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
      : "r"(packed));
  float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  float2 f45 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  float2 f67 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
  out[0] = f01.x; out[1] = f01.y;
  out[2] = f23.x; out[3] = f23.y;
  out[4] = f45.x; out[5] = f45.y;
  out[6] = f67.x; out[7] = f67.y;
}

// Native SM120 PTX: convert 2 non-negative floats (f0 -> low byte, f1 -> high byte) to E4M3FNx2.
__device__ __forceinline__ uint16_t cvt_f32x2_to_ue4m3x2_nonneg(float f0, float f1) {
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(f0), "f"(f1));
  return out;
}

__device__ __forceinline__ uint16_t cvt_f32x2_to_ue4m3x2(float f0, float f1) {
  return cvt_f32x2_to_ue4m3x2_nonneg(fmaxf(f0, 0.0f), fmaxf(f1, 0.0f));
}

// Native SM120 PTX: convert 2 E4M3FN bytes (low byte -> f0, high byte -> f1) to 2 floats.
__device__ __forceinline__ void cvt_ue4m3x2_to_f32x2(uint16_t packed, float& f0, float& f1) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(packed));
  float2 res = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  f0 = res.x;
  f1 = res.y;
}

__device__ __forceinline__ uint8_t cvt_f32_to_ue4m3(float x) {
  uint16_t packed = cvt_f32x2_to_ue4m3x2(x, 0.0f);
  return static_cast<uint8_t>(packed & 0xffu);
}

__device__ __forceinline__ float cvt_ue4m3_to_f32(uint8_t b) {
  float f0, f1;
  cvt_ue4m3x2_to_f32x2(uint16_t(b), f0, f1);
  return f0;
}

// ============================================================================
// Fast FP32x2 Helpers (unrestricted register scheduling + --use_fast_math FTZ)
// ============================================================================
__device__ __forceinline__ float2 add_f32x2(float2 a, float2 b) {
  return make_float2(a.x + b.x, a.y + b.y);
}

__device__ __forceinline__ float2 mul_f32x2(float2 a, float2 b) {
  return make_float2(a.x * b.x, a.y * b.y);
}

__device__ __forceinline__ float2 fma_f32x2(float2 a, float2 b, float2 c) {
  return make_float2(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y));
}

__device__ __forceinline__ float ptx_exp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// Blackwell SM120 2x-throughput packed FP16x2 exp2 (ex2.approx.f16x2)!
// Input float2 x in (-inf, 11.4] -> output __half2 2^x in [0, 2688] with 10-bit precision (>60 dB).
__device__ __forceinline__ __half2 ptx_exp2_h2(float x0, float x1) {
  __half2 h = __floats2half2_rn(x0, x1);
  uint32_t out_u32;
  asm("ex2.approx.f16x2 %0, %1;"
      : "=r"(out_u32)
      : "r"(*reinterpret_cast<const uint32_t*>(&h)));
  return *reinterpret_cast<const __half2*>(&out_u32);
}

__device__ __forceinline__ float2 ptx_exp2_f16x2(float2 x) {
  return __half22float2(ptx_exp2_h2(x.x, x.y));
}

// Convert 4 __half2 (8 FP16 values in [0, 6]) directly to 8 packed E2M1 nibbles in uint32_t.
__device__ __forceinline__ uint32_t cvt_h2x4_to_e2m1x8(
    __half2 h0, __half2 h1, __half2 h2, __half2 h3) {
  float2 f0 = __half22float2(h0);
  float2 f1 = __half22float2(h1);
  float2 f2 = __half22float2(h2);
  float2 f3 = __half22float2(h3);
  return cvt_f32x8_to_e2m1x8(f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y);
}

// Fast packed FP16x2 sum of 4 __half2 values (3 HADD2 -> 1 H2F -> 1 FADD).
__device__ __forceinline__ float sum_h2x4(__half2 h0, __half2 h1, __half2 h2, __half2 h3) {
  __half2 s = __hadd2(__hadd2(h0, h1), __hadd2(h2, h3));
  float2 sf = __half22float2(s);
  return sf.x + sf.y;
}

// ============================================================================
// SM120 TMA (1D Bulk Copy), mbarrier, setmaxnreg & ldmatrix Primitives
// ============================================================================
__device__ __forceinline__ void mbarrier_init(uint64_t* mbar, uint32_t arrive_count) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(arrive_count));
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(addr), "r"(tx_bytes));
}

__device__ __forceinline__ void mbarrier_arrive(uint64_t* mbar) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(addr));
}

__device__ __forceinline__ void mbarrier_wait(uint64_t* mbar, uint32_t phase) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, 0x989680;\n"
      "@!P1 bra.uni LAB_WAIT;\n"
      "}\n"
      :: "r"(addr), "r"(phase));
}

__device__ __forceinline__ void tma_load_1d(
    void* smem_ptr, const void* gmem_ptr, uint64_t* mbar, uint32_t bytes) {
  uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  uint32_t m_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
      :: "r"(s_addr), "l"(gmem_ptr), "r"(bytes), "r"(m_addr) : "memory");
}

__device__ __forceinline__ uint64_t create_l2_evict_last_policy() {
  uint64_t policy;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(policy));
  return policy;
}

__device__ __forceinline__ void tma_load_1d_l2_keep(
    void* smem_ptr, const void* gmem_ptr, uint64_t* mbar, uint32_t bytes, uint64_t cache_policy) {
  uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  uint32_t m_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
      :: "r"(s_addr), "l"(gmem_ptr), "r"(bytes), "r"(m_addr), "l"(cache_policy) : "memory");
}

template <uint32_t N_REGS>
__device__ __forceinline__ void warpgroup_reg_dealloc() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N_REGS));
}

template <uint32_t N_REGS>
__device__ __forceinline__ void warpgroup_reg_alloc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N_REGS));
}

__device__ __forceinline__ bool elect_one_sync() {
  uint32_t pred = 0;
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "elect.sync _|p, 0xffffffff;\n"
      "selp.u32 %0, 1, 0, p;\n"
      "}\n"
      : "=r"(pred));
  return pred != 0;
}

template <int BAR_ID, int N_THREADS>
__device__ __forceinline__ void bar_sync_named() {
  asm volatile("bar.sync %0, %1;\n" :: "n"(BAR_ID), "n"(N_THREADS));
}

template <int BAR_ID, int N_THREADS>
__device__ __forceinline__ void bar_arrive_named() {
  asm volatile("bar.arrive %0, %1;\n" :: "n"(BAR_ID), "n"(N_THREADS));
}

// ============================================================================
// SM120 Programmatic Dependent Launch (PDL) Helpers (CUDA 12+ / SM 90+)
// ============================================================================
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

// Strictly ordered L1-cached global loads for PDL-dependent inputs:
// Prevents NVVM/ptxas from promoting const __restrict__ reads to LDG.E.CONSTANT
// and hoisting them above griddepcontrol.wait (pdl_wait)!
__device__ __forceinline__ float ld_global_ordered_f32(const float* p) {
  float v;
  asm volatile("ld.global.f32 %0, [%1];\n" : "=f"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ float4 ld_global_ordered_f32x4(const float4* p) {
  float4 v;
  asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];\n"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint4 ld_global_ordered_u32x4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

template <typename KernelFn, typename... Args>
inline cudaError_t launch_kernel_pdl(
    KernelFn kernel, dim3 grid, dim3 block, size_t smem_bytes, cudaStream_t stream,
    Args... args) {
  cudaLaunchConfig_t config = {};
  config.gridDim = grid;
  config.blockDim = block;
  config.dynamicSmemBytes = smem_bytes;
  config.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attr;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, kernel, args...);
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    const void* smem_ptr) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    const void* smem_ptr) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr));
}

__device__ __forceinline__ void cp_async_cg_16_z(
    void* smem_ptr, const void* gmem_ptr, int src_bytes) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
      :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// ============================================================================
// Single SM120 NVFP4 block-scaled MMA: D(16x8) = A(16x64) * B(8x64)^T + C(16x8)
// ============================================================================
template <uint16_t TID_B = 0>
__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t sfa, uint32_t sfb) {
  constexpr uint16_t bidA = 0;
  constexpr uint16_t tidA = 0;
  constexpr uint16_t bidB = 0;
  constexpr uint16_t tidB = TID_B;
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
      "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,  %1,  %2,  %3},"
      "{%4,  %5,  %6,  %7},"
      "{%8,  %9},"
      "{%10, %11, %12, %13},"
      "{%14},"
      "{%15, %16},"
      "{%17},"
      "{%18, %19};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3),
        "r"(sfa), "h"(bidA), "h"(tidA),
        "r"(sfb), "h"(bidB), "h"(tidB));
}

// 4-thread quad sum reduction (within lanes {4*g, 4*g+1, 4*g+2, 4*g+3})
__device__ __forceinline__ float quad_reduce_sum(float v) {
  v += __shfl_xor_sync(0xffffffff, v, 1);
  v += __shfl_xor_sync(0xffffffff, v, 2);
  return v;
}

// 4-thread quad (max, argmax) reduction with deterministic first-index tie-breaking
__device__ __forceinline__ void quad_reduce_max_argmax(float& val, int& idx) {
  float o_val = __shfl_xor_sync(0xffffffff, val, 1);
  int   o_idx = __shfl_xor_sync(0xffffffff, idx, 1);
  if (o_val > val || (o_val == val && o_idx < idx)) {
    val = o_val;
    idx = o_idx;
  }
  o_val = __shfl_xor_sync(0xffffffff, val, 2);
  o_idx = __shfl_xor_sync(0xffffffff, idx, 2);
  if (o_val > val || (o_val == val && o_idx < idx)) {
    val = o_val;
    idx = o_idx;
  }
}

// Fast zero-transpose online P quantization for a PAIR of 16-element groups
// (each thread holds 8 consecutive packed elements x[0..7] for row0 and y[0..7] for row1;
//  neighbor thread tid^1 holds the other 8 elements of the EXACT SAME group-16!).
// Returns packed uint32_t directly ready for mma_nvfp4_m16n8k64 (ZERO transpose SHFLs!).
template <bool USE_4OVER6>
__device__ __forceinline__ void quant_pair16_direct_e2m1(
    const float2 x[4], const float2 y[4],
    float amax_x_group16, float amax_y_group16,
    uint8_t& sf_x, uint32_t& px_u32,
    uint8_t& sf_y, uint32_t& py_u32) {
  // Inputs x, y are ALREADY scaled by S_P_GLOB = 2688.0f -> x, y in [0, 2688]!
  // Therefore amax / 6.0f is ALREADY in [0, 448] (exact UE4M3 scale factor!).
  uint16_t sf6_xy = cvt_f32x2_to_ue4m3x2_nonneg(amax_x_group16 * (1.0f / 6.0f),
                                                amax_y_group16 * (1.0f / 6.0f));
  float s6_x, s6_y;
  cvt_ue4m3x2_to_f32x2(sf6_xy, s6_x, s6_y);
  float inv6_x = (s6_x > 0.0f) ? (1.0f / s6_x) : 0.0f;
  float inv6_y = (s6_y > 0.0f) ? (1.0f / s6_y) : 0.0f;

  float2 ix6 = make_float2(inv6_x, inv6_x);
  float2 iy6 = make_float2(inv6_y, inv6_y);
  float2 sx0 = mul_f32x2(x[0], ix6), sx1 = mul_f32x2(x[1], ix6);
  float2 sx2 = mul_f32x2(x[2], ix6), sx3 = mul_f32x2(x[3], ix6);
  float2 sy0 = mul_f32x2(y[0], iy6), sy1 = mul_f32x2(y[1], iy6);
  float2 sy2 = mul_f32x2(y[2], iy6), sy3 = mul_f32x2(y[3], iy6);

  uint32_t px6 = cvt_f32x8_to_e2m1x8(sx0.x, sx0.y, sx1.x, sx1.y, sx2.x, sx2.y, sx3.x, sx3.y);
  uint32_t py6 = cvt_f32x8_to_e2m1x8(sy0.x, sy0.y, sy1.x, sy1.y, sy2.x, sy2.y, sy3.x, sy3.y);

  if constexpr (!USE_4OVER6) {
    sf_x = static_cast<uint8_t>(sf6_xy & 0xffu);
    sf_y = static_cast<uint8_t>(sf6_xy >> 8);
    px_u32 = px6;
    py_u32 = py6;
  } else {
    uint16_t sf4_xy = cvt_f32x2_to_ue4m3x2_nonneg(amax_x_group16 * 0.25f,
                                                  amax_y_group16 * 0.25f);
    float s4_x, s4_y;
    cvt_ue4m3x2_to_f32x2(sf4_xy, s4_x, s4_y);
    float inv4_x = (s4_x > 0.0f) ? (1.0f / s4_x) : 0.0f;
    float inv4_y = (s4_y > 0.0f) ? (1.0f / s4_y) : 0.0f;

    float2 ix4 = make_float2(inv4_x, inv4_x);
    float2 iy4 = make_float2(inv4_y, inv4_y);
    float2 rx0 = mul_f32x2(x[0], ix4), rx1 = mul_f32x2(x[1], ix4);
    float2 rx2 = mul_f32x2(x[2], ix4), rx3 = mul_f32x2(x[3], ix4);
    float2 ry0 = mul_f32x2(y[0], iy4), ry1 = mul_f32x2(y[1], iy4);
    float2 ry2 = mul_f32x2(y[2], iy4), ry3 = mul_f32x2(y[3], iy4);

    uint32_t px4 = cvt_f32x8_to_e2m1x8(rx0.x, rx0.y, rx1.x, rx1.y, rx2.x, rx2.y, rx3.x, rx3.y);
    uint32_t py4 = cvt_f32x8_to_e2m1x8(ry0.x, ry0.y, ry1.x, ry1.y, ry2.x, ry2.y, ry3.x, ry3.y);

    float dx6[8], dx4[8], dy6[8], dy4[8];
    cvt_e2m1x8_to_f32x8(px6, dx6);
    cvt_e2m1x8_to_f32x8(px4, dx4);
    cvt_e2m1x8_to_f32x8(py6, dy6);
    cvt_e2m1x8_to_f32x8(py4, dy4);

    float ex6 = 0.0f, ex4 = 0.0f, ey6 = 0.0f, ey4 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float d0 = x[i].x - dx6[2*i]*s6_x, d1 = x[i].y - dx6[2*i+1]*s6_x;
      ex6 += d0*d0 + d1*d1;
      float e0 = x[i].x - dx4[2*i]*s4_x, e1 = x[i].y - dx4[2*i+1]*s4_x;
      ex4 += e0*e0 + e1*e1;
      float f0 = y[i].x - dy6[2*i]*s6_y, f1 = y[i].y - dy6[2*i+1]*s6_y;
      ey6 += f0*f0 + f1*f1;
      float g0 = y[i].x - dy4[2*i]*s4_y, g1 = y[i].y - dy4[2*i+1]*s4_y;
      ey4 += g0*g0 + g1*g1;
    }
    ex6 += __shfl_xor_sync(0xffffffff, ex6, 1);
    ex4 += __shfl_xor_sync(0xffffffff, ex4, 1);
    ey6 += __shfl_xor_sync(0xffffffff, ey6, 1);
    ey4 += __shfl_xor_sync(0xffffffff, ey4, 1);

    bool u4x = (ex4 < ex6);
    sf_x   = u4x ? static_cast<uint8_t>(sf4_xy & 0xffu) : static_cast<uint8_t>(sf6_xy & 0xffu);
    px_u32 = u4x ? px4 : px6;

    bool u4y = (ey4 < ey6);
    sf_y   = u4y ? static_cast<uint8_t>(sf4_xy >> 8) : static_cast<uint8_t>(sf6_xy >> 8);
    py_u32 = u4y ? py4 : py6;
  }
}

}  // namespace subfold
