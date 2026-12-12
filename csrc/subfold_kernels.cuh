#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace subfold {

// ============================================================================
// Statistics, Smoothing, and Block-128 Centering (subfold_stats.cu)
// ============================================================================
void launch_compute_s_glob_3(
    const void* Q_rot, const void* K_rot, const void* V_rot,
    float* s_q, float* s_k, float* s_v,
    int BH, int N_q, int N_k, cudaStream_t stream);

void launch_single_sglob(
    const void* X_rot, float* s_out, int BH, int N, int N_valid, cudaStream_t stream);

int k_smooth_stats_l2_nchunks(int BH, int N_valid);

void launch_k_smooth_stats_l2(
    const void* K_rot, float* s_k, float* k_mean_rot, float* k_partials,
    int BH, int N, int N_valid, int nchunks, cudaStream_t stream);

void launch_qk_smooth_stats(
    const void* Q_rot, const void* K_rot,
    float* s_q, float* s_k, float* k_mean_rot,
    int BH, int N, int N_valid, cudaStream_t stream);

void launch_qk_global_smooth_bk(
    const void* Q_rot, const void* K_rot,
    float* s_q, float* s_k, float* q_mean_rot, float* k_mean_rot, void* b_k,
    int BH, int N_q_stride, int N_q_valid, int N_k_stride, int N_k_pad, int N_k_valid, cudaStream_t stream);

void launch_block128_center(
    const void* X, void* X_c, void* X_bar, int BH, int N, cudaStream_t stream);

void launch_block128_mu_amax_only(
    const void* V_rot, float* mu_tilde, float* amax_v,
    int BH, int N_stride, int N_valid, cudaStream_t stream);

void launch_block128_center_f32_sglob(
    const void* V_rot, void* V_rot_c, float* mu_tilde, float* s_v,
    int BH, int N_stride, int N_valid, cudaStream_t stream);

void launch_fast_mean_dim1_bf16(
    const void* X, void* mean_out, float* part_sum,
    int BH, int N, int nchunks, cudaStream_t stream);

void launch_fast_mean_dim1_f32(
    const void* X, float* mean_out, float* part_sum,
    int BH, int N, int nchunks, cudaStream_t stream);

void launch_mean_dim1_partials_only(
    const void* X, float* part_sum,
    int BH, int N, int nchunks, cudaStream_t stream);

// ============================================================================
// BF16 TensorCore Rotation GEMM + Fused Stats (subfold_rotate.cu)
// ============================================================================
void launch_bmm_rot128_q_amax(
    const void* X, const void* W, void* Y, float* amax_q,
    int BH, int N_valid, int wait_prior_pdl, cudaStream_t stream);

void launch_bmm_rot128_k_centered_amax(
    const void* X, const void* W, void* Y,
    float* amax_k, const float* k_mean_raw,
    int BH, int N_valid, int wait_prior_pdl, cudaStream_t stream,
    int k_mean_nchunks = 0);

void launch_bmm_rot128_v_stats(
    const void* X, const void* W, void* Y, float* mu_tilde, float* amax_v,
    int BH, int N_valid, int wait_prior_pdl, cudaStream_t stream);

void launch_bmm_rot128_wt(
    const void* X, const void* W, void* Y,
    int BH, int N_valid, cudaStream_t stream);

// ============================================================================
// Dual-NVFP4 Packing (subfold_pack.cu)
// ============================================================================
void launch_pack_qk_192(
    const void* X_rot, void* X_fp4, void* X_sf, const float* s_glob,
    const float* mean_per_bh,
    int BH, int N_stride, int N_pad, int N_valid, bool is_q, bool use_4over6, cudaStream_t stream);

void launch_pack_qk_192_pdl(
    const void* X_rot, void* X_fp4, void* X_sf, const float* s_or_amax, float* s_glob_out,
    const float* mean_per_bh,
    int BH, int N_stride, int N_pad, int N_valid, bool is_q, bool use_4over6, bool read_amax, bool pdl_preload, cudaStream_t stream);

void launch_pack_v_transposed(
    const void* V_rot, void* V_fp4_t, void* V_sf_t, const float* s_glob,
    const float* mu_tilde,
    int BH, int N_stride, int N_pad, int N_valid, bool use_4over6, bool v_fold, cudaStream_t stream);

void launch_pack_v_transposed_pdl(
    const void* V_rot, void* V_fp4_t, void* V_sf_t, const float* amax_v, float* s_v_out,
    const float* mu_tilde,
    int BH, int N_stride, int N_pad, int N_valid, bool use_4over6, bool v_fold, bool early_trigger, bool pdl_preload,
    cudaStream_t stream);

// ============================================================================
// Subspace Basis Estimation (subfold_basis.cu)
// ============================================================================
void launch_basis_subsample_qkv(
    const void* Q_in, const void* K_in, const void* V_in,
    const void* q_mean, const void* k_mean,
    void* qs_out, void* ks_out, void* vs_out, float* vn_out,
    int BH, int N, int n_blks, int blk_stride, int n_sel_blks, int rem, int N_sub,
    cudaStream_t stream, bool km_is_f32 = false);

void launch_basis_subsample_single(
    const void* X_in, const void* x_mean,
    void* xs_out,
    int BH, int N, int n_blks, int blk_stride, int n_sel_blks, int rem, int N_sub,
    cudaStream_t stream);

void launch_basis_subsample_kv(
    const void* K_in, const void* V_in, const void* k_mean,
    void* ks_out, void* vs_out, float* vn_out,
    int BH, int N, int n_blks, int blk_stride, int n_sel_blks, int rem, int N_sub,
    cudaStream_t stream, bool km_is_f32 = false);

void launch_fast_vmed_f32(
    const float* vn, float* vmed_out,
    int BH, int N_sub, int stride, cudaStream_t stream);

void launch_batched_cholesky_trsm(
    const float* G, const float* Y, float* out, int32_t* bad_flag,
    int M, int K, float eps_rel, float eps_abs, cudaStream_t stream);

void launch_batched_chol_qr32(
    const float* Y, float* out, int32_t* bad_flag,
    int M, float eps_rel, float eps_abs, bool two_pass, cudaStream_t stream);

void launch_fused_ortho_complement_96(
    const float* U32, float* U_perp, int M, cudaStream_t stream);

void launch_scale_ks_by_vn_inplace(
    void* ks, const float* vn, const float* vmed, float* tok_p2m_out,
    int BH, int N_sub, cudaStream_t stream);

void launch_fused_subspace_and_ortho(
    const void* CQ, const void* CK, const void* CV,
    float* U32_out, float* U_perp_out,
    int BH, bool has_v, bool is_bf16, int basis_mode, int n_iter, cudaStream_t stream);

void launch_pack_W_bf16_fwht(
    const float* U_perp_rot, const float* U_perp_v, const float* U32,
    void* W_out, int BH, bool has_v, cudaStream_t stream);

// ============================================================================
// SM120 NVFP4 Attention Kernel & PTX MMA Unit Test (subfold_attn_sm120.cu)
// ============================================================================
void launch_test_mma_nvfp4(
    const void* A_fp4, const void* A_sf, const void* B_fp4, const void* B_sf,
    void* C_out, cudaStream_t stream);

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
    cudaStream_t stream);

}  // namespace subfold
