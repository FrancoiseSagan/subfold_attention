#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include "subfold_kernels.cuh"

// ============================================================================
// Statistics, Smoothing, and Block-128 Centering
// ============================================================================

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> compute_s_glob_3_cuda(
    torch::Tensor Q_rot, torch::Tensor K_rot, torch::Tensor V_rot) {
  TORCH_CHECK(Q_rot.is_cuda() && Q_rot.dtype() == torch::kBFloat16 && Q_rot.is_contiguous());
  TORCH_CHECK(K_rot.is_cuda() && K_rot.dtype() == torch::kBFloat16 && K_rot.is_contiguous());
  TORCH_CHECK(V_rot.is_cuda() && V_rot.dtype() == torch::kBFloat16 && V_rot.is_contiguous());
  const c10::cuda::CUDAGuard device_guard(Q_rot.device());
  int BH  = Q_rot.size(0);
  int N_q = Q_rot.size(1);
  int N_k = K_rot.size(1);
  TORCH_CHECK(K_rot.size(0) == BH && V_rot.size(0) == BH && V_rot.size(1) == N_k);
  auto opts = Q_rot.options().dtype(torch::kFloat32);
  auto s_q = torch::empty({BH}, opts);
  auto s_k = torch::empty({BH}, opts);
  auto s_v = torch::empty({BH}, opts);
  subfold::launch_compute_s_glob_3(
      Q_rot.data_ptr(), K_rot.data_ptr(), V_rot.data_ptr(),
      s_q.data_ptr<float>(), s_k.data_ptr<float>(), s_v.data_ptr<float>(),
      BH, N_q, N_k, c10::cuda::getCurrentCUDAStream().stream());
  return {s_q, s_k, s_v};
}

torch::Tensor single_sglob_cuda(torch::Tensor X_rot, int N_valid) {
  TORCH_CHECK(X_rot.is_cuda() && X_rot.dtype() == torch::kBFloat16 && X_rot.is_contiguous());
  const c10::cuda::CUDAGuard device_guard(X_rot.device());
  int BH = X_rot.size(0);
  int N  = X_rot.size(1);
  if (N_valid <= 0 || N_valid > N) N_valid = N;
  auto s_out = torch::empty({BH}, X_rot.options().dtype(torch::kFloat32));
  subfold::launch_single_sglob(
      X_rot.data_ptr(), s_out.data_ptr<float>(), BH, N, N_valid,
      c10::cuda::getCurrentCUDAStream().stream());
  return s_out;
}

std::tuple<torch::Tensor, torch::Tensor> k_smooth_stats_l2_cuda(torch::Tensor K_rot, int N_valid) {
  TORCH_CHECK(K_rot.is_cuda() && K_rot.dtype() == torch::kBFloat16 && K_rot.is_contiguous());
  const c10::cuda::CUDAGuard device_guard(K_rot.device());
  int BH = K_rot.size(0);
  int N  = K_rot.size(1);
  if (N_valid <= 0 || N_valid > N) N_valid = N;
  int nchunks = subfold::k_smooth_stats_l2_nchunks(BH, N_valid);
  auto opts = K_rot.options().dtype(torch::kFloat32);
  auto s_k = torch::empty({BH}, opts);
  auto k_mean_rot = torch::empty({BH, 128}, opts);
  auto k_partials = torch::empty({3, BH, nchunks, 128}, opts);
  subfold::launch_k_smooth_stats_l2(
      K_rot.data_ptr(), s_k.data_ptr<float>(), k_mean_rot.data_ptr<float>(),
      k_partials.data_ptr<float>(),
      BH, N, N_valid, nchunks, c10::cuda::getCurrentCUDAStream().stream());
  return {s_k, k_mean_rot};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> qk_smooth_stats_cuda(
    torch::Tensor Q_rot, torch::Tensor K_rot, int N_valid) {
  TORCH_CHECK(Q_rot.is_cuda() && Q_rot.dtype() == torch::kBFloat16 && Q_rot.is_contiguous());
  TORCH_CHECK(K_rot.is_cuda() && K_rot.dtype() == torch::kBFloat16 && K_rot.is_contiguous());
  const c10::cuda::CUDAGuard device_guard(Q_rot.device());
  int BH = Q_rot.size(0);
  int N  = Q_rot.size(1);
  if (N_valid <= 0 || N_valid > N) N_valid = N;
  auto opts = Q_rot.options().dtype(torch::kFloat32);
  auto s_q = torch::empty({BH}, opts);
  auto s_k = torch::empty({BH}, opts);
  auto k_mean_rot = torch::empty({BH, 128}, opts);
  subfold::launch_qk_smooth_stats(
      Q_rot.data_ptr(), K_rot.data_ptr(),
      s_q.data_ptr<float>(), s_k.data_ptr<float>(), k_mean_rot.data_ptr<float>(),
      BH, N, N_valid, c10::cuda::getCurrentCUDAStream().stream());
  return {s_q, s_k, k_mean_rot};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
qk_global_smooth_bk_cuda(torch::Tensor Q_rot, torch::Tensor K_rot, int N_valid, int N_q_valid) {
  TORCH_CHECK(Q_rot.is_cuda() && Q_rot.dtype() == torch::kBFloat16 && Q_rot.is_contiguous());
  TORCH_CHECK(K_rot.is_cuda() && K_rot.dtype() == torch::kBFloat16 && K_rot.is_contiguous());
  const c10::cuda::CUDAGuard device_guard(Q_rot.device());
  int BH = Q_rot.size(0);
  TORCH_CHECK(K_rot.size(0) == BH);
  int N_q_stride = Q_rot.size(1);
  int N_k_stride = K_rot.size(1);
  int N_k_valid  = (N_valid <= 0 || N_valid > N_k_stride) ? N_k_stride : N_valid;
  int N_q_val    = N_q_valid;
  if (N_q_val <= 0) {
    N_q_val = (N_q_stride == N_k_stride) ? N_k_valid : N_q_stride;
  }
  if (N_q_val > N_q_stride) N_q_val = N_q_stride;
  int N_k_pad = ((N_k_valid + 127) / 128) * 128;
  auto opts_f32 = Q_rot.options().dtype(torch::kFloat32);
  auto s_q = torch::empty({BH}, opts_f32);
  auto s_k = torch::empty({BH}, opts_f32);
  auto q_mean_rot = torch::empty({BH, 128}, opts_f32);
  auto k_mean_rot = torch::empty({BH, 128}, opts_f32);
  auto b_k = torch::empty({BH, N_k_pad}, Q_rot.options());  // BF16 [BH, N_k_pad]
  subfold::launch_qk_global_smooth_bk(
      Q_rot.data_ptr(), K_rot.data_ptr(),
      s_q.data_ptr<float>(), s_k.data_ptr<float>(),
      q_mean_rot.data_ptr<float>(), k_mean_rot.data_ptr<float>(), b_k.data_ptr(),
      BH, N_q_stride, N_q_val, N_k_stride, N_k_pad, N_k_valid, c10::cuda::getCurrentCUDAStream().stream());
  return {s_q, s_k, q_mean_rot, k_mean_rot, b_k};
}

std::tuple<torch::Tensor, torch::Tensor> block128_center_cuda(torch::Tensor X) {
  TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kBFloat16 && X.is_contiguous());
  TORCH_CHECK(X.dim() == 3 && X.size(2) == 128 && (X.size(1) % 128 == 0));
  const c10::cuda::CUDAGuard device_guard(X.device());
  int BH = X.size(0);
  int N  = X.size(1);
  auto X_c   = torch::empty_like(X);
  auto X_bar = torch::empty({BH, N / 128, 128}, X.options());
  subfold::launch_block128_center(
      X.data_ptr(), X_c.data_ptr(), X_bar.data_ptr(),
      BH, N, c10::cuda::getCurrentCUDAStream().stream());
  return {X_c, X_bar};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> block128_center_f32_sglob_cuda(
    torch::Tensor V_rot, int N_valid) {
  TORCH_CHECK(V_rot.is_cuda() && V_rot.dtype() == torch::kBFloat16 && V_rot.is_contiguous());
  TORCH_CHECK(V_rot.dim() == 3 && V_rot.size(2) == 128);
  const c10::cuda::CUDAGuard device_guard(V_rot.device());
  int BH = V_rot.size(0);
  int N_stride = V_rot.size(1);
  if (N_valid <= 0 || N_valid > N_stride) N_valid = N_stride;
  int T = (N_valid + 127) / 128;
  auto V_rot_c  = torch::empty_like(V_rot);
  auto opts_f32 = V_rot.options().dtype(torch::kFloat32);
  auto mu_tilde = torch::empty({BH, T, 128}, opts_f32);
  auto s_v_glob = torch::empty({BH}, opts_f32);
  subfold::launch_block128_center_f32_sglob(
      V_rot.data_ptr(), V_rot_c.data_ptr(),
      mu_tilde.data_ptr<float>(), s_v_glob.data_ptr<float>(),
      BH, N_stride, N_valid, c10::cuda::getCurrentCUDAStream().stream());
  return {V_rot_c, mu_tilde, s_v_glob};
}

std::tuple<torch::Tensor, torch::Tensor> v_block128_mu_sglob_cuda(
    torch::Tensor V_rot, int N_valid) {
  TORCH_CHECK(V_rot.is_cuda() && V_rot.dtype() == torch::kBFloat16 && V_rot.is_contiguous());
  TORCH_CHECK(V_rot.dim() == 3 && V_rot.size(2) == 128);
  const c10::cuda::CUDAGuard device_guard(V_rot.device());
  int BH = V_rot.size(0);
  int N_stride = V_rot.size(1);
  if (N_valid <= 0 || N_valid > N_stride) N_valid = N_stride;
  int T = (N_valid + 127) / 128;
  auto opts_f32 = V_rot.options().dtype(torch::kFloat32);
  auto mu_tilde = torch::empty({BH, T, 128}, opts_f32);
  auto s_v_glob = torch::empty({BH}, opts_f32);
  subfold::launch_block128_center_f32_sglob(
      V_rot.data_ptr(), nullptr,
      mu_tilde.data_ptr<float>(), s_v_glob.data_ptr<float>(),
      BH, N_stride, N_valid, c10::cuda::getCurrentCUDAStream().stream());
  return {mu_tilde, s_v_glob};
}

torch::Tensor fast_mean_dim1_bf16_cuda(torch::Tensor X) {
  TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kBFloat16 && X.is_contiguous());
  TORCH_CHECK(X.dim() == 3 && X.size(2) == 128);
  const c10::cuda::CUDAGuard device_guard(X.device());
  int BH = X.size(0);
  int N  = X.size(1);
  int nchunks = subfold::k_smooth_stats_l2_nchunks(BH, N);
  auto mean_out = torch::empty({BH, 128}, X.options());
  auto part_sum = torch::empty({BH, nchunks, 128}, X.options().dtype(torch::kFloat32));
  subfold::launch_fast_mean_dim1_bf16(
      X.data_ptr(), mean_out.data_ptr(), part_sum.data_ptr<float>(),
      BH, N, nchunks, c10::cuda::getCurrentCUDAStream().stream());
  return mean_out;
}

torch::Tensor fast_mean_dim1_f32_cuda(torch::Tensor X) {
  TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kBFloat16 && X.is_contiguous());
  TORCH_CHECK(X.dim() == 3 && X.size(2) == 128);
  const c10::cuda::CUDAGuard device_guard(X.device());
  int BH = X.size(0);
  int N  = X.size(1);
  int nchunks = subfold::k_smooth_stats_l2_nchunks(BH, N);
  auto opts_f32 = X.options().dtype(torch::kFloat32);
  auto mean_out = torch::empty({BH, 128}, opts_f32);
  auto part_sum = torch::empty({BH, nchunks, 128}, opts_f32);
  subfold::launch_fast_mean_dim1_f32(
      X.data_ptr(), mean_out.data_ptr<float>(), part_sum.data_ptr<float>(),
      BH, N, nchunks, c10::cuda::getCurrentCUDAStream().stream());
  return mean_out;
}

torch::Tensor fast_vmed_f32_cuda(torch::Tensor vn, int stride) {
  TORCH_CHECK(vn.is_cuda() && vn.dtype() == torch::kFloat32 && vn.is_contiguous());
  TORCH_CHECK(vn.dim() == 2 && stride >= 1);
  const c10::cuda::CUDAGuard device_guard(vn.device());
  int BH    = vn.size(0);
  int N_sub = vn.size(1);
  int M     = (N_sub + stride - 1) / stride;
  TORCH_CHECK(M <= 4096, "fast_vmed_f32 supports up to 4096 strided elements");
  auto vmed = torch::empty({BH}, vn.options());
  subfold::launch_fast_vmed_f32(
      vn.data_ptr<float>(), vmed.data_ptr<float>(),
      BH, N_sub, stride, c10::cuda::getCurrentCUDAStream().stream());
  return vmed;
}

// ============================================================================
// L2-Resident Head-Chunked Q/K/V Rotation + Packing Pipeline
// ============================================================================

// Keeps temporary Q_rot / K_rot / V_rot chunks inside SM120 L2 across bmm -> stats -> pack.
std::tuple<
    torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    c10::optional<torch::Tensor>>
prepack_qkv_fast_cuda(
    torch::Tensor q3,
    torch::Tensor k3,
    torch::Tensor v3,
    torch::Tensor W_qk,
    c10::optional<torch::Tensor> W_v,
    bool use_4over6_qkv,
    bool eff_v_fold,
    bool bf16_peel_read,
    int l2_budget_mb,
    c10::optional<torch::Tensor> k_mean_f32_in) {
  TORCH_CHECK(q3.is_cuda() && q3.dtype() == torch::kBFloat16 && q3.is_contiguous());
  TORCH_CHECK(k3.is_cuda() && k3.dtype() == torch::kBFloat16 && k3.is_contiguous());
  TORCH_CHECK(v3.is_cuda() && v3.dtype() == torch::kBFloat16 && v3.is_contiguous());
  TORCH_CHECK(W_qk.is_cuda() && W_qk.dtype() == torch::kBFloat16 && W_qk.is_contiguous());
  const c10::cuda::CUDAGuard device_guard(q3.device());
  const bool do_v_bmm = eff_v_fold && W_v.has_value();
  if (do_v_bmm) {
    TORCH_CHECK(W_v->is_cuda() && W_v->dtype() == torch::kBFloat16 && W_v->is_contiguous());
  }

  const int BH       = q3.size(0);
  const int N_q_orig = q3.size(1);
  const int N_k_orig = k3.size(1);
  TORCH_CHECK(BH > 0 && N_q_orig > 0 && N_k_orig > 0, "Expected positive BH, N_q, and N_k");
  TORCH_CHECK(k3.size(0) == BH && v3.size(0) == BH && v3.size(1) == N_k_orig &&
              q3.size(2) == 128 && k3.size(2) == 128 && v3.size(2) == 128,
              "Expected q3 [BH, N_q, 128] and k3/v3 [BH, N_k, 128]");
  TORCH_CHECK(W_qk.size(0) >= BH, "W_qk must cover all query/key heads");
  if (do_v_bmm) {
    TORCH_CHECK(W_v->size(0) >= BH, "W_v must cover all value heads");
  }
  const int N_q_pad  = ((N_q_orig + 127) / 128) * 128;
  const int N_k_pad  = ((N_k_orig + 127) / 128) * 128;
  const int T_k      = N_k_pad / 128;
  const int V_dim    = eff_v_fold ? 160 : 128;
  const int N_max    = std::max(N_q_orig, N_k_orig);

  const size_t bytes_per_head = size_t(N_max) * 128 * 2;
  int chunk_bh = BH;
  if (l2_budget_mb > 0 && bytes_per_head > 0) {
    // Allow 4% slack over budget (e.g. 48 MB -> ~50 MB) so slightly unaligned
    // 16K shapes like N=16464 (4.02 MB/head) stay in 2x12 instead of 11+11+2,
    // and balance chunk sizes evenly across the chosen number of chunks.
    size_t budget = size_t(l2_budget_mb) * 1024ULL * 1024ULL;
    size_t budget_slack = budget + (budget / 25);
    int max_c = int(budget_slack / bytes_per_head);
    if (max_c < 1) max_c = 1;
    if (max_c > BH) max_c = BH;
    int n_chunks = (BH + max_c - 1) / max_c;
    chunk_bh = (BH + n_chunks - 1) / n_chunks;
  }

  auto opts_u8  = q3.options().dtype(torch::kUInt8);
  auto opts_f32 = q3.options().dtype(torch::kFloat32);
  auto stream   = c10::cuda::getCurrentCUDAStream().stream();

  auto Q_fp4      = torch::empty({BH, N_q_pad, 96}, opts_u8);
  auto Q_sf       = torch::empty({BH, N_q_pad, 12}, opts_u8);
  auto s_q_glob   = torch::empty({BH}, opts_f32);
  auto K_fp4      = torch::empty({BH, N_k_pad, 96}, opts_u8);
  auto K_sf       = torch::empty({BH, N_k_pad, 12}, opts_u8);
  auto s_k_glob   = torch::empty({BH}, opts_f32);
  torch::Tensor k_mean_f32;
  auto V_fp4_t    = torch::empty({BH, V_dim, N_k_pad / 2}, opts_u8);
  auto V_sf_t     = torch::empty({BH, V_dim, N_k_pad / 16}, opts_u8);
  auto mu_tilde   = torch::empty({BH, T_k, 128}, opts_f32);
  auto s_v_glob   = torch::empty({BH}, opts_f32);

  // Reuse precomputed FP32 raw K mean when passed from basis refresh;
  // otherwise compute per-chunk inside the K loop so each 40-48 MB K chunk stays 100% L2-hot for bmm_rot128<1>!
  const bool compute_k_mean_per_chunk = !k_mean_f32_in.has_value();
  torch::Tensor k_mean_part;
  if (!compute_k_mean_per_chunk) {
    TORCH_CHECK(k_mean_f32_in->is_cuda() && k_mean_f32_in->dtype() == torch::kFloat32 &&
                k_mean_f32_in->is_contiguous() && k_mean_f32_in->dim() == 2 &&
                k_mean_f32_in->size(0) == BH && k_mean_f32_in->size(1) == 128,
                "Expected k_mean_f32 [BH, 128] contiguous FP32 CUDA tensor");
    k_mean_f32 = *k_mean_f32_in;
  } else {
    k_mean_part = torch::empty({chunk_bh, 32, 128}, opts_f32);
  }

  // Single L2-resident scratch buffer (contiguous flat [c, N_q_orig or N_k_orig, 128]) and zeroed amax buffer.
  auto rot_buf  = torch::empty({chunk_bh, N_max, 128}, q3.options());
  auto amax_qkv = torch::empty({3, BH}, opts_f32);
  C10_CUDA_CHECK(cudaMemsetAsync(amax_qkv.data_ptr<float>(), 0, size_t(3) * BH * sizeof(float), stream));
  float* amax_q_ptr = amax_qkv.data_ptr<float>();
  float* amax_k_ptr = amax_q_ptr + BH;
  float* amax_v_ptr = amax_k_ptr + BH;

  // Slice by head with pointer offsets. The launchers consume raw addresses, so
  // creating Tensor views for each chunk adds host work without changing the inputs.
  const auto* q_data = q3.const_data_ptr<at::BFloat16>();
  const auto* k_data = k3.const_data_ptr<at::BFloat16>();
  const auto* v_data = v3.const_data_ptr<at::BFloat16>();
  const auto* w_qk_data = W_qk.const_data_ptr<at::BFloat16>();
  const auto* w_v_data = do_v_bmm ? W_v->const_data_ptr<at::BFloat16>() : nullptr;
  const auto q_head_stride = q3.stride(0);
  const auto k_head_stride = k3.stride(0);
  const auto v_head_stride = v3.stride(0);
  const auto w_qk_head_stride = W_qk.stride(0);
  const auto w_v_head_stride = do_v_bmm ? W_v->stride(0) : 0;
  void* rot_ptr = rot_buf.data_ptr();

  // Q pipeline: fused bmm_rot128 + amax_q -> pack_qk_192_pdl.
  for (int h0 = 0; h0 < BH; h0 += chunk_bh) {
    int c = std::min(chunk_bh, BH - h0);
    subfold::launch_bmm_rot128_q_amax(
        q_data + h0 * q_head_stride,
        w_qk_data + h0 * w_qk_head_stride,
        rot_ptr,
        amax_q_ptr + h0, c, N_q_orig, (h0 > 0) ? 1 : 0, stream);
    subfold::launch_pack_qk_192_pdl(
        rot_ptr,
        Q_fp4.data_ptr<uint8_t>() + size_t(h0) * N_q_pad * 96,
        Q_sf.data_ptr<uint8_t>()  + size_t(h0) * N_q_pad * 12,
        amax_q_ptr + h0, s_q_glob.data_ptr<float>() + h0, nullptr,
        c, N_q_orig, N_q_pad, N_q_orig, true, use_4over6_qkv, true, false, stream);
  }

  // K pipeline: per-chunk L2-hot mean_dim1_partials -> fused bmm_rot128<1> + amax_k -> pack_qk_192_pdl.
  for (int h0 = 0; h0 < BH; h0 += chunk_bh) {
    int c = std::min(chunk_bh, BH - h0);
    int nc_m = 0;
    const float* k_mean_arg = nullptr;
    if (compute_k_mean_per_chunk) {
      nc_m = subfold::k_smooth_stats_l2_nchunks(c, N_k_orig);
      subfold::launch_mean_dim1_partials_only(
          k_data + h0 * k_head_stride,
          k_mean_part.data_ptr<float>(),
          c, N_k_orig, nc_m, stream);
      k_mean_arg = k_mean_part.data_ptr<float>();
    } else {
      k_mean_arg = k_mean_f32.data_ptr<float>() + size_t(h0) * 128;
    }
    subfold::launch_bmm_rot128_k_centered_amax(
        k_data + h0 * k_head_stride,
        w_qk_data + h0 * w_qk_head_stride,
        rot_ptr,
        amax_k_ptr + h0,
        k_mean_arg,
        c, N_k_orig, compute_k_mean_per_chunk ? 2 : 1, stream, nc_m);
    subfold::launch_pack_qk_192_pdl(
        rot_ptr,
        K_fp4.data_ptr<uint8_t>() + size_t(h0) * N_k_pad * 96,
        K_sf.data_ptr<uint8_t>()  + size_t(h0) * N_k_pad * 12,
        amax_k_ptr + h0, s_k_glob.data_ptr<float>() + h0, nullptr,
        c, N_k_orig, N_k_pad, N_k_orig, false, use_4over6_qkv, true, false, stream);
  }

  // V pipeline: PDL overlap + early-trigger pack_v -> subfold_attn_sm120.
  c10::optional<torch::Tensor> V_rot_opt = c10::nullopt;
  const bool need_v_rot_tensor = bf16_peel_read && do_v_bmm;
  torch::Tensor V_rot_alloc;
  if (need_v_rot_tensor) {
    V_rot_alloc = torch::empty({BH, N_k_orig, 128}, v3.options());
    V_rot_opt = V_rot_alloc;
  } else if (bf16_peel_read) {
    V_rot_opt = v3;
  }
  auto* v_rot_data = need_v_rot_tensor ? V_rot_alloc.data_ptr<at::BFloat16>() : nullptr;

  for (int h0 = 0; h0 < BH; h0 += chunk_bh) {
    int c = std::min(chunk_bh, BH - h0);
    const auto* v_head = v_data + h0 * v_head_stride;
    const void* v_src_ptr = v_head;
    if (do_v_bmm) {
      void* v_dst_ptr = need_v_rot_tensor ? v_rot_data + h0 * v_head_stride : rot_ptr;
      // Writing disjoint V_rot_alloc has no dependency on pack_qk<K>, so wait_prior_pdl = 0.
      subfold::launch_bmm_rot128_v_stats(
          v_head,
          w_v_data + h0 * w_v_head_stride,
          v_dst_ptr,
          mu_tilde.data_ptr<float>() + size_t(h0) * T_k * 128,
          amax_v_ptr + h0,
          c, N_k_orig, need_v_rot_tensor ? 0 : 1, stream);
      v_src_ptr = v_dst_ptr;
    } else {
      subfold::launch_block128_mu_amax_only(
          v_src_ptr,
          mu_tilde.data_ptr<float>() + size_t(h0) * T_k * 128,
          amax_v_ptr + h0,
          c, N_k_orig, N_k_orig, stream);
    }
    // Early-trigger pack_v to overlap subsequent V-chunk rotation/stats (and attention QK(0) when pack_mu is skipped).
    // (When do_v_bmm && !need_v_rot_tensor && more chunks, next bmm_rot128<2> waits via pdl_wait before writing rot_buf.)
    const bool early_trig = true;
    const bool v_pdl_preload = !do_v_bmm;
    subfold::launch_pack_v_transposed_pdl(
        v_src_ptr,
        V_fp4_t.data_ptr<uint8_t>() + size_t(h0) * V_dim * (N_k_pad / 2),
        V_sf_t.data_ptr<uint8_t>()  + size_t(h0) * V_dim * (N_k_pad / 16),
        amax_v_ptr + h0, s_v_glob.data_ptr<float>() + h0,
        mu_tilde.data_ptr<float>() + size_t(h0) * T_k * 128,
        c, N_k_orig, N_k_pad, N_k_orig, use_4over6_qkv, eff_v_fold, early_trig, v_pdl_preload, stream);
  }

  return {Q_fp4, Q_sf, s_q_glob, K_fp4, K_sf, s_k_glob, V_fp4_t, V_sf_t, mu_tilde, s_v_glob, V_rot_opt};
}

// ============================================================================
// Dual-NVFP4 Packing
// ============================================================================

std::tuple<torch::Tensor, torch::Tensor> pack_qk_192_cuda(
    torch::Tensor X_rot, torch::Tensor s_glob, bool is_q, bool use_4over6,
    c10::optional<torch::Tensor> mean_per_bh, int N_valid) {
  TORCH_CHECK(X_rot.is_cuda() && X_rot.dtype() == torch::kBFloat16 && X_rot.is_contiguous());
  TORCH_CHECK(X_rot.dim() == 3 && X_rot.size(2) == 128);
  TORCH_CHECK(s_glob.is_cuda() && s_glob.dtype() == torch::kFloat32 && s_glob.is_contiguous());
  const c10::cuda::CUDAGuard device_guard(X_rot.device());
  int BH = X_rot.size(0);
  int N_stride = X_rot.size(1);
  if (N_valid <= 0 || N_valid > N_stride) N_valid = N_stride;
  int N_pad = ((N_valid + 127) / 128) * 128;
  const float* mean_ptr = nullptr;
  if (mean_per_bh.has_value()) {
    TORCH_CHECK(mean_per_bh->is_cuda() && mean_per_bh->dtype() == torch::kFloat32 && mean_per_bh->is_contiguous());
    mean_ptr = mean_per_bh->data_ptr<float>();
  }
  auto opts_u8 = X_rot.options().dtype(torch::kUInt8);
  auto X_fp4 = torch::empty({BH, N_pad, 96}, opts_u8);
  auto X_sf  = torch::empty({BH, N_pad, 12}, opts_u8);
  subfold::launch_pack_qk_192(
      X_rot.data_ptr(), X_fp4.data_ptr(), X_sf.data_ptr(),
      s_glob.data_ptr<float>(), mean_ptr, BH, N_stride, N_pad, N_valid, is_q, use_4over6,
      c10::cuda::getCurrentCUDAStream().stream());
  return {X_fp4, X_sf};
}

std::tuple<torch::Tensor, torch::Tensor> pack_v_160_transposed_cuda(
    torch::Tensor V_rot, torch::Tensor s_glob, bool use_4over6,
    c10::optional<torch::Tensor> mu_tilde, int N_valid, bool v_fold) {
  TORCH_CHECK(V_rot.is_cuda() && V_rot.dtype() == torch::kBFloat16 && V_rot.is_contiguous());
  TORCH_CHECK(V_rot.dim() == 3 && V_rot.size(2) == 128);
  TORCH_CHECK(s_glob.is_cuda() && s_glob.dtype() == torch::kFloat32 && s_glob.is_contiguous());
  const c10::cuda::CUDAGuard device_guard(V_rot.device());
  int BH = V_rot.size(0);
  int N_stride = V_rot.size(1);
  if (N_valid <= 0 || N_valid > N_stride) N_valid = N_stride;
  int N_pad = ((N_valid + 127) / 128) * 128;
  int V_dim = v_fold ? 160 : 128;
  const float* mu_ptr = nullptr;
  if (mu_tilde.has_value()) {
    TORCH_CHECK(mu_tilde->is_cuda() && mu_tilde->dtype() == torch::kFloat32 && mu_tilde->is_contiguous());
    mu_ptr = mu_tilde->data_ptr<float>();
  }
  auto opts_u8 = V_rot.options().dtype(torch::kUInt8);
  auto V_fp4_t = torch::empty({BH, V_dim, N_pad / 2}, opts_u8);
  auto V_sf_t  = torch::empty({BH, V_dim, N_pad / 16}, opts_u8);
  subfold::launch_pack_v_transposed(
      V_rot.data_ptr(), V_fp4_t.data_ptr(), V_sf_t.data_ptr(),
      s_glob.data_ptr<float>(), mu_ptr, BH, N_stride, N_pad, N_valid, use_4over6, v_fold,
      c10::cuda::getCurrentCUDAStream().stream());
  return {V_fp4_t, V_sf_t};
}

// ============================================================================
// Subspace Basis Estimation & Rotation Epilogue
// ============================================================================

struct SubsampleKVArgs {
  c10::optional<torch::Tensor> vs_opt = c10::nullopt;
  c10::optional<torch::Tensor> vn_opt = c10::nullopt;
  const void* v_ptr  = nullptr;
  void*       vs_ptr = nullptr;
  float*      vn_ptr = nullptr;
  const void* km_ptr = nullptr;
  bool        km_is_f32 = false;
};

static SubsampleKVArgs prepare_subsample_kv_args(
    const c10::optional<torch::Tensor>& V_in,
    const c10::optional<torch::Tensor>& k_mean,
    int BH,
    int N_sub,
    bool need_vs) {
  SubsampleKVArgs out;
  if (V_in.has_value()) {
    TORCH_CHECK(V_in->is_cuda() && V_in->dtype() == torch::kBFloat16 && V_in->is_contiguous());
    auto vn = torch::empty({BH, N_sub}, V_in->options().dtype(torch::kFloat32));
    out.v_ptr  = V_in->data_ptr();
    out.vn_ptr = vn.data_ptr<float>();
    out.vn_opt = vn;
    if (need_vs) {
      auto vs = torch::empty({BH, N_sub, 128}, V_in->options());
      out.vs_ptr = vs.data_ptr();
      out.vs_opt = vs;
    }
  }
  if (k_mean.has_value()) {
    out.km_is_f32 = (k_mean->dtype() == torch::kFloat32);
    TORCH_CHECK(k_mean->is_cuda() && (out.km_is_f32 || k_mean->dtype() == torch::kBFloat16) && k_mean->is_contiguous());
    out.km_ptr = k_mean->data_ptr();
  }
  return out;
}

std::tuple<torch::Tensor, torch::Tensor, c10::optional<torch::Tensor>, c10::optional<torch::Tensor>>
basis_subsample_qkv_cuda(
    torch::Tensor Q_in,
    torch::Tensor K_in,
    c10::optional<torch::Tensor> V_in,
    c10::optional<torch::Tensor> q_mean,
    c10::optional<torch::Tensor> k_mean,
    int n_blks,
    int blk_stride,
    int n_sel_blks,
    int rem,
    bool need_vs) {
  TORCH_CHECK(Q_in.is_cuda() && Q_in.dtype() == torch::kBFloat16 && Q_in.is_contiguous());
  TORCH_CHECK(K_in.is_cuda() && K_in.dtype() == torch::kBFloat16 && K_in.is_contiguous());
  const c10::cuda::CUDAGuard device_guard(Q_in.device());
  const int BH    = Q_in.size(0);
  const int N     = Q_in.size(1);
  const int N_sub = n_sel_blks * 128 + rem;
  auto qs = torch::empty({BH, N_sub, 128}, Q_in.options());
  auto ks = torch::empty({BH, N_sub, 128}, K_in.options());
  auto kv = prepare_subsample_kv_args(V_in, k_mean, BH, N_sub, need_vs);
  const void* qm_ptr = nullptr;
  if (q_mean.has_value()) {
    TORCH_CHECK(q_mean->is_cuda() && q_mean->dtype() == torch::kBFloat16 && q_mean->is_contiguous());
    qm_ptr = q_mean->data_ptr();
  }
  subfold::launch_basis_subsample_qkv(
      Q_in.data_ptr(), K_in.data_ptr(), kv.v_ptr, qm_ptr, kv.km_ptr,
      qs.data_ptr(), ks.data_ptr(), kv.vs_ptr, kv.vn_ptr,
      BH, N, n_blks, blk_stride, n_sel_blks, rem, N_sub,
      c10::cuda::getCurrentCUDAStream().stream(), kv.km_is_f32);
  return {qs, ks, kv.vs_opt, kv.vn_opt};
}

torch::Tensor basis_subsample_single_cuda(
    torch::Tensor X_in,
    c10::optional<torch::Tensor> x_mean,
    int n_blks,
    int blk_stride,
    int n_sel_blks,
    int rem) {
  TORCH_CHECK(X_in.is_cuda() && X_in.dtype() == torch::kBFloat16 && X_in.is_contiguous());
  const c10::cuda::CUDAGuard device_guard(X_in.device());
  const int BH    = X_in.size(0);
  const int N     = X_in.size(1);
  const int N_sub = n_sel_blks * 128 + rem;
  auto xs = torch::empty({BH, N_sub, 128}, X_in.options());
  const void* xm_ptr = nullptr;
  if (x_mean.has_value()) {
    TORCH_CHECK(x_mean->is_cuda() && x_mean->dtype() == torch::kBFloat16 && x_mean->is_contiguous());
    xm_ptr = x_mean->data_ptr();
  }
  subfold::launch_basis_subsample_single(
      X_in.data_ptr(), xm_ptr, xs.data_ptr(),
      BH, N, n_blks, blk_stride, n_sel_blks, rem, N_sub,
      c10::cuda::getCurrentCUDAStream().stream());
  return xs;
}

std::tuple<torch::Tensor, c10::optional<torch::Tensor>, c10::optional<torch::Tensor>>
basis_subsample_kv_cuda(
    torch::Tensor K_in,
    c10::optional<torch::Tensor> V_in,
    c10::optional<torch::Tensor> k_mean,
    int n_blks,
    int blk_stride,
    int n_sel_blks,
    int rem,
    bool need_vs) {
  TORCH_CHECK(K_in.is_cuda() && K_in.dtype() == torch::kBFloat16 && K_in.is_contiguous());
  const c10::cuda::CUDAGuard device_guard(K_in.device());
  const int BH    = K_in.size(0);
  const int N     = K_in.size(1);
  const int N_sub = n_sel_blks * 128 + rem;
  auto ks = torch::empty({BH, N_sub, 128}, K_in.options());
  auto kv = prepare_subsample_kv_args(V_in, k_mean, BH, N_sub, need_vs);
  subfold::launch_basis_subsample_kv(
      K_in.data_ptr(), kv.v_ptr, kv.km_ptr,
      ks.data_ptr(), kv.vs_ptr, kv.vn_ptr,
      BH, N, n_blks, blk_stride, n_sel_blks, rem, N_sub,
      c10::cuda::getCurrentCUDAStream().stream(), kv.km_is_f32);
  return {ks, kv.vs_opt, kv.vn_opt};
}

torch::Tensor batched_cholesky_trsm_cuda(
    torch::Tensor G,
    torch::Tensor Y,
    torch::Tensor bad_flag,
    double eps_rel,
    double eps_abs) {
  TORCH_CHECK(G.is_cuda() && G.dtype() == torch::kFloat32 && G.is_contiguous());
  TORCH_CHECK(Y.is_cuda() && Y.dtype() == torch::kFloat32 && Y.is_contiguous());
  TORCH_CHECK(bad_flag.is_cuda() && bad_flag.dtype() == torch::kInt32 && bad_flag.is_contiguous());
  const c10::cuda::CUDAGuard device_guard(G.device());
  int M = G.size(0);
  int K = G.size(1);
  TORCH_CHECK(K == 32 || K == 96, "batched_cholesky_trsm supports K=32 or K=96");
  TORCH_CHECK(Y.size(0) == M && Y.size(1) == 128 && Y.size(2) == K);
  auto out = torch::empty_like(Y);
  subfold::launch_batched_cholesky_trsm(
      G.data_ptr<float>(), Y.data_ptr<float>(), out.data_ptr<float>(),
      bad_flag.data_ptr<int32_t>(), M, K, float(eps_rel), float(eps_abs),
      c10::cuda::getCurrentCUDAStream().stream());
  return out;
}

torch::Tensor batched_chol_qr32_cuda(
    torch::Tensor Y,
    torch::Tensor bad_flag,
    double eps_rel,
    double eps_abs,
    bool two_pass) {
  TORCH_CHECK(Y.is_cuda() && Y.dtype() == torch::kFloat32 && Y.is_contiguous());
  TORCH_CHECK(bad_flag.is_cuda() && bad_flag.dtype() == torch::kInt32 && bad_flag.is_contiguous());
  const c10::cuda::CUDAGuard device_guard(Y.device());
  int M = Y.size(0);
  TORCH_CHECK(Y.size(1) == 128 && Y.size(2) == 32);
  auto out = torch::empty_like(Y);
  subfold::launch_batched_chol_qr32(
      Y.data_ptr<float>(), out.data_ptr<float>(),
      bad_flag.data_ptr<int32_t>(), M, float(eps_rel), float(eps_abs), two_pass,
      c10::cuda::getCurrentCUDAStream().stream());
  return out;
}

torch::Tensor fused_ortho_complement_96_cuda(torch::Tensor U32) {
  TORCH_CHECK(U32.is_cuda() && U32.dtype() == torch::kFloat32 && U32.is_contiguous());
  const c10::cuda::CUDAGuard device_guard(U32.device());
  int M = U32.size(0);
  TORCH_CHECK(U32.size(1) == 128 && U32.size(2) == 32);
  auto U_perp = torch::empty({M, 128, 96}, U32.options());
  subfold::launch_fused_ortho_complement_96(
      U32.data_ptr<float>(), U_perp.data_ptr<float>(), M,
      c10::cuda::getCurrentCUDAStream().stream());
  return U_perp;
}

c10::optional<torch::Tensor> scale_ks_by_vn_inplace_cuda(
    torch::Tensor ks, torch::Tensor vn, torch::Tensor vmed, bool compute_p2m) {
  TORCH_CHECK(ks.is_cuda() && ks.dtype() == torch::kBFloat16 && ks.is_contiguous());
  TORCH_CHECK(vn.is_cuda() && vn.dtype() == torch::kFloat32 && vn.is_contiguous());
  TORCH_CHECK(vmed.is_cuda() && vmed.dtype() == torch::kFloat32 && vmed.is_contiguous());
  TORCH_CHECK(ks.dim() == 3 && ks.size(2) == 128);
  const c10::cuda::CUDAGuard device_guard(ks.device());
  int BH = ks.size(0);
  int N_sub = ks.size(1);
  if (compute_p2m) {
    auto tok_p2m = torch::empty({1}, vn.options());
    subfold::launch_scale_ks_by_vn_inplace(
        ks.data_ptr(), vn.data_ptr<float>(), vmed.data_ptr<float>(),
        tok_p2m.data_ptr<float>(), BH, N_sub,
        c10::cuda::getCurrentCUDAStream().stream());
    return tok_p2m;
  }
  subfold::launch_scale_ks_by_vn_inplace(
      ks.data_ptr(), vn.data_ptr<float>(), vmed.data_ptr<float>(),
      nullptr, BH, N_sub,
      c10::cuda::getCurrentCUDAStream().stream());
  return c10::nullopt;
}

torch::Tensor bmm_rot128_wt_cuda(torch::Tensor X, torch::Tensor W) {
  TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kBFloat16 && X.is_contiguous());
  TORCH_CHECK(W.is_cuda() && W.dtype() == torch::kBFloat16 && W.is_contiguous());
  TORCH_CHECK(X.dim() == 3 && X.size(2) == 128 && W.dim() == 3 && W.size(1) == 128 && W.size(2) == 128);
  const c10::cuda::CUDAGuard device_guard(X.device());
  int BH = X.size(0);
  int N_valid = X.size(1);
  TORCH_CHECK(BH > 0 && N_valid > 0 && W.size(0) >= BH, "Expected positive BH, N_valid, and matching W");
  auto Y = torch::empty_like(X);
  subfold::launch_bmm_rot128_wt(
      X.data_ptr(), W.data_ptr(), Y.data_ptr(), BH, N_valid,
      c10::cuda::getCurrentCUDAStream().stream());
  return Y;
}

std::tuple<torch::Tensor, c10::optional<torch::Tensor>> fused_basis_from_cov_cuda(
    torch::Tensor CQ,
    torch::Tensor CK,
    c10::optional<torch::Tensor> CV,
    torch::Tensor C96,
    int basis_mode,
    int n_iter) {
  const bool is_bf16 = (CQ.dtype() == torch::kBFloat16);
  TORCH_CHECK(CQ.is_cuda() && (is_bf16 || CQ.dtype() == torch::kFloat32) && CQ.is_contiguous());
  TORCH_CHECK(CK.is_cuda() && CK.dtype() == CQ.dtype() && CK.is_contiguous());
  TORCH_CHECK(C96.is_cuda() && C96.dtype() == torch::kFloat32 && C96.is_contiguous());
  const c10::cuda::CUDAGuard device_guard(CQ.device());
  int BH = CQ.size(0);
  const bool has_v = CV.has_value();
  const void* cv_ptr = nullptr;
  if (has_v) {
    TORCH_CHECK(CV->is_cuda() && CV->dtype() == CQ.dtype() && CV->is_contiguous());
    cv_ptr = CV->data_ptr();
  }
  int M = has_v ? (2 * BH) : BH;
  auto stream   = c10::cuda::getCurrentCUDAStream().stream();
  auto opts_f32 = CQ.options().dtype(torch::kFloat32);
  auto U32_tmp  = torch::empty({M, 128, 32}, opts_f32);
  auto U_perp   = torch::empty({M, 128, 96}, opts_f32);
  auto W_all    = torch::empty({M, 128, 128}, CQ.options().dtype(torch::kBFloat16));
  subfold::launch_fused_subspace_and_ortho(
      CQ.data_ptr(), CK.data_ptr(), cv_ptr,
      U32_tmp.data_ptr<float>(), U_perp.data_ptr<float>(),
      BH, has_v, is_bf16, basis_mode, n_iter, stream);
  // cuBLAS [BH*128, 96] @ [96, 96] -> U_perp_rot
  auto U_perp_qk_2d = U_perp.narrow(0, 0, BH).view({BH * 128, 96});
  auto U_perp_rot   = at::mm(U_perp_qk_2d, C96);
  const float* up_v_ptr = has_v ? (U_perp.data_ptr<float>() + size_t(BH) * 128 * 96) : nullptr;
  subfold::launch_pack_W_bf16_fwht(
      U_perp_rot.data_ptr<float>(), up_v_ptr, U32_tmp.data_ptr<float>(),
      W_all.data_ptr(), BH, has_v, stream);
  if (has_v) {
    return {W_all.narrow(0, 0, BH), W_all.narrow(0, BH, BH)};
  }
  return {W_all, c10::nullopt};
}

// ============================================================================
// Attention Kernel & PTX MMA Unit Test
// ============================================================================

torch::Tensor test_mma_nvfp4_cuda(
    torch::Tensor A_fp4, torch::Tensor A_sf,
    torch::Tensor B_fp4, torch::Tensor B_sf) {
  TORCH_CHECK(A_fp4.is_cuda() && A_sf.is_cuda() && B_fp4.is_cuda() && B_sf.is_cuda());
  const c10::cuda::CUDAGuard device_guard(A_fp4.device());
  auto C = torch::zeros({16, 32}, A_fp4.options().dtype(torch::kFloat32));
  subfold::launch_test_mma_nvfp4(
      A_fp4.data_ptr(), A_sf.data_ptr(), B_fp4.data_ptr(), B_sf.data_ptr(),
      C.data_ptr(), c10::cuda::getCurrentCUDAStream().stream());
  return C;
}

torch::Tensor subfold_attn_sm120_cuda(
    torch::Tensor Q_fp4, torch::Tensor Q_sf,
    torch::Tensor K_fp4, torch::Tensor K_sf,
    torch::Tensor V_fp4_t, torch::Tensor V_sf_t,
    c10::optional<torch::Tensor> V_rot_bf16,
    c10::optional<torch::Tensor> dS_q, c10::optional<torch::Tensor> dS_k,
    torch::Tensor mu_tilde,
    torch::Tensor s_q_glob, torch::Tensor s_k_glob, torch::Tensor s_v_glob,
    float inv_sqrt_d, float peel_delta,
    bool peel_enabled, bool bf16_peel_read, bool use_4over6_p,
    int N_valid, bool v_fold, int N_q_valid) {
  TORCH_CHECK(Q_fp4.is_cuda() && Q_fp4.is_contiguous() && Q_sf.is_cuda() && Q_sf.is_contiguous());
  TORCH_CHECK(K_fp4.is_cuda() && K_fp4.is_contiguous() && K_sf.is_cuda() && K_sf.is_contiguous());
  TORCH_CHECK(V_fp4_t.is_cuda() && V_fp4_t.is_contiguous() && V_sf_t.is_cuda() && V_sf_t.is_contiguous());
  TORCH_CHECK(s_q_glob.is_cuda() && s_q_glob.dtype() == torch::kFloat32 && s_q_glob.is_contiguous());
  TORCH_CHECK(s_k_glob.is_cuda() && s_k_glob.dtype() == torch::kFloat32 && s_k_glob.is_contiguous());
  TORCH_CHECK(s_v_glob.is_cuda() && s_v_glob.dtype() == torch::kFloat32 && s_v_glob.is_contiguous());
  const c10::cuda::CUDAGuard device_guard(Q_fp4.device());
  int BH      = Q_fp4.size(0);
  int N_q_pad = Q_fp4.size(1);
  int N_k_pad = K_fp4.size(1);
  TORCH_CHECK(BH > 0 && N_q_pad > 0 && N_k_pad > 0, "BH, N_q_pad, and N_k_pad must be positive");
  TORCH_CHECK(K_fp4.size(0) == BH && V_fp4_t.size(0) == BH, "BH mismatch between Q, K, V");
  TORCH_CHECK(Q_sf.size(0) == BH && K_sf.size(0) == BH && V_sf_t.size(0) == BH, "BH mismatch in scale factors");
  TORCH_CHECK(s_q_glob.numel() >= BH && s_k_glob.numel() >= BH && s_v_glob.numel() >= BH, "Global scale size mismatch");
  TORCH_CHECK(N_q_pad % 128 == 0 && N_k_pad % 128 == 0, "N_q_pad and N_k_pad must be multiples of 128");
  int N_k_val = (N_valid <= 0 || N_valid > N_k_pad) ? N_k_pad : N_valid;
  int N_q_val = N_q_valid;
  if (N_q_val <= 0) {
    N_q_val = (N_q_pad == N_k_pad) ? N_k_val : N_q_pad;
  }
  if (N_q_val > N_q_pad) N_q_val = N_q_pad;
  const bool eff_bf16_peel = peel_enabled && bf16_peel_read;
  const void* v_rot_ptr = nullptr;
  int N_k_bf16_stride = N_k_val;
  if (eff_bf16_peel) {
    TORCH_CHECK(V_rot_bf16.has_value() && V_rot_bf16->is_cuda() &&
                V_rot_bf16->dtype() == torch::kBFloat16 && V_rot_bf16->is_contiguous());
    v_rot_ptr = V_rot_bf16->data_ptr();
    N_k_bf16_stride = V_rot_bf16->size(1);
  }
  int N_q_out_stride = N_q_val;
  auto O_128 = torch::empty({BH, N_q_out_stride, 128}, Q_fp4.options().dtype(torch::kBFloat16));
  int bias_mode = 0;
  const void* dsq_ptr = nullptr;
  const void* dsk_ptr = nullptr;
  if (dS_q.has_value() && dS_k.has_value()) {
    bias_mode = 2;
    TORCH_CHECK(dS_q->is_cuda() && dS_q->dtype() == torch::kBFloat16 && dS_q->is_contiguous());
    TORCH_CHECK(dS_k->is_cuda() && dS_k->dtype() == torch::kBFloat16 && dS_k->is_contiguous());
    dsq_ptr = dS_q->data_ptr();
    dsk_ptr = dS_k->data_ptr();
  } else if (dS_q.has_value()) {
    bias_mode = 1;  // 1D b_K [BH, N_k_pad] BF16
    TORCH_CHECK(dS_q->is_cuda() && dS_q->dtype() == torch::kBFloat16 && dS_q->is_contiguous());
    dsq_ptr = dS_q->data_ptr();
  }
  TORCH_CHECK(v_fold || bias_mode == 0, "dS_q / dS_k bias modes require v_fold=True");
  TORCH_CHECK(mu_tilde.is_cuda() && mu_tilde.dtype() == torch::kFloat32 && mu_tilde.is_contiguous());
  subfold::launch_subfold_attn_sm120(
      Q_fp4.data_ptr(), Q_sf.data_ptr(),
      K_fp4.data_ptr(), K_sf.data_ptr(),
      V_fp4_t.data_ptr(), V_sf_t.data_ptr(),
      v_rot_ptr,
      dsq_ptr, dsk_ptr, mu_tilde.data_ptr<float>(),
      s_q_glob.data_ptr<float>(), s_k_glob.data_ptr<float>(), s_v_glob.data_ptr<float>(),
      O_128.data_ptr(),
      BH, N_q_pad, N_q_val, N_q_out_stride,
      N_k_pad, N_k_val, N_k_bf16_stride, inv_sqrt_d, peel_delta,
      bias_mode, peel_enabled, eff_bf16_peel, use_4over6_p, v_fold,
      c10::cuda::getCurrentCUDAStream().stream());
  return O_128;
}

// ============================================================================
// PyBind11 Module Registration
// ============================================================================

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("compute_s_glob_3", &compute_s_glob_3_cuda,
        "Fused vectorized per-BH global NVFP4 scales for Q, K, V");
  m.def("single_sglob", &single_sglob_cuda,
        "Zero-pad L2-local high-occupancy single-tensor global scale",
        py::arg("X_rot"), py::arg("N_valid") = -1);
  m.def("k_smooth_stats_l2", &k_smooth_stats_l2_cuda,
        "Deterministic zero-atomic K mean and centered global scale",
        py::arg("K_rot"), py::arg("N_valid") = -1);
  m.def("prepack_qkv_fast", &prepack_qkv_fast_cuda,
        "L2-resident PDL head-chunked Q/K/V rotation, stats, and packing pipeline",
        py::arg("q3"), py::arg("k3"), py::arg("v3"), py::arg("W_qk"),
        py::arg("W_v") = py::none(), py::arg("use_4over6_qkv") = true,
        py::arg("eff_v_fold") = false, py::arg("bf16_peel_read") = true,
        py::arg("l2_budget_mb") = 48, py::arg("k_mean_f32") = py::none());
  m.def("batched_cholesky_trsm", &batched_cholesky_trsm_cuda,
        "Fused SMEM batched Cholesky + TRSM (Y @ L^{-T}) for K=32 or K=96",
        py::arg("G"), py::arg("Y"), py::arg("bad_flag"),
        py::arg("eps_rel") = 0.0, py::arg("eps_abs") = 0.0);
  m.def("batched_chol_qr32", &batched_chol_qr32_cuda,
        "Hybrid Cholesky-QR32 with in-kernel exact Householder fallback for [M, 128, 32]",
        py::arg("Y"), py::arg("bad_flag"),
        py::arg("eps_rel") = 0.0, py::arg("eps_abs") = 0.0, py::arg("two_pass") = true);
  m.def("fused_ortho_complement_96", &fused_ortho_complement_96_cuda,
        "Fused SMEM orthogonal complement (Bitonic-TopK96 + G_perp + Chol96 + TRSM)",
        py::arg("U32"));
  m.def("fast_mean_dim1_bf16", &fast_mean_dim1_bf16_cuda,
        "PDL vectorized dim=1 mean for [BH, N, 128] BF16 -> [BH, 128] BF16",
        py::arg("X"));
  m.def("fast_mean_dim1_f32", &fast_mean_dim1_f32_cuda,
        "PDL vectorized dim=1 mean for [BH, N, 128] BF16 -> [BH, 128] FP32",
        py::arg("X"));
  m.def("fast_vmed_f32", &fast_vmed_f32_cuda,
        "SMEM radix-select lower median for non-negative [BH, N_sub] FP32 with stride",
        py::arg("vn"), py::arg("stride") = 1);
  m.def("scale_ks_by_vn_inplace", &scale_ks_by_vn_inplace_cuda,
        "In-place vectorized BF16x2 value-weighted K row scaling + optional fused tok_p2m",
        py::arg("ks"), py::arg("vn"), py::arg("vmed"), py::arg("compute_p2m") = false);
  m.def("bmm_rot128_wt", &bmm_rot128_wt_cuda,
        "SM120 BF16 TensorCore [BH, N, 128] @ [BH, 128, 128]^T with PDL wait",
        py::arg("X"), py::arg("W"));
  m.def("fused_basis_from_cov", &fused_basis_from_cov_cuda,
        "Fused SMEM covariance subspace iteration + orthogonal complement + DCT96 + FWHT32",
        py::arg("CQ"), py::arg("CK"), py::arg("CV") = py::none(), py::arg("C96") = py::none(),
        py::arg("basis_mode") = 0, py::arg("n_iter") = 3);
  m.def("basis_subsample_qkv", &basis_subsample_qkv_cuda,
        "Fused basis Q/K subsampling, mean subtraction, Block-128 V centering, and L2 norm",
        py::arg("Q_in"), py::arg("K_in"), py::arg("V_in") = py::none(),
        py::arg("q_mean") = py::none(), py::arg("k_mean") = py::none(),
        py::arg("n_blks") = 0, py::arg("blk_stride") = 1,
        py::arg("n_sel_blks") = 0, py::arg("rem") = 0, py::arg("need_vs") = true);
  m.def("basis_subsample_single", &basis_subsample_single_cuda,
        "Fused basis single-tensor (Q) subsampling and optional mean subtraction",
        py::arg("X_in"), py::arg("x_mean") = py::none(),
        py::arg("n_blks") = 0, py::arg("blk_stride") = 1,
        py::arg("n_sel_blks") = 0, py::arg("rem") = 0);
  m.def("basis_subsample_kv", &basis_subsample_kv_cuda,
        "Fused basis K/V subsampling, K mean subtraction, Block-128 V centering, and L2 norm",
        py::arg("K_in"), py::arg("V_in") = py::none(),
        py::arg("k_mean") = py::none(),
        py::arg("n_blks") = 0, py::arg("blk_stride") = 1,
        py::arg("n_sel_blks") = 0, py::arg("rem") = 0, py::arg("need_vs") = true);
  m.def("qk_smooth_stats", &qk_smooth_stats_cuda,
        "Fused read-only Q/K global scales and K rotated mean",
        py::arg("Q_rot"), py::arg("K_rot"), py::arg("N_valid") = -1);
  m.def("qk_global_smooth_bk", &qk_global_smooth_bk_cuda,
        "Zero-pad global Q+K smoothing stats and 1D bias b_K [BH, N_k_pad]",
        py::arg("Q_rot"), py::arg("K_rot"), py::arg("N_valid") = -1, py::arg("N_q_valid") = -1);
  m.def("block128_center", &block128_center_cuda,
        "Block-128 centering (BF16)");
  m.def("block128_center_f32_sglob", &block128_center_f32_sglob_cuda,
        "Fused Block-128 centering, FP32 mu_tilde, and global V scale",
        py::arg("V_rot"), py::arg("N_valid") = -1);
  m.def("v_block128_mu_sglob", &v_block128_mu_sglob_cuda,
        "Zero-write zero-pad Block-128 mu_tilde (FP32) and global V scale",
        py::arg("V_rot"), py::arg("N_valid") = -1);
  m.def("pack_qk_192", &pack_qk_192_cuda,
        "Zero-SMEM zero-pad Dual-NVFP4 192-dim QK packing",
        py::arg("X_rot"), py::arg("s_glob"), py::arg("is_q"), py::arg("use_4over6"),
        py::arg("mean_per_bh") = py::none(), py::arg("N_valid") = -1);
  m.def("pack_v_160_transposed", &pack_v_160_transposed_cuda,
        "Zero-pad transposed V packing (160-dim or 128-dim)",
        py::arg("V_rot"), py::arg("s_glob"), py::arg("use_4over6"),
        py::arg("mu_tilde") = py::none(), py::arg("N_valid") = -1, py::arg("v_fold") = true);
  m.def("test_mma_nvfp4", &test_mma_nvfp4_cuda,
        "Unit test for SM120 NVFP4 m16n8k64 PTX");
  m.def("subfold_attn_sm120", &subfold_attn_sm120_cuda,
        "Fused SM120 SubFold-FP4 attention kernel (192/160 or 192/128)",
        py::arg("Q_fp4"), py::arg("Q_sf"),
        py::arg("K_fp4"), py::arg("K_sf"),
        py::arg("V_fp4_t"), py::arg("V_sf_t"),
        py::arg("V_rot_bf16"),
        py::arg("dS_q"), py::arg("dS_k"), py::arg("mu_tilde"),
        py::arg("s_q_glob"), py::arg("s_k_glob"), py::arg("s_v_glob"),
        py::arg("inv_sqrt_d"), py::arg("peel_delta"),
        py::arg("peel_enabled"), py::arg("bf16_peel_read"), py::arg("use_4over6_p"),
        py::arg("N_valid") = -1, py::arg("v_fold") = true, py::arg("N_q_valid") = -1);
}
