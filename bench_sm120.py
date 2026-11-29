"""
Comprehensive SM120 Blackwell Benchmark for SubFold-FP4:
  1. Fused kernel-only latency & TFLOPS vs PyTorch BF16 FlashAttention (SDPA)
  2. Full end-to-end stage-by-stage timing breakdown (Cache Hit, Cache Miss, K=3 amortized)
     across N in {4096, 8192, 16384, 32768}, D=128.
  3. Comparison of Pure-NVFP4 vs BF16 peak-read modes and Offline-V variant.
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build import build_extension
from subfold_fp4.attention import SubFoldBasisCache, compute_subfold_bases, subfold_fp4_attention

device = torch.device("cuda")
ext = build_extension(verbose=False)


def bench_cuda(fn, warmup=10, iters=30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters  # ms


def run_benchmark():
    print(f"GPU: {torch.cuda.get_device_name(0)} (SM {torch.cuda.get_device_capability(0)})")
    B, H, D = 1, 16, 128

    print("\n=== PART 1: KERNEL-ONLY & FULL E2E LATENCY vs PyTorch BF16 SDPA (B=1, H=16, D=128) ===")
    header = (
        f"{'N':>6s} | {'BF16 SDPA':>10s} | {'KernelOnly':>10s} | {'K-Spd':>6s} | "
        f"{'E2E Hit':>9s} | {'E2E Miss':>9s} | {'E2E(K=3)':>9s} | {'E2E Spd':>7s} | {'OffV Hit':>9s}"
    )
    print(header)
    print("-" * len(header))

    for N in [4096, 8192, 16384, 32768]:
        torch.manual_seed(0)
        Q = torch.randn(B, H, N, D, device=device, dtype=torch.bfloat16)
        K = torch.randn(B, H, N, D, device=device, dtype=torch.bfloat16)
        V = torch.randn(B, H, N, D, device=device, dtype=torch.bfloat16)

        # 1. PyTorch BF16 SDPA (FlashAttention / cuDNN)
        t_bf16 = bench_cuda(lambda: F.scaled_dot_product_attention(Q, K, V), warmup=5, iters=20)

        # Prepare pre-packed tensors for kernel-only measurement
        BH = B * H
        q3, k3, v3 = Q.view(BH, N, D), K.view(BH, N, D), V.view(BH, N, D)
        Q_c, Q_bar = ext.block128_center(q3)
        K_c, K_bar = ext.block128_center(k3)
        V_c, mu_b = ext.block128_center(v3)
        inv_sqrt_d = 1.0 / math.sqrt(D)
        dS_q = torch.bmm(Q_bar, K_c.transpose(1, 2))
        dS_k = torch.bmm(K_bar, q3.transpose(1, 2))
        W_qk, W_v = compute_subfold_bases(Q_c, K_c, V_c)
        Q_rot = torch.bmm(Q_c, W_qk).contiguous()
        K_rot = torch.bmm(K_c, W_qk).contiguous()
        V_rot = torch.bmm(V_c, W_v).contiguous()
        mu_tilde = torch.bmm(mu_b, W_v).float().contiguous()
        sq = (448.0 * 6.0) / Q_rot.abs().amax(dim=(1, 2)).float().clamp(min=1e-6)
        sk = (448.0 * 6.0) / K_rot.abs().amax(dim=(1, 2)).float().clamp(min=1e-6)
        sv = (448.0 * 6.0) / V_rot.abs().amax(dim=(1, 2)).float().clamp(min=1e-6)
        Q_fp4, Q_sf = ext.pack_qk_192(Q_rot, sq, True, True)
        K_fp4, K_sf = ext.pack_qk_192(K_rot, sk, False, True)
        V_fp4_t, V_sf_t = ext.pack_v_160_transposed(V_rot, sv, True)

        # 2. Fused kernel only (Pure-NVFP4 Peel delta=1.0, amax6 P)
        t_kern = bench_cuda(
            lambda: ext.subfold_attn_sm120(
                Q_fp4, Q_sf, K_fp4, K_sf, V_fp4_t, V_sf_t, None,
                dS_q, dS_k, mu_tilde, sq, sk, sv, inv_sqrt_d, 1.0, True, False, False
            ),
            warmup=5, iters=20
        )

        # 3. Full E2E Cache Hit / Cache Miss / OfflineV Hit
        cache = SubFoldBasisCache()
        _ = subfold_fp4_attention(Q, K, V, cache=cache, update_cache=True, peel_delta=1.0, bf16_peel_read=False)
        t_e2e_hit = bench_cuda(
            lambda: subfold_fp4_attention(Q, K, V, cache=cache, update_cache=False, peel_delta=1.0, bf16_peel_read=False),
            warmup=5, iters=20
        )
        t_e2e_miss = bench_cuda(
            lambda: subfold_fp4_attention(Q, K, V, cache=cache, update_cache=True, peel_delta=1.0, bf16_peel_read=False),
            warmup=3, iters=10
        )
        t_e2e_k3 = (5.0 * t_e2e_hit + 1.0 * t_e2e_miss) / 6.0
        t_offv_hit = bench_cuda(
            lambda: subfold_fp4_attention(Q, K, V, cache=cache, update_cache=False, peel_delta=1.0, bf16_peel_read=False, offline_v=True),
            warmup=5, iters=20
        )

        print(
            f"{N:6d} | {t_bf16:8.3f}ms | {t_kern:8.3f}ms | {t_bf16/t_kern:5.2f}x | "
            f"{t_e2e_hit:7.3f}ms | {t_e2e_miss:7.3f}ms | {t_e2e_k3:7.3f}ms | "
            f"{t_bf16/t_e2e_k3:6.2f}x | {t_offv_hit:7.3f}ms"
        )

    # Detailed stage breakdown at N = 16384 and N = 32768
    print("\n=== PART 2: STAGE-BY-STAGE BREAKDOWN AT N=32768 (720p 5s Video DiT) ===")
    N = 32768
    Q = torch.randn(B, H, N, D, device=device, dtype=torch.bfloat16)
    K = torch.randn(B, H, N, D, device=device, dtype=torch.bfloat16)
    V = torch.randn(B, H, N, D, device=device, dtype=torch.bfloat16)
    BH = B * H
    q3, k3, v3 = Q.view(BH, N, D), K.view(BH, N, D), V.view(BH, N, D)

    t_center = bench_cuda(lambda: (ext.block128_center(q3), ext.block128_center(k3), ext.block128_center(v3)), 3, 15)
    Q_c, Q_bar = ext.block128_center(q3)
    K_c, K_bar = ext.block128_center(k3)
    V_c, mu_b = ext.block128_center(v3)
    inv_sqrt_d = 1.0 / math.sqrt(D)
    t_bias = bench_cuda(
        lambda: (torch.bmm(Q_bar, K_c.transpose(1, 2)),
                 torch.bmm(K_bar, q3.transpose(1, 2))), 3, 15
    )
    dS_q = torch.bmm(Q_bar, K_c.transpose(1, 2))
    dS_k = torch.bmm(K_bar, q3.transpose(1, 2))
    t_basis = bench_cuda(lambda: compute_subfold_bases(Q_c, K_c, V_c), 3, 10)
    W_qk, W_v = compute_subfold_bases(Q_c, K_c, V_c)
    t_proj = bench_cuda(
        lambda: (torch.bmm(Q_c, W_qk), torch.bmm(K_c, W_qk), torch.bmm(V_c, W_v), torch.bmm(mu_b, W_v)), 3, 15
    )
    Q_rot = torch.bmm(Q_c, W_qk).contiguous()
    K_rot = torch.bmm(K_c, W_qk).contiguous()
    V_rot = torch.bmm(V_c, W_v).contiguous()
    mu_tilde = torch.bmm(mu_b, W_v).float().contiguous()
    sq = (448.0 * 6.0) / Q_rot.abs().amax(dim=(1, 2)).float().clamp(min=1e-6)
    sk = (448.0 * 6.0) / K_rot.abs().amax(dim=(1, 2)).float().clamp(min=1e-6)
    sv = (448.0 * 6.0) / V_rot.abs().amax(dim=(1, 2)).float().clamp(min=1e-6)
    t_pack = bench_cuda(
        lambda: (ext.pack_qk_192(Q_rot, sq, True, True),
                 ext.pack_qk_192(K_rot, sk, False, True),
                 ext.pack_v_160_transposed(V_rot, sv, True)), 3, 15
    )
    Q_fp4, Q_sf = ext.pack_qk_192(Q_rot, sq, True, True)
    K_fp4, K_sf = ext.pack_qk_192(K_rot, sk, False, True)
    V_fp4_t, V_sf_t = ext.pack_v_160_transposed(V_rot, sv, True)

    t_k_nopeel = bench_cuda(
        lambda: ext.subfold_attn_sm120(Q_fp4, Q_sf, K_fp4, K_sf, V_fp4_t, V_sf_t, None,
                                       dS_q, dS_k, mu_tilde, sq, sk, sv, inv_sqrt_d, 0.0, False, False, False), 3, 15)
    t_k_nvfp4_d0 = bench_cuda(
        lambda: ext.subfold_attn_sm120(Q_fp4, Q_sf, K_fp4, K_sf, V_fp4_t, V_sf_t, None,
                                       dS_q, dS_k, mu_tilde, sq, sk, sv, inv_sqrt_d, 0.0, True, False, False), 3, 15)
    t_k_nvfp4_d1 = bench_cuda(
        lambda: ext.subfold_attn_sm120(Q_fp4, Q_sf, K_fp4, K_sf, V_fp4_t, V_sf_t, None,
                                       dS_q, dS_k, mu_tilde, sq, sk, sv, inv_sqrt_d, 1.0, True, False, False), 3, 15)
    t_k_bf16_d1 = bench_cuda(
        lambda: ext.subfold_attn_sm120(Q_fp4, Q_sf, K_fp4, K_sf, V_fp4_t, V_sf_t, V_rot,
                                       dS_q, dS_k, mu_tilde, sq, sk, sv, inv_sqrt_d, 1.0, True, True, False), 3, 15)
    O_128 = ext.subfold_attn_sm120(Q_fp4, Q_sf, K_fp4, K_sf, V_fp4_t, V_sf_t, None,
                                   dS_q, dS_k, mu_tilde, sq, sk, sv, inv_sqrt_d, 1.0, True, False, False)
    t_epilogue = bench_cuda(lambda: torch.bmm(O_128, W_v.transpose(1, 2)), 3, 15)
    t_bf16_32k = bench_cuda(lambda: F.scaled_dot_product_attention(Q, K, V), 3, 15)

    attn_flops_2u = 4.0 * B * H * N * N * D
    print(f"  PyTorch BF16 SDPA (FlashAttn): {t_bf16_32k:7.3f} ms ({attn_flops_2u / (t_bf16_32k*1e9):.1f} TFLOPS equiv)")
    print(f"  1. Block-128 Centering (QKV) : {t_center:7.3f} ms")
    print(f"  2. BiCenter Bias GEMMs       : {t_bias:7.3f} ms")
    print(f"  3. Basis Eigendecomp (Miss)  : {t_basis:7.3f} ms  (6x amortized: {t_basis/6:.3f} ms)")
    print(f"  4. Orthogonal Proj (Q,K,V)   : {t_proj:7.3f} ms")
    print(f"  5. Dual-NVFP4 192/160 Pack   : {t_pack:7.3f} ms")
    print(f"  6a. Fused Kernel (NoPeel)    : {t_k_nopeel:7.3f} ms ({attn_flops_2u / (t_k_nopeel*1e9):.1f} TFLOPS equiv)")
    print(f"  6b. Fused Kernel (NVFP4 d=0) : {t_k_nvfp4_d0:7.3f} ms ({attn_flops_2u / (t_k_nvfp4_d0*1e9):.1f} TFLOPS equiv)")
    print(f"  6c. Fused Kernel (NVFP4 d=1) : {t_k_nvfp4_d1:7.3f} ms ({attn_flops_2u / (t_k_nvfp4_d1*1e9):.1f} TFLOPS equiv)")
    print(f"  6d. Fused Kernel (BF16  d=1) : {t_k_bf16_d1:7.3f} ms ({attn_flops_2u / (t_k_bf16_d1*1e9):.1f} TFLOPS equiv)")
    print(f"  7. Epilogue Fold Proj (O WvT): {t_epilogue:7.3f} ms")

    # Part 3: Authentic Video DiT distribution (true sparse/peaked attention scores, scaled to N=32768)
    print("\n=== PART 3: AUTHENTIC VIDEO DiT DISTRIBUTION AT N=32768 (True Peak-Peeling Rate) ===")
    dump_path = Path(__file__).resolve().parent.parent / "experiments" / "qkv_dumps" / "wan22_5b_s10_t833_L10.pt"
    if dump_path.exists():
        d = torch.load(dump_path, map_location="cpu", weights_only=True)
        q_raw, k_raw, v_raw = d["q"], d["k"], d["v"]
        if q_raw.dim() == 3:
            q_raw, k_raw, v_raw = q_raw.unsqueeze(0), k_raw.unsqueeze(0), v_raw.unsqueeze(0)
        # Repeat heads if needed to reach H=16, and scale sequence with RoPE-like frame rotation so peaks stay sparse
        if q_raw.shape[1] < H:
            hrep = (H + q_raw.shape[1] - 1) // q_raw.shape[1]
            q_raw = q_raw.repeat(1, hrep, 1, 1)
            k_raw = k_raw.repeat(1, hrep, 1, 1)
            v_raw = v_raw.repeat(1, hrep, 1, 1)
        q_raw = q_raw[:1, :H].to(device=device, dtype=torch.bfloat16)
        k_raw = k_raw[:1, :H].to(device=device, dtype=torch.bfloat16)
        v_raw = v_raw[:1, :H].to(device=device, dtype=torch.bfloat16)
        reps = (N + q_raw.shape[2] - 1) // q_raw.shape[2]
        Q_d = q_raw.repeat(1, 1, reps, 1)[:, :, :N, :].contiguous()
        K_d = k_raw.repeat(1, 1, reps, 1)[:, :, :N, :].contiguous()
        V_d = v_raw.repeat(1, 1, reps, 1)[:, :, :N, :].contiguous()
        # Apply orthogonal block-wise frame rotation on Q & K (mimicking 3D RoPE across video frames)
        chunk = q_raw.shape[2]
        for r in range(1, reps):
            s0, s1 = r * chunk, min((r + 1) * chunk, N)
            theta = r * 0.7
            c, sn = math.cos(theta), math.sin(theta)
            q_even, q_odd = Q_d[:, :, s0:s1, 0::2].float(), Q_d[:, :, s0:s1, 1::2].float()
            k_even, k_odd = K_d[:, :, s0:s1, 0::2].float(), K_d[:, :, s0:s1, 1::2].float()
            Q_d[:, :, s0:s1, 0::2] = (q_even * c - q_odd * sn).to(torch.bfloat16)
            Q_d[:, :, s0:s1, 1::2] = (q_even * sn + q_odd * c).to(torch.bfloat16)
            K_d[:, :, s0:s1, 0::2] = (k_even * c - k_odd * sn).to(torch.bfloat16)
            K_d[:, :, s0:s1, 1::2] = (k_even * sn + k_odd * c).to(torch.bfloat16)

        t_bf16_d = bench_cuda(lambda: F.scaled_dot_product_attention(Q_d, K_d, V_d), 3, 15)
        cache_d = SubFoldBasisCache()
        _ = subfold_fp4_attention(Q_d, K_d, V_d, cache=cache_d, update_cache=True, peel_delta=1.0, bf16_peel_read=False)

        q3d, k3d, v3d = Q_d.view(BH, N, D), K_d.view(BH, N, D), V_d.view(BH, N, D)
        Q_c, Q_bar = ext.block128_center(q3d)
        K_c, K_bar = ext.block128_center(k3d)
        V_c, mu_b = ext.block128_center(v3d)
        dS_q = torch.bmm(Q_bar, K_c.transpose(1, 2))
        dS_k = torch.bmm(K_bar, q3d.transpose(1, 2))
        W_qk, W_v = cache_d.W_qk, cache_d.W_v
        Q_rot = torch.bmm(Q_c, W_qk).contiguous()
        K_rot = torch.bmm(K_c, W_qk).contiguous()
        V_rot = torch.bmm(V_c, W_v).contiguous()
        mu_tilde = torch.bmm(mu_b, W_v).float().contiguous()
        sq = (448.0 * 6.0) / Q_rot.abs().amax(dim=(1, 2)).float().clamp(min=1e-6)
        sk = (448.0 * 6.0) / K_rot.abs().amax(dim=(1, 2)).float().clamp(min=1e-6)
        sv = (448.0 * 6.0) / V_rot.abs().amax(dim=(1, 2)).float().clamp(min=1e-6)
        Q_fp4, Q_sf = ext.pack_qk_192(Q_rot, sq, True, True)
        K_fp4, K_sf = ext.pack_qk_192(K_rot, sk, False, True)
        V_fp4_t, V_sf_t = ext.pack_v_160_transposed(V_rot, sv, True)

        tk_np  = bench_cuda(lambda: ext.subfold_attn_sm120(Q_fp4, Q_sf, K_fp4, K_sf, V_fp4_t, V_sf_t, None,
                                                           dS_q, dS_k, mu_tilde, sq, sk, sv, inv_sqrt_d, 0.0, False, False, False), 3, 15)
        tk_nv0 = bench_cuda(lambda: ext.subfold_attn_sm120(Q_fp4, Q_sf, K_fp4, K_sf, V_fp4_t, V_sf_t, None,
                                                           dS_q, dS_k, mu_tilde, sq, sk, sv, inv_sqrt_d, 0.0, True, False, False), 3, 15)
        tk_nv1 = bench_cuda(lambda: ext.subfold_attn_sm120(Q_fp4, Q_sf, K_fp4, K_sf, V_fp4_t, V_sf_t, None,
                                                           dS_q, dS_k, mu_tilde, sq, sk, sv, inv_sqrt_d, 1.0, True, False, False), 3, 15)
        tk_bf1 = bench_cuda(lambda: ext.subfold_attn_sm120(Q_fp4, Q_sf, K_fp4, K_sf, V_fp4_t, V_sf_t, V_rot,
                                                           dS_q, dS_k, mu_tilde, sq, sk, sv, inv_sqrt_d, 1.0, True, True, False), 3, 15)
        te_np  = bench_cuda(lambda: subfold_fp4_attention(Q_d, K_d, V_d, cache=cache_d, update_cache=False, peel_enabled=False), 3, 15)
        te_nv0 = bench_cuda(lambda: subfold_fp4_attention(Q_d, K_d, V_d, cache=cache_d, update_cache=False, peel_delta=0.0, bf16_peel_read=False), 3, 15)
        te_nv1 = bench_cuda(lambda: subfold_fp4_attention(Q_d, K_d, V_d, cache=cache_d, update_cache=False, peel_delta=1.0, bf16_peel_read=False), 3, 15)
        te_bf1 = bench_cuda(lambda: subfold_fp4_attention(Q_d, K_d, V_d, cache=cache_d, update_cache=False, peel_delta=1.0, bf16_peel_read=True), 3, 15)

        print(f"  BF16 SDPA (FlashAttn)       : {t_bf16_d:7.3f} ms ({attn_flops_2u/(t_bf16_d*1e9):.1f} TFLOPS)")
        print(f"  Kernel NoPeel               : {tk_np:7.3f} ms ({attn_flops_2u/(tk_np*1e9):.1f} TFLOPS, {t_bf16_d/tk_np:.2f}x) | E2E Hit: {te_np:7.3f} ms ({t_bf16_d/te_np:.2f}x)")
        print(f"  Kernel NVFP4(d=0)           : {tk_nv0:7.3f} ms ({attn_flops_2u/(tk_nv0*1e9):.1f} TFLOPS, {t_bf16_d/tk_nv0:.2f}x) | E2E Hit: {te_nv0:7.3f} ms ({t_bf16_d/te_nv0:.2f}x)")
        print(f"  Kernel NVFP4(d=1)           : {tk_nv1:7.3f} ms ({attn_flops_2u/(tk_nv1*1e9):.1f} TFLOPS, {t_bf16_d/tk_nv1:.2f}x) | E2E Hit: {te_nv1:7.3f} ms ({t_bf16_d/te_nv1:.2f}x)")
        print(f"  Kernel BF16 (d=1)           : {tk_bf1:7.3f} ms ({attn_flops_2u/(tk_bf1*1e9):.1f} TFLOPS, {t_bf16_d/tk_bf1:.2f}x) | E2E Hit: {te_bf1:7.3f} ms ({t_bf16_d/te_bf1:.2f}x)")


if __name__ == "__main__":
    run_benchmark()
