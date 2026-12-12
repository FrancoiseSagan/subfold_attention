"""
Comprehensive SM120 Blackwell Benchmark for SubFold-FP4:
  1. Fused kernel-only latency & TFLOPS vs PyTorch BF16 SDPA
  2. Full end-to-end stage-by-stage timing breakdown (Cache Hit, Cache Miss, K=3 amortized)
     across N in {4096, 8192, 16384, 32768}, D=128.
  3. Comparison of Pure-NVFP4 vs BF16 peak-read modes and Offline-V variant.
"""

import math
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from build import build_extension
from subfold_fp4 import SubFoldBasisCache, compute_subfold_bases, subfold_fp4_attention

device = torch.device("cuda")
ext = build_extension(verbose=False)
REFRESH_INTERVAL = 3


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


def _prepare_kernel(q, k, v, cache):
    """Prepack once with the same basis, smoothing and V layout as the fast API."""
    n, d = q.shape[-2:]
    fold = bool(cache.use_v_fold)
    q4, qs, sq, k4, ks, sk, v4, vs, mu, sv, raw_v = ext.prepack_qkv_fast(
        q.flatten(0, 1),
        k.flatten(0, 1),
        v.flatten(0, 1),
        cache.W_qk,
        cache.W_v,
        eff_v_fold=fold,
        bf16_peel_read=True,
    )

    def kernel(peel_enabled=True, peel_delta=1.0, bf16_peel_read=False):
        return ext.subfold_attn_sm120(
            q4,
            qs,
            k4,
            ks,
            v4,
            vs,
            raw_v if bf16_peel_read else None,
            None,
            None,
            mu,
            sq,
            sk,
            sv,
            1 / math.sqrt(d),
            peel_delta,
            peel_enabled,
            bf16_peel_read,
            False,
            n,
            fold,
            n,
        )

    return kernel


def _benchmark_length(batch, heads, n, dim):
    torch.manual_seed(0)
    q, k, v = [
        torch.randn(batch, heads, n, dim, device=device, dtype=torch.bfloat16)
        for _ in range(3)
    ]
    sdpa = bench_cuda(
        partial(F.scaled_dot_product_attention, q, k, v), warmup=5, iters=20
    )

    cache = SubFoldBasisCache()
    attention = partial(
        subfold_fp4_attention,
        q,
        k,
        v,
        cache=cache,
        peel_delta=1.0,
        bf16_peel_read=False,
    )
    attention(update_cache=True)
    kernel = bench_cuda(_prepare_kernel(q, k, v, cache), warmup=5, iters=20)
    hit = bench_cuda(partial(attention, update_cache=False), warmup=5, iters=20)
    miss = bench_cuda(partial(attention, update_cache=True), warmup=3, iters=10)
    amortized = ((REFRESH_INTERVAL - 1) * hit + miss) / REFRESH_INTERVAL
    offline = bench_cuda(
        partial(attention, update_cache=False, offline_v=True), warmup=5, iters=20
    )
    print(
        f"{n:6d} | {sdpa:8.3f}ms | {kernel:8.3f}ms | {sdpa / kernel:5.2f}x | "
        f"{hit:7.3f}ms | {miss:7.3f}ms | {amortized:7.3f}ms | "
        f"{sdpa / amortized:6.2f}x | {offline:7.3f}ms"
    )


def run_benchmark():
    print(
        f"GPU: {torch.cuda.get_device_name(0)} (SM {torch.cuda.get_device_capability(0)})"
    )
    B, H, D = 1, 16, 128
    print("\n=== PART 1: AUTO V FOLDING, NVFP4 PEEL d=1 (B=1, H=16, D=128) ===")
    avg_label = f"E2E(K={REFRESH_INTERVAL})"
    header = (
        f"{'N':>6s} | {'BF16 SDPA':>10s} | {'KernelOnly':>10s} | {'K-Spd':>6s} | "
        f"{'E2E Hit':>9s} | {'E2E Miss':>9s} | {avg_label:>9s} | {'E2E Spd':>7s} | {'OffV Hit':>9s}"
    )
    print(header)
    print("-" * len(header))
    for n in (4096, 8192, 16384, 32768):
        _benchmark_length(B, H, n, D)

    # This breakdown measures the bi-centered path, which always rotates V.
    print("\n=== PART 2: BI-CENTERING WITH 160-DIM V AT N=32768 ===")
    N = 32768
    Q = torch.randn(B, H, N, D, device=device, dtype=torch.bfloat16)
    K = torch.randn(B, H, N, D, device=device, dtype=torch.bfloat16)
    V = torch.randn(B, H, N, D, device=device, dtype=torch.bfloat16)
    BH = B * H
    q3, k3, v3 = Q.view(BH, N, D), K.view(BH, N, D), V.view(BH, N, D)

    t_center = bench_cuda(
        lambda: (
            ext.block128_center(q3),
            ext.block128_center(k3),
            ext.block128_center(v3),
        ),
        3,
        15,
    )
    Q_c, Q_bar = ext.block128_center(q3)
    K_c, K_bar = ext.block128_center(k3)
    V_c, mu_b = ext.block128_center(v3)
    inv_sqrt_d = 1.0 / math.sqrt(D)
    t_bias = bench_cuda(
        lambda: (
            torch.bmm(Q_bar, K_c.transpose(1, 2)),
            torch.bmm(K_bar, q3.transpose(1, 2)),
        ),
        3,
        15,
    )
    dS_q = torch.bmm(Q_bar, K_c.transpose(1, 2))
    dS_k = torch.bmm(K_bar, q3.transpose(1, 2))
    t_basis = bench_cuda(
        lambda: compute_subfold_bases(Q_c, K_c, V_c, compute_v_basis=True), 3, 10
    )
    W_qk, W_v = compute_subfold_bases(Q_c, K_c, V_c, compute_v_basis=True)
    t_proj = bench_cuda(
        lambda: (
            torch.bmm(Q_c, W_qk),
            torch.bmm(K_c, W_qk),
            torch.bmm(V_c, W_v),
            torch.bmm(mu_b, W_v),
        ),
        3,
        15,
    )
    Q_rot = torch.bmm(Q_c, W_qk).contiguous()
    K_rot = torch.bmm(K_c, W_qk).contiguous()
    V_rot = torch.bmm(V_c, W_v).contiguous()
    mu_tilde = torch.bmm(mu_b, W_v).float().contiguous()
    sq = (448.0 * 6.0) / Q_rot.abs().amax(dim=(1, 2)).float().clamp(min=1e-6)
    sk = (448.0 * 6.0) / K_rot.abs().amax(dim=(1, 2)).float().clamp(min=1e-6)
    sv = (448.0 * 6.0) / V_rot.abs().amax(dim=(1, 2)).float().clamp(min=1e-6)
    t_pack = bench_cuda(
        lambda: (
            ext.pack_qk_192(Q_rot, sq, True, True),
            ext.pack_qk_192(K_rot, sk, False, True),
            ext.pack_v_160_transposed(V_rot, sv, True),
        ),
        3,
        15,
    )
    Q_fp4, Q_sf = ext.pack_qk_192(Q_rot, sq, True, True)
    K_fp4, K_sf = ext.pack_qk_192(K_rot, sk, False, True)
    V_fp4_t, V_sf_t = ext.pack_v_160_transposed(V_rot, sv, True)

    def bias_kernel(peel=True, delta=1.0, bf16=False):
        return ext.subfold_attn_sm120(
            Q_fp4,
            Q_sf,
            K_fp4,
            K_sf,
            V_fp4_t,
            V_sf_t,
            V_rot if bf16 else None,
            dS_q,
            dS_k,
            mu_tilde,
            sq,
            sk,
            sv,
            inv_sqrt_d,
            delta,
            peel,
            bf16,
            False,
        )

    t_k_nopeel = bench_cuda(partial(bias_kernel, peel=False, delta=0.0), 3, 15)
    t_k_nvfp4_d0 = bench_cuda(partial(bias_kernel, delta=0.0), 3, 15)
    t_k_nvfp4_d1 = bench_cuda(bias_kernel, 3, 15)
    t_k_bf16_d1 = bench_cuda(partial(bias_kernel, bf16=True), 3, 15)
    O_128 = bias_kernel()
    t_epilogue = bench_cuda(lambda: torch.bmm(O_128, W_v.transpose(1, 2)), 3, 15)
    t_bf16_32k = bench_cuda(lambda: F.scaled_dot_product_attention(Q, K, V), 3, 15)

    attn_flops_2u = 4.0 * B * H * N * N * D
    print(
        f"  PyTorch BF16 SDPA: {t_bf16_32k:7.3f} ms ({attn_flops_2u / (t_bf16_32k * 1e9):.1f} TFLOPS equiv)"
    )
    print(f"  1. Block-128 Centering (QKV) : {t_center:7.3f} ms")
    print(f"  2. BiCenter Bias GEMMs       : {t_bias:7.3f} ms")
    print(
        f"  3. Basis computation (Miss)  : {t_basis:7.3f} ms  ({REFRESH_INTERVAL}x amortized: {t_basis / REFRESH_INTERVAL:.3f} ms)"
    )
    print(f"  4. Orthogonal Proj (Q,K,V)   : {t_proj:7.3f} ms")
    print(f"  5. Dual-NVFP4 192/160 Pack   : {t_pack:7.3f} ms")
    print(
        f"  6a. Fused Kernel (NoPeel)    : {t_k_nopeel:7.3f} ms ({attn_flops_2u / (t_k_nopeel * 1e9):.1f} TFLOPS equiv)"
    )
    print(
        f"  6b. Fused Kernel (NVFP4 d=0) : {t_k_nvfp4_d0:7.3f} ms ({attn_flops_2u / (t_k_nvfp4_d0 * 1e9):.1f} TFLOPS equiv)"
    )
    print(
        f"  6c. Fused Kernel (NVFP4 d=1) : {t_k_nvfp4_d1:7.3f} ms ({attn_flops_2u / (t_k_nvfp4_d1 * 1e9):.1f} TFLOPS equiv)"
    )
    print(
        f"  6d. Fused Kernel (BF16  d=1) : {t_k_bf16_d1:7.3f} ms ({attn_flops_2u / (t_k_bf16_d1 * 1e9):.1f} TFLOPS equiv)"
    )
    print(f"  7. Epilogue Fold Proj (O WvT): {t_epilogue:7.3f} ms")

    # Part 3: Authentic Video DiT distribution (true sparse/peaked attention scores, scaled to N=32768)
    print("\n=== PART 3: REPEATED VIDEO DiT INPUT AT N=32768 ===")
    dump_path = (
        Path(__file__).resolve().parent.parent
        / "experiments"
        / "qkv_dumps"
        / "wan22_5b_s10_t833_L10.pt"
    )
    if not dump_path.exists():
        print(f"Skipped missing QKV sample {dump_path}")
        return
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
    _ = subfold_fp4_attention(
        Q_d,
        K_d,
        V_d,
        cache=cache_d,
        update_cache=True,
        peel_delta=1.0,
        bf16_peel_read=False,
    )

    kernel = _prepare_kernel(Q_d, K_d, V_d, cache_d)
    attention = partial(
        subfold_fp4_attention, Q_d, K_d, V_d, cache=cache_d, update_cache=False
    )
    print(
        f"  BF16 SDPA {t_bf16_d:7.3f} ms ({attn_flops_2u / (t_bf16_d * 1e9):.1f} TFLOPS)"
    )
    for name, peel, delta, bf16 in (
        ("NoPeel", False, 0.0, False),
        ("NVFP4(d=0)", True, 0.0, False),
        ("NVFP4(d=1)", True, 1.0, False),
        ("BF16(d=1)", True, 1.0, True),
    ):
        options = {"peel_enabled": peel, "peel_delta": delta, "bf16_peel_read": bf16}
        tk = bench_cuda(partial(kernel, **options), 3, 15)
        te = bench_cuda(partial(attention, **options), 3, 15)
        print(
            f"  Kernel {name:12s} {tk:7.3f} ms ({attn_flops_2u / (tk * 1e9):.1f} TFLOPS, "
            f"{t_bf16_d / tk:.2f}x) | E2E Hit {te:7.3f} ms ({t_bf16_d / te:.2f}x)"
        )


if __name__ == "__main__":
    run_benchmark()
