"""
Numerical correctness verification for SubFold-FP4 SM120 CUDA kernels:
  1. Raw SM120 PTX mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64 unit test
  2. Dual-NVFP4 192-dim QK & 160-dim V^T packing accuracy vs FP32 reference
  3. Full fused SubFold-FP4 attention kernel vs FP32 exact attention on synthetic
     (and optional local DiT dump) inputs, plus basis cache hit/miss equivalence.
"""

import math
from pathlib import Path

import torch

from build import build_extension
from subfold_fp4 import SubFoldBasisCache, subfold_fp4_attention

device = torch.device("cuda")
ext = build_extension(verbose=False)


def snr_db(ref: torch.Tensor, est: torch.Tensor) -> float:
    ref_f, est_f = ref.float(), est.float()
    return 10.0 * math.log10(
        ref_f.pow(2).sum().item() / ((ref_f - est_f).pow(2).sum().item() + 1e-12)
    )


def decode_fp4_packed_tensor(
    packed_u8: torch.Tensor, sf_u8: torch.Tensor, s_glob: torch.Tensor
):
    """Exact software decode of packed NVFP4 [..., K/2] + UE4M3 scales [..., K/16] -> FP32 [..., K]."""
    lut = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        device=packed_u8.device,
        dtype=torch.float32,
    )
    lo = (packed_u8 & 0x0F).long()
    hi = ((packed_u8 >> 4) & 0x0F).long()
    vals = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(*packed_u8.shape[:-1], -1)
    sf_f = sf_u8.view(torch.float8_e4m3fn).float()
    vals_g = vals.view(*vals.shape[:-1], -1, 16) * sf_f.unsqueeze(-1)
    vals = vals_g.reshape(*vals.shape)
    while s_glob.dim() < vals.dim():
        s_glob = s_glob.unsqueeze(-1)
    return vals / s_glob


def test_1_raw_ptx_mma():
    print("=== Test 1: Raw SM120 PTX mma.sync.mxf4nvf4.scale_vec::4X.m16n8k64 ===")
    torch.manual_seed(42)
    A_nib = torch.randint(0, 16, (16, 64), device=device, dtype=torch.uint8)
    B_nib = torch.randint(0, 16, (32, 64), device=device, dtype=torch.uint8)
    A_fp4 = (A_nib[:, 0::2] | (A_nib[:, 1::2] << 4)).contiguous()
    B_fp4 = (B_nib[:, 0::2] | (B_nib[:, 1::2] << 4)).contiguous()

    A_sf_f = (torch.rand(16, 4, device=device) * 4.0 + 0.5).to(torch.float8_e4m3fn)
    B_sf_f = (torch.rand(32, 4, device=device) * 4.0 + 0.5).to(torch.float8_e4m3fn)
    A_sf = A_sf_f.view(torch.uint8).contiguous()
    B_sf = B_sf_f.view(torch.uint8).contiguous()

    C_gpu = ext.test_mma_nvfp4(A_fp4, A_sf, B_fp4, B_sf)

    ones = torch.ones(1, device=device)
    A_ref = decode_fp4_packed_tensor(A_fp4, A_sf, ones)
    B_ref = decode_fp4_packed_tensor(B_fp4, B_sf, ones)
    C_ref = A_ref @ B_ref.T

    max_err = (C_gpu - C_ref).abs().max().item()
    print(f"  Max abs error vs exact FP32 decode matmul: {max_err:.3e}")
    assert max_err < 1e-3, f"PTX MMA mismatch! max_err={max_err}"
    print("  PASSED (bit-accurate SM120 NVFP4 MMA)!")


def unswizzle_k_tile(K_fp4_u8: torch.Tensor, K_sf_u8: torch.Tensor, BH: int, N: int):
    """Unswizzle tile-major kc-outer K [BH, T, 3, 32, 8, 16B] -> linear [BH, N, 96B] and SF [BH, N, 12B]."""
    T = N // 128
    k_raw = K_fp4_u8.view(BH, T, 3, 32, 8, 16)
    out_fp4 = torch.empty(
        (BH, T, 128, 3, 32), device=K_fp4_u8.device, dtype=torch.uint8
    )
    for r_grp in range(32):
        for sub in range(4):
            r = r_grp * 4 + sub
            swz0 = (sub * 2 + 0) ^ (r_grp & 7)
            swz1 = (sub * 2 + 1) ^ (r_grp & 7)
            out_fp4[:, :, r, :, 0:16] = k_raw[:, :, :, r_grp, swz0, :]
            out_fp4[:, :, r, :, 16:32] = k_raw[:, :, :, r_grp, swz1, :]
    out_fp4 = out_fp4.reshape(BH, N, 96)
    out_sf = K_sf_u8.view(BH, T, 3, 128, 4).permute(0, 1, 3, 2, 4).reshape(BH, N, 12)
    return out_fp4, out_sf


def unswizzle_v_tile(V_fp4_u8: torch.Tensor, V_sf_u8: torch.Tensor, BH: int, N: int):
    """Unswizzle tile-major kc-outer V^T -> linear [BH, T, 160, 64] and SF [BH, T, 160, 8]."""
    T = N // 128
    v_raw = V_fp4_u8.view(BH, T, 2, 40, 8, 16)
    v_lin = torch.empty((BH, T, 160, 2, 32), device=V_fp4_u8.device, dtype=torch.uint8)
    for d_grp in range(40):
        for sub in range(4):
            d = d_grp * 4 + sub
            swz0 = (sub * 2 + 0) ^ (d_grp & 7)
            swz1 = (sub * 2 + 1) ^ (d_grp & 7)
            v_lin[:, :, d, :, 0:16] = v_raw[:, :, :, d_grp, swz0, :]
            v_lin[:, :, d, :, 16:32] = v_raw[:, :, :, d_grp, swz1, :]
    v_lin = v_lin.reshape(BH, T, 160, 64)
    sf_lin = (
        V_sf_u8.view(BH, T, 2, 160, 4).permute(0, 1, 3, 2, 4).reshape(BH, T, 160, 8)
    )
    return v_lin, sf_lin


def test_2_pack_and_dequant():
    print(
        "\n=== Test 2: Dual-NVFP4 192-dim QK & 160-dim Transposed V Packing (TMA Swizzled + pi32) ==="
    )
    torch.manual_seed(7)
    BH, N, D = 4, 256, 128
    Q_rot = torch.randn(BH, N, D, device=device, dtype=torch.bfloat16)
    K_rot = torch.randn(BH, N, D, device=device, dtype=torch.bfloat16)
    V_rot = torch.randn(BH, N, D, device=device, dtype=torch.bfloat16)
    sq = (448.0 * 6.0) / Q_rot.abs().amax(dim=(1, 2)).float().clamp(min=1e-6)
    sk = (448.0 * 6.0) / K_rot.abs().amax(dim=(1, 2)).float().clamp(min=1e-6)
    sv = (448.0 * 6.0) / V_rot.abs().amax(dim=(1, 2)).float().clamp(min=1e-6)

    Q_fp4, Q_sf = ext.pack_qk_192(Q_rot, sq, True, True)
    K_fp4, K_sf = ext.pack_qk_192(K_rot, sk, False, True)
    V_fp4_t, V_sf_t = ext.pack_v_160_transposed(V_rot, sv, True)

    K_fp4_lin, K_sf_lin = unswizzle_k_tile(K_fp4, K_sf, BH, N)
    Q_dec = decode_fp4_packed_tensor(Q_fp4, Q_sf, sq)
    K_dec = decode_fp4_packed_tensor(K_fp4_lin, K_sf_lin, sk)

    V_lin, V_sf_lin = unswizzle_v_tile(V_fp4_t, V_sf_t, BH, N)
    V_dec_tile = decode_fp4_packed_tensor(V_lin, V_sf_lin, sv.view(BH, 1, 1, 1))
    pi32_idx = torch.tensor(
        [(j & ~31) | ((j & 6) << 2) | ((j & 24) >> 2) | (j & 1) for j in range(128)],
        device=device,
    )
    V_dec_unp = torch.empty_like(V_dec_tile)
    V_dec_unp[:, :, :, pi32_idx] = V_dec_tile
    V_dec_t = V_dec_unp.permute(0, 2, 1, 3).reshape(BH, 160, N)

    S_ref = torch.bmm(Q_rot.float(), K_rot.float().transpose(1, 2))
    S_dec = torch.bmm(Q_dec, K_dec.transpose(1, 2))
    V_rec = torch.cat(
        [V_dec_t[:, :96, :], V_dec_t[:, 96:128, :] + V_dec_t[:, 128:160, :]], dim=1
    ).transpose(1, 2)
    print(
        f"  192-dim QK dot-product SNR (random Gaussian): {snr_db(S_ref, S_dec):.2f} dB"
    )
    print(
        f"  160-dim V^T reconstruction SNR (random Gaussian): {snr_db(V_rot.float(), V_rec):.2f} dB"
    )
    assert snr_db(S_ref, S_dec) > 15.0 and snr_db(V_rot.float(), V_rec) > 16.0
    print("  PASSED!")


def _check_attention_case(
    name: str, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, min_snr_db: float
):
    N = Q.shape[2]
    scale = 1.0 / math.sqrt(128.0)
    S_ref = torch.matmul(Q.float(), K.float().transpose(-1, -2)) * scale
    O_ref = torch.matmul(torch.softmax(S_ref, dim=-1), V.float())

    O_nopeel = subfold_fp4_attention(Q, K, V, peel_enabled=False, use_4over6_p=False)
    O_nvfp4_d0 = subfold_fp4_attention(
        Q,
        K,
        V,
        peel_enabled=True,
        peel_delta=0.0,
        bf16_peel_read=False,
        use_4over6_p=False,
    )
    O_nvfp4_d1 = subfold_fp4_attention(
        Q,
        K,
        V,
        peel_enabled=True,
        peel_delta=1.0,
        bf16_peel_read=False,
        use_4over6_p=False,
    )
    O_bf16_d1 = subfold_fp4_attention(
        Q,
        K,
        V,
        peel_enabled=True,
        peel_delta=1.0,
        bf16_peel_read=True,
        use_4over6_p=False,
    )
    O_bf16_d1_46 = subfold_fp4_attention(
        Q,
        K,
        V,
        peel_enabled=True,
        peel_delta=1.0,
        bf16_peel_read=True,
        use_4over6_p=True,
    )

    print(
        f"  {name:28s} (N={N:4d}) | "
        f"NoPeel={snr_db(O_ref, O_nopeel):5.2f}dB | "
        f"NVFP4(d=0)={snr_db(O_ref, O_nvfp4_d0):5.2f}dB | "
        f"NVFP4(d=1)={snr_db(O_ref, O_nvfp4_d1):5.2f}dB | "
        f"BF16(d=1)={snr_db(O_ref, O_bf16_d1):5.2f}dB | "
        f"BF16+4/6P={snr_db(O_ref, O_bf16_d1_46):5.2f}dB"
    )
    assert snr_db(O_ref, O_bf16_d1) > min_snr_db, f"Unexpectedly low SNR on {name}!"


def test_3_fused_attention():
    print("\n=== Test 3: Full Fused SM120 SubFold-FP4 Attention Kernel ===")
    dump_dir = Path(__file__).resolve().parent.parent / "experiments" / "qkv_dumps"
    dump_paths = [
        dump_dir / "wan21_1.3b_s10_t833_L14.pt",
        dump_dir / "wan22_5b_s10_t833_L10.pt",
        dump_dir / "wan22_a14b_hi_s4_L19.pt",
        dump_dir / "hy15_auth_s10_L18.pt",
    ]

    last_qkv = None
    for p in dump_paths:
        if not p.exists():
            continue
        d = torch.load(p, map_location=device)
        Q, K, V = (
            d["q"].to(torch.bfloat16),
            d["k"].to(torch.bfloat16),
            d["v"].to(torch.bfloat16),
        )
        if Q.dim() == 3:
            Q, K, V = Q.unsqueeze(0), K.unsqueeze(0), V.unsqueeze(0)
        N = (Q.shape[2] // 128) * 128
        Q, K, V = (
            Q[:, :, :N, :].contiguous(),
            K[:, :, :N, :].contiguous(),
            V[:, :, :N, :].contiguous(),
        )
        _check_attention_case(p.stem, Q, K, V, min_snr_db=29.0)
        last_qkv = (Q, K, V)

    # Always run synthetic checks (aligned & non-128-aligned sequence lengths, plus v_fold=True/False).
    torch.manual_seed(123)
    for N, label in [(512, "synthetic_aligned"), (550, "synthetic_unaligned")]:
        Q = torch.randn(1, 8, N, 128, device=device, dtype=torch.bfloat16)
        K = torch.randn(1, 8, N, 128, device=device, dtype=torch.bfloat16)
        V = torch.randn(1, 8, N, 128, device=device, dtype=torch.bfloat16)
        # Inject low-rank subspace energy + channel DC offset to exercise subspace folding & smoothing.
        Q[:, :, :, :8] *= 4.0
        K[:, :, :, :8] *= 4.0
        K += 2.0
        _check_attention_case(label, Q, K, V, min_snr_db=20.0)
        last_qkv = (Q, K, V)

    # Test cross-step basis cache hit vs miss equivalence.
    Q, K, V = last_qkv
    for vf in (False, True, "auto"):
        cache = SubFoldBasisCache()
        O_miss = subfold_fp4_attention(
            Q, K, V, cache=cache, update_cache=True, v_fold=vf
        )
        O_hit = subfold_fp4_attention(
            Q, K, V, cache=cache, update_cache=False, v_fold=vf
        )
        diff = (O_miss.float() - O_hit.float()).abs().max().item()
        print(f"  Cache miss vs hit max diff (v_fold={vf}): {diff:.3e}")
        assert diff == 0.0
    print("  ALL FUSED ATTENTION TESTS PASSED!")


def test_4_asymmetric_seq_len():
    print("\n=== Test 4: Native Asymmetric Sequence Lengths (N_q != N_k) ===")
    torch.manual_seed(2026)

    def _make_qkv(H: int, N_q: int, N_k: int):
        Q = torch.randn(1, H, N_q, 128, device=device, dtype=torch.bfloat16)
        K = torch.randn(1, H, N_k, 128, device=device, dtype=torch.bfloat16)
        V = torch.randn(1, H, N_k, 128, device=device, dtype=torch.bfloat16)
        Q[:, :, :, :8] *= 4.0
        K[:, :, :, :8] *= 4.0
        K += 2.0
        return Q, K, V

    cases = [
        # (H, N_q, N_k, label)
        (4, 37, 53, "short_nq_lt_nk"),
        (4, 73, 19, "short_nq_gt_nk"),
        (4, 64, 128, "subtile_q_full_k"),
        (4, 256, 77, "cross_attn_nq_gt_nk"),
        (4, 512, 550, "aligned_q_unaligned_k"),
        (4, 550, 512, "unaligned_q_aligned_k"),
        (4, 550, 700, "both_unaligned_lt"),
        (4, 700, 300, "both_unaligned_gt"),
        (4, 129, 1, "odd_nq_gt_nk_pad_1"),
        (4, 513, 512, "odd_nq_gt_nk_pad_512"),
        (4, 4096, 512, "long_q_short_k"),
    ]
    scale = 1.0 / math.sqrt(128.0)
    for H, N_q, N_k, label in cases:
        Q, K, V = _make_qkv(H, N_q, N_k)
        S_ref = torch.matmul(Q.float(), K.float().transpose(-1, -2)) * scale
        O_ref = torch.matmul(torch.softmax(S_ref, dim=-1), V.float())

        for vf in (False, True, "auto"):
            cache = SubFoldBasisCache()
            O_def = subfold_fp4_attention(
                Q, K, V, v_fold=vf, cache=cache, update_cache=True
            )
            assert O_def.shape == (1, H, N_q, 128), f"Bad shape {O_def.shape}"
            assert torch.isfinite(O_def).all(), (
                f"Non-finite output on {label} v_fold={vf}"
            )
            O_hit = subfold_fp4_attention(
                Q, K, V, v_fold=vf, cache=cache, update_cache=False
            )
            assert (O_def.float() - O_hit.float()).abs().max().item() == 0.0, (
                f"Cache mismatch on {label}"
            )
            O_det = subfold_fp4_attention(Q, K, V, v_fold=vf)
            assert (O_def.float() - O_det.float()).abs().max().item() == 0.0, (
                f"Non-deterministic on {label}"
            )
            s_db = snr_db(O_ref, O_def)
            assert s_db > 19.0, (
                f"Low SNR {s_db:.2f} dB on {label} (N_q={N_q}, N_k={N_k}, v_fold={vf})"
            )

        O_qs = subfold_fp4_attention(Q, K, V, use_q_smooth=True)
        assert O_qs.shape == (1, H, N_q, 128) and torch.isfinite(O_qs).all()
        s_qs = snr_db(O_ref, O_qs)
        assert s_qs > 19.0, f"Low use_q_smooth SNR {s_qs:.2f} dB on {label}"

        O_bi = subfold_fp4_attention(Q, K, V, use_bias=True)
        assert O_bi.shape == (1, H, N_q, 128) and torch.isfinite(O_bi).all()
        s_bi = snr_db(O_ref, O_bi)
        assert s_bi > 19.0, f"Low use_bias SNR {s_bi:.2f} dB on {label}"

        O_np = subfold_fp4_attention(Q, K, V, peel_enabled=False, v_fold=True)
        assert O_np.shape == (1, H, N_q, 128) and torch.isfinite(O_np).all()
        print(
            f"  {label:24s} (N_q={N_q:4d}, N_k={N_k:4d}) | "
            f"default={snr_db(O_ref, O_def):5.2f}dB | q_smooth={s_qs:5.2f}dB | bias={s_bi:5.2f}dB"
        )

    # Verify Qwen-Image-2.1 shape (N_q=16384, N_k=16409):
    #   (a) Given the same basis, native vs zero-padded Q must be 100% bit-exact (max_diff == 0.0);
    #   (b) With fresh basis, W_qk agrees to ~1 BF16 ULP (cuBLAS K=4096 vs K=4121 reduction order).
    H, N_q, N_k = 4, 16384, 16409
    Q, K, V = _make_qkv(H, N_q, N_k)
    Q_pad = torch.cat(
        [Q, torch.zeros((1, H, N_k - N_q, 128), device=device, dtype=Q.dtype)], dim=2
    ).contiguous()
    for vf in (False, True):
        cache_shared = SubFoldBasisCache()
        O_native = subfold_fp4_attention(
            Q, K, V, v_fold=vf, cache=cache_shared, update_cache=True
        )
        O_padded_same_basis = subfold_fp4_attention(
            Q_pad, K, V, v_fold=vf, cache=cache_shared, update_cache=False
        )[:, :, :N_q, :]
        same_basis_diff = (
            (O_native.float() - O_padded_same_basis.float()).abs().max().item()
        )
        cache_pad = SubFoldBasisCache()
        _ = subfold_fp4_attention(
            Q_pad, K, V, v_fold=vf, cache=cache_pad, update_cache=True
        )
        w_diff = (cache_shared.W_qk.float() - cache_pad.W_qk.float()).abs().max().item()
        print(
            f"  Qwen2.1 shape (16384 vs 16409) v_fold={vf!s:5s} | "
            f"same-basis max_diff={same_basis_diff:.3e} | fresh W_qk max_diff={w_diff:.3e}"
        )
        assert same_basis_diff == 0.0, (
            f"Expected bit-exact match vs zero-padded Q with shared basis, got {same_basis_diff}"
        )
        assert w_diff < 1e-2, f"Unexpectedly large fresh W_qk diff: {w_diff}"

    print("  ALL ASYMMETRIC N_q != N_k TESTS PASSED!")


def _check_workspace_reuse(nq, nk, bf16):
    """Constant V isolates block means. Adjacent launches alternate signs."""

    def zeros(*shape):
        return torch.zeros(shape, dtype=torch.uint8, device=device)

    packed = (
        zeros(1, nq, 96),
        zeros(1, nq, 12),
        zeros(1, nk, 96),
        zeros(1, nk, 12),
        zeros(1, 128, nk // 2),
        zeros(1, 128, nk // 16),
    )
    scale = torch.ones(1, device=device)
    means = [
        torch.full((1, nk // 128, 128), sign, device=device) for sign in (1.0, -1.0)
    ]
    raw = [m.repeat_interleave(128, dim=1).bfloat16() for m in means]
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]

    def launch(i):
        return ext.subfold_attn_sm120(
            *packed,
            raw[i] if bf16 else None,
            None,
            None,
            means[i],
            scale,
            scale,
            scale,
            1 / math.sqrt(128),
            0.0,
            True,
            bf16,
            False,
            nk,
            False,
            nq,
        )

    # Warm up the specialization and finish input construction before using side streams.
    launch(0)
    torch.cuda.synchronize()
    for count in (1, 2):
        outputs = []
        for i in range(20):
            with torch.cuda.stream(streams[i % count]):
                outputs.append(launch(i % 2))
        torch.cuda.synchronize()
        errors = torch.stack(
            [
                (out - (1 if i % 2 == 0 else -1)).abs().max()
                for i, out in enumerate(outputs)
            ]
        )
        assert errors.max().item() == 0, (nq, nk, bf16, count, errors.tolist())


def test_5_workspace_reuse():
    print("\n=== Test 5: Block means and Split-K workspace reuse ===")
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    # One full wave and one tail tile with 64 full K tiles forces an eight-way split.
    for bf16 in (False, True):
        _check_workspace_reuse(8192, 32768, bf16)
        _check_workspace_reuse((sms + 1) * 128, 8192, bf16)
    print("  PASSED single-stream and two-stream launches")


def test_6_probability_quantization():
    print("\n=== Test 6: Probability quantization dispatch ===")
    torch.manual_seed(123)
    q, k, v = [
        torch.randn(1, 3, n, 128, device=device, dtype=torch.bfloat16)
        for n in (550, 700, 700)
    ]
    scores = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(128)
    ref = scores.softmax(-1) @ v.float()
    for mode in (
        {"v_fold": False},
        {"v_fold": True},
        {"use_q_smooth": True},
        {"use_bias": True},
    ):
        cache = SubFoldBasisCache()
        subfold_fp4_attention(q, k, v, cache=cache, **mode)
        for peel, bf16, delta in (
            (False, False, 0.0),
            (True, False, 0.0),
            (True, True, 0.0),
            (True, False, 1.0),
            (True, True, 1.0),
        ):
            standard, alternate = [
                subfold_fp4_attention(
                    q,
                    k,
                    v,
                    cache=cache,
                    update_cache=False,
                    peel_enabled=peel,
                    bf16_peel_read=bf16,
                    peel_delta=delta,
                    use_4over6_p=flag,
                    **mode,
                )
                for flag in (False, True)
            ]
            case = (mode, peel, bf16, delta)
            assert not torch.equal(standard, alternate), case
            assert torch.isfinite(alternate).all(), case
            assert snr_db(ref, alternate) > 12.0, (case, snr_db(ref, alternate))
    print("  PASSED all 20 mode and peel combinations")


if __name__ == "__main__":
    test_1_raw_ptx_mma()
    test_2_pack_and_dequant()
    test_3_fused_attention()
    test_4_asymmetric_seq_len()
    test_5_workspace_reuse()
    test_6_probability_quantization()
