"""
SubFold-FP4: End-to-End Blackwell SM120 NVFP4 Attention API.

Implements both axes of SubFold-FP4:
  - Channel Axis: Zero-write Block-128 V centering, Global-K-Smooth or Global-QK-Smooth
    (with 1D bias b_K [BH, N]), joint value-weighted covariance basis, and 192/160 (or 192/128)
    dual-NVFP4 packing.
  - Sequence Axis: Single-pass online margin peak peeling (delta=0 default), exact FP32
    MUFU.EX2 online softmax, 2-warp dual-barrier ping-pong, and generalized tail Split-K.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ._ext import get_ext
from .basis import (
    SubFoldBasisCache,
    _fast_batched_subspace_split,
    _get_dct96,
    _get_had32,
    compute_subfold_bases,
)


def _resolve_fast_path_bases(
    ext,
    q3: torch.Tensor,
    k3: torch.Tensor,
    v3: torch.Tensor,
    *,
    req_v_fold: bool | str,
    basis_mode: str,
    use_q_smooth: bool,
    cache: SubFoldBasisCache | None,
    update_cache: bool,
    offline_v: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, bool, torch.Tensor | None]:
    """Lookup or recompute (W_qk, W_v) and determine whether V subspace folding is enabled."""
    if cache is not None and (not update_cache) and (cache.W_qk is not None):
        if req_v_fold == "auto":
            eff_v_fold = (
                bool(cache.use_v_fold)
                if cache.use_v_fold is not None
                else (cache.W_v is not None)
            )
        else:
            eff_v_fold = bool(req_v_fold)
        cache_hit = (not eff_v_fold) or offline_v or (cache.W_v is not None)
    else:
        cache_hit = False
        eff_v_fold = False

    if cache_hit:
        return cache.W_qk, cache.W_v, eff_v_fold, None

    # Compute FP32 K mean once when refreshing on the default zero-pad path so
    # both basis subsampling and prepack_qkv_fast share a single K scan.
    k_mean_f32: torch.Tensor | None = None
    if (
        (not use_q_smooth)
        and hasattr(ext, "fast_mean_dim1_f32")
        and k3.is_cuda
        and k3.dtype == torch.bfloat16
        and k3.shape[-1] == 128
    ):
        k_mean_f32 = ext.fast_mean_dim1_f32(k3.contiguous())

    basis_v_arg: bool | str = False if offline_v else req_v_fold
    W_qk, W_v = compute_subfold_bases(
        q3,
        k3,
        v3,
        basis_mode=basis_mode,
        compute_v_basis=basis_v_arg,
        center_q=use_q_smooth,
        center_k=True,
        k_mean_f32=k_mean_f32,
    )
    if offline_v:
        eff_v_fold = req_v_fold is True
    else:
        eff_v_fold = W_v is not None

    if cache is not None:
        cache.W_qk = W_qk
        cache.W_v = W_v
        cache.use_v_fold = eff_v_fold
    return W_qk, W_v, eff_v_fold, k_mean_f32


def _run_zero_pad_fast_path(
    ext,
    q3: torch.Tensor,
    k3: torch.Tensor,
    v3: torch.Tensor,
    *,
    N_q: int,
    N_k: int,
    inv_sqrt_d: float,
    peel_enabled: bool,
    peel_delta: float,
    bf16_peel_read: bool,
    use_4over6_qkv: bool,
    use_4over6_p: bool,
    use_q_smooth: bool,
    v_fold: bool | str,
    basis_mode: str,
    cache: SubFoldBasisCache | None,
    update_cache: bool,
    offline_v: bool,
) -> torch.Tensor:
    """Zero-pad fast path avoiding F.pad input copies and output slice copies."""
    BH, _, D = q3.shape
    req_v_fold: bool | str = True if use_q_smooth else v_fold
    W_qk, W_v, eff_v_fold, k_mean_f32 = _resolve_fast_path_bases(
        ext,
        q3,
        k3,
        v3,
        req_v_fold=req_v_fold,
        basis_mode=basis_mode,
        use_q_smooth=use_q_smooth,
        cache=cache,
        update_cache=update_cache,
        offline_v=offline_v,
    )

    eff_bf16_peel = peel_enabled and bf16_peel_read
    if use_q_smooth:
        Q_rot = torch.bmm(q3, W_qk).contiguous()
        K_rot = torch.bmm(k3, W_qk).contiguous()
        s_q_glob, s_k_glob, q_mean_rot, k_mean_rot, b_k = ext.qk_global_smooth_bk(
            Q_rot, K_rot, N_k, N_q
        )
        Q_fp4, Q_sf = ext.pack_qk_192(
            Q_rot, s_q_glob, True, use_4over6_qkv, q_mean_rot, N_q
        )
        del Q_rot
        K_fp4, K_sf = ext.pack_qk_192(
            K_rot, s_k_glob, False, use_4over6_qkv, k_mean_rot, N_k
        )
        del K_rot
        V_rot = v3 if offline_v else torch.bmm(v3, W_v).contiguous()
        mu_tilde, s_v_glob = ext.v_block128_mu_sglob(V_rot, N_k)
        V_fp4_t, V_sf_t = ext.pack_v_160_transposed(
            V_rot, s_v_glob, use_4over6_qkv, mu_tilde, N_k, True
        )
        O_128 = ext.subfold_attn_sm120(
            Q_fp4,
            Q_sf,
            K_fp4,
            K_sf,
            V_fp4_t,
            V_sf_t,
            V_rot if eff_bf16_peel else None,
            b_k,
            None,
            mu_tilde,
            s_q_glob,
            s_k_glob,
            s_v_glob,
            inv_sqrt_d,
            float(peel_delta),
            peel_enabled,
            eff_bf16_peel,
            use_4over6_p,
            N_k,
            True,
            N_q,
        )
    else:
        # L2-resident head-chunked Q -> K -> V rotate, stats, and NVFP4 pack pipeline.
        # 48 MB keeps rotated scratch resident inside SM120 L2 across 16K..111K sequences.
        l2_budget_mb = 48
        (
            Q_fp4,
            Q_sf,
            s_q_glob,
            K_fp4,
            K_sf,
            s_k_glob,
            V_fp4_t,
            V_sf_t,
            mu_tilde,
            s_v_glob,
            V_rot,
        ) = ext.prepack_qkv_fast(
            q3,
            k3,
            v3,
            W_qk,
            None if (not eff_v_fold or offline_v) else W_v,
            use_4over6_qkv,
            eff_v_fold,
            eff_bf16_peel,
            l2_budget_mb,
            k_mean_f32,
        )
        O_128 = ext.subfold_attn_sm120(
            Q_fp4,
            Q_sf,
            K_fp4,
            K_sf,
            V_fp4_t,
            V_sf_t,
            V_rot,
            None,
            None,
            mu_tilde,
            s_q_glob,
            s_k_glob,
            s_v_glob,
            inv_sqrt_d,
            float(peel_delta),
            peel_enabled,
            eff_bf16_peel,
            use_4over6_p,
            N_k,
            eff_v_fold,
            N_q,
        )

    if eff_v_fold and (not offline_v):
        if (
            hasattr(ext, "bmm_rot128_wt")
            and O_128.is_cuda
            and D == 128
            and (BH * N_q <= 524288)
        ):
            return ext.bmm_rot128_wt(O_128, W_v)
        return torch.bmm(O_128, W_v.transpose(1, 2))
    return O_128


def _run_bicenter_bias_path(
    ext,
    q3: torch.Tensor,
    k3: torch.Tensor,
    v3: torch.Tensor,
    *,
    N_q: int,
    N_k: int,
    inv_sqrt_d: float,
    peel_enabled: bool,
    peel_delta: float,
    bf16_peel_read: bool,
    use_4over6_qkv: bool,
    use_4over6_p: bool,
    basis_mode: str,
    cache: SubFoldBasisCache | None,
    update_cache: bool,
    offline_v: bool,
) -> torch.Tensor:
    """High-precision path with full Block-128 bi-centering (Q, K, V) and 2D bias terms."""
    pad_q = (128 - (N_q % 128)) % 128
    pad_k = (128 - (N_k % 128)) % 128
    if pad_q > 0:
        q3 = F.pad(q3, (0, 0, 0, pad_q), value=0.0).contiguous()
    if pad_k > 0:
        k3 = F.pad(k3, (0, 0, 0, pad_k), value=0.0).contiguous()
        v3 = F.pad(v3, (0, 0, 0, pad_k), value=0.0).contiguous()
    Q_c, Q_bar = ext.block128_center(q3)
    K_c, K_bar = ext.block128_center(k3)
    V_c, mu_b = ext.block128_center(v3)

    dS_q = torch.bmm(Q_bar, K_c.transpose(1, 2))
    if pad_k > 0:
        dS_q[:, :, N_k:] = -1e4
    dS_k = torch.bmm(K_bar, q3.transpose(1, 2))

    if (
        cache is not None
        and (not update_cache)
        and (cache.W_qk is not None)
        and (cache.W_v is not None)
    ):
        W_qk, W_v = cache.W_qk, cache.W_v
    else:
        W_qk, W_v = compute_subfold_bases(
            Q_c[:, :N_q, :],
            K_c[:, :N_k, :],
            V_c[:, :N_k, :],
            basis_mode=basis_mode,
            compute_v_basis=True,
        )
        if cache is not None:
            cache.W_qk = W_qk
            cache.W_v = W_v
            cache.use_v_fold = True

    Q_rot = torch.bmm(Q_c, W_qk).contiguous()
    K_rot = torch.bmm(K_c, W_qk).contiguous()
    if offline_v:
        V_rot = V_c
        mu_tilde = mu_b.float().contiguous()
    else:
        V_rot = torch.bmm(V_c, W_v).contiguous()
        mu_tilde = torch.bmm(mu_b, W_v).float().contiguous()

    s_q_glob, s_k_glob, s_v_glob = ext.compute_s_glob_3(Q_rot, K_rot, V_rot)
    Q_fp4, Q_sf = ext.pack_qk_192(Q_rot, s_q_glob, True, use_4over6_qkv, None, N_q)
    K_fp4, K_sf = ext.pack_qk_192(K_rot, s_k_glob, False, use_4over6_qkv, None, N_k)
    V_fp4_t, V_sf_t = ext.pack_v_160_transposed(
        V_rot, s_v_glob, use_4over6_qkv, None, N_k, True
    )

    eff_bf16_peel = peel_enabled and bf16_peel_read
    O_128 = ext.subfold_attn_sm120(
        Q_fp4,
        Q_sf,
        K_fp4,
        K_sf,
        V_fp4_t,
        V_sf_t,
        V_rot if eff_bf16_peel else None,
        dS_q,
        dS_k,
        mu_tilde,
        s_q_glob,
        s_k_glob,
        s_v_glob,
        inv_sqrt_d,
        float(peel_delta),
        peel_enabled,
        eff_bf16_peel,
        use_4over6_p,
        N_k,
        True,
        N_q,
    )

    O_out = O_128 if offline_v else torch.bmm(O_128, W_v.transpose(1, 2))
    return O_out


def subfold_fp4_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    *,
    peel_enabled: bool = True,
    peel_delta: float = 0.0,
    bf16_peel_read: bool = True,
    use_4over6_qkv: bool = True,
    use_4over6_p: bool = False,
    use_bias: bool = False,
    use_q_smooth: bool = False,
    v_fold: bool | str = "auto",
    basis_mode: str = "sum_cov",
    cache: SubFoldBasisCache | None = None,
    update_cache: bool = True,
    offline_v: bool = False,
) -> torch.Tensor:
    """
    Execute fused SM120 SubFold-FP4 attention on Q in [B, H, N_q, 128] and K, V in [B, H, N_k, 128] (BF16).

    Default algorithm:
      - QK: 192-dim dual-NVFP4 channel-axis subspace folding (r_QK = 32) + Global-K-Smooth.
      - V:  Zero-write Block-128 centering + on-demand token-axis subspace folding (v_fold="auto"):
            r_V = 0 (128-dim, W_V = I, 8-step PV) when tokP2M <= 32.0;
            r_V = 32 (160-dim dual-NVFP4 V, 10-step PV) when tokP2M > 32.0.
      - P:  Single-pass online margin peak peeling with direct BF16 V read + sink/diagonal tile order.
    """
    ext = get_ext()
    assert Q.dim() == 4 and K.dim() == 4 and V.dim() == 4 and Q.shape[-1] == 128, (
        "Expected Q [B, H, N_q, 128] and K, V [B, H, N_k, 128]"
    )
    assert K.shape == V.shape and Q.shape[:2] == K.shape[:2] and K.shape[-1] == 128, (
        f"Shape mismatch: Q={tuple(Q.shape)}, K={tuple(K.shape)}, V={tuple(V.shape)}"
    )
    B, H, N_q, D = Q.shape
    N_k = K.shape[2]
    assert B > 0 and H > 0 and N_q > 0 and N_k > 0, (
        f"Batch, head, and sequence dimensions must be positive: B={B}, H={H}, N_q={N_q}, N_k={N_k}"
    )
    BH = B * H
    inv_sqrt_d = 1.0 / math.sqrt(D)

    q3 = Q.to(torch.bfloat16).contiguous().view(BH, N_q, D)
    k3 = K.to(torch.bfloat16).contiguous().view(BH, N_k, D)
    v3 = V.to(torch.bfloat16).contiguous().view(BH, N_k, D)

    if not use_bias:
        O_out = _run_zero_pad_fast_path(
            ext,
            q3,
            k3,
            v3,
            N_q=N_q,
            N_k=N_k,
            inv_sqrt_d=inv_sqrt_d,
            peel_enabled=peel_enabled,
            peel_delta=peel_delta,
            bf16_peel_read=bf16_peel_read,
            use_4over6_qkv=use_4over6_qkv,
            use_4over6_p=use_4over6_p,
            use_q_smooth=use_q_smooth,
            v_fold=v_fold,
            basis_mode=basis_mode,
            cache=cache,
            update_cache=update_cache,
            offline_v=offline_v,
        )
    else:
        O_out = _run_bicenter_bias_path(
            ext,
            q3,
            k3,
            v3,
            N_q=N_q,
            N_k=N_k,
            inv_sqrt_d=inv_sqrt_d,
            peel_enabled=peel_enabled,
            peel_delta=peel_delta,
            bf16_peel_read=bf16_peel_read,
            use_4over6_qkv=use_4over6_qkv,
            use_4over6_p=use_4over6_p,
            basis_mode=basis_mode,
            cache=cache,
            update_cache=update_cache,
            offline_v=offline_v,
        )
    return O_out.view(B, H, N_q, D)


__all__ = [
    "SubFoldBasisCache",
    "_fast_batched_subspace_split",
    "_get_dct96",
    "_get_had32",
    "compute_subfold_bases",
    "subfold_fp4_attention",
]
