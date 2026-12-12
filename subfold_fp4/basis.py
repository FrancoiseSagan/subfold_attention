"""Subspace basis estimation and orthogonal transform caches for SubFold-FP4."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ._ext import get_ext

_HAD32_CACHE: dict[str, torch.Tensor] = {}
_DCT96_CACHE: dict[str, torch.Tensor] = {}


def _get_had32(device: torch.device) -> torch.Tensor:
    """Return the cached normalized 32x32 Walsh-Hadamard matrix on `device`."""
    key = str(device)
    if key not in _HAD32_CACHE:
        H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
        while H.shape[0] < 32:
            H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
        _HAD32_CACHE[key] = H / math.sqrt(32.0)
    return _HAD32_CACHE[key]


def _get_dct96(device: torch.device) -> torch.Tensor:
    """Return the cached transposed 96x96 orthonormal DCT-II matrix on `device`."""
    key = str(device)
    if key not in _DCT96_CACHE:
        n = torch.arange(96, device=device, dtype=torch.float32)
        k = torch.arange(96, device=device, dtype=torch.float32)[:, None]
        C = torch.cos(math.pi * (n + 0.5) * k / 96.0)
        C[0] *= 1.0 / math.sqrt(96.0)
        C[1:] *= math.sqrt(2.0 / 96.0)
        _DCT96_CACHE[key] = C.t().contiguous()
    return _DCT96_CACHE[key]


@dataclass
class SubFoldBasisCache:
    """Caches fused orthogonal transforms W_QK = [U_perp C_96, U_32 H_32] and optional W_V = [U_V_perp, U_V_32]."""

    W_qk: torch.Tensor | None = None  # [BH, 128, 128] BF16
    W_v: torch.Tensor | None = None  # [BH, 128, 128] BF16 (None when r_V = 0)
    use_v_fold: bool | None = (
        None  # Decided once at basis-refresh time (on-demand V-folding)
    )


def _fast_batched_subspace_split(
    S: torch.Tensor, n_iter: int = 3
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Batched Cholesky-QR block subspace iteration and exact orthogonal complement
    for [M, 128, 128] symmetric matrices.

    Uses fused shared-memory CUDA Cholesky-QR / TRSM kernels when available,
    with a PyTorch fallback for non-CUDA or non-128 inputs.
    """
    with torch.amp.autocast("cuda", enabled=False):
        S = S.float().contiguous()
        M, D, _ = S.shape
        diag = S.diagonal(dim1=1, dim2=2)
        idx = diag.topk(32, dim=-1).indices  # [M, 32]
        Y_init = torch.gather(S, 2, idx.unsqueeze(1).expand(M, D, 32)).contiguous()
        Y = Y_init

        ext = get_ext() if (S.is_cuda and D == 128) else None
        use_fused = (
            (ext is not None)
            and hasattr(ext, "batched_chol_qr32")
            and hasattr(ext, "batched_cholesky_trsm")
        )
        if use_fused:
            bad_flag = torch.zeros((1,), dtype=torch.int32, device=S.device)
            for _ in range(n_iter):
                Q = ext.batched_chol_qr32(Y, bad_flag, 0.0, 0.0, False)
                Y = torch.bmm(S, Q)

            # Exact 2-pass Cholesky-QR with automatic in-kernel Householder fallback.
            U32 = ext.batched_chol_qr32(Y, bad_flag, 0.0, 0.0, True)

            if hasattr(ext, "fused_ortho_complement_96"):
                U_perp = ext.fused_ortho_complement_96(U32)
            else:
                rn2 = (U32 * U32).sum(dim=-1)  # [M, 128]
                idx96 = rn2.topk(96, dim=-1, largest=False).indices  # [M, 96]
                U96 = torch.gather(
                    U32, 1, idx96.unsqueeze(-1).expand(M, 96, 32)
                )  # [M, 96, 32]
                U96_t = U96.transpose(1, 2)  # [M, 32, 96]

                G_perp = -torch.bmm(U96, U96_t)  # [M, 96, 96]
                G_perp.diagonal(dim1=1, dim2=2).add_(1.0)
                X = -torch.bmm(U32, U96_t)  # [M, 128, 96]
                X.scatter_add_(
                    1,
                    idx96.unsqueeze(1),
                    torch.ones((M, 1, 96), device=S.device, dtype=S.dtype),
                )
                U_perp = ext.batched_cholesky_trsm(G_perp, X, bad_flag, 0.0, 1e-12)
            return U_perp, U32

        bad = torch.zeros(M, dtype=torch.bool, device=S.device)
        for _ in range(n_iter):
            G = torch.bmm(Y.transpose(1, 2), Y)
            dmax = (
                G.diagonal(dim1=1, dim2=2).amax(dim=-1, keepdim=True).clamp(min=1e-12)
            )
            G.diagonal(dim1=1, dim2=2).add_(1e-5 * dmax + 1e-6)
            L, info = torch.linalg.cholesky_ex(G, check_errors=False)
            bad |= info != 0
            Q = torch.linalg.solve_triangular(
                L.transpose(1, 2), Y, upper=True, left=False
            )
            Y = torch.bmm(S, Q)

        G1 = torch.bmm(Y.transpose(1, 2), Y)
        dmax1 = G1.diagonal(dim1=1, dim2=2).amax(dim=-1, keepdim=True).clamp(min=1e-12)
        G1.diagonal(dim1=1, dim2=2).add_(1e-7 * dmax1 + 1e-12)
        L1, info1 = torch.linalg.cholesky_ex(G1, check_errors=False)
        bad |= info1 != 0
        U32 = torch.linalg.solve_triangular(
            L1.transpose(1, 2), Y, upper=True, left=False
        )

        G2 = torch.bmm(U32.transpose(1, 2), U32)
        L2, info2 = torch.linalg.cholesky_ex(G2, check_errors=False)
        bad |= info2 != 0
        U32 = torch.linalg.solve_triangular(
            L2.transpose(1, 2), U32, upper=True, left=False
        )

        rn2 = (U32 * U32).sum(dim=-1)
        idx96 = rn2.topk(96, dim=-1, largest=False).indices
        U96 = torch.gather(U32, 1, idx96.unsqueeze(-1).expand(M, 96, 32))
        U96_t = U96.transpose(1, 2)

        G_perp = -torch.bmm(U96, U96_t)
        G_perp.diagonal(dim1=1, dim2=2).add_(1.0)
        L_p, info_p = torch.linalg.cholesky_ex(G_perp, check_errors=False)
        bad |= info_p != 0

        if bool(bad.any().item()):
            Y_fb = Y_init
            for _ in range(n_iter):
                Q_fb, _ = torch.linalg.qr(Y_fb, mode="reduced")
                Y_fb = torch.bmm(S, Q_fb)
            Q_full, _ = torch.linalg.qr(Y_fb, mode="complete")
            return Q_full[:, :, 32:], Q_full[:, :, :32]

        X = -torch.bmm(U32, U96_t)
        X.scatter_add_(
            1,
            idx96.unsqueeze(1),
            torch.ones((M, 1, 96), device=S.device, dtype=S.dtype),
        )
        U_perp = torch.linalg.solve_triangular(
            L_p.transpose(1, 2), X, upper=True, left=False
        )
        return U_perp, U32


def _subsample_single_pytorch(
    X_in: torch.Tensor,
    x_mean: torch.Tensor | None,
    n_subsample: int,
    n_blks: int,
    rem: int,
) -> torch.Tensor:
    """PyTorch fallback for block-strided single-tensor subsampling and optional mean subtraction."""
    BH, N, D = X_in.shape
    if n_subsample > 0 and N > n_subsample and n_blks > 0:
        keep_blks = max(1, min(n_blks, n_subsample // 128))
        blk_stride = max(1, n_blks // keep_blks)
        x_view = X_in[:, : n_blks * 128, :].view(BH, n_blks, 128, D)[
            :, ::blk_stride, :, :
        ]
        n_sel_blks = x_view.shape[1]
        n_blk_tok = n_sel_blks * 128
        if rem > 0:
            xs = torch.empty(
                (BH, n_blk_tok + rem, D), device=X_in.device, dtype=X_in.dtype
            )
            xs[:, :n_blk_tok, :].view(BH, n_sel_blks, 128, D).copy_(x_view)
            xs[:, n_blk_tok:, :].copy_(X_in[:, n_blks * 128 :, :])
        else:
            xs = x_view.reshape(BH, n_blk_tok, D)
    else:
        xs = X_in
    if x_mean is not None:
        xs = xs - x_mean
    return xs


def _subsample_kv_pytorch(
    K_in: torch.Tensor,
    V_in: torch.Tensor | None,
    k_mean: torch.Tensor | None,
    n_subsample: int,
    n_blks: int,
    rem: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """PyTorch fallback for block-strided K/V subsampling, K mean subtraction, and Block-128 V centering."""
    BH, N, D = K_in.shape
    if n_subsample > 0 and N > n_subsample and n_blks > 0:
        keep_blks = max(1, min(n_blks, n_subsample // 128))
        blk_stride = max(1, n_blks // keep_blks)
        k_view = K_in[:, : n_blks * 128, :].view(BH, n_blks, 128, D)[
            :, ::blk_stride, :, :
        ]
        n_sel_blks = k_view.shape[1]
        n_blk_tok = n_sel_blks * 128
        if rem > 0:
            ks = torch.empty(
                (BH, n_blk_tok + rem, D), device=K_in.device, dtype=K_in.dtype
            )
            ks[:, :n_blk_tok, :].view(BH, n_sel_blks, 128, D).copy_(k_view)
            ks[:, n_blk_tok:, :].copy_(K_in[:, n_blks * 128 :, :])
        else:
            ks = k_view.reshape(BH, n_blk_tok, D)
        if V_in is not None:
            v_blks = V_in[:, : n_blks * 128, :].view(BH, n_blks, 128, D)[
                :, ::blk_stride, :, :
            ]
            if rem > 0:
                vs = torch.empty(
                    (BH, n_blk_tok + rem, D), device=V_in.device, dtype=V_in.dtype
                )
                torch.sub(
                    v_blks,
                    v_blks.mean(dim=2, keepdim=True),
                    out=vs[:, :n_blk_tok, :].view(BH, n_sel_blks, 128, D),
                )
                v_tail = V_in[:, n_blks * 128 :, :]
                torch.sub(
                    v_tail, v_tail.mean(dim=1, keepdim=True), out=vs[:, n_blk_tok:, :]
                )
            else:
                vs = (v_blks - v_blks.mean(dim=2, keepdim=True)).reshape(
                    BH, n_blk_tok, D
                )
        else:
            vs = None
    else:
        ks = K_in
        if V_in is not None and n_blks > 0:
            v_blks = V_in[:, : n_blks * 128, :].view(BH, n_blks, 128, D)
            n_blk_tok = n_blks * 128
            if rem > 0:
                vs = torch.empty((BH, N, D), device=V_in.device, dtype=V_in.dtype)
                torch.sub(
                    v_blks,
                    v_blks.mean(dim=2, keepdim=True),
                    out=vs[:, :n_blk_tok, :].view(BH, n_blks, 128, D),
                )
                v_tail = V_in[:, n_blk_tok:, :]
                torch.sub(
                    v_tail, v_tail.mean(dim=1, keepdim=True), out=vs[:, n_blk_tok:, :]
                )
            else:
                vs = (v_blks - v_blks.mean(dim=2, keepdim=True)).reshape(
                    BH, n_blk_tok, D
                )
        else:
            vs = (V_in - V_in.mean(dim=1, keepdim=True)) if V_in is not None else None

    if k_mean is not None:
        ks = ks - k_mean
    return ks, vs


def _subsample_qkv_pytorch(
    Q_in: torch.Tensor,
    K_in: torch.Tensor,
    V_in: torch.Tensor | None,
    q_mean: torch.Tensor | None,
    k_mean: torch.Tensor | None,
    n_subsample: int,
    n_blks_q: int,
    rem_q: int,
    n_blks_k: int,
    rem_k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """PyTorch fallback for block-strided Q/K/V subsampling, mean subtraction, and V centering."""
    qs = _subsample_single_pytorch(Q_in, q_mean, n_subsample, n_blks_q, rem_q)
    ks, vs = _subsample_kv_pytorch(K_in, V_in, k_mean, n_subsample, n_blks_k, rem_k)
    return qs, ks, vs


def _subsample_block_params(N: int, n_subsample: int) -> tuple[int, int, int, int]:
    """Compute (n_blks, rem, blk_stride, n_sel_blks) preserving block 0 and any partial tail."""
    n_blks = N // 128
    rem = N - n_blks * 128
    if n_subsample > 0 and N > n_subsample and n_blks > 0:
        keep_blks = max(1, min(n_blks, n_subsample // 128))
        blk_stride = max(1, n_blks // keep_blks)
        n_sel_blks = (n_blks + blk_stride - 1) // blk_stride
    else:
        blk_stride = 1
        n_sel_blks = n_blks
    return n_blks, rem, blk_stride, n_sel_blks


def compute_subfold_bases(
    Q_in: torch.Tensor,
    K_in: torch.Tensor,
    V_in: torch.Tensor | None = None,
    basis_mode: str = "sum_cov",
    n_subsample: int = 4096,
    value_weighted_k: bool = True,
    compute_v_basis: bool | str = "auto",
    v_fold_threshold: float = 32.0,
    center_q: bool = False,
    center_k: bool = False,
    k_mean_f32: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Compute fused orthogonal rotation matrices W_QK (and on-demand W_V) in BF16 ([BH, 128, 128]).

    Subsamples up to `n_subsample` tokens while preserving block 0 and any partial tail block
    (e.g., MM-DiT text tokens), and selects V subspace folding dimension r_V in {0, 32} via
    the token-norm peak-to-median criterion (tokP2M > v_fold_threshold -> r_V=32; else r_V=0).
    """
    with torch.amp.autocast("cuda", enabled=False):
        if Q_in.ndim == 4:
            B_, H_, N_q, D = Q_in.shape
            N_k = K_in.shape[2]
            BH = B_ * H_
            Q_in = Q_in.reshape(BH, N_q, D)
            K_in = K_in.reshape(BH, N_k, D)
            if V_in is not None:
                V_in = V_in.reshape(BH, N_k, D)
        else:
            BH, N_q, D = Q_in.shape
            N_k = K_in.shape[1]

        ext_fast = (
            get_ext()
            if (Q_in.is_cuda and D == 128 and Q_in.dtype == torch.bfloat16)
            else None
        )
        use_fast_mean = (ext_fast is not None) and hasattr(
            ext_fast, "fast_mean_dim1_bf16"
        )
        if center_q:
            q_mean = (
                ext_fast.fast_mean_dim1_bf16(Q_in.contiguous()).unsqueeze(1)
                if use_fast_mean
                else Q_in.mean(dim=1, keepdim=True)
            )
        else:
            q_mean = None
        if center_k:
            if k_mean_f32 is not None:
                k_mean = k_mean_f32.unsqueeze(1)
            else:
                k_mean = (
                    ext_fast.fast_mean_dim1_bf16(K_in.contiguous()).unsqueeze(1)
                    if use_fast_mean
                    else K_in.mean(dim=1, keepdim=True)
                )
        else:
            k_mean = None

        # Always preserve block 0 (leading sink/text) and any partial tail block.
        n_blks_q, rem_q, blk_stride_q, n_sel_blks_q = _subsample_block_params(
            N_q, n_subsample
        )
        n_blks_k, rem_k, blk_stride_k, n_sel_blks_k = _subsample_block_params(
            N_k, n_subsample
        )
        vn = None
        vmed = None
        ext = get_ext() if (Q_in.is_cuda and D == 128) else None
        is_bf16_cuda = (
            (ext is not None)
            and Q_in.dtype == torch.bfloat16
            and K_in.dtype == torch.bfloat16
            and (V_in is None or V_in.dtype == torch.bfloat16)
        )
        need_vs = compute_v_basis is not False
        if (
            N_q == N_k
            and is_bf16_cuda
            and n_blks_k > 0
            and hasattr(ext, "basis_subsample_qkv")
        ):
            qs, ks, vs, vn = ext.basis_subsample_qkv(
                Q_in.contiguous(),
                K_in.contiguous(),
                V_in.contiguous() if V_in is not None else None,
                q_mean.squeeze(1).contiguous() if q_mean is not None else None,
                k_mean.squeeze(1).contiguous() if k_mean is not None else None,
                n_blks_k,
                blk_stride_k,
                n_sel_blks_k,
                rem_k,
                need_vs,
            )
        elif N_q != N_k and is_bf16_cuda:
            if n_blks_q > 0 and hasattr(ext, "basis_subsample_single"):
                qs = ext.basis_subsample_single(
                    Q_in.contiguous(),
                    q_mean.squeeze(1).contiguous() if q_mean is not None else None,
                    n_blks_q,
                    blk_stride_q,
                    n_sel_blks_q,
                    rem_q,
                )
            else:
                qs = _subsample_single_pytorch(
                    Q_in, q_mean, n_subsample, n_blks_q, rem_q
                )

            if n_blks_k > 0 and hasattr(ext, "basis_subsample_kv"):
                ks, vs, vn = ext.basis_subsample_kv(
                    K_in.contiguous(),
                    V_in.contiguous() if V_in is not None else None,
                    k_mean.squeeze(1).contiguous() if k_mean is not None else None,
                    n_blks_k,
                    blk_stride_k,
                    n_sel_blks_k,
                    rem_k,
                    need_vs,
                )
            else:
                k_mean_pt = (
                    k_mean.to(K_in.dtype)
                    if (k_mean is not None and k_mean.dtype != K_in.dtype)
                    else k_mean
                )
                ks, vs = _subsample_kv_pytorch(
                    K_in, V_in, k_mean_pt, n_subsample, n_blks_k, rem_k
                )
        else:
            k_mean_pt = (
                k_mean.to(K_in.dtype)
                if (k_mean is not None and k_mean.dtype != K_in.dtype)
                else k_mean
            )
            qs, ks, vs = _subsample_qkv_pytorch(
                Q_in,
                K_in,
                V_in,
                q_mean,
                k_mean_pt,
                n_subsample,
                n_blks_q,
                rem_q,
                n_blks_k,
                rem_k,
            )

        ext_b = ext if (qs.is_cuda and D == 128) else None
        use_fused_cov = (
            (ext_b is not None)
            and hasattr(ext_b, "fused_basis_from_cov")
            and (qs.dtype == torch.bfloat16)
        )

        CQ = torch.bmm(qs.transpose(1, 2), qs)
        if not use_fused_cov:
            CQ = CQ.float()

        use_fast_scale = (
            value_weighted_k
            and (vn is not None)
            and (ext is not None)
            and hasattr(ext, "scale_ks_by_vn_inplace")
            and ks.dtype == torch.bfloat16
            and ks.is_cuda
            and ks.is_contiguous()
        )
        if (vs is not None or vn is not None) and (
            value_weighted_k or compute_v_basis == "auto"
        ):
            if vn is None:
                vn = torch.linalg.vector_norm(vs, dim=-1, dtype=torch.float32)
            m_stride = max(1, vn.shape[1] // 2048)
            m_count = (vn.shape[1] + m_stride - 1) // m_stride
            if (
                ext is not None
                and hasattr(ext, "fast_vmed_f32")
                and vn.is_cuda
                and vn.dtype == torch.float32
                and vn.is_contiguous()
                and m_count <= 4096
            ):
                vmed_raw = ext.fast_vmed_f32(vn, m_stride).unsqueeze(-1)
            else:
                vmed_raw = vn[:, ::m_stride].median(dim=-1, keepdim=True).values
            vmed = vmed_raw if use_fast_scale else vmed_raw.clamp(min=1e-6)

        tok_p2m_fused = None
        if value_weighted_k and (vs is not None or vn is not None):
            if use_fast_scale:
                want_p2m = compute_v_basis == "auto"
                tok_p2m_fused = ext.scale_ks_by_vn_inplace(
                    ks, vn, vmed.squeeze(-1).contiguous(), want_p2m
                )
                CK = torch.bmm(ks.transpose(1, 2), ks)
            else:
                w = (vn / vmed).clamp(min=0.5, max=16.0).to(ks.dtype).unsqueeze(-1)
                kw = ks * w
                CK = torch.bmm(kw.transpose(1, 2), kw)
        else:
            CK = torch.bmm(ks.transpose(1, 2), ks)
        if not use_fused_cov:
            CK = CK.float()

        if compute_v_basis == "auto":
            if tok_p2m_fused is not None:
                tok_p2m = float(tok_p2m_fused.item())
                do_v_basis = tok_p2m > v_fold_threshold
            elif vs is not None and vn is not None and vmed is not None:
                tok_p2m = float((vn.amax(dim=-1) / vmed.squeeze(-1)).max().item())
                do_v_basis = tok_p2m > v_fold_threshold
            else:
                do_v_basis = False
        else:
            do_v_basis = bool(compute_v_basis) and (vs is not None)

        C96 = _get_dct96(Q_in.device)
        bmode_id = {"sum_cov": 0, "k_pca": 1, "raw_concat": 2}.get(basis_mode, -1)
        if bmode_id < 0:
            raise ValueError(f"Unknown basis_mode: {basis_mode}")

        if use_fused_cov:
            CV = torch.bmm(vs.transpose(1, 2), vs).contiguous() if do_v_basis else None
            W_qk, W_v = ext_b.fused_basis_from_cov(
                CQ.contiguous(), CK.contiguous(), CV, C96, bmode_id, 3
            )
            return W_qk, W_v

        if basis_mode == "sum_cov":
            trQ = (
                CQ.diagonal(dim1=1, dim2=2)
                .sum(-1, keepdim=True)
                .unsqueeze(-1)
                .clamp(min=1e-12)
            )
            trK = (
                CK.diagonal(dim1=1, dim2=2)
                .sum(-1, keepdim=True)
                .unsqueeze(-1)
                .clamp(min=1e-12)
            )
            Sigma = CQ / trQ + CK / trK
        elif basis_mode == "k_pca":
            Sigma = CK
        else:
            Sigma = CQ + CK

        H32 = _get_had32(Q_in.device)

        if do_v_basis:
            CV = torch.bmm(vs.transpose(1, 2), vs).float()
            S_both = torch.cat([Sigma, CV], dim=0)
            S_both = 0.5 * (S_both + S_both.transpose(1, 2))
            U_perp_both, U_32_both = _fast_batched_subspace_split(S_both, n_iter=3)
            U_perp, U_32 = U_perp_both[:BH], U_32_both[:BH]
            Uv_perp, Uv_32 = U_perp_both[BH:], U_32_both[BH:]
            W_qk = (
                torch.cat([torch.matmul(U_perp, C96), torch.matmul(U_32, H32)], dim=-1)
                .to(torch.bfloat16)
                .contiguous()
            )
            W_v = torch.cat([Uv_perp, Uv_32], dim=-1).to(torch.bfloat16).contiguous()
            return W_qk, W_v

        S_qk = 0.5 * (Sigma + Sigma.transpose(1, 2))
        U_perp, U_32 = _fast_batched_subspace_split(S_qk, n_iter=3)
        W_qk = (
            torch.cat([torch.matmul(U_perp, C96), torch.matmul(U_32, H32)], dim=-1)
            .to(torch.bfloat16)
            .contiguous()
        )
        return W_qk, None
