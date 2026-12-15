"""Custom fused Triton kernels for frozen HIP-UMA-DFT inference (both fast FP16 and strict FP32).

Includes:
1. dual_cutoff_graph: 2-pass batched Triton radius graph simultaneously emitting
   target-sorted readout (< ro_cutoff) and message (< msg_cutoff) edges + vectors +
   distances + target pointers in a single pass over coordinates.
2. fused_rbf_species_l0: single-launch Triton kernel computing 32-dim Gaussian or
   InverseDistance RBF in registers + first linear + species tables + LayerNorm + SiLU,
   eliminating (E, 288) x_edge materialization.
3. fused_edge_degree_scatter: single-launch Triton kernel for backbone EdgeDegreeEmbedding
   (wigner_inv_m0 @ radial / rescale + segmented/atomic scatter to nodes).
4. fused_readout_to_blocks: single-launch Triton kernel fusing GateActivation +
   projected SO(2) readout + Wigner-inv M->L rotation + edge_projection.bias +
   Cartesian Wigner-3j contraction directly into (E, 3, 3) blocks.
5. fused_assemble_dense_hessian / fused_finalize_asr_diag: zero-index-array dense
   Hessian assembly with exact structural ASR and analytical bias restoration for
   skipped pairs >= readout_cutoff.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

from fairchem.core.frozen_hip.kernels import _owner


# =============================================================================
# 1. Dual-cutoff batched Triton radius graph (target-sorted, max(sizes) <= 1024)
# =============================================================================


@triton.jit
def _dual_count_kernel(
    P,
    AP,
    FLAGS,
    RO_COUNTS,
    MSG_COUNTS,
    B,
    RO_C2: tl.constexpr,
    MSG_C2: tl.constexpr,
    HAS_MSG: tl.constexpr,
    WIDTH: tl.constexpr,
    LEVELS: tl.constexpr,
):
    atom = tl.program_id(0)
    sample = _owner(atom, AP, B, LEVELS)
    start = tl.load(AP + sample)
    n = tl.load(AP + sample + 1) - start
    j = tl.arange(0, WIDTH)
    valid = (j < n) & (start + j != atom)
    px = tl.load(P + atom * 3)
    py = tl.load(P + atom * 3 + 1)
    pz = tl.load(P + atom * 3 + 2)
    qx = tl.load(P + (start + j) * 3, valid, 0.0)
    qy = tl.load(P + (start + j) * 3 + 1, valid, 0.0)
    qz = tl.load(P + (start + j) * 3 + 2, valid, 0.0)
    dx = qx - px
    dy = qy - py
    dz = qz - pz
    d2 = dx * dx + dy * dy + dz * dz
    keep_ro = valid & (d2 < RO_C2)
    if HAS_MSG:
        keep_msg = valid & (d2 < MSG_C2)
        flag = keep_ro.to(tl.uint8) + keep_msg.to(tl.uint8)
        tl.store(FLAGS + atom * WIDTH + j, flag)
        tl.store(RO_COUNTS + atom, tl.sum(keep_ro.to(tl.int32), axis=0))
        tl.store(MSG_COUNTS + atom, tl.sum(keep_msg.to(tl.int32), axis=0))
    else:
        tl.store(FLAGS + atom * WIDTH + j, keep_ro.to(tl.uint8))
        tl.store(RO_COUNTS + atom, tl.sum(keep_ro.to(tl.int32), axis=0))


@triton.jit
def _dual_write_kernel(
    P,
    AP,
    FLAGS,
    RO_PTR,
    MSG_PTR,
    RO_EI,
    RO_V,
    RO_D,
    MSG_EI,
    MSG_V,
    MSG_D,
    E_RO,
    E_MSG,
    B,
    HAS_MSG: tl.constexpr,
    WIDTH: tl.constexpr,
    LEVELS: tl.constexpr,
):
    atom = tl.program_id(0)
    sample = _owner(atom, AP, B, LEVELS)
    start = tl.load(AP + sample)
    j = tl.arange(0, WIDTH)
    flag = tl.load(FLAGS + atom * WIDTH + j)
    keep_ro = flag >= 1
    source = start + j
    px = tl.load(P + atom * 3)
    py = tl.load(P + atom * 3 + 1)
    pz = tl.load(P + atom * 3 + 2)
    dx = tl.load(P + source * 3, keep_ro, 0.0) - px
    dy = tl.load(P + source * 3 + 1, keep_ro, 0.0) - py
    dz = tl.load(P + source * 3 + 2, keep_ro, 0.0) - pz
    dist = tl.sqrt(dx * dx + dy * dy + dz * dz)

    e_ro64 = E_RO.to(tl.int64)
    out_ro = (tl.load(RO_PTR + atom) + tl.cumsum(keep_ro.to(tl.int32), axis=0) - 1).to(tl.int64)
    tl.store(RO_EI + out_ro, source, keep_ro)
    tl.store(RO_EI + e_ro64 + out_ro, atom, keep_ro)
    tl.store(RO_V + out_ro * 3, dx, keep_ro)
    tl.store(RO_V + out_ro * 3 + 1, dy, keep_ro)
    tl.store(RO_V + out_ro * 3 + 2, dz, keep_ro)
    tl.store(RO_D + out_ro, dist, keep_ro)

    if HAS_MSG:
        keep_msg = flag >= 2
        e_msg64 = E_MSG.to(tl.int64)
        out_msg = (tl.load(MSG_PTR + atom) + tl.cumsum(keep_msg.to(tl.int32), axis=0) - 1).to(tl.int64)
        tl.store(MSG_EI + out_msg, source, keep_msg)
        tl.store(MSG_EI + e_msg64 + out_msg, atom, keep_msg)
        tl.store(MSG_V + out_msg * 3, dx, keep_msg)
        tl.store(MSG_V + out_msg * 3 + 1, dy, keep_msg)
        tl.store(MSG_V + out_msg * 3 + 2, dz, keep_msg)
        tl.store(MSG_D + out_msg, dist, keep_msg)


def dual_cutoff_graph(
    pos: torch.Tensor,
    atom_ptr: torch.Tensor,
    sizes: list[int],
    ro_cutoff: float,
    msg_cutoff: float | None,
):
    """Build target-sorted readout (< ro_cutoff) and message (< msg_cutoff) graphs in 2 launches.

    Returns:
        ro_ei, ro_vec, ro_dist, ro_ptr, msg_ei, msg_vec, msg_dist, msg_ptr
    """
    atoms = pos.shape[0]
    batch = len(sizes)
    max_n = max(sizes)
    dev = pos.device
    pos_c = pos.contiguous()

    if max_n <= 1024:
        width = max(16, triton.next_power_of_2(max_n))
        levels = (batch + 1).bit_length()
        has_msg = msg_cutoff is not None and float(msg_cutoff) < float(ro_cutoff)
        ro_c2 = float(ro_cutoff) * float(ro_cutoff)
        msg_c2 = float(msg_cutoff) * float(msg_cutoff) if has_msg else ro_c2
        flags = torch.empty((atoms, width), dtype=torch.uint8, device=dev)
        ro_counts = torch.empty(atoms, dtype=torch.int32, device=dev)
        msg_counts = torch.empty(atoms, dtype=torch.int32, device=dev) if has_msg else ro_counts
        _dual_count_kernel[(atoms,)](
            pos_c,
            atom_ptr,
            flags,
            ro_counts,
            msg_counts,
            batch,
            ro_c2,
            msg_c2,
            has_msg,
            width,
            levels,
            num_warps=4 if width >= 256 else 2,
        )
        ro_ptr = torch.empty(atoms + 1, dtype=torch.int32, device=dev)
        ro_ptr[0] = 0
        torch.cumsum(ro_counts, dim=0, out=ro_ptr[1:])
        if has_msg:
            msg_ptr = torch.empty(atoms + 1, dtype=torch.int32, device=dev)
            msg_ptr[0] = 0
            torch.cumsum(msg_counts, dim=0, out=msg_ptr[1:])
            totals = torch.stack((ro_ptr[-1], msg_ptr[-1])).tolist()
            e_ro, e_msg = int(totals[0]), int(totals[1])
        else:
            msg_ptr = ro_ptr
            e_ro = e_msg = int(ro_ptr[-1].item())

        ro_ei = torch.empty((2, e_ro), dtype=torch.int64, device=dev)
        ro_vec = torch.empty((e_ro, 3), dtype=torch.float32, device=dev)
        ro_dist = torch.empty(e_ro, dtype=torch.float32, device=dev)
        if has_msg:
            msg_ei = torch.empty((2, e_msg), dtype=torch.int64, device=dev)
            msg_vec = torch.empty((e_msg, 3), dtype=torch.float32, device=dev)
            msg_dist = torch.empty(e_msg, dtype=torch.float32, device=dev)
        else:
            msg_ei, msg_vec, msg_dist = ro_ei, ro_vec, ro_dist

        if e_ro > 0:
            _dual_write_kernel[(atoms,)](
                pos_c,
                atom_ptr,
                flags,
                ro_ptr,
                msg_ptr,
                ro_ei,
                ro_vec,
                ro_dist,
                msg_ei,
                msg_vec,
                msg_dist,
                e_ro,
                e_msg,
                batch,
                has_msg,
                width,
                levels,
                num_warps=4 if width >= 256 else 2,
            )
        return ro_ei, ro_vec, ro_dist, ro_ptr, msg_ei, msg_vec, msg_dist, msg_ptr

    # Large single structure (e.g. protein N > 1024): O(N) Triton cell list once!
    assert batch == 1, "Cell-list dual_cutoff_graph currently supports single large structures"
    from fairchem.core.frozen_hip.chunked import _pair_list_cell
    from fairchem.core.frozen_hip.radial_segmented import radial_target_offsets

    ro_ei = _pair_list_cell(pos_c, float(ro_cutoff))
    ro_vec = pos_c[ro_ei[0]] - pos_c[ro_ei[1]]
    ro_dist = ro_vec.norm(dim=-1)
    # Match strict `< ro_cutoff` semantics of dense head
    strict_ro = ro_dist < float(ro_cutoff)
    if not bool(strict_ro.all()):
        ro_ei = ro_ei[:, strict_ro]
        ro_vec = ro_vec[strict_ro]
        ro_dist = ro_dist[strict_ro]
    ro_ptr = radial_target_offsets(ro_ei, atoms)

    if msg_cutoff is not None and float(msg_cutoff) < float(ro_cutoff):
        keep_m = ro_dist < float(msg_cutoff)
        msg_ei = ro_ei[:, keep_m]
        msg_vec = ro_vec[keep_m]
        msg_dist = ro_dist[keep_m]
        msg_ptr = radial_target_offsets(msg_ei, atoms)
    else:
        msg_ei, msg_vec, msg_dist, msg_ptr = ro_ei, ro_vec, ro_dist, ro_ptr
    return ro_ei, ro_vec, ro_dist, ro_ptr, msg_ei, msg_vec, msg_dist, msg_ptr


# =============================================================================
# 2. Fused RBF(32) + Linear(32->C) + SpeciesTables + LayerNorm + SiLU kernel
# =============================================================================


@triton.jit
def _rbf_species_l0_kernel(
    DIST,
    EDGES,
    NUMBERS,
    RBF_OFF,
    W_DIST_T,
    B0,
    S_TBL,
    T_TBL,
    LN_W,
    LN_B,
    OUT,
    OUT_LO,
    E,
    RBF_COEFF: tl.constexpr,
    IS_INVR: tl.constexpr,
    INVR_SIGMA2: tl.constexpr,
    LN_EPS: tl.constexpr,
    C: tl.constexpr,
    BM: tl.constexpr,
    OUT_FP16: tl.constexpr,
    PRESPLIT: tl.constexpr,
):
    row = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
    valid = row < E
    d = tl.load(DIST + row, valid, 0.0)
    k = tl.arange(0, 32)
    off = tl.load(RBF_OFF + k)
    if IS_INVR:
        u = tl.rsqrt(d * d + INVR_SIGMA2)
        diff = u[:, None] - off[None, :]
    else:
        diff = d[:, None] - off[None, :]
    rbf = tl.exp(RBF_COEFF * diff * diff)  # (BM, 32) fp32

    c = tl.arange(0, C)
    w = tl.load(W_DIST_T + k[:, None] * C + c[None, :])  # (32, C) fp32
    h = tl.dot(rbf, w, input_precision="tf32x3")

    e64 = E.to(tl.int64)
    src_atom = tl.load(EDGES + row, valid, 0).to(tl.int64)
    tgt_atom = tl.load(EDGES + e64 + row, valid, 0).to(tl.int64)
    src_z = tl.load(NUMBERS + src_atom, valid, 0).to(tl.int64)
    tgt_z = tl.load(NUMBERS + tgt_atom, valid, 0).to(tl.int64)

    b0 = tl.load(B0 + c)
    s_val = tl.load(S_TBL + src_z[:, None] * C + c[None, :], valid[:, None], 0.0)
    t_val = tl.load(T_TBL + tgt_z[:, None] * C + c[None, :], valid[:, None], 0.0)
    h = h + b0[None, :] + s_val + t_val

    # LayerNorm over C in FP32
    mean = tl.sum(h, axis=1) / C
    centered = h - mean[:, None]
    var = tl.sum(centered * centered, axis=1) / C
    rstd = tl.rsqrt(var + LN_EPS)
    ln_w = tl.load(LN_W + c)
    ln_b = tl.load(LN_B + c)
    y = centered * rstd[:, None] * ln_w[None, :] + ln_b[None, :]
    # SiLU
    y = y * tl.sigmoid(y)
    if OUT_FP16:
        tl.store(OUT + row[:, None] * C + c[None, :], y.to(tl.float16), valid[:, None])
    elif PRESPLIT:
        bits = y.to(tl.int32, bitcast=True)
        yh = ((bits + 0x1000) & (~0x1FFF)).to(tl.float32, bitcast=True)
        tl.store(OUT + row[:, None] * C + c[None, :], yh, valid[:, None])
        tl.store(OUT_LO + row[:, None] * C + c[None, :], y - yh, valid[:, None])
    else:
        tl.store(OUT + row[:, None] * C + c[None, :], y, valid[:, None])


@triton_op("fairchem::hip_rbf_species_l0", mutates_args={})
def fused_rbf_species_l0(
    dist: torch.Tensor,
    edges: torch.Tensor,
    numbers: torch.Tensor,
    rbf_offset: torch.Tensor,
    w_dist_t: torch.Tensor,
    b0: torch.Tensor,
    s_tbl: torch.Tensor,
    t_tbl: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    rbf_coeff: float,
    is_invr: bool,
    invr_sigma: float,
    ln_eps: float,
    out_fp16: bool,
    use_ieee: bool = False,
) -> torch.Tensor:
    e = dist.shape[0]
    c = w_dist_t.shape[1]
    out = torch.empty((e, c), device=dist.device, dtype=torch.float16 if out_fp16 else torch.float32)
    if e == 0:
        return out
    bm = 32 if c >= 256 else 64
    wrap_triton(_rbf_species_l0_kernel)[(triton.cdiv(e, bm),)](
        dist.contiguous(),
        edges.contiguous(),
        numbers.contiguous(),
        rbf_offset,
        w_dist_t,
        b0,
        s_tbl,
        t_tbl,
        ln_w,
        ln_b,
        out,
        out,
        e,
        float(rbf_coeff),
        bool(is_invr),
        float(invr_sigma * invr_sigma),
        float(ln_eps),
        c,
        bm,
        bool(out_fp16),
        False,
        num_warps=4,
    )
    return out


@triton_op("fairchem::hip_rbf_species_l0_presplit", mutates_args={})
def fused_rbf_species_l0_presplit(
    dist: torch.Tensor,
    edges: torch.Tensor,
    numbers: torch.Tensor,
    rbf_offset: torch.Tensor,
    w_dist_t: torch.Tensor,
    b0: torch.Tensor,
    s_tbl: torch.Tensor,
    t_tbl: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    rbf_coeff: float,
    is_invr: bool,
    invr_sigma: float,
    ln_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    e = dist.shape[0]
    c = w_dist_t.shape[1]
    out_hi = torch.empty((e, c), device=dist.device, dtype=torch.float32)
    out_lo = torch.empty((e, c), device=dist.device, dtype=torch.float32)
    if e == 0:
        return out_hi, out_lo
    bm = 32 if c >= 256 else 64
    wrap_triton(_rbf_species_l0_kernel)[(triton.cdiv(e, bm),)](
        dist.contiguous(),
        edges.contiguous(),
        numbers.contiguous(),
        rbf_offset,
        w_dist_t,
        b0,
        s_tbl,
        t_tbl,
        ln_w,
        ln_b,
        out_hi,
        out_lo,
        e,
        float(rbf_coeff),
        bool(is_invr),
        float(invr_sigma * invr_sigma),
        float(ln_eps),
        c,
        bm,
        False,
        True,
        num_warps=4,
    )
    return out_hi, out_lo


@triton.jit
def _bias_ln_silu_presplit_kernel(
    X, BIAS, LN_W, LN_B, OUT_HI, OUT_LO, E,
    LN_EPS: tl.constexpr, C: tl.constexpr, BM: tl.constexpr, HAS_BIAS: tl.constexpr,
):
    row = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
    valid = row < E
    c = tl.arange(0, C)
    h = tl.load(X + row[:, None] * C + c[None, :], valid[:, None], 0.0).to(tl.float32)
    if HAS_BIAS:
        h = h + tl.load(BIAS + c)[None, :]
    mean = tl.sum(h, axis=1) / C
    centered = h - mean[:, None]
    var = tl.sum(centered * centered, axis=1) / C
    rstd = tl.rsqrt(var + LN_EPS)
    y = centered * rstd[:, None] * tl.load(LN_W + c)[None, :] + tl.load(LN_B + c)[None, :]
    y = y * tl.sigmoid(y)
    bits = y.to(tl.int32, bitcast=True)
    yh = ((bits + 0x1000) & (~0x1FFF)).to(tl.float32, bitcast=True)
    tl.store(OUT_HI + row[:, None] * C + c[None, :], yh, valid[:, None])
    tl.store(OUT_LO + row[:, None] * C + c[None, :], y - yh, valid[:, None])


@triton_op("fairchem::hip_bias_ln_silu_presplit", mutates_args={})
def _fused_bias_ln_silu_presplit_op(
    x: torch.Tensor,
    bias: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    ln_eps: float,
    has_bias: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    e, c = x.shape
    out_hi = torch.empty((e, c), device=x.device, dtype=torch.float32)
    out_lo = torch.empty((e, c), device=x.device, dtype=torch.float32)
    if e == 0:
        return out_hi, out_lo
    bm = 16 if c >= 256 else 32
    wrap_triton(_bias_ln_silu_presplit_kernel)[(triton.cdiv(e, bm),)](
        x.contiguous(), bias.contiguous(), ln_w.contiguous(), ln_b.contiguous(),
        out_hi, out_lo, e, float(ln_eps), c, bm, bool(has_bias), num_warps=4,
    )
    return out_hi, out_lo


def fused_bias_ln_silu_presplit(
    x: torch.Tensor,
    bias: torch.Tensor | None,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    ln_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    has_b = bias is not None
    return _fused_bias_ln_silu_presplit_op(x, bias if has_b else ln_b, ln_w, ln_b, ln_eps, has_b)


def precompute_radial_l0_tables(rad_func, source_emb_w, target_emb_w, num_rbf: int = 32):
    """Extract fused L0+LN tables for a frozen RadialMLP."""
    l0 = rad_func.net[0]
    ln1 = rad_func.net[1]
    w_full = l0.weight.detach().float()
    w_dist, w_src, w_tgt = w_full.split((num_rbf, source_emb_w.shape[1], target_emb_w.shape[1]), dim=1)
    w_dist_t = w_dist.t().contiguous()
    s_tbl = (source_emb_w.detach().float() @ w_src.t()).contiguous()
    t_tbl = (target_emb_w.detach().float() @ w_tgt.t()).contiguous()
    b0 = l0.bias.detach().float().contiguous()
    ln_w = ln1.weight.detach().float().contiguous()
    ln_b = ln1.bias.detach().float().contiguous()
    ln_eps = float(ln1.eps)
    return w_dist_t, b0, s_tbl, t_tbl, ln_w, ln_b, ln_eps


# =============================================================================
# 3. Fused EdgeDegreeEmbedding scatter kernel (backbone)
# =============================================================================


@triton.jit
def _edge_degree_scatter_seg_kernel(
    RADIAL,   # (E, 3, C)
    WINV,     # (E, 9, 9) L-ordered, envelope pre-fused
    PTR,      # (N + 1,) int32 target-sorted pointers
    X,        # (N, 9, C) in-place add (or OUT)
    OUT,      # (N, 9, C)
    INV_RESCALE: tl.constexpr,
    C: tl.constexpr,
    BC: tl.constexpr,
    BE: tl.constexpr,
):
    atom = tl.program_id(0).to(tl.int64)
    c_offs = tl.program_id(1) * BC + tl.arange(0, BC)
    c_mask = c_offs < C
    edge = tl.load(PTR + atom)
    end = tl.load(PTR + atom + 1)

    # Accumulate all 9 L-components for this atom & channel block in registers!
    # Notice m=0 columns in L-order are indices (0, 2, 6):
    #   l=0 (row 0): only col 0 is nonzero!
    #   l=1 (rows 1,2,3): only col 2 is nonzero!
    #   l=2 (rows 4,5,6,7,8): only col 6 is nonzero!
    acc0 = tl.zeros((BC,), dtype=tl.float32)
    acc1 = tl.zeros((BC,), dtype=tl.float32)
    acc2 = tl.zeros((BC,), dtype=tl.float32)
    acc3 = tl.zeros((BC,), dtype=tl.float32)
    acc4 = tl.zeros((BC,), dtype=tl.float32)
    acc5 = tl.zeros((BC,), dtype=tl.float32)
    acc6 = tl.zeros((BC,), dtype=tl.float32)
    acc7 = tl.zeros((BC,), dtype=tl.float32)
    acc8 = tl.zeros((BC,), dtype=tl.float32)

    rows = tl.arange(0, BE)
    while edge < end:
        e = (edge + rows).to(tl.int64)
        e_valid = e < end
        m_ec = e_valid[:, None] & c_mask[None, :]
        r0 = tl.load(RADIAL + (e[:, None] * 3 + 0) * C + c_offs[None, :], m_ec, 0.0).to(tl.float32)
        r1 = tl.load(RADIAL + (e[:, None] * 3 + 1) * C + c_offs[None, :], m_ec, 0.0).to(tl.float32)
        r2 = tl.load(RADIAL + (e[:, None] * 3 + 2) * C + c_offs[None, :], m_ec, 0.0).to(tl.float32)

        w00 = tl.load(WINV + e * 81 + 0, e_valid, 0.0)[:, None]
        acc0 += tl.sum(w00 * r0, axis=0)

        w12 = tl.load(WINV + e * 81 + 1 * 9 + 2, e_valid, 0.0)[:, None]
        w22 = tl.load(WINV + e * 81 + 2 * 9 + 2, e_valid, 0.0)[:, None]
        w32 = tl.load(WINV + e * 81 + 3 * 9 + 2, e_valid, 0.0)[:, None]
        acc1 += tl.sum(w12 * r1, axis=0)
        acc2 += tl.sum(w22 * r1, axis=0)
        acc3 += tl.sum(w32 * r1, axis=0)

        w46 = tl.load(WINV + e * 81 + 4 * 9 + 6, e_valid, 0.0)[:, None]
        w56 = tl.load(WINV + e * 81 + 5 * 9 + 6, e_valid, 0.0)[:, None]
        w66 = tl.load(WINV + e * 81 + 6 * 9 + 6, e_valid, 0.0)[:, None]
        w76 = tl.load(WINV + e * 81 + 7 * 9 + 6, e_valid, 0.0)[:, None]
        w86 = tl.load(WINV + e * 81 + 8 * 9 + 6, e_valid, 0.0)[:, None]
        acc4 += tl.sum(w46 * r2, axis=0)
        acc5 += tl.sum(w56 * r2, axis=0)
        acc6 += tl.sum(w66 * r2, axis=0)
        acc7 += tl.sum(w76 * r2, axis=0)
        acc8 += tl.sum(w86 * r2, axis=0)
        edge += BE

    base = atom * 9 * C + c_offs
    x0 = tl.load(X + base, c_mask, 0.0).to(tl.float32)
    tl.store(OUT + base + 0 * C, x0 + acc0 * INV_RESCALE, c_mask)
    tl.store(OUT + base + 1 * C, tl.load(X + base + 1 * C, c_mask, 0.0).to(tl.float32) + acc1 * INV_RESCALE, c_mask)
    tl.store(OUT + base + 2 * C, tl.load(X + base + 2 * C, c_mask, 0.0).to(tl.float32) + acc2 * INV_RESCALE, c_mask)
    tl.store(OUT + base + 3 * C, tl.load(X + base + 3 * C, c_mask, 0.0).to(tl.float32) + acc3 * INV_RESCALE, c_mask)
    tl.store(OUT + base + 4 * C, tl.load(X + base + 4 * C, c_mask, 0.0).to(tl.float32) + acc4 * INV_RESCALE, c_mask)
    tl.store(OUT + base + 5 * C, tl.load(X + base + 5 * C, c_mask, 0.0).to(tl.float32) + acc5 * INV_RESCALE, c_mask)
    tl.store(OUT + base + 6 * C, tl.load(X + base + 6 * C, c_mask, 0.0).to(tl.float32) + acc6 * INV_RESCALE, c_mask)
    tl.store(OUT + base + 7 * C, tl.load(X + base + 7 * C, c_mask, 0.0).to(tl.float32) + acc7 * INV_RESCALE, c_mask)
    tl.store(OUT + base + 8 * C, tl.load(X + base + 8 * C, c_mask, 0.0).to(tl.float32) + acc8 * INV_RESCALE, c_mask)


@triton_op("fairchem::hip_edge_degree_scatter_seg", mutates_args={})
def fused_edge_degree_scatter(
    x: torch.Tensor,
    radial: torch.Tensor,
    wigner_inv: torch.Tensor,
    ptr: torch.Tensor,
    rescale_factor: float,
) -> torch.Tensor:
    n, _, c = x.shape
    out = torch.empty_like(x)
    bc = min(triton.next_power_of_2(c), 128)
    wrap_triton(_edge_degree_scatter_seg_kernel)[(n, triton.cdiv(c, bc))](
        radial.contiguous(),
        wigner_inv.contiguous(),
        ptr.contiguous(),
        x.contiguous(),
        out,
        1.0 / float(rescale_factor),
        c,
        bc,
        16,
        num_warps=4,
    )
    return out


# =============================================================================
# 4. Fused Readout: GateActivation + Projected SO2 + Wigner_inv + Bias + 3x3 Blocks
# =============================================================================


@triton.jit
def _readout_gate_proj_wigner_3x3_kernel(
    M0,       # (E, 3, C) fp16 or fp32
    M1,       # (E, 4, C) fp16 or fp32
    M2,       # (E, 2, C) fp16 or fp32
    GATES,    # (E, 2, C) fp16 or fp32
    W0,       # (3, 3, C) fp32
    B0,       # (3,) fp32
    W1,       # (4, 4, C) fp32
    W2,       # (2, 2, C) fp32
    WINV,     # (E, 9, 9) fp32 (L-ordered, envelope fused)
    BASIS,    # (9, 9) fp32 (row=ij, col=irrep_k)
    PROJ_BIAS,# scalar float
    OUT_BLK,  # (E, 9) fp32 Cartesian 3x3 blocks
    E,
    C: tl.constexpr,
    BE: tl.constexpr,
):
    c = tl.arange(0, C)
    # Load small bias and basis into registers once per persistent CTA!
    b0_0 = tl.load(B0 + 0)
    b0_1 = tl.load(B0 + 1)
    b0_2 = tl.load(B0 + 2)

    e_start = tl.program_id(0).to(tl.int64) * BE
    offs_e = tl.arange(0, BE).to(tl.int64)
    step = tl.num_programs(0).to(tl.int64) * BE

    while e_start < E:
        e = e_start + offs_e
        valid = e < E
        mask = valid[:, None]

        # Load gates and apply sigmoid once!
        g0 = tl.sigmoid(tl.load(GATES + (e[:, None] * 2 + 0) * C + c[None, :], mask, 0.0).to(tl.float32))
        g1 = tl.sigmoid(tl.load(GATES + (e[:, None] * 2 + 1) * C + c[None, :], mask, 0.0).to(tl.float32))

        # --- m=0 group (3 components: l0m0, l1m0, l2m0) ---
        x0_0 = tl.load(M0 + (e[:, None] * 3 + 0) * C + c[None, :], mask, 0.0).to(tl.float32)
        x0_0 = x0_0 * tl.sigmoid(x0_0)  # SiLU on l=0
        x0_1 = tl.load(M0 + (e[:, None] * 3 + 1) * C + c[None, :], mask, 0.0).to(tl.float32) * g0
        x0_2 = tl.load(M0 + (e[:, None] * 3 + 2) * C + c[None, :], mask, 0.0).to(tl.float32) * g1

        y0 = b0_0 + tl.sum(
            x0_0 * tl.load(W0 + (0 * 3 + 0) * C + c)[None, :]
            + x0_1 * tl.load(W0 + (0 * 3 + 1) * C + c)[None, :]
            + x0_2 * tl.load(W0 + (0 * 3 + 2) * C + c)[None, :],
            axis=1,
        )
        y1 = b0_1 + tl.sum(
            x0_0 * tl.load(W0 + (1 * 3 + 0) * C + c)[None, :]
            + x0_1 * tl.load(W0 + (1 * 3 + 1) * C + c)[None, :]
            + x0_2 * tl.load(W0 + (1 * 3 + 2) * C + c)[None, :],
            axis=1,
        )
        y2 = b0_2 + tl.sum(
            x0_0 * tl.load(W0 + (2 * 3 + 0) * C + c)[None, :]
            + x0_1 * tl.load(W0 + (2 * 3 + 1) * C + c)[None, :]
            + x0_2 * tl.load(W0 + (2 * 3 + 2) * C + c)[None, :],
            axis=1,
        )

        # --- m=1 group (4 components: re_l1, re_l2, im_l1, im_l2) ---
        x1_0 = tl.load(M1 + (e[:, None] * 4 + 0) * C + c[None, :], mask, 0.0).to(tl.float32) * g0
        x1_1 = tl.load(M1 + (e[:, None] * 4 + 1) * C + c[None, :], mask, 0.0).to(tl.float32) * g1
        x1_2 = tl.load(M1 + (e[:, None] * 4 + 2) * C + c[None, :], mask, 0.0).to(tl.float32) * g0
        x1_3 = tl.load(M1 + (e[:, None] * 4 + 3) * C + c[None, :], mask, 0.0).to(tl.float32) * g1

        y3 = tl.sum(
            x1_0 * tl.load(W1 + (0 * 4 + 0) * C + c)[None, :]
            + x1_1 * tl.load(W1 + (0 * 4 + 1) * C + c)[None, :]
            + x1_2 * tl.load(W1 + (0 * 4 + 2) * C + c)[None, :]
            + x1_3 * tl.load(W1 + (0 * 4 + 3) * C + c)[None, :],
            axis=1,
        )
        y4 = tl.sum(
            x1_0 * tl.load(W1 + (1 * 4 + 0) * C + c)[None, :]
            + x1_1 * tl.load(W1 + (1 * 4 + 1) * C + c)[None, :]
            + x1_2 * tl.load(W1 + (1 * 4 + 2) * C + c)[None, :]
            + x1_3 * tl.load(W1 + (1 * 4 + 3) * C + c)[None, :],
            axis=1,
        )
        y5 = tl.sum(
            x1_0 * tl.load(W1 + (2 * 4 + 0) * C + c)[None, :]
            + x1_1 * tl.load(W1 + (2 * 4 + 1) * C + c)[None, :]
            + x1_2 * tl.load(W1 + (2 * 4 + 2) * C + c)[None, :]
            + x1_3 * tl.load(W1 + (2 * 4 + 3) * C + c)[None, :],
            axis=1,
        )
        y6 = tl.sum(
            x1_0 * tl.load(W1 + (3 * 4 + 0) * C + c)[None, :]
            + x1_1 * tl.load(W1 + (3 * 4 + 1) * C + c)[None, :]
            + x1_2 * tl.load(W1 + (3 * 4 + 2) * C + c)[None, :]
            + x1_3 * tl.load(W1 + (3 * 4 + 3) * C + c)[None, :],
            axis=1,
        )

        # --- m=2 group (2 components: re_l2, im_l2) ---
        x2_0 = tl.load(M2 + (e[:, None] * 2 + 0) * C + c[None, :], mask, 0.0).to(tl.float32) * g1
        x2_1 = tl.load(M2 + (e[:, None] * 2 + 1) * C + c[None, :], mask, 0.0).to(tl.float32) * g1

        y7 = tl.sum(
            x2_0 * tl.load(W2 + (0 * 2 + 0) * C + c)[None, :]
            + x2_1 * tl.load(W2 + (0 * 2 + 1) * C + c)[None, :],
            axis=1,
        )
        y8 = tl.sum(
            x2_0 * tl.load(W2 + (1 * 2 + 0) * C + c)[None, :]
            + x2_1 * tl.load(W2 + (1 * 2 + 1) * C + c)[None, :],
            axis=1,
        )

        # --- Wigner-inv M->L rotation in registers ---
        wb = e * 81
        L0 = tl.load(WINV + wb + 0, valid, 0.0) * y0 + PROJ_BIAS
        L1 = (
            tl.load(WINV + wb + 10, valid, 0.0) * y5
            + tl.load(WINV + wb + 11, valid, 0.0) * y1
            + tl.load(WINV + wb + 12, valid, 0.0) * y3
        )
        L2 = (
            tl.load(WINV + wb + 19, valid, 0.0) * y5
            + tl.load(WINV + wb + 20, valid, 0.0) * y1
            + tl.load(WINV + wb + 21, valid, 0.0) * y3
        )
        L3 = (
            tl.load(WINV + wb + 28, valid, 0.0) * y5
            + tl.load(WINV + wb + 29, valid, 0.0) * y1
            + tl.load(WINV + wb + 30, valid, 0.0) * y3
        )
        L4 = (
            tl.load(WINV + wb + 40, valid, 0.0) * y8
            + tl.load(WINV + wb + 41, valid, 0.0) * y6
            + tl.load(WINV + wb + 42, valid, 0.0) * y2
            + tl.load(WINV + wb + 43, valid, 0.0) * y4
            + tl.load(WINV + wb + 44, valid, 0.0) * y7
        )
        L5 = (
            tl.load(WINV + wb + 49, valid, 0.0) * y8
            + tl.load(WINV + wb + 50, valid, 0.0) * y6
            + tl.load(WINV + wb + 51, valid, 0.0) * y2
            + tl.load(WINV + wb + 52, valid, 0.0) * y4
            + tl.load(WINV + wb + 53, valid, 0.0) * y7
        )
        L6 = (
            tl.load(WINV + wb + 58, valid, 0.0) * y8
            + tl.load(WINV + wb + 59, valid, 0.0) * y6
            + tl.load(WINV + wb + 60, valid, 0.0) * y2
            + tl.load(WINV + wb + 61, valid, 0.0) * y4
            + tl.load(WINV + wb + 62, valid, 0.0) * y7
        )
        L7 = (
            tl.load(WINV + wb + 67, valid, 0.0) * y8
            + tl.load(WINV + wb + 68, valid, 0.0) * y6
            + tl.load(WINV + wb + 69, valid, 0.0) * y2
            + tl.load(WINV + wb + 70, valid, 0.0) * y4
            + tl.load(WINV + wb + 71, valid, 0.0) * y7
        )
        L8 = (
            tl.load(WINV + wb + 76, valid, 0.0) * y8
            + tl.load(WINV + wb + 77, valid, 0.0) * y6
            + tl.load(WINV + wb + 78, valid, 0.0) * y2
            + tl.load(WINV + wb + 79, valid, 0.0) * y4
            + tl.load(WINV + wb + 80, valid, 0.0) * y7
        )

        # --- Cartesian 3x3 block via Wigner-3j basis (9x9) ---
        for ij in tl.static_range(9):
            val = (
                L0 * tl.load(BASIS + ij * 9 + 0)
                + L1 * tl.load(BASIS + ij * 9 + 1)
                + L2 * tl.load(BASIS + ij * 9 + 2)
                + L3 * tl.load(BASIS + ij * 9 + 3)
                + L4 * tl.load(BASIS + ij * 9 + 4)
                + L5 * tl.load(BASIS + ij * 9 + 5)
                + L6 * tl.load(BASIS + ij * 9 + 6)
                + L7 * tl.load(BASIS + ij * 9 + 7)
                + L8 * tl.load(BASIS + ij * 9 + 8)
            )
            tl.store(OUT_BLK + e * 9 + ij, val, valid)

        e_start += step


@triton_op("fairchem::hip_readout_to_blocks", mutates_args={})
def fused_readout_to_blocks(
    m0: torch.Tensor,
    m1: torch.Tensor,
    m2: torch.Tensor,
    gates: torch.Tensor,
    w0: torch.Tensor,
    b0: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    wigner_inv: torch.Tensor,
    basis_flat: torch.Tensor,
    proj_bias: float,
) -> torch.Tensor:
    e = m0.shape[0]
    c = m0.shape[-1]
    out = torch.empty((e, 3, 3), device=m0.device, dtype=torch.float32)
    if e == 0:
        return out
    be = 16
    n_blocks = triton.cdiv(e, be)
    grid_n = min(n_blocks, 528)
    wrap_triton(_readout_gate_proj_wigner_3x3_kernel)[(grid_n,)](
        m0.contiguous(),
        m1.contiguous(),
        m2.contiguous(),
        gates.contiguous(),
        w0,
        b0,
        w1,
        w2,
        wigner_inv.contiguous(),
        basis_flat,
        float(proj_bias),
        out,
        e,
        c,
        be,
        num_warps=4,
    )
    return out


# =============================================================================
# 4b. Fused Modal GateActivation (FP16/FP32 -> FP16 or FP32)
# =============================================================================


@triton.jit
def _fused_gate_act_modal_kernel(
    GATES,   # (E, 2, C)
    M0,      # (E, 3, C)
    M1,      # (E, 4, C)
    M2,      # (E, 2, C)
    A0,      # (E, 3, C)
    A1,      # (E, 4, C)
    A2,      # (E, 2, C)
    E,
    C: tl.constexpr,
    BE: tl.constexpr,
    OUT_FP16: tl.constexpr,
):
    e = (tl.program_id(0) * BE + tl.arange(0, BE)).to(tl.int64)
    valid = e < E
    c = tl.arange(0, C)
    mask = valid[:, None]

    g0 = tl.sigmoid(tl.load(GATES + (e[:, None] * 2 + 0) * C + c[None, :], mask, 0.0).to(tl.float32))
    g1 = tl.sigmoid(tl.load(GATES + (e[:, None] * 2 + 1) * C + c[None, :], mask, 0.0).to(tl.float32))

    v00 = tl.load(M0 + (e[:, None] * 3 + 0) * C + c[None, :], mask, 0.0).to(tl.float32)
    v00 = v00 * tl.sigmoid(v00)
    v01 = tl.load(M0 + (e[:, None] * 3 + 1) * C + c[None, :], mask, 0.0).to(tl.float32) * g0
    v02 = tl.load(M0 + (e[:, None] * 3 + 2) * C + c[None, :], mask, 0.0).to(tl.float32) * g1

    v10 = tl.load(M1 + (e[:, None] * 4 + 0) * C + c[None, :], mask, 0.0).to(tl.float32) * g0
    v11 = tl.load(M1 + (e[:, None] * 4 + 1) * C + c[None, :], mask, 0.0).to(tl.float32) * g1
    v12 = tl.load(M1 + (e[:, None] * 4 + 2) * C + c[None, :], mask, 0.0).to(tl.float32) * g0
    v13 = tl.load(M1 + (e[:, None] * 4 + 3) * C + c[None, :], mask, 0.0).to(tl.float32) * g1

    v20 = tl.load(M2 + (e[:, None] * 2 + 0) * C + c[None, :], mask, 0.0).to(tl.float32) * g1
    v21 = tl.load(M2 + (e[:, None] * 2 + 1) * C + c[None, :], mask, 0.0).to(tl.float32) * g1

    if OUT_FP16:
        v00, v01, v02 = v00.to(tl.float16), v01.to(tl.float16), v02.to(tl.float16)
        v10, v11, v12, v13 = v10.to(tl.float16), v11.to(tl.float16), v12.to(tl.float16), v13.to(tl.float16)
        v20, v21 = v20.to(tl.float16), v21.to(tl.float16)

    tl.store(A0 + (e[:, None] * 3 + 0) * C + c[None, :], v00, mask)
    tl.store(A0 + (e[:, None] * 3 + 1) * C + c[None, :], v01, mask)
    tl.store(A0 + (e[:, None] * 3 + 2) * C + c[None, :], v02, mask)
    tl.store(A1 + (e[:, None] * 4 + 0) * C + c[None, :], v10, mask)
    tl.store(A1 + (e[:, None] * 4 + 1) * C + c[None, :], v11, mask)
    tl.store(A1 + (e[:, None] * 4 + 2) * C + c[None, :], v12, mask)
    tl.store(A1 + (e[:, None] * 4 + 3) * C + c[None, :], v13, mask)
    tl.store(A2 + (e[:, None] * 2 + 0) * C + c[None, :], v20, mask)
    tl.store(A2 + (e[:, None] * 2 + 1) * C + c[None, :], v21, mask)


@triton_op("fairchem::hip_fused_gate_act_modal", mutates_args={})
def fused_gate_act_modal(
    gates: torch.Tensor,
    m0: torch.Tensor,
    m1: torch.Tensor,
    m2: torch.Tensor,
    out_fp16: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    e = m0.shape[0]
    c = m0.shape[-1]
    dt = torch.float16 if out_fp16 else torch.float32
    a0 = torch.empty((e, 3, c), device=m0.device, dtype=dt)
    a1 = torch.empty((e, 2, 2, c), device=m0.device, dtype=dt)
    a2 = torch.empty((e, 2, 1, c), device=m0.device, dtype=dt)
    if e == 0:
        return a0, a1, a2
    be = 16 if c <= 128 else 8
    wrap_triton(_fused_gate_act_modal_kernel)[(triton.cdiv(e, be),)](
        gates.contiguous(),
        m0.contiguous(),
        m1.contiguous(),
        m2.contiguous(),
        a0,
        a1,
        a2,
        e,
        c,
        be,
        bool(out_fp16),
        num_warps=4,
    )
    return a0, a1, a2


def atom_aligned_tile_ranges(ptr: torch.Tensor, n_atoms: int, e_total: int, max_edges: int):
    """Partition target-sorted edges into non-overlapping atom-aligned tiles with 1 tiny D2H sync."""
    if e_total <= max_edges:
        return [(0, n_atoms, 0, e_total)]
    n_tiles = max(2, math.ceil(e_total / max_edges))
    # Pick evenly spaced atom boundaries and read their edge offsets in ONE tiny D2H copy
    atom_bounds = [round(i * n_atoms / n_tiles) for i in range(n_tiles + 1)]
    idx_t = torch.tensor(atom_bounds, device=ptr.device, dtype=torch.int64)
    edge_bounds = ptr[idx_t].tolist()
    tiles = []
    for i in range(n_tiles):
        a0, a1 = atom_bounds[i], atom_bounds[i + 1]
        e0, e1 = int(edge_bounds[i]), int(edge_bounds[i + 1])
        if a1 > a0:
            tiles.append((a0, a1, e0, e1))
    return tiles


def precompute_projected_readout_weights(head):
    """Pre-contract edge_readout.so2_conv_2 and edge_projection once for eval."""
    conv = head.edge_readout.so2_conv_2
    proj = head.edge_projection
    c = conv.m_output_channels
    degrees = conv.lmax + 1
    p = proj.weight.detach().float()[:, 0, :]  # (3, C)

    orig0 = conv.fc_m0
    w0 = torch.einsum("lc,lci->li", p, orig0.weight.detach().float().reshape(degrees, c, -1)).contiguous()
    if orig0.bias is not None:
        b0 = (orig0.bias.detach().float().reshape(degrees, c) * p).sum(-1).contiguous()
    else:
        b0 = torch.zeros(3, device=p.device, dtype=torch.float32)

    weights = [w0]
    for m, block in enumerate(conv.so2_m_conv, 1):
        count = degrees - m
        orig = block.fc.weight.detach().float().reshape(2, count, c, -1)
        eff = torch.einsum("lc,slci->sli", p[m:], orig)
        real, imag = eff.unbind(0)
        w_m = torch.cat((torch.cat((real, -imag), dim=1), torch.cat((imag, real), dim=1)), dim=0).contiguous()
        weights.append(w_m)

    proj_bias = float(proj.bias.detach().float().item()) if proj.bias is not None else 0.0
    basis_flat = head.cartesian_wigner_3j_basis.detach().to(device=p.device, dtype=torch.float32).reshape(9, 9).contiguous()
    return weights[0], b0, weights[1], weights[2], proj_bias, basis_flat


# =============================================================================
# 5. Zero-index-array Dense Hessian Assembly + Structural ASR (+ Bias Restore)
# =============================================================================


@triton.jit
def _init_bias_dense_kernel(
    H,
    ROW_SUM,
    AP,
    HP,
    NATOMS,
    B,
    BIAS_DIAG: tl.constexpr,
    TOTAL_N,
    BLOCK: tl.constexpr,
    LEVELS: tl.constexpr,
):
    """Fill off-diagonal 3x3 blocks with 2*bias_diag*I_3 and row_sum with 2*(n-1)*bias_diag*I_3."""
    atom = tl.program_id(0)
    if atom >= TOTAL_N:
        return
    sample = _owner(atom, AP, B, LEVELS)
    start = tl.load(AP + sample)
    n = tl.load(AP + sample + 1) - start
    h_off = tl.load(HP + sample)
    i_loc = atom - start
    n3 = n * 3
    two_b = 2.0 * BIAS_DIAG

    # Initialize row_sum diagonal entries to 2*(n-1)*BIAS_DIAG
    rs_val = two_b * (n - 1).to(tl.float32)
    a64 = atom.to(tl.int64)
    tl.store(ROW_SUM + a64 * 9 + 0, rs_val)
    tl.store(ROW_SUM + a64 * 9 + 4, rs_val)
    tl.store(ROW_SUM + a64 * 9 + 8, rs_val)

    # Fill off-diagonal (i_loc, j_loc) diagonal 3x3 entries with 2*BIAS_DIAG
    offs = tl.arange(0, BLOCK)
    j = 0
    while j < n:
        jl = j + offs
        valid = (jl < n) & (jl != i_loc)
        jl64 = jl.to(tl.int64)
        base = h_off + (i_loc.to(tl.int64) * 3) * n3 + jl64 * 3
        tl.store(H + base + 0 * n3 + 0, two_b, valid)
        tl.store(H + base + 1 * n3 + 1, two_b, valid)
        tl.store(H + base + 2 * n3 + 2, two_b, valid)
        j += BLOCK


@triton.jit
def _scatter_blocks_dense_asr_kernel(
    BLOCKS,      # (E, 9) fp32
    EDGES,       # (2, E) int64
    ATOM_BATCH,  # (N,) int64
    NODE_OFF,    # (B,) int64
    HESS_OFF,    # (B,) int64
    NATOMS,      # (B,) int64
    H,           # (total_entries,) fp32
    ROW_SUM,     # (N, 9) fp32
    E,
    SUB_BIAS: tl.constexpr,
    BIAS_DIAG: tl.constexpr,
    BE: tl.constexpr,
):
    e = (tl.program_id(0) * BE + tl.arange(0, BE)).to(tl.int64)
    valid = e < E
    e64 = E.to(tl.int64)
    s = tl.load(EDGES + e, valid, 0).to(tl.int64)
    t = tl.load(EDGES + e64 + e, valid, 0).to(tl.int64)
    b = tl.load(ATOM_BATCH + s, valid, 0).to(tl.int64)
    n_off = tl.load(NODE_OFF + b, valid, 0).to(tl.int64)
    h_off = tl.load(HESS_OFF + b, valid, 0).to(tl.int64)
    n3 = tl.load(NATOMS + b, valid, 1).to(tl.int64) * 3
    si = s - n_off
    tj = t - n_off

    base_st = h_off + (si * 3) * n3 + tj * 3
    base_ts = h_off + (tj * 3) * n3 + si * 3

    for r in tl.static_range(3):
        for col in tl.static_range(3):
            ij = r * 3 + col
            ji = col * 3 + r
            val = tl.load(BLOCKS + e * 9 + ij, valid, 0.0)
            if SUB_BIAS and r == col:
                val = val - BIAS_DIAG
            tl.atomic_add(H + base_st + r * n3 + col, val, valid, sem="relaxed")
            tl.atomic_add(H + base_ts + col * n3 + r, val, valid, sem="relaxed")
            tl.atomic_add(ROW_SUM + s * 9 + ij, val, valid, sem="relaxed")
            tl.atomic_add(ROW_SUM + t * 9 + ji, val, valid, sem="relaxed")


@triton.jit
def _finalize_diag_asr_kernel(
    H,
    ROW_SUM,
    ATOM_BATCH,
    NODE_OFF,
    HESS_OFF,
    NATOMS,
    N,
    BN: tl.constexpr,
):
    atom = (tl.program_id(0) * BN + tl.arange(0, BN)).to(tl.int64)
    valid = atom < N
    b = tl.load(ATOM_BATCH + atom, valid, 0).to(tl.int64)
    n_off = tl.load(NODE_OFF + b, valid, 0).to(tl.int64)
    h_off = tl.load(HESS_OFF + b, valid, 0).to(tl.int64)
    n3 = tl.load(NATOMS + b, valid, 1).to(tl.int64) * 3
    loc = atom - n_off
    base = h_off + (loc * 3) * n3 + loc * 3
    for r in tl.static_range(3):
        for col in tl.static_range(3):
            v1 = tl.load(ROW_SUM + atom * 9 + r * 3 + col, valid, 0.0)
            v2 = tl.load(ROW_SUM + atom * 9 + col * 3 + r, valid, 0.0)
            # Exact symmetrized ASR diagonal: -0.5 * (row_sum + row_sum^T)
            tl.store(H + base + r * n3 + col, -0.5 * (v1 + v2), valid)


def init_dense_hessian_buffers(
    data,
    bias_diag: float,
    skipped_any: bool,
):
    """Allocate flat dense Hessian & row_sum buffers and prepare batch offsets."""
    dev = data.pos.device
    natoms = data.natoms.to(device=dev, dtype=torch.int64)
    b = natoms.numel()
    node_cumsum = torch.cumsum(natoms, dim=0)
    node_off = torch.zeros_like(node_cumsum)
    if b > 1:
        node_off[1:] = node_cumsum[:-1]
    h_entries = 9 * natoms * natoms
    h_cumsum = torch.cumsum(h_entries, dim=0)
    hess_off = torch.zeros_like(h_cumsum)
    if b > 1:
        hess_off[1:] = h_cumsum[:-1]
    total_entries = int(h_cumsum[-1].item())

    n_total = data.pos.shape[0]
    hessian = torch.zeros(total_entries, device=dev, dtype=torch.float32)
    row_sum = torch.zeros((n_total, 9), device=dev, dtype=torch.float32)

    bias_diag = float(bias_diag)
    sub_bias = skipped_any and abs(bias_diag) > 0.0
    if sub_bias:
        ap = getattr(data, "hip_atom_ptr", None)
        if ap is None:
            ap = torch.cat((node_off.new_zeros(1), node_cumsum))
        _init_bias_dense_kernel[(n_total,)](
            hessian,
            row_sum,
            ap,
            hess_off,
            natoms,
            b,
            bias_diag,
            n_total,
            128,
            (b + 1).bit_length(),
            num_warps=4,
        )

    atom_batch = data.batch.to(device=dev, dtype=torch.int64)
    return hessian, row_sum, atom_batch, node_off, hess_off, natoms, sub_bias, bias_diag


def scatter_blocks_dense_asr(
    blocks: torch.Tensor,
    edges: torch.Tensor,
    atom_batch: torch.Tensor,
    node_off: torch.Tensor,
    hess_off: torch.Tensor,
    natoms: torch.Tensor,
    hessian: torch.Tensor,
    row_sum: torch.Tensor,
    sub_bias: bool,
    bias_diag: float,
) -> None:
    e = edges.shape[1]
    if e == 0:
        return
    be = 128
    _scatter_blocks_dense_asr_kernel[(triton.cdiv(e, be),)](
        blocks.contiguous(),
        edges.contiguous(),
        atom_batch,
        node_off,
        hess_off,
        natoms,
        hessian,
        row_sum,
        e,
        sub_bias,
        bias_diag,
        be,
        num_warps=4,
    )


def finalize_dense_hessian_asr(
    hessian: torch.Tensor,
    row_sum: torch.Tensor,
    atom_batch: torch.Tensor,
    node_off: torch.Tensor,
    hess_off: torch.Tensor,
    natoms: torch.Tensor,
) -> torch.Tensor:
    n = row_sum.shape[0]
    bn = 128
    _finalize_diag_asr_kernel[(triton.cdiv(n, bn),)](
        hessian,
        row_sum,
        atom_batch,
        node_off,
        hess_off,
        natoms,
        n,
        bn,
        num_warps=4,
    )
    return hessian


# =============================================================================
# 6. Compact Wigner (E, 36) = [env, W1(9), W2(25), 0] (4.5x smaller than W+Winv!)
# =============================================================================


@triton.jit
def _power_c(x, exponent):
    sq = x * x
    return tl.where(
        exponent == 0,
        1.0,
        tl.where(
            exponent == 1,
            x,
            tl.where(exponent == 2, sq, tl.where(exponent == 3, sq * x, sq * sq)),
        ),
    )


@triton.jit
def _rotation_compact_kernel(
    V,
    DIST,
    GAMMA,
    POWERS,
    COEFF,
    WC,
    E,
    CUTOFF: tl.constexpr,
    BM: tl.constexpr,
    ENV_MODE: tl.constexpr = 0,
    ENV_SCALE: tl.constexpr = 6.0,
    TAPER_FRAC: tl.constexpr = 0.8,
    TRUNCATE_CUTOFF: tl.constexpr = False,
):
    edge = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
    valid = edge < E
    vx = tl.load(V + edge * 3, valid, 0.0)
    vy = tl.load(V + edge * 3 + 1, valid, 0.0)
    vz = tl.load(V + edge * 3 + 2, valid, 0.0)
    norm = tl.maximum(tl.sqrt(vx * vx + vy * vy + vz * vz), 1.0e-12)
    ex, ey, ez = vx / norm, vy / norm, vz / norm
    na = tl.sqrt(tl.maximum((1.0 + ey) * (1.0 + ey) + ez * ez + ex * ex, 1.1920928955078125e-7))
    nb = tl.sqrt(tl.maximum(ez * ez + (1.0 - ey) * (1.0 - ey) + ex * ex, 1.1920928955078125e-7))
    a0, a1, a3 = (1.0 + ey) / na, -ez / na, ex / na
    b0, b1, b2 = -ez / nb, (1.0 - ey) / nb, ex / nb
    sign = tl.where(a0 * b0 + a1 * b1 < 0.0, -1.0, 1.0)
    t = tl.minimum(1.0, tl.maximum(0.0, (ey + 0.9) / 1.8))
    arg = (2.0 * t - 1.0) / tl.maximum(t * (1.0 - t), 1.1920928955078125e-7)
    blend = 1.0 / (1.0 + tl.exp(-arg))
    blend = tl.where(t < 1.1920928955078125e-7, 0.0, tl.where(t > 1.0 - 1.1920928955078125e-7, 1.0, blend))
    q0 = (1.0 - blend) * b0 + blend * a0 * sign
    q1 = (1.0 - blend) * b1 + blend * a1 * sign
    q2 = (1.0 - blend) * b2
    q3 = blend * a3 * sign
    qn = tl.maximum(tl.sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3), 1.0e-12)
    q0, q1, q2, q3 = q0 / qn, q1 / qn, q2 / qn, q3 / qn
    angle = tl.load(GAMMA + edge, valid, 0.0) * 0.5
    cosine, sine = tl.cos(angle), tl.sin(angle)
    w = cosine * q0 - sine * q2
    x = cosine * q1 + sine * q3
    y = cosine * q2 + sine * q0
    z = cosine * q3 - sine * q1

    term = tl.arange(0, 64)
    p0 = tl.load(POWERS + term * 4, term < 35, 0)
    p1 = tl.load(POWERS + term * 4 + 1, term < 35, 0)
    p2 = tl.load(POWERS + term * 4 + 2, term < 35, 0)
    p3 = tl.load(POWERS + term * 4 + 3, term < 35, 0)
    basis = (
        _power_c(w[:, None], p0[None, :])
        * _power_c(x[:, None], p1[None, :])
        * _power_c(y[:, None], p2[None, :])
        * _power_c(z[:, None], p3[None, :])
    )
    basis = tl.where((valid[:, None]) & (term[None, :] < 35), basis, 0.0)
    entry = tl.arange(0, 32)
    coeff = tl.load(COEFF + term[:, None] * 25 + entry[None, :], (term[:, None] < 35) & (entry[None, :] < 25), 0.0)
    l2 = tl.dot(basis, coeff, input_precision="tf32x3")

    dist = tl.load(DIST + edge, valid, 0.0)
    if ENV_MODE == 0:
        distance = dist / CUTOFF
        d2 = distance * distance
        envelope = 1.0 + d2 * d2 * distance * (-21.0 + distance * (35.0 - 15.0 * distance))
        envelope = tl.where(distance < 1.0, envelope, 0.0)
    else:
        s2 = ENV_SCALE * ENV_SCALE
        ratio = s2 / (dist * dist + s2)
        envelope = ratio * tl.sqrt(ratio)
        if ENV_MODE == 2:
            if TAPER_FRAC < 1.0 and CUTOFF > 0.0:
                r_on = TAPER_FRAC * CUTOFF
                u = tl.minimum(1.0, tl.maximum(0.0, (dist - r_on) / (CUTOFF - r_on)))
                envelope = envelope * (0.5 * (1.0 + tl.cos(3.141592653589793 * u)))
        elif TRUNCATE_CUTOFF:
            envelope = tl.where(dist < CUTOFF, envelope, 0.0)

    base = edge * 36
    # Store l=2 block (slots 10..34) in ONE coalesced 2D store!
    tl.store(WC + base[:, None] + (10 + entry)[None, :], l2, valid[:, None] & (entry[None, :] < 25))
    # Store env (slot 0) and l=1 block (slots 1..9)
    tl.store(WC + base + 0, envelope, valid)
    tl.store(WC + base + 1, 1.0 - 2.0 * (y * y + z * z), valid)
    tl.store(WC + base + 2, 2.0 * (x * y - w * z), valid)
    tl.store(WC + base + 3, 2.0 * (x * z + w * y), valid)
    tl.store(WC + base + 4, 2.0 * (x * y + w * z), valid)
    tl.store(WC + base + 5, 1.0 - 2.0 * (x * x + z * z), valid)
    tl.store(WC + base + 6, 2.0 * (y * z - w * x), valid)
    tl.store(WC + base + 7, 2.0 * (x * z - w * y), valid)
    tl.store(WC + base + 8, 2.0 * (y * z + w * x), valid)
    tl.store(WC + base + 9, 1.0 - 2.0 * (x * x + y * y), valid)


@triton_op("fairchem::hip_rotations_compact", mutates_args={})
def rotations_compact(
    v: torch.Tensor,
    distances: torch.Tensor,
    gamma: torch.Tensor,
    powers: torch.Tensor,
    coefficients: torch.Tensor,
    cutoff: float,
    envelope_mode: int = 0,
    envelope_scale: float = 6.0,
    taper_fraction: float = 0.8,
    truncate_cutoff: bool = False,
) -> torch.Tensor:
    n = v.shape[0]
    wc = v.new_empty((n, 36), dtype=torch.float32)
    if n:
        bm = 128
        wrap_triton(_rotation_compact_kernel)[(triton.cdiv(n, bm),)](
            v.contiguous(),
            distances.contiguous(),
            gamma.contiguous(),
            powers,
            coefficients,
            wc,
            n,
            float(cutoff),
            bm,
            int(envelope_mode),
            float(envelope_scale),
            float(taper_fraction),
            bool(truncate_cutoff),
            num_warps=4,
        )
    return wc


# =============================================================================
# 7. Fast Coalesced Split Radial Gather (Compact Wigner, BC=128, optional TF32 split!)
# =============================================================================


@triton.jit
def _round_tf32_inline(x):
    bits = x.to(tl.int32, bitcast=True)
    # Handle NaN/Inf safely while keeping branchless fast path
    rounded = (bits + 0x1000) & (~0x1FFF)
    return rounded.to(tl.float32, bitcast=True)


@triton.jit
def _fast_split_radial_kernel(
    X,        # (N, 9, C) fp32
    WC,       # (E, 36) fp32 compact Wigner
    EDGES,    # (2, E) int64 contiguous
    R,        # (E, 6, 2*C) fp16 or fp32
    R_BIAS,   # optional (6*2*C,) fp32 when HAS_R_BIAS=True
    OUT0,     # (E, 3, 2*C)
    OUT1,     # (E, 4, 2*C)
    OUT2,     # (E, 2, 2*C)
    OUT0_LO,  # optional (E, 3, 2*C) fp32 when PRESPLIT=True
    OUT1_LO,  # optional (E, 4, 2*C) fp32
    OUT2_LO,  # optional (E, 2, 2*C) fp32
    E,
    C: tl.constexpr,
    BC: tl.constexpr,
    NC_HALF: tl.constexpr,
    OUT_FP16: tl.constexpr,
    PRESPLIT: tl.constexpr,
    HAS_R_BIAS: tl.constexpr,
):
    e = tl.program_id(0).to(tl.int64)
    step_e = tl.num_programs(0).to(tl.int64)
    pid_c = tl.program_id(1)
    is_tgt = pid_c // NC_HALF
    c_blk = pid_c - is_tgt * NC_HALF
    c_local = c_blk * BC + tl.arange(0, BC)
    c_out = is_tgt * C + c_local
    e64 = E.to(tl.int64)
    edge_row_off = is_tgt * e64

    if HAS_R_BIAS:
        rb0 = tl.load(R_BIAS + 0 * (2 * C) + c_out)
        rb1 = tl.load(R_BIAS + 1 * (2 * C) + c_out)
        rb2 = tl.load(R_BIAS + 2 * (2 * C) + c_out)
        rb3 = tl.load(R_BIAS + 3 * (2 * C) + c_out)
        rb4 = tl.load(R_BIAS + 4 * (2 * C) + c_out)
        rb5 = tl.load(R_BIAS + 5 * (2 * C) + c_out)

    while e < e64:
        atom = tl.load(EDGES + edge_row_off + e).to(tl.int64)
        x_base = atom * 9 * C + c_local
        r_base = e * 6 * (2 * C) + c_out
        w_base = e * 36

        # Load all 6 radial weights ONCE (reuse r3, r4, r5 for +-m pairs!)
        r0 = tl.load(R + r_base + 0 * (2 * C)).to(tl.float32)
        r1 = tl.load(R + r_base + 1 * (2 * C)).to(tl.float32)
        r2 = tl.load(R + r_base + 2 * (2 * C)).to(tl.float32)
        r3 = tl.load(R + r_base + 3 * (2 * C)).to(tl.float32)
        r4 = tl.load(R + r_base + 4 * (2 * C)).to(tl.float32)
        r5 = tl.load(R + r_base + 5 * (2 * C)).to(tl.float32)
        if HAS_R_BIAS:
            r0 = r0 + rb0
            r1 = r1 + rb1
            r2 = r2 + rb2
            r3 = r3 + rb3
            r4 = r4 + rb4
            r5 = r5 + rb5

        # --- l=0 (W[0,0] = 1.0) ---
        v_m0 = tl.load(X + x_base + 0 * C).to(tl.float32) * r0

        # --- l=1 ---
        x1 = tl.load(X + x_base + 1 * C).to(tl.float32)
        x2 = tl.load(X + x_base + 2 * C).to(tl.float32)
        x3 = tl.load(X + x_base + 3 * C).to(tl.float32)
        v_m5 = (tl.load(WC + w_base + 1) * x1 + tl.load(WC + w_base + 2) * x2 + tl.load(WC + w_base + 3) * x3) * r3
        v_m1 = (tl.load(WC + w_base + 4) * x1 + tl.load(WC + w_base + 5) * x2 + tl.load(WC + w_base + 6) * x3) * r1
        v_m3 = (tl.load(WC + w_base + 7) * x1 + tl.load(WC + w_base + 8) * x2 + tl.load(WC + w_base + 9) * x3) * r3

        # --- l=2 ---
        x4 = tl.load(X + x_base + 4 * C).to(tl.float32)
        x5 = tl.load(X + x_base + 5 * C).to(tl.float32)
        x6 = tl.load(X + x_base + 6 * C).to(tl.float32)
        x7 = tl.load(X + x_base + 7 * C).to(tl.float32)
        x8 = tl.load(X + x_base + 8 * C).to(tl.float32)
        v_m8 = (
            tl.load(WC + w_base + 10) * x4 + tl.load(WC + w_base + 11) * x5 + tl.load(WC + w_base + 12) * x6
            + tl.load(WC + w_base + 13) * x7 + tl.load(WC + w_base + 14) * x8
        ) * r5
        v_m6 = (
            tl.load(WC + w_base + 15) * x4 + tl.load(WC + w_base + 16) * x5 + tl.load(WC + w_base + 17) * x6
            + tl.load(WC + w_base + 18) * x7 + tl.load(WC + w_base + 19) * x8
        ) * r4
        v_m2 = (
            tl.load(WC + w_base + 20) * x4 + tl.load(WC + w_base + 21) * x5 + tl.load(WC + w_base + 22) * x6
            + tl.load(WC + w_base + 23) * x7 + tl.load(WC + w_base + 24) * x8
        ) * r2
        v_m4 = (
            tl.load(WC + w_base + 25) * x4 + tl.load(WC + w_base + 26) * x5 + tl.load(WC + w_base + 27) * x6
            + tl.load(WC + w_base + 28) * x7 + tl.load(WC + w_base + 29) * x8
        ) * r4
        v_m7 = (
            tl.load(WC + w_base + 30) * x4 + tl.load(WC + w_base + 31) * x5 + tl.load(WC + w_base + 32) * x6
            + tl.load(WC + w_base + 33) * x7 + tl.load(WC + w_base + 34) * x8
        ) * r5

        o0_base = e * 3 * (2 * C) + c_out
        o1_base = e * 4 * (2 * C) + c_out
        o2_base = e * 2 * (2 * C) + c_out

        if OUT_FP16:
            tl.store(OUT0 + o0_base + 0 * (2 * C), v_m0.to(tl.float16))
            tl.store(OUT0 + o0_base + 1 * (2 * C), v_m1.to(tl.float16))
            tl.store(OUT0 + o0_base + 2 * (2 * C), v_m2.to(tl.float16))
            tl.store(OUT1 + o1_base + 0 * (2 * C), v_m3.to(tl.float16))
            tl.store(OUT1 + o1_base + 1 * (2 * C), v_m4.to(tl.float16))
            tl.store(OUT1 + o1_base + 2 * (2 * C), v_m5.to(tl.float16))
            tl.store(OUT1 + o1_base + 3 * (2 * C), v_m6.to(tl.float16))
            tl.store(OUT2 + o2_base + 0 * (2 * C), v_m7.to(tl.float16))
            tl.store(OUT2 + o2_base + 1 * (2 * C), v_m8.to(tl.float16))
        elif PRESPLIT:
            h0, h1, h2 = _round_tf32_inline(v_m0), _round_tf32_inline(v_m1), _round_tf32_inline(v_m2)
            h3, h4, h5, h6 = _round_tf32_inline(v_m3), _round_tf32_inline(v_m4), _round_tf32_inline(v_m5), _round_tf32_inline(v_m6)
            h7, h8 = _round_tf32_inline(v_m7), _round_tf32_inline(v_m8)
            tl.store(OUT0 + o0_base + 0 * (2 * C), h0)
            tl.store(OUT0 + o0_base + 1 * (2 * C), h1)
            tl.store(OUT0 + o0_base + 2 * (2 * C), h2)
            tl.store(OUT0_LO + o0_base + 0 * (2 * C), v_m0 - h0)
            tl.store(OUT0_LO + o0_base + 1 * (2 * C), v_m1 - h1)
            tl.store(OUT0_LO + o0_base + 2 * (2 * C), v_m2 - h2)
            tl.store(OUT1 + o1_base + 0 * (2 * C), h3)
            tl.store(OUT1 + o1_base + 1 * (2 * C), h4)
            tl.store(OUT1 + o1_base + 2 * (2 * C), h5)
            tl.store(OUT1 + o1_base + 3 * (2 * C), h6)
            tl.store(OUT1_LO + o1_base + 0 * (2 * C), v_m3 - h3)
            tl.store(OUT1_LO + o1_base + 1 * (2 * C), v_m4 - h4)
            tl.store(OUT1_LO + o1_base + 2 * (2 * C), v_m5 - h5)
            tl.store(OUT1_LO + o1_base + 3 * (2 * C), v_m6 - h6)
            tl.store(OUT2 + o2_base + 0 * (2 * C), h7)
            tl.store(OUT2 + o2_base + 1 * (2 * C), h8)
            tl.store(OUT2_LO + o2_base + 0 * (2 * C), v_m7 - h7)
            tl.store(OUT2_LO + o2_base + 1 * (2 * C), v_m8 - h8)
        else:
            tl.store(OUT0 + o0_base + 0 * (2 * C), v_m0)
            tl.store(OUT0 + o0_base + 1 * (2 * C), v_m1)
            tl.store(OUT0 + o0_base + 2 * (2 * C), v_m2)
            tl.store(OUT1 + o1_base + 0 * (2 * C), v_m3)
            tl.store(OUT1 + o1_base + 1 * (2 * C), v_m4)
            tl.store(OUT1 + o1_base + 2 * (2 * C), v_m5)
            tl.store(OUT1 + o1_base + 3 * (2 * C), v_m6)
            tl.store(OUT2 + o2_base + 0 * (2 * C), v_m7)
            tl.store(OUT2 + o2_base + 1 * (2 * C), v_m8)

        e += step_e


@triton_op("fairchem::hip_fast_split_radial_fp16", mutates_args={})
def fast_split_radial_fp16(
    x: torch.Tensor, wc: torch.Tensor, edges: torch.Tensor, r: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    e, c = edges.shape[1], x.shape[-1]
    out0 = torch.empty((e, 3, 2 * c), device=x.device, dtype=torch.float16)
    out1 = torch.empty((e, 4, 2 * c), device=x.device, dtype=torch.float16)
    out2 = torch.empty((e, 2, 2 * c), device=x.device, dtype=torch.float16)
    if e == 0:
        return out0, out1, out2
    bc = min(256, triton.next_power_of_2(c))
    nc_half = c // bc
    grid_e = min(e, 8192)
    wrap_triton(_fast_split_radial_kernel)[(grid_e, 2 * nc_half)](
        x.contiguous(), wc.contiguous(), edges.contiguous(), r.contiguous(), r,
        out0, out1, out2, out0, out1, out2,
        e, c, bc, nc_half, True, False, False, num_warps=4,
    )
    return out0, out1, out2


@triton_op("fairchem::hip_fast_split_radial_fp32", mutates_args={})
def fast_split_radial_fp32(
    x: torch.Tensor, wc: torch.Tensor, edges: torch.Tensor, r: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    e, c = edges.shape[1], x.shape[-1]
    out0 = torch.empty((e, 3, 2 * c), device=x.device, dtype=torch.float32)
    out1 = torch.empty((e, 4, 2 * c), device=x.device, dtype=torch.float32)
    out2 = torch.empty((e, 2, 2 * c), device=x.device, dtype=torch.float32)
    if e == 0:
        return out0, out1, out2
    bc = min(256, triton.next_power_of_2(c))
    nc_half = c // bc
    grid_e = min(e, 8192)
    wrap_triton(_fast_split_radial_kernel)[(grid_e, 2 * nc_half)](
        x.contiguous(), wc.contiguous(), edges.contiguous(), r.contiguous(), r,
        out0, out1, out2, out0, out1, out2,
        e, c, bc, nc_half, False, False, False, num_warps=4,
    )
    return out0, out1, out2


@triton_op("fairchem::hip_fast_split_radial_presplit", mutates_args={})
def _fast_split_radial_presplit_op(
    x: torch.Tensor, wc: torch.Tensor, edges: torch.Tensor, r: torch.Tensor,
    r_bias: torch.Tensor, has_r_bias: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Emit pre-split (hi, lo) TF32 pairs directly in FP32, fusing optional radial bias!"""
    e, c = edges.shape[1], x.shape[-1]
    o0h = torch.empty((e, 3, 2 * c), device=x.device, dtype=torch.float32)
    o0l = torch.empty((e, 3, 2 * c), device=x.device, dtype=torch.float32)
    o1h = torch.empty((e, 4, 2 * c), device=x.device, dtype=torch.float32)
    o1l = torch.empty((e, 4, 2 * c), device=x.device, dtype=torch.float32)
    o2h = torch.empty((e, 2, 2 * c), device=x.device, dtype=torch.float32)
    o2l = torch.empty((e, 2, 2 * c), device=x.device, dtype=torch.float32)
    if e == 0:
        return o0h, o0l, o1h, o1l, o2h, o2l
    bc = min(256, triton.next_power_of_2(c))
    nc_half = c // bc
    grid_e = min(e, 8192)
    wrap_triton(_fast_split_radial_kernel)[(grid_e, 2 * nc_half)](
        x.contiguous(), wc.contiguous(), edges.contiguous(), r.contiguous(), r_bias.contiguous(),
        o0h, o1h, o2h, o0l, o1l, o2l,
        e, c, bc, nc_half, False, True, bool(has_r_bias), num_warps=4,
    )
    return o0h, o0l, o1h, o1l, o2h, o2l


def fast_split_radial_presplit(
    x: torch.Tensor, wc: torch.Tensor, edges: torch.Tensor, r: torch.Tensor,
    r_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    has_rb = r_bias is not None
    return _fast_split_radial_presplit_op(x, wc, edges, r, r_bias if has_rb else r, has_rb)


# =============================================================================
# 8. Fused GateActivation with direct TF32 presplit (+ fused fc_m0 bias!)
# =============================================================================


@triton.jit
def _fused_gate_act_presplit_kernel(
    SC,      # (E, 5*C) fp32 = [gates(2*C), m0(3*C)] directly from fc_m0 (zero split/clone!)
    SC_BIAS, # optional (5*C,) fp32
    M1,      # (E, 4, C) fp32
    M2,      # (E, 2, C) fp32
    A0_HI, A0_LO,
    A1_HI, A1_LO,
    A2_HI, A2_LO,
    E,
    C: tl.constexpr,
    BE: tl.constexpr,
    PRESPLIT: tl.constexpr,
    OUT_FP16: tl.constexpr,
    HAS_SC_BIAS: tl.constexpr,
):
    e = (tl.program_id(0) * BE + tl.arange(0, BE)).to(tl.int64)
    valid = e < E
    c = tl.arange(0, C)
    mask = valid[:, None]

    # Read gates & m0 directly from contiguous fc_m0 output (eliminates split/clone & bias copies!)
    s0 = tl.load(SC + (e[:, None] * 5 + 0) * C + c[None, :], mask, 0.0).to(tl.float32)
    s1 = tl.load(SC + (e[:, None] * 5 + 1) * C + c[None, :], mask, 0.0).to(tl.float32)
    s2 = tl.load(SC + (e[:, None] * 5 + 2) * C + c[None, :], mask, 0.0).to(tl.float32)
    s3 = tl.load(SC + (e[:, None] * 5 + 3) * C + c[None, :], mask, 0.0).to(tl.float32)
    s4 = tl.load(SC + (e[:, None] * 5 + 4) * C + c[None, :], mask, 0.0).to(tl.float32)
    if HAS_SC_BIAS:
        s0 = s0 + tl.load(SC_BIAS + 0 * C + c)[None, :]
        s1 = s1 + tl.load(SC_BIAS + 1 * C + c)[None, :]
        s2 = s2 + tl.load(SC_BIAS + 2 * C + c)[None, :]
        s3 = s3 + tl.load(SC_BIAS + 3 * C + c)[None, :]
        s4 = s4 + tl.load(SC_BIAS + 4 * C + c)[None, :]

    g0 = tl.sigmoid(s0)
    g1 = tl.sigmoid(s1)

    v00 = s2 * tl.sigmoid(s2)
    v01 = s3 * g0
    v02 = s4 * g1

    v10 = tl.load(M1 + (e[:, None] * 4 + 0) * C + c[None, :], mask, 0.0).to(tl.float32) * g0
    v11 = tl.load(M1 + (e[:, None] * 4 + 1) * C + c[None, :], mask, 0.0).to(tl.float32) * g1
    v12 = tl.load(M1 + (e[:, None] * 4 + 2) * C + c[None, :], mask, 0.0).to(tl.float32) * g0
    v13 = tl.load(M1 + (e[:, None] * 4 + 3) * C + c[None, :], mask, 0.0).to(tl.float32) * g1

    v20 = tl.load(M2 + (e[:, None] * 2 + 0) * C + c[None, :], mask, 0.0).to(tl.float32) * g1
    v21 = tl.load(M2 + (e[:, None] * 2 + 1) * C + c[None, :], mask, 0.0).to(tl.float32) * g1

    if OUT_FP16:
        tl.store(A0_HI + (e[:, None] * 3 + 0) * C + c[None, :], v00.to(tl.float16), mask)
        tl.store(A0_HI + (e[:, None] * 3 + 1) * C + c[None, :], v01.to(tl.float16), mask)
        tl.store(A0_HI + (e[:, None] * 3 + 2) * C + c[None, :], v02.to(tl.float16), mask)
        tl.store(A1_HI + (e[:, None] * 4 + 0) * C + c[None, :], v10.to(tl.float16), mask)
        tl.store(A1_HI + (e[:, None] * 4 + 1) * C + c[None, :], v11.to(tl.float16), mask)
        tl.store(A1_HI + (e[:, None] * 4 + 2) * C + c[None, :], v12.to(tl.float16), mask)
        tl.store(A1_HI + (e[:, None] * 4 + 3) * C + c[None, :], v13.to(tl.float16), mask)
        tl.store(A2_HI + (e[:, None] * 2 + 0) * C + c[None, :], v20.to(tl.float16), mask)
        tl.store(A2_HI + (e[:, None] * 2 + 1) * C + c[None, :], v21.to(tl.float16), mask)
    elif PRESPLIT:
        h00, h01, h02 = _round_tf32_inline(v00), _round_tf32_inline(v01), _round_tf32_inline(v02)
        h10, h11, h12, h13 = _round_tf32_inline(v10), _round_tf32_inline(v11), _round_tf32_inline(v12), _round_tf32_inline(v13)
        h20, h21 = _round_tf32_inline(v20), _round_tf32_inline(v21)
        tl.store(A0_HI + (e[:, None] * 3 + 0) * C + c[None, :], h00, mask)
        tl.store(A0_HI + (e[:, None] * 3 + 1) * C + c[None, :], h01, mask)
        tl.store(A0_HI + (e[:, None] * 3 + 2) * C + c[None, :], h02, mask)
        tl.store(A0_LO + (e[:, None] * 3 + 0) * C + c[None, :], v00 - h00, mask)
        tl.store(A0_LO + (e[:, None] * 3 + 1) * C + c[None, :], v01 - h01, mask)
        tl.store(A0_LO + (e[:, None] * 3 + 2) * C + c[None, :], v02 - h02, mask)
        tl.store(A1_HI + (e[:, None] * 4 + 0) * C + c[None, :], h10, mask)
        tl.store(A1_HI + (e[:, None] * 4 + 1) * C + c[None, :], h11, mask)
        tl.store(A1_HI + (e[:, None] * 4 + 2) * C + c[None, :], h12, mask)
        tl.store(A1_HI + (e[:, None] * 4 + 3) * C + c[None, :], h13, mask)
        tl.store(A1_LO + (e[:, None] * 4 + 0) * C + c[None, :], v10 - h10, mask)
        tl.store(A1_LO + (e[:, None] * 4 + 1) * C + c[None, :], v11 - h11, mask)
        tl.store(A1_LO + (e[:, None] * 4 + 2) * C + c[None, :], v12 - h12, mask)
        tl.store(A1_LO + (e[:, None] * 4 + 3) * C + c[None, :], v13 - h13, mask)
        tl.store(A2_HI + (e[:, None] * 2 + 0) * C + c[None, :], h20, mask)
        tl.store(A2_HI + (e[:, None] * 2 + 1) * C + c[None, :], h21, mask)
        tl.store(A2_LO + (e[:, None] * 2 + 0) * C + c[None, :], v20 - h20, mask)
        tl.store(A2_LO + (e[:, None] * 2 + 1) * C + c[None, :], v21 - h21, mask)
    else:
        tl.store(A0_HI + (e[:, None] * 3 + 0) * C + c[None, :], v00, mask)
        tl.store(A0_HI + (e[:, None] * 3 + 1) * C + c[None, :], v01, mask)
        tl.store(A0_HI + (e[:, None] * 3 + 2) * C + c[None, :], v02, mask)
        tl.store(A1_HI + (e[:, None] * 4 + 0) * C + c[None, :], v10, mask)
        tl.store(A1_HI + (e[:, None] * 4 + 1) * C + c[None, :], v11, mask)
        tl.store(A1_HI + (e[:, None] * 4 + 2) * C + c[None, :], v12, mask)
        tl.store(A1_HI + (e[:, None] * 4 + 3) * C + c[None, :], v13, mask)
        tl.store(A2_HI + (e[:, None] * 2 + 0) * C + c[None, :], v20, mask)
        tl.store(A2_HI + (e[:, None] * 2 + 1) * C + c[None, :], v21, mask)


@triton_op("fairchem::hip_gate_act_from_sc_fp16", mutates_args={})
def fused_gate_act_from_sc_fp16(
    sc: torch.Tensor, m1: torch.Tensor, m2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    e = sc.shape[0]
    c = sc.shape[1] // 5
    a0 = torch.empty((e, 3, c), device=sc.device, dtype=torch.float16)
    a1 = torch.empty((e, 2, 2, c), device=sc.device, dtype=torch.float16)
    a2 = torch.empty((e, 2, 1, c), device=sc.device, dtype=torch.float16)
    if e == 0:
        return a0, a1, a2
    be = 16 if c <= 128 else 8
    wrap_triton(_fused_gate_act_presplit_kernel)[(triton.cdiv(e, be),)](
        sc.contiguous(), sc, m1.contiguous(), m2.contiguous(),
        a0, a0, a1, a1, a2, a2, e, c, be, False, True, False, num_warps=4,
    )
    return a0, a1, a2


@triton_op("fairchem::hip_gate_act_from_sc_fp32", mutates_args={})
def fused_gate_act_from_sc_fp32(
    sc: torch.Tensor, m1: torch.Tensor, m2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    e = sc.shape[0]
    c = sc.shape[1] // 5
    a0 = torch.empty((e, 3, c), device=sc.device, dtype=torch.float32)
    a1 = torch.empty((e, 2, 2, c), device=sc.device, dtype=torch.float32)
    a2 = torch.empty((e, 2, 1, c), device=sc.device, dtype=torch.float32)
    if e == 0:
        return a0, a1, a2
    be = 16 if c <= 128 else 8
    wrap_triton(_fused_gate_act_presplit_kernel)[(triton.cdiv(e, be),)](
        sc.contiguous(), sc, m1.contiguous(), m2.contiguous(),
        a0, a0, a1, a1, a2, a2, e, c, be, False, False, False, num_warps=4,
    )
    return a0, a1, a2


@triton_op("fairchem::hip_gate_act_from_sc_presplit", mutates_args={})
def _fused_gate_act_from_sc_presplit_op(
    sc: torch.Tensor, m1: torch.Tensor, m2: torch.Tensor,
    sc_bias: torch.Tensor, has_bias: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    e = sc.shape[0]
    c = sc.shape[1] // 5
    a0h = torch.empty((e, 3, c), device=sc.device, dtype=torch.float32)
    a0l = torch.empty((e, 3, c), device=sc.device, dtype=torch.float32)
    a1h = torch.empty((e, 2, 2, c), device=sc.device, dtype=torch.float32)
    a1l = torch.empty((e, 2, 2, c), device=sc.device, dtype=torch.float32)
    a2h = torch.empty((e, 2, 1, c), device=sc.device, dtype=torch.float32)
    a2l = torch.empty((e, 2, 1, c), device=sc.device, dtype=torch.float32)
    if e == 0:
        return a0h, a0l, a1h, a1l, a2h, a2l
    be = 16 if c <= 128 else 8
    wrap_triton(_fused_gate_act_presplit_kernel)[(triton.cdiv(e, be),)](
        sc.contiguous(), sc_bias.contiguous(), m1.contiguous(), m2.contiguous(),
        a0h, a0l, a1h, a1l, a2h, a2l, e, c, be, True, False, bool(has_bias), num_warps=4,
    )
    return a0h, a0l, a1h, a1l, a2h, a2l


def fused_gate_act_from_sc_presplit(
    sc: torch.Tensor, m1: torch.Tensor, m2: torch.Tensor,
    sc_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    has_b = sc_bias is not None
    return _fused_gate_act_from_sc_presplit_op(sc, m1, m2, sc_bias if has_b else sc, has_b)


# =============================================================================
# 9. Compact-Wigner Segmented Scatter, EdgeDegree Scatter, and Readout-to-3x3
# =============================================================================


@triton.jit
def _segment_rotate_compact_kernel(
    X0, X0_BIAS, X1, X2, WC, PTR, OUT,
    C: tl.constexpr, BC: tl.constexpr, BE: tl.constexpr, HAS_X0_BIAS: tl.constexpr,
):
    degree = tl.program_id(0) % 3
    atom = (tl.program_id(0) // 3).to(tl.int64)
    c_offs = tl.program_id(1) * BC + tl.arange(0, BC)
    c_mask = c_offs < C
    edge = tl.load(PTR + atom)
    end = tl.load(PTR + atom + 1)
    rows = tl.arange(0, BE)

    if degree == 0:
        tot0 = tl.zeros((BE, BC), dtype=tl.float32)
        if HAS_X0_BIAS:
            b0 = tl.load(X0_BIAS + 0 * C + c_offs, c_mask, 0.0)[None, :]
        while edge < end:
            e = (edge + rows).to(tl.int64)
            ev = e < end
            m = ev[:, None] & c_mask[None, :]
            env = tl.load(WC + e * 36 + 0, ev, 0.0)[:, None]
            v0 = tl.load(X0 + (e[:, None] * 3 + 0) * C + c_offs[None, :], m, 0.0).to(tl.float32)
            if HAS_X0_BIAS:
                v0 = v0 + b0
            tot0 += env * v0
            edge += BE
        tl.store(OUT + (atom * 9 + 0) * C + c_offs, tl.sum(tot0, axis=0), c_mask)
    elif degree == 1:
        t1 = tl.zeros((BE, BC), dtype=tl.float32)
        t2 = tl.zeros((BE, BC), dtype=tl.float32)
        t3 = tl.zeros((BE, BC), dtype=tl.float32)
        if HAS_X0_BIAS:
            b1 = tl.load(X0_BIAS + 1 * C + c_offs, c_mask, 0.0)[None, :]
        while edge < end:
            e = (edge + rows).to(tl.int64)
            ev = e < end
            m = ev[:, None] & c_mask[None, :]
            wb = e * 36
            env = tl.load(WC + wb + 0, ev, 0.0)[:, None]
            vm5 = tl.load(X1 + (e[:, None] * 4 + 2) * C + c_offs[None, :], m, 0.0).to(tl.float32) * env
            v1_raw = tl.load(X0 + (e[:, None] * 3 + 1) * C + c_offs[None, :], m, 0.0).to(tl.float32)
            if HAS_X0_BIAS:
                v1_raw = v1_raw + b1
            vm1 = v1_raw * env
            vm3 = tl.load(X1 + (e[:, None] * 4 + 0) * C + c_offs[None, :], m, 0.0).to(tl.float32) * env
            t1 += tl.load(WC + wb + 1, ev, 0.0)[:, None] * vm5 + tl.load(WC + wb + 4, ev, 0.0)[:, None] * vm1 + tl.load(WC + wb + 7, ev, 0.0)[:, None] * vm3
            t2 += tl.load(WC + wb + 2, ev, 0.0)[:, None] * vm5 + tl.load(WC + wb + 5, ev, 0.0)[:, None] * vm1 + tl.load(WC + wb + 8, ev, 0.0)[:, None] * vm3
            t3 += tl.load(WC + wb + 3, ev, 0.0)[:, None] * vm5 + tl.load(WC + wb + 6, ev, 0.0)[:, None] * vm1 + tl.load(WC + wb + 9, ev, 0.0)[:, None] * vm3
            edge += BE
        tl.store(OUT + (atom * 9 + 1) * C + c_offs, tl.sum(t1, axis=0), c_mask)
        tl.store(OUT + (atom * 9 + 2) * C + c_offs, tl.sum(t2, axis=0), c_mask)
        tl.store(OUT + (atom * 9 + 3) * C + c_offs, tl.sum(t3, axis=0), c_mask)
    else:
        t4 = tl.zeros((BE, BC), dtype=tl.float32)
        t5 = tl.zeros((BE, BC), dtype=tl.float32)
        t6 = tl.zeros((BE, BC), dtype=tl.float32)
        t7 = tl.zeros((BE, BC), dtype=tl.float32)
        t8 = tl.zeros((BE, BC), dtype=tl.float32)
        if HAS_X0_BIAS:
            b2 = tl.load(X0_BIAS + 2 * C + c_offs, c_mask, 0.0)[None, :]
        while edge < end:
            e = (edge + rows).to(tl.int64)
            ev = e < end
            m = ev[:, None] & c_mask[None, :]
            wb = e * 36
            env = tl.load(WC + wb + 0, ev, 0.0)[:, None]
            vm8 = tl.load(X2 + (e[:, None] * 2 + 1) * C + c_offs[None, :], m, 0.0).to(tl.float32) * env
            vm6 = tl.load(X1 + (e[:, None] * 4 + 3) * C + c_offs[None, :], m, 0.0).to(tl.float32) * env
            v2_raw = tl.load(X0 + (e[:, None] * 3 + 2) * C + c_offs[None, :], m, 0.0).to(tl.float32)
            if HAS_X0_BIAS:
                v2_raw = v2_raw + b2
            vm2 = v2_raw * env
            vm4 = tl.load(X1 + (e[:, None] * 4 + 1) * C + c_offs[None, :], m, 0.0).to(tl.float32) * env
            vm7 = tl.load(X2 + (e[:, None] * 2 + 0) * C + c_offs[None, :], m, 0.0).to(tl.float32) * env
            t4 += tl.load(WC + wb + 10, ev, 0.0)[:, None] * vm8 + tl.load(WC + wb + 15, ev, 0.0)[:, None] * vm6 + tl.load(WC + wb + 20, ev, 0.0)[:, None] * vm2 + tl.load(WC + wb + 25, ev, 0.0)[:, None] * vm4 + tl.load(WC + wb + 30, ev, 0.0)[:, None] * vm7
            t5 += tl.load(WC + wb + 11, ev, 0.0)[:, None] * vm8 + tl.load(WC + wb + 16, ev, 0.0)[:, None] * vm6 + tl.load(WC + wb + 21, ev, 0.0)[:, None] * vm2 + tl.load(WC + wb + 26, ev, 0.0)[:, None] * vm4 + tl.load(WC + wb + 31, ev, 0.0)[:, None] * vm7
            t6 += tl.load(WC + wb + 12, ev, 0.0)[:, None] * vm8 + tl.load(WC + wb + 17, ev, 0.0)[:, None] * vm6 + tl.load(WC + wb + 22, ev, 0.0)[:, None] * vm2 + tl.load(WC + wb + 27, ev, 0.0)[:, None] * vm4 + tl.load(WC + wb + 32, ev, 0.0)[:, None] * vm7
            t7 += tl.load(WC + wb + 13, ev, 0.0)[:, None] * vm8 + tl.load(WC + wb + 18, ev, 0.0)[:, None] * vm6 + tl.load(WC + wb + 23, ev, 0.0)[:, None] * vm2 + tl.load(WC + wb + 28, ev, 0.0)[:, None] * vm4 + tl.load(WC + wb + 33, ev, 0.0)[:, None] * vm7
            t8 += tl.load(WC + wb + 14, ev, 0.0)[:, None] * vm8 + tl.load(WC + wb + 19, ev, 0.0)[:, None] * vm6 + tl.load(WC + wb + 24, ev, 0.0)[:, None] * vm2 + tl.load(WC + wb + 29, ev, 0.0)[:, None] * vm4 + tl.load(WC + wb + 34, ev, 0.0)[:, None] * vm7
            edge += BE
        tl.store(OUT + (atom * 9 + 4) * C + c_offs, tl.sum(t4, axis=0), c_mask)
        tl.store(OUT + (atom * 9 + 5) * C + c_offs, tl.sum(t5, axis=0), c_mask)
        tl.store(OUT + (atom * 9 + 6) * C + c_offs, tl.sum(t6, axis=0), c_mask)
        tl.store(OUT + (atom * 9 + 7) * C + c_offs, tl.sum(t7, axis=0), c_mask)
        tl.store(OUT + (atom * 9 + 8) * C + c_offs, tl.sum(t8, axis=0), c_mask)


@triton_op("fairchem::hip_segment_rotate_compact", mutates_args={})
def _segment_rotate_compact_op(
    x0: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor,
    wc: torch.Tensor, ptr: torch.Tensor, nodes: int,
    x0_bias: torch.Tensor, has_bias: bool,
) -> torch.Tensor:
    c = x0.shape[-1]
    out = torch.empty((nodes, 9, c), device=x0.device, dtype=torch.float32)
    if nodes == 0:
        return out
    bc = min(triton.next_power_of_2(c), 128)
    be = 8 if bc >= 128 else 16
    wrap_triton(_segment_rotate_compact_kernel)[(nodes * 3, triton.cdiv(c, bc))](
        x0.contiguous(), x0_bias.contiguous(), x1.contiguous(), x2.contiguous(), wc.contiguous(), ptr.contiguous(), out,
        c, bc, be, bool(has_bias), num_warps=4,
    )
    return out


def segment_rotate_compact(
    x0: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor,
    wc: torch.Tensor, ptr: torch.Tensor, nodes: int,
    x0_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    has_b = x0_bias is not None
    return _segment_rotate_compact_op(x0, x1, x2, wc, ptr, nodes, x0_bias if has_b else x0, has_b)


@triton.jit
def _edge_degree_scatter_compact_kernel(
    RADIAL, WC, PTR, X, OUT,
    INV_RESCALE: tl.constexpr, C: tl.constexpr, BC: tl.constexpr, BE: tl.constexpr,
):
    atom = tl.program_id(0).to(tl.int64)
    c_offs = tl.program_id(1) * BC + tl.arange(0, BC)
    c_mask = c_offs < C
    edge = tl.load(PTR + atom)
    end = tl.load(PTR + atom + 1)

    acc0 = tl.zeros((BC,), dtype=tl.float32)
    acc1 = tl.zeros((BC,), dtype=tl.float32)
    acc2 = tl.zeros((BC,), dtype=tl.float32)
    acc3 = tl.zeros((BC,), dtype=tl.float32)
    acc4 = tl.zeros((BC,), dtype=tl.float32)
    acc5 = tl.zeros((BC,), dtype=tl.float32)
    acc6 = tl.zeros((BC,), dtype=tl.float32)
    acc7 = tl.zeros((BC,), dtype=tl.float32)
    acc8 = tl.zeros((BC,), dtype=tl.float32)

    rows = tl.arange(0, BE)
    while edge < end:
        e = (edge + rows).to(tl.int64)
        ev = e < end
        m = ev[:, None] & c_mask[None, :]
        wb = e * 36
        env = tl.load(WC + wb + 0, ev, 0.0)[:, None]
        r0 = tl.load(RADIAL + (e[:, None] * 3 + 0) * C + c_offs[None, :], m, 0.0).to(tl.float32) * env
        r1 = tl.load(RADIAL + (e[:, None] * 3 + 1) * C + c_offs[None, :], m, 0.0).to(tl.float32) * env
        r2 = tl.load(RADIAL + (e[:, None] * 3 + 2) * C + c_offs[None, :], m, 0.0).to(tl.float32) * env

        acc0 += tl.sum(r0, axis=0)
        acc1 += tl.sum(tl.load(WC + wb + 4, ev, 0.0)[:, None] * r1, axis=0)
        acc2 += tl.sum(tl.load(WC + wb + 5, ev, 0.0)[:, None] * r1, axis=0)
        acc3 += tl.sum(tl.load(WC + wb + 6, ev, 0.0)[:, None] * r1, axis=0)
        acc4 += tl.sum(tl.load(WC + wb + 20, ev, 0.0)[:, None] * r2, axis=0)
        acc5 += tl.sum(tl.load(WC + wb + 21, ev, 0.0)[:, None] * r2, axis=0)
        acc6 += tl.sum(tl.load(WC + wb + 22, ev, 0.0)[:, None] * r2, axis=0)
        acc7 += tl.sum(tl.load(WC + wb + 23, ev, 0.0)[:, None] * r2, axis=0)
        acc8 += tl.sum(tl.load(WC + wb + 24, ev, 0.0)[:, None] * r2, axis=0)
        edge += BE

    base = atom * 9 * C + c_offs
    tl.store(OUT + base + 0 * C, tl.load(X + base + 0 * C, c_mask, 0.0).to(tl.float32) + acc0 * INV_RESCALE, c_mask)
    tl.store(OUT + base + 1 * C, tl.load(X + base + 1 * C, c_mask, 0.0).to(tl.float32) + acc1 * INV_RESCALE, c_mask)
    tl.store(OUT + base + 2 * C, tl.load(X + base + 2 * C, c_mask, 0.0).to(tl.float32) + acc2 * INV_RESCALE, c_mask)
    tl.store(OUT + base + 3 * C, tl.load(X + base + 3 * C, c_mask, 0.0).to(tl.float32) + acc3 * INV_RESCALE, c_mask)
    tl.store(OUT + base + 4 * C, tl.load(X + base + 4 * C, c_mask, 0.0).to(tl.float32) + acc4 * INV_RESCALE, c_mask)
    tl.store(OUT + base + 5 * C, tl.load(X + base + 5 * C, c_mask, 0.0).to(tl.float32) + acc5 * INV_RESCALE, c_mask)
    tl.store(OUT + base + 6 * C, tl.load(X + base + 6 * C, c_mask, 0.0).to(tl.float32) + acc6 * INV_RESCALE, c_mask)
    tl.store(OUT + base + 7 * C, tl.load(X + base + 7 * C, c_mask, 0.0).to(tl.float32) + acc7 * INV_RESCALE, c_mask)
    tl.store(OUT + base + 8 * C, tl.load(X + base + 8 * C, c_mask, 0.0).to(tl.float32) + acc8 * INV_RESCALE, c_mask)


@triton_op("fairchem::hip_edge_degree_scatter_compact", mutates_args={})
def fused_edge_degree_scatter_compact(
    x: torch.Tensor, radial: torch.Tensor, wc: torch.Tensor, ptr: torch.Tensor, rescale_factor: float,
) -> torch.Tensor:
    n, _, c = x.shape
    out = torch.empty_like(x)
    bc = min(triton.next_power_of_2(c), 128)
    wrap_triton(_edge_degree_scatter_compact_kernel)[(n, triton.cdiv(c, bc))](
        radial.contiguous(), wc.contiguous(), ptr.contiguous(), x.contiguous(), out,
        1.0 / float(rescale_factor), c, bc, 16, num_warps=4,
    )
    return out


@triton.jit
def _readout_compact_kernel(
    SC,       # (E, 5*C) [gates(2*C), m0(3*C)] directly from fc_m0!
    SC_BIAS,  # optional (5*C,) fp32
    M1,       # (E, 4, C)
    M2,       # (E, 2, C)
    W0, B0, W1, W2,
    WC,       # (E, 36) compact Wigner
    BASIS,    # (9, 9)
    PROJ_BIAS,
    OUT_BLK,  # (E, 9)
    E,
    C: tl.constexpr,
    BE: tl.constexpr,
    HAS_SC_BIAS: tl.constexpr,
):
    c = tl.arange(0, C)
    b0_0 = tl.load(B0 + 0)
    b0_1 = tl.load(B0 + 1)
    b0_2 = tl.load(B0 + 2)
    if HAS_SC_BIAS:
        sb0 = tl.load(SC_BIAS + 0 * C + c)[None, :]
        sb1 = tl.load(SC_BIAS + 1 * C + c)[None, :]
        sb2 = tl.load(SC_BIAS + 2 * C + c)[None, :]
        sb3 = tl.load(SC_BIAS + 3 * C + c)[None, :]
        sb4 = tl.load(SC_BIAS + 4 * C + c)[None, :]
    e_start = tl.program_id(0).to(tl.int64) * BE
    offs_e = tl.arange(0, BE).to(tl.int64)
    step = tl.num_programs(0).to(tl.int64) * BE

    while e_start < E:
        e = e_start + offs_e
        valid = e < E
        mask = valid[:, None]

        s0 = tl.load(SC + (e[:, None] * 5 + 0) * C + c[None, :], mask, 0.0).to(tl.float32)
        s1 = tl.load(SC + (e[:, None] * 5 + 1) * C + c[None, :], mask, 0.0).to(tl.float32)
        s2 = tl.load(SC + (e[:, None] * 5 + 2) * C + c[None, :], mask, 0.0).to(tl.float32)
        s3 = tl.load(SC + (e[:, None] * 5 + 3) * C + c[None, :], mask, 0.0).to(tl.float32)
        s4 = tl.load(SC + (e[:, None] * 5 + 4) * C + c[None, :], mask, 0.0).to(tl.float32)
        if HAS_SC_BIAS:
            s0 = s0 + sb0
            s1 = s1 + sb1
            s2 = s2 + sb2
            s3 = s3 + sb3
            s4 = s4 + sb4
        g0 = tl.sigmoid(s0)
        g1 = tl.sigmoid(s1)
        x0_0 = s2 * tl.sigmoid(s2)
        x0_1 = s3 * g0
        x0_2 = s4 * g1

        y0 = b0_0 + tl.sum(x0_0 * tl.load(W0 + 0 * C + c)[None, :] + x0_1 * tl.load(W0 + 1 * C + c)[None, :] + x0_2 * tl.load(W0 + 2 * C + c)[None, :], axis=1)
        y1 = b0_1 + tl.sum(x0_0 * tl.load(W0 + 3 * C + c)[None, :] + x0_1 * tl.load(W0 + 4 * C + c)[None, :] + x0_2 * tl.load(W0 + 5 * C + c)[None, :], axis=1)
        y2 = b0_2 + tl.sum(x0_0 * tl.load(W0 + 6 * C + c)[None, :] + x0_1 * tl.load(W0 + 7 * C + c)[None, :] + x0_2 * tl.load(W0 + 8 * C + c)[None, :], axis=1)

        x1_0 = tl.load(M1 + (e[:, None] * 4 + 0) * C + c[None, :], mask, 0.0).to(tl.float32) * g0
        x1_1 = tl.load(M1 + (e[:, None] * 4 + 1) * C + c[None, :], mask, 0.0).to(tl.float32) * g1
        x1_2 = tl.load(M1 + (e[:, None] * 4 + 2) * C + c[None, :], mask, 0.0).to(tl.float32) * g0
        x1_3 = tl.load(M1 + (e[:, None] * 4 + 3) * C + c[None, :], mask, 0.0).to(tl.float32) * g1

        y3 = tl.sum(x1_0 * tl.load(W1 + 0 * C + c)[None, :] + x1_1 * tl.load(W1 + 1 * C + c)[None, :] + x1_2 * tl.load(W1 + 2 * C + c)[None, :] + x1_3 * tl.load(W1 + 3 * C + c)[None, :], axis=1)
        y4 = tl.sum(x1_0 * tl.load(W1 + 4 * C + c)[None, :] + x1_1 * tl.load(W1 + 5 * C + c)[None, :] + x1_2 * tl.load(W1 + 6 * C + c)[None, :] + x1_3 * tl.load(W1 + 7 * C + c)[None, :], axis=1)
        y5 = tl.sum(x1_0 * tl.load(W1 + 8 * C + c)[None, :] + x1_1 * tl.load(W1 + 9 * C + c)[None, :] + x1_2 * tl.load(W1 + 10 * C + c)[None, :] + x1_3 * tl.load(W1 + 11 * C + c)[None, :], axis=1)
        y6 = tl.sum(x1_0 * tl.load(W1 + 12 * C + c)[None, :] + x1_1 * tl.load(W1 + 13 * C + c)[None, :] + x1_2 * tl.load(W1 + 14 * C + c)[None, :] + x1_3 * tl.load(W1 + 15 * C + c)[None, :], axis=1)

        x2_0 = tl.load(M2 + (e[:, None] * 2 + 0) * C + c[None, :], mask, 0.0).to(tl.float32) * g1
        x2_1 = tl.load(M2 + (e[:, None] * 2 + 1) * C + c[None, :], mask, 0.0).to(tl.float32) * g1

        y7 = tl.sum(x2_0 * tl.load(W2 + 0 * C + c)[None, :] + x2_1 * tl.load(W2 + 1 * C + c)[None, :], axis=1)
        y8 = tl.sum(x2_0 * tl.load(W2 + 2 * C + c)[None, :] + x2_1 * tl.load(W2 + 3 * C + c)[None, :], axis=1)

        wb = e * 36
        env = tl.load(WC + wb + 0, valid, 0.0)
        y0e = y0 * env
        y1e, y3e, y5e = y1 * env, y3 * env, y5 * env
        y2e, y4e, y6e, y7e, y8e = y2 * env, y4 * env, y6 * env, y7 * env, y8 * env

        L0 = y0e + PROJ_BIAS
        L1 = tl.load(WC + wb + 1, valid, 0.0) * y5e + tl.load(WC + wb + 4, valid, 0.0) * y1e + tl.load(WC + wb + 7, valid, 0.0) * y3e
        L2 = tl.load(WC + wb + 2, valid, 0.0) * y5e + tl.load(WC + wb + 5, valid, 0.0) * y1e + tl.load(WC + wb + 8, valid, 0.0) * y3e
        L3 = tl.load(WC + wb + 3, valid, 0.0) * y5e + tl.load(WC + wb + 6, valid, 0.0) * y1e + tl.load(WC + wb + 9, valid, 0.0) * y3e
        L4 = tl.load(WC + wb + 10, valid, 0.0) * y8e + tl.load(WC + wb + 15, valid, 0.0) * y6e + tl.load(WC + wb + 20, valid, 0.0) * y2e + tl.load(WC + wb + 25, valid, 0.0) * y4e + tl.load(WC + wb + 30, valid, 0.0) * y7e
        L5 = tl.load(WC + wb + 11, valid, 0.0) * y8e + tl.load(WC + wb + 16, valid, 0.0) * y6e + tl.load(WC + wb + 21, valid, 0.0) * y2e + tl.load(WC + wb + 26, valid, 0.0) * y4e + tl.load(WC + wb + 31, valid, 0.0) * y7e
        L6 = tl.load(WC + wb + 12, valid, 0.0) * y8e + tl.load(WC + wb + 17, valid, 0.0) * y6e + tl.load(WC + wb + 22, valid, 0.0) * y2e + tl.load(WC + wb + 27, valid, 0.0) * y4e + tl.load(WC + wb + 32, valid, 0.0) * y7e
        L7 = tl.load(WC + wb + 13, valid, 0.0) * y8e + tl.load(WC + wb + 18, valid, 0.0) * y6e + tl.load(WC + wb + 23, valid, 0.0) * y2e + tl.load(WC + wb + 28, valid, 0.0) * y4e + tl.load(WC + wb + 33, valid, 0.0) * y7e
        L8 = tl.load(WC + wb + 14, valid, 0.0) * y8e + tl.load(WC + wb + 19, valid, 0.0) * y6e + tl.load(WC + wb + 24, valid, 0.0) * y2e + tl.load(WC + wb + 29, valid, 0.0) * y4e + tl.load(WC + wb + 34, valid, 0.0) * y7e

        for ij in tl.static_range(9):
            val = (
                L0 * tl.load(BASIS + ij * 9 + 0)
                + L1 * tl.load(BASIS + ij * 9 + 1)
                + L2 * tl.load(BASIS + ij * 9 + 2)
                + L3 * tl.load(BASIS + ij * 9 + 3)
                + L4 * tl.load(BASIS + ij * 9 + 4)
                + L5 * tl.load(BASIS + ij * 9 + 5)
                + L6 * tl.load(BASIS + ij * 9 + 6)
                + L7 * tl.load(BASIS + ij * 9 + 7)
                + L8 * tl.load(BASIS + ij * 9 + 8)
            )
            tl.store(OUT_BLK + e * 9 + ij, val, valid)

        e_start += step


@triton_op("fairchem::hip_readout_compact", mutates_args={})
def _fused_readout_to_blocks_compact_op(
    sc: torch.Tensor,
    m1: torch.Tensor,
    m2: torch.Tensor,
    w0: torch.Tensor,
    b0: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    wc: torch.Tensor,
    basis_flat: torch.Tensor,
    proj_bias: float,
    sc_bias: torch.Tensor,
    has_bias: bool,
) -> torch.Tensor:
    e = sc.shape[0]
    c = sc.shape[1] // 5
    out = torch.empty((e, 3, 3), device=sc.device, dtype=torch.float32)
    if e == 0:
        return out
    be = 16
    grid_n = min(triton.cdiv(e, be), 528)
    wrap_triton(_readout_compact_kernel)[(grid_n,)](
        sc.contiguous(), sc_bias.contiguous(), m1.contiguous(), m2.contiguous(),
        w0, b0, w1, w2, wc.contiguous(), basis_flat, float(proj_bias), out,
        e, c, be, bool(has_bias), num_warps=4,
    )
    return out


def fused_readout_to_blocks_compact(
    sc: torch.Tensor,
    m1: torch.Tensor,
    m2: torch.Tensor,
    w0: torch.Tensor,
    b0: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    wc: torch.Tensor,
    basis_flat: torch.Tensor,
    proj_bias: float,
    sc_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    has_b = sc_bias is not None
    return _fused_readout_to_blocks_compact_op(
        sc, m1, m2, w0, b0, w1, w2, wc, basis_flat, proj_bias, sc_bias if has_b else sc, has_b
    )
