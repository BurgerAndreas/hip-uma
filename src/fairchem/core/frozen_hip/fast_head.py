"""Optimized frozen inference engine for 2L/2x HIP-UMA-DFT Hessian_Head.

Supports both `fast` (pure FP16 TensorCore edge layers with FP32 node/radial-L0/
scatter/readout/Hessian accumulation) and `strict` (pure FP32, allow_tf32=False,
exact 3xTF32 cuBLAS CUDA kernels with fused presplit) across dense OMol25, dense
proteins, chunked all-pairs, and chunked 20 A cutoff.
"""

from __future__ import annotations

import math
from types import MethodType

import torch
from torch.nn import functional as F

from fairchem.core.frozen_hip.fast_backbone import (
    _copy_or_reg,
    _refresh_fast_complex,
    _refresh_fast_linear,
    _refresh_strict_complex,
    _refresh_strict_linear,
    _run_radial_tail,
    _run_radial_tail_presplit,
)
from fairchem.core.frozen_hip.fp32_exact import fp32_exact_presplit_linear_op
from fairchem.core.frozen_hip.head_kernels import (
    atom_aligned_tile_ranges,
    dual_cutoff_graph,
    fast_split_radial_fp16,
    fast_split_radial_fp32,
    fast_split_radial_presplit,
    finalize_dense_hessian_asr,
    fused_gate_act_from_sc_fp16,
    fused_gate_act_from_sc_fp32,
    fused_gate_act_from_sc_presplit,
    fused_rbf_species_l0,
    fused_rbf_species_l0_presplit,
    fused_readout_to_blocks_compact,
    init_dense_hessian_buffers,
    precompute_projected_readout_weights,
    precompute_radial_l0_tables,
    rotations_compact,
    scatter_blocks_dense_asr,
    segment_rotate_compact,
)
from fairchem.core.frozen_hip.wigner import _ENVELOPE_MODE_IDS


def _head_msg_edge_chunk(
    ew,
    x_norm: torch.Tensor,
    dist: torch.Tensor,
    edges: torch.Tensor,
    numbers: torch.Tensor,
    wc: torch.Tensor,
    ptr: torch.Tensor,
    rbf_offset: torch.Tensor,
    rbf_coeff: float,
    n_out_atoms: int,
    *,
    fast: bool,
    use_presplit: bool = False,
) -> torch.Tensor:
    e = edges.shape[1]
    c = ew.so2_conv_1.m_output_channels
    c1_0 = ew.so2_conv_1.fc_m0
    c1_1 = ew.so2_conv_1.so2_m_conv[0]
    c1_2 = ew.so2_conv_1.so2_m_conv[1]
    c2_0 = ew.so2_conv_2.fc_m0
    c2_1 = ew.so2_conv_2.so2_m_conv[0]
    c2_2 = ew.so2_conv_2.so2_m_conv[1]

    if fast:
        h0 = fused_rbf_species_l0(
            dist, edges, numbers, rbf_offset,
            ew._l0_w_dist_t, ew._l0_b0, ew._l0_s_tbl, ew._l0_t_tbl, ew._l0_ln_w, ew._l0_ln_b,
            rbf_coeff, False, 1.0, ew._l0_ln_eps, True, False,
        )
        r = _run_radial_tail(ew.so2_conv_1.rad_func, h0, fast=True, use_3xtf32=False)
        p0, p1, p2 = fast_split_radial_fp16(x_norm, wc, edges, r)
        sc = F.linear(p0.flatten(1), c1_0._fast_w_fp16, c1_0._fast_b_fp16)
        m1 = F.linear(p1.flatten(1), c1_1._fast_w_fp16).reshape(e, 2, 2, c)
        m2 = F.linear(p2.flatten(1), c1_2._fast_w_fp16).reshape(e, 2, 1, c)
        a0, a1, a2 = fused_gate_act_from_sc_fp16(sc, m1, m2)
        o0 = F.linear(a0.flatten(1), c2_0._fast_w_fp16, c2_0._fast_b_fp16).reshape(e, 3, c)
        o1 = F.linear(a1.flatten(1), c2_1._fast_w_fp16).reshape(e, 2, 2, c)
        o2 = F.linear(a2.flatten(1), c2_2._fast_w_fp16).reshape(e, 2, 1, c)
        return segment_rotate_compact(o0, o1, o2, wc, ptr, n_out_atoms)
    if use_presplit:
        h0_hi, h0_lo = fused_rbf_species_l0_presplit(
            dist, edges, numbers, rbf_offset,
            ew._l0_w_dist_t, ew._l0_b0, ew._l0_s_tbl, ew._l0_t_tbl, ew._l0_ln_w, ew._l0_ln_b,
            rbf_coeff, False, 1.0, ew._l0_ln_eps,
        )
        r, r_bias = _run_radial_tail_presplit(ew.so2_conv_1.rad_func, h0_hi, h0_lo)
        p0h, p0l, p1h, p1l, p2h, p2l = fast_split_radial_presplit(x_norm, wc, edges, r, r_bias)
        sc = fp32_exact_presplit_linear_op(p0h.flatten(1), p0l.flatten(1), c1_0._s_w_hi, c1_0._s_w_lo, None)
        m1 = fp32_exact_presplit_linear_op(p1h.flatten(1), p1l.flatten(1), c1_1._s_w_hi, c1_1._s_w_lo, None).reshape(e, 2, 2, c)
        m2 = fp32_exact_presplit_linear_op(p2h.flatten(1), p2l.flatten(1), c1_2._s_w_hi, c1_2._s_w_lo, None).reshape(e, 2, 1, c)
        a0h, a0l, a1h, a1l, a2h, a2l = fused_gate_act_from_sc_presplit(sc, m1, m2, c1_0.bias)
        o0 = fp32_exact_presplit_linear_op(a0h.flatten(1), a0l.flatten(1), c2_0._s_w_hi, c2_0._s_w_lo, None).reshape(e, 3, c)
        o1 = fp32_exact_presplit_linear_op(a1h.flatten(1), a1l.flatten(1), c2_1._s_w_hi, c2_1._s_w_lo, None).reshape(e, 2, 2, c)
        o2 = fp32_exact_presplit_linear_op(a2h.flatten(1), a2l.flatten(1), c2_2._s_w_hi, c2_2._s_w_lo, None).reshape(e, 2, 1, c)
        return segment_rotate_compact(o0, o1, o2, wc, ptr, n_out_atoms, c2_0.bias)

    h0 = fused_rbf_species_l0(
        dist, edges, numbers, rbf_offset,
        ew._l0_w_dist_t, ew._l0_b0, ew._l0_s_tbl, ew._l0_t_tbl, ew._l0_ln_w, ew._l0_ln_b,
        rbf_coeff, False, 1.0, ew._l0_ln_eps, False, False,
    )
    r = _run_radial_tail(ew.so2_conv_1.rad_func, h0, fast=False, use_3xtf32=False)
    p0, p1, p2 = fast_split_radial_fp32(x_norm, wc, edges, r)
    sc = F.linear(p0.flatten(1), c1_0.weight, c1_0.bias)
    m1 = F.linear(p1.flatten(1), c1_1._s_w_blk).reshape(e, 2, 2, c)
    m2 = F.linear(p2.flatten(1), c1_2._s_w_blk).reshape(e, 2, 1, c)
    a0, a1, a2 = fused_gate_act_from_sc_fp32(sc, m1, m2)
    o0 = F.linear(a0.flatten(1), c2_0.weight, c2_0.bias).reshape(e, 3, c)
    o1 = F.linear(a1.flatten(1), c2_1._s_w_blk).reshape(e, 2, 2, c)
    o2 = F.linear(a2.flatten(1), c2_2._s_w_blk).reshape(e, 2, 1, c)
    return segment_rotate_compact(o0, o1, o2, wc, ptr, n_out_atoms)


def _head_readout_edge_chunk(
    head,
    x: torch.Tensor,
    dist: torch.Tensor,
    edges: torch.Tensor,
    numbers: torch.Tensor,
    wc: torch.Tensor,
    *,
    fast: bool,
    use_presplit: bool = False,
) -> torch.Tensor:
    ro = head.edge_readout
    e = edges.shape[1]
    c = ro.so2_conv_1.m_output_channels
    c1_0 = ro.so2_conv_1.fc_m0
    c1_1 = ro.so2_conv_1.so2_m_conv[0]
    c1_2 = ro.so2_conv_1.so2_m_conv[1]

    if fast:
        h0 = fused_rbf_species_l0(
            dist, edges, numbers, head._ro_rbf_offset,
            ro._l0_w_dist_t, ro._l0_b0, ro._l0_s_tbl, ro._l0_t_tbl, ro._l0_ln_w, ro._l0_ln_b,
            head._ro_rbf_coeff, head._ro_is_invr, head._ro_invr_sigma, ro._l0_ln_eps, True, False,
        )
        r = _run_radial_tail(ro.so2_conv_1.rad_func, h0, fast=True, use_3xtf32=False)
        p0, p1, p2 = fast_split_radial_fp16(x, wc, edges, r)
        sc = F.linear(p0.flatten(1), c1_0._fast_w_fp16, c1_0._fast_b_fp16)
        m1 = F.linear(p1.flatten(1), c1_1._fast_w_fp16).reshape(e, 2, 2, c)
        m2 = F.linear(p2.flatten(1), c1_2._fast_w_fp16).reshape(e, 2, 1, c)
        sc_bias = None
    elif use_presplit:
        h0_hi, h0_lo = fused_rbf_species_l0_presplit(
            dist, edges, numbers, head._ro_rbf_offset,
            ro._l0_w_dist_t, ro._l0_b0, ro._l0_s_tbl, ro._l0_t_tbl, ro._l0_ln_w, ro._l0_ln_b,
            head._ro_rbf_coeff, head._ro_is_invr, head._ro_invr_sigma, ro._l0_ln_eps,
        )
        r, r_bias = _run_radial_tail_presplit(ro.so2_conv_1.rad_func, h0_hi, h0_lo)
        p0h, p0l, p1h, p1l, p2h, p2l = fast_split_radial_presplit(x, wc, edges, r, r_bias)
        sc = fp32_exact_presplit_linear_op(p0h.flatten(1), p0l.flatten(1), c1_0._s_w_hi, c1_0._s_w_lo, None)
        m1 = fp32_exact_presplit_linear_op(p1h.flatten(1), p1l.flatten(1), c1_1._s_w_hi, c1_1._s_w_lo, None).reshape(e, 2, 2, c)
        m2 = fp32_exact_presplit_linear_op(p2h.flatten(1), p2l.flatten(1), c1_2._s_w_hi, c1_2._s_w_lo, None).reshape(e, 2, 1, c)
        sc_bias = c1_0.bias
    else:
        h0 = fused_rbf_species_l0(
            dist, edges, numbers, head._ro_rbf_offset,
            ro._l0_w_dist_t, ro._l0_b0, ro._l0_s_tbl, ro._l0_t_tbl, ro._l0_ln_w, ro._l0_ln_b,
            head._ro_rbf_coeff, head._ro_is_invr, head._ro_invr_sigma, ro._l0_ln_eps, False, False,
        )
        r = _run_radial_tail(ro.so2_conv_1.rad_func, h0, fast=False, use_3xtf32=False)
        p0, p1, p2 = fast_split_radial_fp32(x, wc, edges, r)
        sc = F.linear(p0.flatten(1), c1_0.weight, c1_0.bias)
        m1 = F.linear(p1.flatten(1), c1_1._s_w_blk).reshape(e, 2, 2, c)
        m2 = F.linear(p2.flatten(1), c1_2._s_w_blk).reshape(e, 2, 1, c)
        sc_bias = None

    return fused_readout_to_blocks_compact(
        sc, m1, m2,
        head._ro_w0, head._ro_b0, head._ro_w1, head._ro_w2,
        wc, head._ro_basis_flat, head._ro_proj_bias, sc_bias,
    )


def fast_head_forward(head, data, emb):
    """End-to-end optimized dense inference for Hessian_Head (eval + no_grad only)."""
    pos = data.pos
    sizes = getattr(data, "hip_sizes", None)
    if sizes is None:
        sizes = data.natoms.tolist()
    ap = getattr(data, "hip_atom_ptr", None)
    if ap is None:
        ap = torch.tensor([0, *sizes], device=pos.device, dtype=torch.int64).cumsum(0)
    numbers = data.get("atomic_numbers_full", data.atomic_numbers).long()

    ro_cutoff = float(head.cutoff_hessian)
    msg_cutoff = float(head.message_cutoff_hessian) if head.message_cutoff_hessian is not None else ro_cutoff
    ro_ei, ro_vec, ro_dist, ro_ptr, msg_ei, msg_vec, msg_dist, msg_ptr = dual_cutoff_graph(
        pos, ap, sizes, ro_cutoff, head.message_cutoff_hessian
    )

    e_ro = ro_ei.shape[1]
    e_msg = msg_ei.shape[1]
    e_all = sum(n * (n - 1) for n in sizes)
    skipped_any = e_ro < e_all

    x = emb["node_embedding"]
    if hasattr(head, "hip_charge_spin"):
        x = head.hip_charge_spin(x, data.charge, data.spin, data.batch, natoms=data.natoms)
    x = head.input_projection(x)

    tile_msg = head._fast_tile_msg
    tile_ro = head._fast_tile_ro
    msg_gamma = torch.rand(e_msg, device=pos.device, dtype=torch.float32) * (2.0 * torch.pi)
    ro_gamma = torch.rand(e_ro, device=pos.device, dtype=torch.float32) * (2.0 * torch.pi)

    # --- Message blocks ---
    n_total = pos.shape[0]
    if e_msg <= tile_msg:
        if head._fast_is_fast or e_msg < 4096:
            msg_fn = head._fast_msg_all_compiled_small
        else:
            msg_fn = head._fast_msg_all_compiled_large
        x = msg_fn(x, msg_dist, msg_vec, msg_ei, numbers, msg_ptr, msg_gamma)
    else:
        tiles = atom_aligned_tile_ranges(msg_ptr, n_total, e_msg, tile_msg)
        # Compact Wigner is 36 floats (144 B/edge): 6M edges = 864 MB!
        cache_w = e_msg <= 6_000_000
        if cache_w:
            wc_all = rotations_compact(
                msg_vec, msg_dist, msg_gamma,
                head.hip_wigner_powers, head.hip_wigner_coefficients,
                msg_cutoff, 0, 6.0, 0.8, False,
            )
        else:
            wc_all = None

        acc = torch.empty_like(x)
        for i, blk in enumerate(head.blocks):
            x_res = x
            xn = blk.norm_1(x)
            blk_fn = head._fast_msg_blk_compiled[i]
            for a0, a1, e0, e1 in tiles:
                if e1 == e0:
                    acc[a0:a1].zero_()
                    continue
                t_ei = msg_ei[:, e0:e1].contiguous()
                t_dist = msg_dist[e0:e1]
                t_ptr = msg_ptr[a0 : a1 + 1] - e0
                if cache_w:
                    t_wc = wc_all[e0:e1]
                else:
                    t_wc = rotations_compact(
                        msg_vec[e0:e1], t_dist, msg_gamma[e0:e1],
                        head.hip_wigner_powers, head.hip_wigner_coefficients,
                        msg_cutoff, 0, 6.0, 0.8, False,
                    )
                acc[a0:a1] = blk_fn(xn, t_dist, t_ei, numbers, t_wc, t_ptr, a1 - a0)
            x = acc + x_res
            x = x + blk.atom_wise(blk.norm_2(x))
        x = head.norm(x)
        del wc_all, acc

    # --- Readout + Dense Hessian + Structural ASR ---
    hessian, row_sum, atom_batch, node_off, hess_off, natoms, sub_bias, bias_diag = init_dense_hessian_buffers(
        data, head._ro_bias_diag, skipped_any
    )
    if e_ro <= tile_ro:
        ro_fn = head._fast_ro_compiled_small if (head._fast_is_fast or e_ro < 4096) else head._fast_ro_compiled_large
        blocks = ro_fn(x, ro_dist, ro_vec, ro_ei, numbers, ro_gamma)
        scatter_blocks_dense_asr(
            blocks, ro_ei, atom_batch, node_off, hess_off, natoms, hessian, row_sum, sub_bias, bias_diag
        )
    else:
        n_ro_tiles = math.ceil(e_ro / tile_ro)
        ro_step = math.ceil(e_ro / n_ro_tiles)
        for begin in range(0, e_ro, ro_step):
            end = min(begin + ro_step, e_ro)
            t_e = end - begin
            t_ei = ro_ei[:, begin:end].contiguous()
            t_dist = ro_dist[begin:end]
            t_vec = ro_vec[begin:end]
            ro_fn = head._fast_ro_compiled_small if (head._fast_is_fast or t_e < 4096) else head._fast_ro_compiled_large
            blocks = ro_fn(x, t_dist, t_vec, t_ei, numbers, ro_gamma[begin:end])
            scatter_blocks_dense_asr(
                blocks, t_ei, atom_batch, node_off, hess_off, natoms, hessian, row_sum, sub_bias, bias_diag
            )
            del blocks

    hessian = finalize_dense_hessian_asr(hessian, row_sum, atom_batch, node_off, hess_off, natoms)
    return {"hessian": hessian}


def fast_run_message_blocks_chunked(head, data, emb, msg_edges, gamma_msg, chunk_edges=262144, charge_clamp=None):
    """Accelerated drop-in for chunked._run_message_blocks using fused kernels."""
    from fairchem.core.frozen_hip.chunked import _clamped_charge
    from fairchem.core.frozen_hip.radial_segmented import radial_target_offsets

    pos = data.pos
    n = pos.shape[0]
    total = msg_edges.shape[1]
    numbers = data.get("atomic_numbers_full", data.atomic_numbers).long()
    x = emb["node_embedding"]
    if hasattr(head, "hip_charge_spin"):
        x = head.hip_charge_spin(
            x, _clamped_charge(data.charge, charge_clamp), data.spin, data.batch, natoms=data.natoms
        )
    x = head.input_projection(x)

    msg_cutoff = float(head.message_cutoff_hessian or head.cutoff_hessian)
    msg_ptr = radial_target_offsets(msg_edges, n)
    tile = min(int(chunk_edges), head._fast_tile_msg)

    if total <= tile:
        vec = pos[msg_edges[0]] - pos[msg_edges[1]]
        dist = vec.norm(dim=-1)
        if gamma_msg is None:
            gamma_msg = torch.rand(total, device=pos.device, dtype=torch.float32) * (2.0 * torch.pi)
        msg_fn = head._fast_msg_all_compiled_small if (head._fast_is_fast or total < 4096) else head._fast_msg_all_compiled_large
        x = msg_fn(x, dist, vec, msg_edges.contiguous(), numbers, msg_ptr, gamma_msg)
    else:
        tiles = atom_aligned_tile_ranges(msg_ptr, n, total, tile)
        cache_w = total <= 2 * tile
        if cache_w:
            vec_all = pos[msg_edges[0]] - pos[msg_edges[1]]
            dist_all = vec_all.norm(dim=-1)
            if gamma_msg is None:
                gamma_msg = torch.rand(total, device=pos.device, dtype=torch.float32) * (2.0 * torch.pi)
            wc_all = rotations_compact(
                vec_all, dist_all, gamma_msg,
                head.hip_wigner_powers, head.hip_wigner_coefficients,
                msg_cutoff, 0, 6.0, 0.8, False,
            )
            del vec_all
        else:
            dist_all = wc_all = None

        acc = torch.empty_like(x)
        for i, blk in enumerate(head.blocks):
            x_res = x
            xn = blk.norm_1(x)
            blk_fn = head._fast_msg_blk_compiled[i]
            for a0, a1, e0, e1 in tiles:
                if e1 == e0:
                    acc[a0:a1].zero_()
                    continue
                t_ei = msg_edges[:, e0:e1].contiguous()
                t_ptr = msg_ptr[a0 : a1 + 1] - e0
                if cache_w:
                    t_dist = dist_all[e0:e1]
                    t_wc = wc_all[e0:e1]
                else:
                    t_vec = pos[t_ei[0]] - pos[t_ei[1]]
                    t_dist = t_vec.norm(dim=-1)
                    t_gamma = (
                        torch.rand(e1 - e0, device=pos.device, dtype=torch.float32) * (2.0 * torch.pi)
                        if gamma_msg is None
                        else gamma_msg[e0:e1]
                    )
                    t_wc = rotations_compact(
                        t_vec, t_dist, t_gamma,
                        head.hip_wigner_powers, head.hip_wigner_coefficients,
                        msg_cutoff, 0, 6.0, 0.8, False,
                    )
                    del t_vec, t_gamma
                acc[a0:a1] = blk_fn(xn, t_dist, t_ei, numbers, t_wc, t_ptr, a1 - a0)
                del t_ei, t_ptr, t_dist, t_wc
            x = acc + x_res
            x = x + blk.atom_wise(blk.norm_2(x))
        x = head.norm(x)
        del dist_all, wc_all, acc
    return x


def fast_readout_blocks_chunk(head, x, pos, numbers, edges, gamma=None, *, cutoff=None, envelope_mode=None):
    """Accelerated drop-in for readout on a chunk of edges (chunked 20A & all-pairs)."""
    edges_c = edges.contiguous()
    vec = pos[edges_c[0]] - pos[edges_c[1]]
    dist = vec.norm(dim=-1)
    e = edges_c.shape[1]
    if gamma is None:
        gamma = torch.rand(e, device=pos.device, dtype=torch.float32) * (2.0 * torch.pi)
    if cutoff is None and envelope_mode is None:
        ro_fn = head._fast_ro_compiled_small if (head._fast_is_fast or e < 4096) else head._fast_ro_compiled_large
        return ro_fn(x, dist, vec, edges_c, numbers, gamma)
    eff_cut = float(head.cutoff_hessian if cutoff is None else cutoff)
    mode_str = getattr(head, "readout_radial_mode", "inverse_distance") if envelope_mode is None else envelope_mode
    env_mode = _ENVELOPE_MODE_IDS[mode_str]
    ro_scale = float(getattr(head, "readout_envelope_scale", 6.0))
    ro_taper = float(getattr(head, "readout_taper_fraction", 0.8))
    ro_trunc = env_mode == 1 and eff_cut < 100.0
    wc = rotations_compact(
        vec, dist, gamma, head.hip_wigner_powers, head.hip_wigner_coefficients,
        eff_cut, env_mode, ro_scale, ro_taper, ro_trunc,
    )
    ro_w_fn = head._fast_ro_wigner_compiled_small if (head._fast_is_fast or e < 4096) else head._fast_ro_wigner_compiled_large
    return ro_w_fn(x, dist, edges_c, numbers, wc)


def optimize_hessian_head(
    head,
    *,
    precision: str = "fast",
    tile_edges_msg: int | None = None,
    tile_edges_ro: int | None = None,
    compile_mode: str = "default",
):
    """Prepare a frozen eval Hessian_Head with fused Triton/CUDA kernels and cached weights."""
    from fairchem.core.frozen_hip.wigner import enable_fused_wigner

    fast = precision == "fast"
    enable_fused_wigner(head, enabled=True)

    backbone = head.backbone
    src_w = backbone.source_embedding.weight
    tgt_w = backbone.target_embedding.weight
    num_rbf = int(backbone.num_distance_basis)

    msg_basis = head.distance_expansion_message or head.distance_expansion_hessian
    msg_rbf_offset = msg_basis.offset.to(device=src_w.device, dtype=torch.float32).contiguous()
    msg_rbf_coeff = float(msg_basis.coeff)
    msg_cutoff = float(head.message_cutoff_hessian or head.cutoff_hessian)

    ro_basis = head.distance_expansion_hessian
    _copy_or_reg(head, "_ro_rbf_offset", ro_basis.offset.to(device=src_w.device, dtype=torch.float32).contiguous())
    head._ro_rbf_coeff = float(ro_basis.coeff)
    head._ro_is_invr = hasattr(ro_basis, "sigma")
    head._ro_invr_sigma = float(getattr(ro_basis, "sigma", 1.0))

    r_lin = _refresh_fast_linear if fast else _refresh_strict_linear
    r_cpx = _refresh_fast_complex if fast else _refresh_strict_complex

    for ew in [blk.edge_wise for blk in head.blocks] + [head.edge_readout]:
        w_dt, b0, s_t, t_t, ln_w, ln_b, ln_eps = precompute_radial_l0_tables(
            ew.so2_conv_1.rad_func, src_w, tgt_w, num_rbf
        )
        for nm, val in (("_l0_w_dist_t", w_dt), ("_l0_b0", b0), ("_l0_s_tbl", s_t), ("_l0_t_tbl", t_t), ("_l0_ln_w", ln_w), ("_l0_ln_b", ln_b)):
            _copy_or_reg(ew, nm, val)
        ew._l0_ln_eps = ln_eps

        r_lin(ew.so2_conv_1.rad_func.net[3])
        r_lin(ew.so2_conv_1.rad_func.net[6])
        r_lin(ew.so2_conv_1.fc_m0)
        for m_conv in ew.so2_conv_1.so2_m_conv:
            r_cpx(m_conv)
        if ew is not head.edge_readout:
            r_lin(ew.so2_conv_2.fc_m0)
            for m_conv in ew.so2_conv_2.so2_m_conv:
                r_cpx(m_conv)

    w0, b0, w1, w2, proj_bias, basis_flat = precompute_projected_readout_weights(head)
    _copy_or_reg(head, "_ro_w0", w0)
    _copy_or_reg(head, "_ro_b0", b0)
    _copy_or_reg(head, "_ro_w1", w1)
    _copy_or_reg(head, "_ro_w2", w2)
    _copy_or_reg(head, "_ro_basis_flat", basis_flat)
    head._ro_proj_bias = proj_bias
    head._ro_bias_diag = float(proj_bias * float(basis_flat[0, 0].item()))

    head._fast_tile_msg = int(tile_edges_msg or 196608)
    head._fast_tile_ro = int(tile_edges_ro or 196608)
    head._fast_is_fast = fast

    def _make_msg_all(use_presplit: bool):
        def _msg_all(x, dist, vec, ei, numbers, ptr, gamma):
            wc = rotations_compact(
                vec, dist, gamma, head.hip_wigner_powers, head.hip_wigner_coefficients,
                msg_cutoff, 0, 6.0, 0.8, False,
            )
            n = x.shape[0]
            for blk in head.blocks:
                x_res = x
                xn = blk.norm_1(x)
                part = _head_msg_edge_chunk(
                    blk.edge_wise, xn, dist, ei, numbers, wc, ptr,
                    msg_rbf_offset, msg_rbf_coeff, n,
                    fast=fast, use_presplit=use_presplit,
                )
                x = part + x_res
                x = x + blk.atom_wise(blk.norm_2(x))
            return head.norm(x)

        return _msg_all

    ro_cutoff = float(head.cutoff_hessian)
    ro_env_mode = _ENVELOPE_MODE_IDS[getattr(head, "readout_radial_mode", "inverse_distance")]
    ro_scale = float(getattr(head, "readout_envelope_scale", 6.0))
    ro_taper = float(getattr(head, "readout_taper_fraction", 0.8))
    ro_trunc = ro_env_mode == 1 and ro_cutoff < 100.0

    def _make_ro_full(use_presplit: bool):
        def _ro_full(x, dist, vec, ei, numbers, gamma):
            wc = rotations_compact(
                vec, dist, gamma, head.hip_wigner_powers, head.hip_wigner_coefficients,
                ro_cutoff, ro_env_mode, ro_scale, ro_taper, ro_trunc,
            )
            return _head_readout_edge_chunk(
                head, x, dist, ei, numbers, wc, fast=fast, use_presplit=use_presplit
            )

        return _ro_full

    def _make_ro_wigner(use_presplit: bool):
        def _ro_wigner(x, dist, ei, numbers, wc):
            return _head_readout_edge_chunk(
                head, x, dist, ei, numbers, wc, fast=fast, use_presplit=use_presplit
            )

        return _ro_wigner

    blk_fns = []
    for blk in head.blocks:
        ew = blk.edge_wise

        def _make_blk(ew_mod):
            def _fn(xn, d, e_idx, nums, wc, ptr, n_out):
                return _head_msg_edge_chunk(
                    ew_mod, xn, d, e_idx, nums, wc, ptr,
                    msg_rbf_offset, msg_rbf_coeff, n_out,
                    fast=fast, use_presplit=not fast,
                )

            return _fn

        fn = _make_blk(ew)
        if compile_mode:
            fn = torch.compile(fn, dynamic=True, mode=compile_mode)
        blk_fns.append(fn)

    def _maybe_compile(fn):
        return torch.compile(fn, dynamic=True, mode=compile_mode) if compile_mode else fn

    msg_small = _maybe_compile(_make_msg_all(False))
    head._fast_msg_all_compiled_small = msg_small
    head._fast_msg_all_compiled_large = msg_small if fast else _maybe_compile(_make_msg_all(True))
    head._fast_msg_blk_compiled = blk_fns

    ro_small = _maybe_compile(_make_ro_full(False))
    head._fast_ro_compiled_small = ro_small
    head._fast_ro_compiled_large = ro_small if fast else _maybe_compile(_make_ro_full(True))

    ro_w_small = _maybe_compile(_make_ro_wigner(False))
    head._fast_ro_wigner_compiled_small = ro_w_small
    head._fast_ro_wigner_compiled_large = ro_w_small if fast else _maybe_compile(_make_ro_wigner(True))

    head.fast_inference = True

    if not hasattr(head, "_orig_dense_forward"):
        head._orig_dense_forward = head.forward

    def _dispatched_forward(self, data, emb):
        if (
            not self.training
            and not torch.is_grad_enabled()
            and getattr(self, "fast_inference", False)
            and getattr(self, "structural_asr", False)
            and getattr(self, "projected_readout", False)
            and not hasattr(data, "hip_pair_targets")
            and not hasattr(self, "hip_mole_router")
            and data.pos.is_cuda
        ):
            return fast_head_forward(self, data, emb)
        return self._orig_dense_forward(data, emb)

    head.forward = MethodType(_dispatched_forward, head)
    return head
