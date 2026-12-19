"""Optimized frozen inference path for merged eSCNMDBackbone (both fast FP16 and strict FP32)."""

from __future__ import annotations

import itertools
from types import MethodType

import torch
import triton
from torch.nn import functional as F

from fairchem.core.frozen_hip.fp32_exact import (
    fp32_exact_linear_op,
    fp32_exact_presplit_linear_op,
    split_tf32_tensor,
)
from fairchem.core.frozen_hip.head_kernels import (
    atom_aligned_tile_ranges,
    fast_split_radial_fp16,
    fast_split_radial_fp32,
    fast_split_radial_presplit,
    fused_bias_ln_silu_presplit,
    fused_edge_degree_scatter_compact,
    fused_gate_act_from_sc_fp16,
    fused_gate_act_from_sc_fp32,
    fused_gate_act_from_sc_presplit,
    fused_rbf_species_l0,
    fused_rbf_species_l0_presplit,
    precompute_radial_l0_tables,
    rotations_compact,
    segment_rotate_compact,
)
from fairchem.core.frozen_hip.radial_segmented import radial_target_offsets


def _copy_or_reg(mod: torch.nn.Module, name: str, tensor: torch.Tensor) -> None:
    if name in mod._buffers and mod._buffers[name] is not None and mod._buffers[name].shape == tensor.shape:
        mod._buffers[name].copy_(tensor)
    else:
        mod.register_buffer(name, tensor, persistent=False)


def _refresh_fast_linear(mod: torch.nn.Linear) -> None:
    w = mod.weight.detach().float()
    _copy_or_reg(mod, "_fast_w_fp16", w.half().contiguous())
    if mod.bias is not None:
        _copy_or_reg(mod, "_fast_b_fp16", mod.bias.detach().half().contiguous())
    else:
        mod._fast_b_fp16 = None


def _refresh_fast_complex(so2_m) -> None:
    w = so2_m.fc.weight.detach().float()
    w1, w2 = w.split(so2_m.out_channels_half, dim=0)
    w_blk = torch.cat(
        (torch.cat((w1, -w2), dim=1), torch.cat((w2, w1), dim=1)), dim=0
    ).contiguous()
    _copy_or_reg(so2_m, "_fast_w_fp16", w_blk.half().contiguous())


def _refresh_strict_linear(mod: torch.nn.Linear) -> None:
    w_hi, w_lo = split_tf32_tensor(mod.weight.detach().float())
    _copy_or_reg(mod, "_s_w_hi", w_hi)
    _copy_or_reg(mod, "_s_w_lo", w_lo)


def _refresh_strict_complex(so2_m) -> None:
    w = so2_m.fc.weight.detach().float()
    w1, w2 = w.split(so2_m.out_channels_half, dim=0)
    w_blk = torch.cat(
        (torch.cat((w1, -w2), dim=1), torch.cat((w2, w1), dim=1)), dim=0
    ).contiguous()
    w_hi, w_lo = split_tf32_tensor(w_blk)
    _copy_or_reg(so2_m, "_s_w_blk", w_blk)
    _copy_or_reg(so2_m, "_s_w_hi", w_hi)
    _copy_or_reg(so2_m, "_s_w_lo", w_lo)


def _init_backbone_wigner_tables(backbone) -> None:
    if hasattr(backbone, "hip_wigner_coefficients"):
        return
    c = (
        backbone.wigner_data.custom_kernels.C_l2.detach()
        .cpu()
        .double()
        .reshape(25, 4, 4, 4, 4)
    )
    terms = list(itertools.combinations_with_replacement(range(4), 4))
    powers = [tuple(t.count(k) for k in range(4)) for t in terms]
    lookup = {p: i for i, p in enumerate(powers)}
    coefficients = torch.zeros(35, 25, dtype=torch.float64)
    for indices in itertools.product(range(4), repeat=4):
        power = tuple(indices.count(k) for k in range(4))
        coefficients[lookup[power]] += c[(slice(None), *indices)]
    device = backbone.sphere_embedding.weight.device
    backbone.register_buffer(
        "hip_wigner_powers",
        torch.tensor(powers, dtype=torch.int32, device=device),
        persistent=False,
    )
    backbone.register_buffer(
        "hip_wigner_coefficients",
        coefficients.float().to(device),
        persistent=False,
    )


def _strict_mm(x: torch.Tensor, mod, *, is_complex: bool = False, use_3xtf32: bool = True) -> torch.Tensor:
    w = mod._s_w_blk if is_complex else mod.weight
    b = None if is_complex else mod.bias
    if use_3xtf32 and w.shape[0] >= 128 and w.shape[1] >= 128:
        return fp32_exact_linear_op(x, mod._s_w_hi, mod._s_w_lo, b)
    return F.linear(x, w, b)


def _run_radial_tail(rad_func, h0: torch.Tensor, *, fast: bool, use_3xtf32: bool = True) -> torch.Tensor:
    """Run layers 3..6 of RadialMLP (Linear -> LN -> SiLU -> Linear)."""
    l1 = rad_func.net[3]
    ln2 = rad_func.net[4]
    l2 = rad_func.net[6]
    if fast:
        # h0 is already FP16 from fused_rbf_species_l0(out_fp16=True)!
        h = F.linear(h0, l1._fast_w_fp16, l1._fast_b_fp16).float()
        h = F.silu(F.layer_norm(h, ln2.normalized_shape, ln2.weight, ln2.bias, ln2.eps))
        return F.linear(h.half(), l2._fast_w_fp16, l2._fast_b_fp16)
    h = _strict_mm(h0, l1, use_3xtf32=use_3xtf32)
    h = F.silu(F.layer_norm(h, ln2.normalized_shape, ln2.weight, ln2.bias, ln2.eps))
    return _strict_mm(h, l2, use_3xtf32=use_3xtf32)


def _run_radial_tail_presplit(rad_func, h0_hi: torch.Tensor, h0_lo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Zero-bias-kernel strict FP32 radial tail: l1 -> fused(bias+LN+SiLU+presplit) -> l2 (bias deferred!)."""
    l1 = rad_func.net[3]
    ln2 = rad_func.net[4]
    l2 = rad_func.net[6]
    h = fp32_exact_presplit_linear_op(h0_hi, h0_lo, l1._s_w_hi, l1._s_w_lo, None)
    hh, hl = fused_bias_ln_silu_presplit(h, l1.bias, ln2.weight, ln2.bias, float(ln2.eps))
    r = fp32_exact_presplit_linear_op(hh, hl, l2._s_w_hi, l2._s_w_lo, None)
    return r, l2.bias


def _run_so2_block_edge_chunk(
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
    """Single compiled edge-chunk pass writing directly to n_out_atoms target atoms."""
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


def _fast_backbone_graph(bb, data_dict):
    """Fast nonperiodic radius graph returning (ei, dist, vec, ptr) target-sorted."""
    pos = data_dict["pos"]
    sizes = getattr(data_dict, "hip_sizes", None)
    if sizes is None:
        sizes = data_dict["natoms"].tolist()
    max_n = max(sizes)
    atoms = pos.shape[0]

    if pos.is_cuda and max_n <= 1024 and not bb.always_use_pbc:
        from fairchem.core.frozen_hip.radius import _select_neighbors, _write_neighbors

        batch = len(sizes)
        width = triton.next_power_of_2(max_n)
        ap = getattr(data_dict, "hip_atom_ptr", None)
        if ap is None:
            ap = torch.tensor([0, *sizes], device=pos.device).cumsum(0)
        mask = torch.empty((atoms, width), device=pos.device, dtype=torch.uint8)
        counts = torch.empty(atoms, device=pos.device, dtype=torch.int64)
        _select_neighbors[(atoms,)](
            pos, ap, mask, counts, batch, bb.cutoff, bb.max_neighbors, width, (batch + 1).bit_length(),
            enable_fp_fusion=False,
        )
        ptr64 = torch.empty(atoms + 1, device=pos.device, dtype=torch.int64)
        ptr64[0] = 0
        torch.cumsum(counts, dim=0, out=ptr64[1:])
        edges = int(ptr64[-1].item())
        if edges == 0:
            ei = pos.new_zeros((2, 1), dtype=torch.int64)
            vec = pos.new_ones((1, 3)) + bb.cutoff
            dist = vec.norm(dim=-1)
            ptr = radial_target_offsets(ei, atoms)
            return ei, dist, vec, ptr
        ei = torch.empty((2, edges), device=pos.device, dtype=torch.int64)
        vec = pos.new_empty((edges, 3))
        dist = pos.new_empty(edges)
        offsets = pos.new_empty((edges, 3))
        _write_neighbors[(atoms,)](
            pos, ap, mask, ptr64, ei, vec, dist, offsets, edges, batch, width, (batch + 1).bit_length(),
            enable_fp_fusion=False,
        )
        return ei, dist, vec, ptr64.to(torch.int32)

    if pos.is_cuda and len(sizes) == 1 and max_n > 1024 and not bb.always_use_pbc:
        from fairchem.core.frozen_hip.chunked import _pair_list_cell

        ei = _pair_list_cell(pos, float(bb.cutoff))
        if ei.shape[1] == 0:
            ei = pos.new_zeros((2, 1), dtype=torch.int64)
            vec = pos.new_ones((1, 3)) + bb.cutoff
            dist = vec.norm(dim=-1)
        else:
            vec = pos[ei[0]] - pos[ei[1]]
            dist = vec.norm(dim=-1)
        ptr = radial_target_offsets(ei, atoms)
        return ei, dist, vec, ptr

    g = bb._generate_graph(data_dict)
    ei = g["edge_index"]
    order = torch.argsort(ei[1], stable=True)
    ei = ei[:, order]
    dist = g["edge_distance"][order]
    vec = g["edge_distance_vec"][order]
    ptr = radial_target_offsets(ei, atoms)
    return ei, dist, vec, ptr


def _make_compiled_backbone_step(bb, *, fast: bool, use_presplit: bool = False):
    rbf_offset = bb.distance_expansion.offset
    rbf_coeff = float(bb.distance_expansion.coeff)
    cutoff = float(bb.cutoff)
    rescale = float(bb.edge_degree_embedding.rescale_factor)

    def _body_single(
        numbers: torch.Tensor,
        batch_idx: torch.Tensor,
        charge: torch.Tensor,
        spin: torch.Tensor,
        natoms: torch.Tensor,
        csd_mixed_emb: torch.Tensor,
        ei: torch.Tensor,
        dist: torch.Tensor,
        vec: torch.Tensor,
        ptr: torch.Tensor,
        gamma: torch.Tensor,
    ) -> torch.Tensor:
        wc = rotations_compact(
            vec,
            dist,
            gamma,
            bb.hip_wigner_powers,
            bb.hip_wigner_coefficients,
            cutoff,
            0,
            6.0,
            0.8,
            False,
        )
        n = numbers.shape[0]
        x = torch.zeros((n, 9, bb.sphere_channels), device=numbers.device, dtype=torch.float32)
        sys_emb = csd_mixed_emb[batch_idx]
        x[:, 0, :] = bb.sphere_embedding(numbers) + sys_emb

        ed = bb.edge_degree_embedding
        h_ed = fused_rbf_species_l0(
            dist, ei, numbers, rbf_offset,
            ed._l0_w_dist_t, ed._l0_b0, ed._l0_s_tbl, ed._l0_t_tbl, ed._l0_ln_w, ed._l0_ln_b,
            rbf_coeff, False, 1.0, ed._l0_ln_eps, fast, not fast,
        )
        r_ed = _run_radial_tail(ed.rad_func, h_ed, fast=fast, use_3xtf32=use_presplit)
        x = fused_edge_degree_scatter_compact(x, r_ed, wc, ptr, rescale)

        for blk in bb.blocks:
            x_res = x
            xn = blk.norm_1(x)
            xn[:, 0, :] = xn[:, 0, :] + sys_emb
            x_msg = _run_so2_block_edge_chunk(
                blk.edge_wise, xn, dist, ei, numbers, wc, ptr, rbf_offset, rbf_coeff, n,
                fast=fast, use_presplit=use_presplit,
            )
            x = x_msg + x_res
            x = x + blk.atom_wise(blk.norm_2(x))
            x = bb.balance_channels(x, charge, spin, natoms, batch_idx)
        return bb.norm(x)

    def _edge_deg_slice(x_slice, numbers, ei, dist, wc, ptr_slice):
        ed = bb.edge_degree_embedding
        h_ed = fused_rbf_species_l0(
            dist, ei, numbers, rbf_offset,
            ed._l0_w_dist_t, ed._l0_b0, ed._l0_s_tbl, ed._l0_t_tbl, ed._l0_ln_w, ed._l0_ln_b,
            rbf_coeff, False, 1.0, ed._l0_ln_eps, fast, not fast,
        )
        r_ed = _run_radial_tail(ed.rad_func, h_ed, fast=fast, use_3xtf32=use_presplit)
        return fused_edge_degree_scatter_compact(x_slice, r_ed, wc, ptr_slice, rescale)

    return _body_single, _edge_deg_slice


def _fast_backbone_forward(self, data_dict):
    with torch.autocast("cuda", enabled=False):
        data_dict["atomic_numbers"] = data_dict["atomic_numbers"].long()
        data_dict["atomic_numbers_full"] = data_dict["atomic_numbers"]
        data_dict["batch_full"] = data_dict["batch"]
        numbers = data_dict["atomic_numbers"]
        batch_idx = data_dict["batch"]
        charge = data_dict["charge"]
        spin = data_dict["spin"]
        natoms = data_dict["natoms"]
        csd_mixed_emb = self.csd_embedding(
            charge=charge,
            spin=spin,
            dataset=data_dict.get("dataset", default=None),
        )
        ei, dist, vec, ptr = _fast_backbone_graph(self, data_dict)
        e_total = ei.shape[1]
        tile = self._fast_bb_chunk_edges

        if e_total <= tile:
            gamma = torch.rand(e_total, device=vec.device, dtype=torch.float32) * (2.0 * torch.pi)
            if self._fast_bb_is_fast or e_total < 4096:
                body = self._fast_bb_body_compiled_small
            else:
                body = self._fast_bb_body_compiled_large
            x = body(
                numbers, batch_idx, charge, spin, natoms, csd_mixed_emb, ei, dist, vec, ptr, gamma
            )
        else:
            n = numbers.shape[0]
            x = torch.zeros((n, 9, self.sphere_channels), device=numbers.device, dtype=torch.float32)
            sys_emb = csd_mixed_emb[batch_idx]
            x[:, 0, :] = self.sphere_embedding(numbers) + sys_emb
            gamma = torch.rand(e_total, device=vec.device, dtype=torch.float32) * (2.0 * torch.pi)
            cutoff = float(self.cutoff)

            tiles = atom_aligned_tile_ranges(ptr, n, e_total, tile)
            # Compact Wigner is 36 floats (144 B/edge): 6M edges = 864 MB!
            cache_wigner = e_total <= 6_000_000
            if cache_wigner:
                wc_all = rotations_compact(
                    vec, dist, gamma,
                    self.hip_wigner_powers, self.hip_wigner_coefficients,
                    cutoff, 0, 6.0, 0.8, False,
                )
            else:
                wc_all = None

            for a0, a1, e0, e1 in tiles:
                if e1 == e0:
                    continue
                t_ei = ei[:, e0:e1].contiguous()
                t_dist = dist[e0:e1]
                t_ptr = ptr[a0 : a1 + 1] - e0
                if cache_wigner:
                    t_wc = wc_all[e0:e1]
                else:
                    t_wc = rotations_compact(
                        vec[e0:e1], t_dist, gamma[e0:e1],
                        self.hip_wigner_powers, self.hip_wigner_coefficients,
                        cutoff, 0, 6.0, 0.8, False,
                    )
                x[a0:a1] = self._fast_bb_edeg_chunk(x[a0:a1], numbers, t_ei, t_dist, t_wc, t_ptr)

            acc = torch.empty_like(x)
            for i, blk in enumerate(self.blocks):
                x_res = x
                xn = blk.norm_1(x)
                xn[:, 0, :] = xn[:, 0, :] + sys_emb
                blk_fn = self._fast_bb_blk_compiled[i]
                for a0, a1, e0, e1 in tiles:
                    if e1 == e0:
                        acc[a0:a1].zero_()
                        continue
                    t_ei = ei[:, e0:e1].contiguous()
                    t_dist = dist[e0:e1]
                    t_ptr = ptr[a0 : a1 + 1] - e0
                    if cache_wigner:
                        t_wc = wc_all[e0:e1]
                    else:
                        t_wc = rotations_compact(
                            vec[e0:e1], t_dist, gamma[e0:e1],
                            self.hip_wigner_powers, self.hip_wigner_coefficients,
                            cutoff, 0, 6.0, 0.8, False,
                        )
                    acc[a0:a1] = blk_fn(xn, t_dist, t_ei, numbers, t_wc, t_ptr, a1 - a0)
                x = acc + x_res
                x = x + blk.atom_wise(blk.norm_2(x))
                x = self.balance_channels(x, charge, spin, natoms, batch_idx)
            x = self.norm(x)

        return {"node_embedding": x, "batch": batch_idx}


def refresh_backbone_caches(backbone, *, precision: str = "fast") -> None:
    """Update cached fused tables / quantized weights in-place (zero torch.compile recompiles!)."""
    fast = precision == "fast"
    src_w = backbone.source_embedding.weight
    tgt_w = backbone.target_embedding.weight
    num_rbf = int(backbone.num_distance_basis)

    ed = backbone.edge_degree_embedding
    w_dt, b0, s_t, t_t, ln_w, ln_b, ln_eps = precompute_radial_l0_tables(ed.rad_func, src_w, tgt_w, num_rbf)
    for nm, val in (("_l0_w_dist_t", w_dt), ("_l0_b0", b0), ("_l0_s_tbl", s_t), ("_l0_t_tbl", t_t), ("_l0_ln_w", ln_w), ("_l0_ln_b", ln_b)):
        _copy_or_reg(ed, nm, val)
    ed._l0_ln_eps = ln_eps
    r_lin = _refresh_fast_linear if fast else _refresh_strict_linear
    r_cpx = _refresh_fast_complex if fast else _refresh_strict_complex
    r_lin(ed.rad_func.net[3])
    r_lin(ed.rad_func.net[6])

    for blk in backbone.blocks:
        ew = blk.edge_wise
        w_dt, b0, s_t, t_t, ln_w, ln_b, ln_eps = precompute_radial_l0_tables(ew.so2_conv_1.rad_func, src_w, tgt_w, num_rbf)
        for nm, val in (("_l0_w_dist_t", w_dt), ("_l0_b0", b0), ("_l0_s_tbl", s_t), ("_l0_t_tbl", t_t), ("_l0_ln_w", ln_w), ("_l0_ln_b", ln_b)):
            _copy_or_reg(ew, nm, val)
        ew._l0_ln_eps = ln_eps
        r_lin(ew.so2_conv_1.rad_func.net[3])
        r_lin(ew.so2_conv_1.rad_func.net[6])
        r_lin(ew.so2_conv_1.fc_m0)
        for m_conv in ew.so2_conv_1.so2_m_conv:
            r_cpx(m_conv)
        r_lin(ew.so2_conv_2.fc_m0)
        for m_conv in ew.so2_conv_2.so2_m_conv:
            r_cpx(m_conv)


def update_persistent_merged_backbone(persistent_bb, new_merged_bb, *, precision: str = "fast") -> None:
    """Copy newly merged MoLE weights into a persistent compiled backbone in-place."""
    with torch.no_grad():
        src_sd = new_merged_bb.state_dict()
        dst_sd = persistent_bb.state_dict()
        for k, v in src_sd.items():
            if k in dst_sd and dst_sd[k].shape == v.shape:
                dst_sd[k].copy_(v)
        for attr in ("_merged_composition", "_merged_charge", "_merged_spin", "_merged_dataset"):
            if hasattr(new_merged_bb, attr):
                setattr(persistent_bb, attr, getattr(new_merged_bb, attr))
    refresh_backbone_caches(persistent_bb, precision=precision)


def optimize_merged_backbone(
    backbone,
    *,
    precision: str = "fast",
    chunk_edges: int | None = None,
    compile_mode: str = "default",
):
    """Prepare a merged frozen eSCNMDBackbone for ultra-fast H100 inference."""
    fast = precision == "fast"
    _init_backbone_wigner_tables(backbone)
    refresh_backbone_caches(backbone, precision=precision)

    body_small, _ = _make_compiled_backbone_step(backbone, fast=fast, use_presplit=False)
    if fast:
        body_large = body_small
        _, edeg_fn = _make_compiled_backbone_step(backbone, fast=True, use_presplit=False)
    else:
        body_large, edeg_fn = _make_compiled_backbone_step(backbone, fast=False, use_presplit=True)

    rbf_offset = backbone.distance_expansion.offset
    rbf_coeff = float(backbone.distance_expansion.coeff)

    blk_fns = []
    for blk in backbone.blocks:
        ew = blk.edge_wise

        def _make_blk(ew_mod):
            def _fn(xn, d, e_idx, nums, wc, ptr, n_out):
                return _run_so2_block_edge_chunk(
                    ew_mod, xn, d, e_idx, nums, wc, ptr, rbf_offset, rbf_coeff, n_out,
                    fast=fast, use_presplit=not fast,
                )

            return _fn

        fn = _make_blk(ew)
        if compile_mode:
            fn = torch.compile(fn, dynamic=True, mode=compile_mode)
        blk_fns.append(fn)

    backbone._fast_bb_is_fast = fast
    backbone._fast_bb_chunk_edges = int(chunk_edges or 196608)
    c_small = torch.compile(body_small, dynamic=True, mode=compile_mode) if compile_mode else body_small
    backbone._fast_bb_body_compiled_small = c_small
    backbone._fast_bb_body_compiled_large = (
        c_small
        if fast
        else (torch.compile(body_large, dynamic=True, mode=compile_mode) if compile_mode else body_large)
    )
    backbone._fast_bb_edeg_chunk = (
        torch.compile(edeg_fn, dynamic=True, mode=compile_mode) if compile_mode else edeg_fn
    )
    backbone._fast_bb_blk_compiled = blk_fns
    backbone.forward = MethodType(_fast_backbone_forward, backbone)
    return backbone
