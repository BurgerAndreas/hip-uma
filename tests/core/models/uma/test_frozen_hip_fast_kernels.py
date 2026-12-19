"""Unit tests for fused Triton & exact-FP32 CUDA kernels in fairchem.core.frozen_hip."""

from __future__ import annotations

import itertools
import math

import pytest
import torch
from torch.nn import functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _make_wigner_tables(device):
    torch.manual_seed(0)
    terms = list(itertools.combinations_with_replacement(range(4), 4))
    powers = torch.tensor(
        [tuple(t.count(k) for k in range(4)) for t in terms],
        dtype=torch.int32,
        device=device,
    )
    coeff = torch.randn(35, 25, dtype=torch.float32, device=device) * 0.25
    return powers, coeff


@pytest.mark.parametrize("env_mode", [0, 1, 2])
def test_rotations_compact_matches_full_wigner(env_mode):
    from fairchem.core.frozen_hip.head_kernels import rotations_compact
    from fairchem.core.frozen_hip.wigner import rotations

    torch.manual_seed(13)
    e = 512
    vec = torch.randn(e, 3, device="cuda", dtype=torch.float32) * 8.0
    dist = vec.norm(dim=-1).clamp_min(0.4)
    gamma = torch.rand(e, device="cuda", dtype=torch.float32) * (2 * math.pi)
    powers, coeff = _make_wigner_tables(vec.device)

    w, winv = rotations(vec, dist, gamma, powers, coeff, 15.0, env_mode, 6.0, 0.8, env_mode == 1)
    wc = rotations_compact(vec, dist, gamma, powers, coeff, 15.0, env_mode, 6.0, 0.8, env_mode == 1)

    torch.testing.assert_close(wc[:, 0], winv[:, 0, 0], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(wc[:, 1:10].reshape(e, 3, 3), w[:, 1:4, 1:4], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(wc[:, 10:35].reshape(e, 5, 5), w[:, 4:9, 4:9], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("c", [128, 256])
def test_fast_split_radial_and_presplit_with_bias(c):
    from fairchem.core.frozen_hip.head_kernels import (
        fast_split_radial_fp16,
        fast_split_radial_fp32,
        fast_split_radial_presplit,
        rotations_compact,
    )
    from fairchem.core.frozen_hip.radial import _forward as _radial_fwd
    from fairchem.core.frozen_hip.wigner import rotations

    torch.manual_seed(17)
    n = 24
    x = torch.randn(n, 9, c, device="cuda", dtype=torch.float32)
    pos = torch.randn(n, 3, device="cuda", dtype=torch.float32) * 4.0
    src = torch.arange(n, device="cuda").repeat(n)
    tgt = torch.arange(n, device="cuda").repeat_interleave(n)
    keep = src != tgt
    edges = torch.stack((src[keep], tgt[keep]), dim=0)
    # Test non-contiguous edge slice regression explicitly
    edges_slice = edges[:, 10:210]
    e = edges_slice.shape[1]
    vec = pos[edges_slice[0]] - pos[edges_slice[1]]
    dist = vec.norm(dim=-1)
    gamma = torch.rand(e, device="cuda", dtype=torch.float32) * (2 * math.pi)
    powers, coeff = _make_wigner_tables(pos.device)

    w, _ = rotations(vec, dist, gamma, powers, coeff, 12.0)
    wc = rotations_compact(vec, dist, gamma, powers, coeff, 12.0)
    r_raw = torch.randn(e, 6 * 2 * c, device="cuda", dtype=torch.float32) * 0.2
    r_bias = torch.randn(6 * 2 * c, device="cuda", dtype=torch.float32) * 0.1
    r_full = r_raw + r_bias

    # Reference via original radial._forward
    ref0 = torch.empty((e, 3, 2 * c), device="cuda", dtype=torch.float32)
    ref1 = torch.empty((e, 4, 2 * c), device="cuda", dtype=torch.float32)
    ref2 = torch.empty((e, 2, 2 * c), device="cuda", dtype=torch.float32)
    _radial_fwd[(e, (2 * c) // 64)](
        x, w, edges_slice.contiguous(), r_full, ref0, e, c, 64, e,
        OUT1=ref1, OUT2=ref2, SPLIT=True, num_warps=2,
    )

    p0, p1, p2 = fast_split_radial_fp32(x, wc, edges_slice, r_full)
    torch.testing.assert_close(p0, ref0, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(p1, ref1, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(p2, ref2, rtol=1e-5, atol=1e-5)

    o0h, o0l, o1h, o1l, o2h, o2l = fast_split_radial_presplit(x, wc, edges_slice, r_raw, r_bias)
    torch.testing.assert_close(o0h + o0l, ref0, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(o1h + o1l, ref1, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(o2h + o2l, ref2, rtol=1e-5, atol=1e-5)

    q0, q1, q2 = fast_split_radial_fp16(x, wc, edges_slice, r_full.half())
    assert q0.dtype == torch.float16
    torch.testing.assert_close(q0.float(), ref0, rtol=5e-3, atol=5e-3)
    torch.testing.assert_close(q1.float(), ref1, rtol=5e-3, atol=5e-3)
    torch.testing.assert_close(q2.float(), ref2, rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("is_invr", [False, True])
def test_fused_rbf_species_l0_and_presplit(is_invr):
    from fairchem.core.frozen_hip.head_kernels import (
        fused_rbf_species_l0,
        fused_rbf_species_l0_presplit,
    )

    torch.manual_seed(23)
    n, e, c = 32, 300, 256
    dist = torch.rand(e, device="cuda", dtype=torch.float32) * 15.0 + 0.5
    edges = torch.randint(0, n, (2, e + 20), device="cuda", dtype=torch.int64)[:, 5 : 5 + e]
    numbers = torch.randint(1, 10, (n,), device="cuda", dtype=torch.int64)
    rbf_off = torch.linspace(0.0, 1.0 if is_invr else 12.0, 32, device="cuda", dtype=torch.float32)
    rbf_coeff = -2.5
    invr_sigma = 1.5
    w_dist_t = torch.randn(32, c, device="cuda", dtype=torch.float32) * 0.2
    b0 = torch.randn(c, device="cuda", dtype=torch.float32) * 0.1
    s_tbl = torch.randn(16, c, device="cuda", dtype=torch.float32) * 0.2
    t_tbl = torch.randn(16, c, device="cuda", dtype=torch.float32) * 0.2
    ln_w = torch.randn(c, device="cuda", dtype=torch.float32) + 1.0
    ln_b = torch.randn(c, device="cuda", dtype=torch.float32) * 0.1
    eps = 1e-5

    u = torch.rsqrt(dist * dist + invr_sigma * invr_sigma) if is_invr else dist
    rbf = torch.exp(rbf_coeff * (u[:, None] - rbf_off[None, :]).square())
    h_ref = rbf @ w_dist_t + b0 + s_tbl[numbers[edges[0]]] + t_tbl[numbers[edges[1]]]
    y_ref = F.silu(F.layer_norm(h_ref, (c,), ln_w, ln_b, eps))

    y_f32 = fused_rbf_species_l0(
        dist, edges, numbers, rbf_off, w_dist_t, b0, s_tbl, t_tbl, ln_w, ln_b,
        rbf_coeff, is_invr, invr_sigma, eps, False, False,
    )
    yh, yl = fused_rbf_species_l0_presplit(
        dist, edges, numbers, rbf_off, w_dist_t, b0, s_tbl, t_tbl, ln_w, ln_b,
        rbf_coeff, is_invr, invr_sigma, eps,
    )
    torch.testing.assert_close(y_f32, y_ref, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(yh + yl, y_ref, rtol=1e-4, atol=1e-5)


def test_fused_bias_ln_silu_and_gate_act_presplit():
    from fairchem.core.frozen_hip.head_kernels import (
        fused_bias_ln_silu_presplit,
        fused_gate_act_from_sc_presplit,
    )

    torch.manual_seed(29)
    e, c = 257, 256
    x = torch.randn(e, c, device="cuda", dtype=torch.float32)
    b = torch.randn(c, device="cuda", dtype=torch.float32)
    lw = torch.randn(c, device="cuda", dtype=torch.float32) + 1.0
    lb = torch.randn(c, device="cuda", dtype=torch.float32) * 0.1
    yh, yl = fused_bias_ln_silu_presplit(x, b, lw, lb, 1e-5)
    y_ref = F.silu(F.layer_norm(x + b, (c,), lw, lb, 1e-5))
    torch.testing.assert_close(yh + yl, y_ref, rtol=1e-5, atol=1e-5)

    sc = torch.randn(e, 5 * c, device="cuda", dtype=torch.float32)
    sc_b = torch.randn(5 * c, device="cuda", dtype=torch.float32)
    m1 = torch.randn(e, 2, 2, c, device="cuda", dtype=torch.float32)
    m2 = torch.randn(e, 2, 1, c, device="cuda", dtype=torch.float32)
    a0h, a0l, a1h, a1l, a2h, a2l = fused_gate_act_from_sc_presplit(sc, m1, m2, sc_b)

    sc_full = (sc + sc_b).reshape(e, 5, c)
    g0, g1 = torch.sigmoid(sc_full[:, 0]), torch.sigmoid(sc_full[:, 1])
    ref0 = torch.stack((F.silu(sc_full[:, 2]), sc_full[:, 3] * g0, sc_full[:, 4] * g1), dim=1)
    ref1 = torch.stack((m1[:, :, 0] * g0[:, None], m1[:, :, 1] * g1[:, None]), dim=2)
    ref2 = m2 * g1[:, None, None]
    torch.testing.assert_close(a0h + a0l, ref0, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(a1h + a1l, ref1, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(a2h + a2l, ref2, rtol=1e-5, atol=1e-5)


def test_segment_rotate_and_edge_degree_compact():
    from fairchem.core.frozen_hip.head_kernels import (
        fused_edge_degree_scatter,
        fused_edge_degree_scatter_compact,
        rotations_compact,
        segment_rotate_compact,
    )
    from fairchem.core.frozen_hip.radial_segmented import radial_target_offsets
    from fairchem.core.frozen_hip.wigner import rotations

    torch.manual_seed(31)
    n, c = 18, 128
    pos = torch.randn(n, 3, device="cuda", dtype=torch.float32) * 3.0
    src = torch.arange(n, device="cuda").repeat(n)
    tgt = torch.arange(n, device="cuda").repeat_interleave(n)
    keep = src != tgt
    edges = torch.stack((src[keep], tgt[keep]), dim=0)
    e = edges.shape[1]
    ptr = radial_target_offsets(edges, n)
    vec = pos[edges[0]] - pos[edges[1]]
    dist = vec.norm(dim=-1)
    gamma = torch.rand(e, device="cuda", dtype=torch.float32) * (2 * math.pi)
    powers, coeff = _make_wigner_tables(pos.device)

    _, winv = rotations(vec, dist, gamma, powers, coeff, 10.0)
    wc = rotations_compact(vec, dist, gamma, powers, coeff, 10.0)

    x0 = torch.randn(e, 3, c, device="cuda", dtype=torch.float32)
    x0_b = torch.randn(3 * c, device="cuda", dtype=torch.float32) * 0.2
    x1 = torch.randn(e, 2, 2, c, device="cuda", dtype=torch.float32)
    x2 = torch.randn(e, 2, 1, c, device="cuda", dtype=torch.float32)

    out_c = segment_rotate_compact(x0, x1, x2, wc, ptr, n, x0_b)

    # Dense M->L scatter reference
    x0_full = x0 + x0_b.reshape(1, 3, c)
    x1_f = x1.reshape(e, 4, c)
    x2_f = x2.reshape(e, 2, c)
    # L-order components: [m0_l0, im_l1, m0_l1, re_l1, im_l2, im_l2_m1, m0_l2, re_l2_m1, re_l2]
    l_in = torch.stack(
        (x0_full[:, 0], x1_f[:, 2], x0_full[:, 1], x1_f[:, 0], x2_f[:, 1], x1_f[:, 3], x0_full[:, 2], x1_f[:, 1], x2_f[:, 0]),
        dim=1,
    )
    rot = torch.bmm(winv, l_in)
    ref = torch.zeros((n, 9, c), device="cuda", dtype=torch.float32)
    ref.index_add_(0, edges[1], rot)
    torch.testing.assert_close(out_c, ref, rtol=1e-4, atol=1e-4)

    # Edge degree scatter compact vs original
    x_init = torch.randn(n, 9, c, device="cuda", dtype=torch.float32)
    rad = torch.randn(e, 3, c, device="cuda", dtype=torch.float32)
    ed_ref = fused_edge_degree_scatter(x_init, rad, winv, ptr, 5.0)
    ed_c = fused_edge_degree_scatter_compact(x_init, rad, wc, ptr, 5.0)
    torch.testing.assert_close(ed_c, ed_ref, rtol=1e-5, atol=1e-5)


def test_dual_cutoff_graph_and_dense_asr_bias_restoration():
    from fairchem.core.frozen_hip.head_kernels import (
        dual_cutoff_graph,
        finalize_dense_hessian_asr,
        init_dense_hessian_buffers,
        scatter_blocks_dense_asr,
    )

    torch.manual_seed(37)
    sizes = [12, 19, 8]
    n_tot = sum(sizes)
    pos = torch.randn(n_tot, 3, device="cuda", dtype=torch.float32) * 9.0
    ap = torch.tensor([0, *sizes], device="cuda", dtype=torch.int64).cumsum(0)
    ro_ei, ro_vec, ro_dist, ro_ptr, msg_ei, msg_vec, msg_dist, msg_ptr = dual_cutoff_graph(
        pos, ap, sizes, 14.0, 8.0
    )

    # Verify exact edge counts & target sorting against brute-force
    ref_ro, ref_msg = 0, 0
    for b_idx, n in enumerate(sizes):
        p = pos[ap[b_idx] : ap[b_idx + 1]]
        d = torch.cdist(p, p)
        eye = torch.eye(n, device="cuda", dtype=torch.bool)
        ref_ro += int(((d < 14.0) & ~eye).sum().item())
        ref_msg += int(((d < 8.0) & ~eye).sum().item())
    assert ro_ei.shape[1] == ref_ro
    assert msg_ei.shape[1] == ref_msg
    assert bool((ro_ei[1, 1:] >= ro_ei[1, :-1]).all().item())
    assert bool((msg_ei[1, 1:] >= msg_ei[1, :-1]).all().item())

    # Verify dense ASR + analytical bias restoration for skipped pairs
    class _DummyData:
        pass

    data = _DummyData()
    data.pos = pos
    data.natoms = torch.tensor(sizes, device="cuda", dtype=torch.int64)
    data.batch = torch.repeat_interleave(torch.arange(len(sizes), device="cuda"), data.natoms)
    data.hip_atom_ptr = ap

    bias_diag = 0.035
    e_ro = ro_ei.shape[1]
    e_all = sum(n * (n - 1) for n in sizes)
    assert e_ro < e_all
    blocks_ro = torch.randn(e_ro, 3, 3, device="cuda", dtype=torch.float32)
    blocks_ro[:, 0, 0] += bias_diag
    blocks_ro[:, 1, 1] += bias_diag
    blocks_ro[:, 2, 2] += bias_diag

    h, rs, ab, no, ho, na, sub_b, bd = init_dense_hessian_buffers(data, bias_diag, True)
    scatter_blocks_dense_asr(blocks_ro, ro_ei, ab, no, ho, na, h, rs, sub_b, bd)
    h = finalize_dense_hessian_asr(h, rs, ab, no, ho, na)

    # Check exact symmetry and exact bias_diag on skipped pairs
    off = 0
    for b_idx, n in enumerate(sizes):
        hb = h[off : off + 9 * n * n].reshape(3 * n, 3 * n)
        off += 9 * n * n
        torch.testing.assert_close(hb, hb.T, rtol=1e-6, atol=1e-6)
        # Check skipped pair (d >= 14.0) has exact 2*bias_diag*I_3
        p = pos[ap[b_idx] : ap[b_idx + 1]]
        d = torch.cdist(p, p)
        skipped = (d >= 14.0).nonzero(as_tuple=False)
        if skipped.numel() > 0:
            i, j = int(skipped[0, 0].item()), int(skipped[0, 1].item())
            expected_blk = torch.eye(3, device="cuda") * (2.0 * bias_diag)
            torch.testing.assert_close(hb[3 * i : 3 * i + 3, 3 * j : 3 * j + 3], expected_blk, rtol=1e-5, atol=1e-5)


def test_fp32_exact_linear_and_presplit_accuracy():
    from fairchem.core.frozen_hip.fp32_exact import (
        fp32_exact_linear_op,
        fp32_exact_presplit_linear_op,
        split_tf32_tensor,
    )

    prev_mm = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(41)
        m, k, n = 4096, 256, 256
        a = torch.randn(m, k, device="cuda", dtype=torch.float32)
        w = torch.randn(n, k, device="cuda", dtype=torch.float32)
        b = torch.randn(n, device="cuda", dtype=torch.float32)
        ref = F.linear(a, w, b)

        ah, al = split_tf32_tensor(a)
        wh, wl = split_tf32_tensor(w)
        out1 = fp32_exact_linear_op(a, wh, wl, b)
        out2 = fp32_exact_presplit_linear_op(ah, al, wh, wl, b)

        rel1 = float((out1 - ref).double().norm() / ref.double().norm())
        rel2 = float((out2 - ref).double().norm() / ref.double().norm())
        assert rel1 < 1e-5, f"fp32_exact_linear_op rel_err={rel1}"
        assert rel2 < 1e-5, f"fp32_exact_presplit_linear_op rel_err={rel2}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
