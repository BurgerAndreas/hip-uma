"""Accumulate complete-graph radial input gradients without atomic writes."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

from fairchem.core.frozen_hip.radial import (
    _UNUSED_MODAL_STRIDES,
    _load_modal_gradient,
    _radial_row,
)
from fairchem.core.frozen_hip.scatter import _bounds, _m_order


@triton.jit
def _node_gradient(
    W,
    EDGES,
    R,
    G,
    PTR,
    OUT,
    C: tl.constexpr,
    BC: tl.constexpr,
    BE: tl.constexpr,
    G1,
    G2,
    SPLIT: tl.constexpr,
    REV,
    HAS_REV: tl.constexpr,
    S0_EDGE,
    S0_MODE,
    S0_CHANNEL,
    S1_EDGE,
    S1_MODE,
    S1_CHANNEL,
    S2_EDGE,
    S2_MODE,
    S2_CHANNEL,
):
    strides = (
        S0_EDGE,
        S0_MODE,
        S0_CHANNEL,
        S1_EDGE,
        S1_MODE,
        S1_CHANNEL,
        S2_EDGE,
        S2_MODE,
        S2_CHANNEL,
    )
    degree = tl.program_id(0) % 3
    if degree == 0:
        _node_gradient_degree(
            W,
            EDGES,
            R,
            G,
            PTR,
            OUT,
            G1,
            G2,
            REV,
            strides,
            C,
            BC,
            BE,
            SPLIT,
            HAS_REV,
            0,
            1,
        )
    elif degree == 1:
        _node_gradient_degree(
            W,
            EDGES,
            R,
            G,
            PTR,
            OUT,
            G1,
            G2,
            REV,
            strides,
            C,
            BC,
            BE,
            SPLIT,
            HAS_REV,
            1,
            3,
        )
    else:
        _node_gradient_degree(
            W,
            EDGES,
            R,
            G,
            PTR,
            OUT,
            G1,
            G2,
            REV,
            strides,
            C,
            BC,
            BE,
            SPLIT,
            HAS_REV,
            4,
            5,
        )


@triton.jit
def _node_gradient_degree(
    W,
    EDGES,
    R,
    G,
    PTR,
    OUT,
    G1,
    G2,
    REV,
    strides,
    C: tl.constexpr,
    BC: tl.constexpr,
    BE: tl.constexpr,
    SPLIT: tl.constexpr,
    HAS_REV: tl.constexpr,
    START: tl.constexpr,
    WIDTH: tl.constexpr,
):
    atom = tl.program_id(0) // 3
    channel = tl.program_id(1) * BC + tl.arange(0, BC)
    rows = tl.arange(0, BE)
    edge = tl.load(PTR + atom)
    end = tl.load(PTR + atom + 1)
    first = tl.load(EDGES + edge, edge < end, atom).to(tl.int32)
    molecule_start = tl.minimum(first, atom)
    local_atom = atom - molecule_start
    totals = ()
    for _ in tl.static_range(WIDTH):
        totals += (tl.zeros((BE, BC), tl.float32),)
    while edge < end:
        incoming = (edge + rows).to(tl.int64)
        active = incoming < end
        source = tl.load(EDGES + incoming, active, atom).to(tl.int32)
        # Target-major complete graphs contain each reciprocal edge. Recover its
        # address directly, rather than constructing an edge-sized inverse map.
        # A graph with skipped pairs has no closed form: read the address.
        if HAS_REV:
            reverse = tl.load(REV + incoming, active, 0).to(tl.int64)
        else:
            reverse = (tl.load(PTR + source) + local_atom - (atom > source)).to(
                tl.int64
            )
        mask = active[:, None] & (channel[None, :] < C)
        incoming_values = ()
        reverse_values = ()
        for row in tl.static_range(START, START + WIDTH):
            m = _m_order(row)
            radial_row = _radial_row(m)
            ri = tl.load(
                R
                + (incoming[:, None] * 6 + radial_row) * (2 * C)
                + C
                + channel[None, :],
                mask,
                0,
            ).to(tl.float32)
            gi = _load_modal_gradient(
                G,
                G1,
                G2,
                incoming[:, None],
                m,
                C + channel[None, :],
                mask,
                C,
                SPLIT,
                strides,
            ).to(tl.float32)
            rr = tl.load(
                R + (reverse[:, None] * 6 + radial_row) * (2 * C) + channel[None, :],
                mask,
                0,
            ).to(tl.float32)
            gr = _load_modal_gradient(
                G,
                G1,
                G2,
                reverse[:, None],
                m,
                channel[None, :],
                mask,
                C,
                SPLIT,
                strides,
            ).to(tl.float32)
            incoming_values += (ri * gi,)
            reverse_values += (rr * gr,)
        next_totals = ()
        for r in tl.static_range(WIDTH):
            coefficient = START + r
            value = tl.zeros((BE, BC), tl.float32)
            for j in tl.static_range(WIDTH):
                row = START + j
                wi = tl.load(W + incoming * 81 + row * 9 + coefficient, active, 0)
                wr = tl.load(W + reverse * 81 + row * 9 + coefficient, active, 0)
                value += (
                    wi[:, None] * incoming_values[j] + wr[:, None] * reverse_values[j]
                )
            next_totals += (totals[r] + value,)
        totals = next_totals
        edge += BE
    for r in tl.static_range(WIDTH):
        tl.store(
            OUT + (atom * 9 + START + r) * C + channel,
            tl.sum(totals[r], axis=0),
            channel < C,
        )


@triton_op("fairchem::hip_radial_target_offsets", mutates_args={})
def radial_target_offsets(
    edges: torch.Tensor, nodes: int, offset: int = 0
) -> torch.Tensor:
    ptr = torch.empty(nodes + 1, device=edges.device, dtype=torch.int32)
    wrap_triton(_bounds)[(triton.cdiv(nodes + 1, 32),)](
        edges, ptr, edges.shape[1], nodes, offset, 32, num_warps=1
    )
    return ptr


def reciprocal_indices(edges, nodes):
    source, target = edges[0].long(), edges[1].long()
    reverse = torch.searchsorted(target * nodes + source, source * nodes + target)
    return reverse.clamp_(max=max(edges.shape[1] - 1, 0)).int()


@triton_op("fairchem::hip_segmented_radial_dx", mutates_args={})
def segmented_radial_dx(
    w: torch.Tensor,
    edges: torch.Tensor,
    radial: torch.Tensor,
    gradient: torch.Tensor,
    nodes: int,
    channel_tile: int = 32,
    edge_tile: int = 16,
    gradient1: torch.Tensor | None = None,
    gradient2: torch.Tensor | None = None,
    subset: bool = False,
    ptr: torch.Tensor | None = None,
    reverse: torch.Tensor | None = None,
) -> torch.Tensor:
    """Require target-major graphs that contain each reciprocal edge.

    Complete graphs with contiguous molecule atoms use a closed form for the
    reciprocal edge. With subset=True the graph may skip pairs (a symmetric
    distance cut-off), and the reciprocal addresses come from a sorted search.
    Radial coefficients and incoming gradients may use FP16. All products,
    reductions, and returned node gradients use FP32.
    """
    if (gradient1 is None) != (gradient2 is None):
        raise ValueError("Both additional angular gradient groups are required")
    c = radial.shape[-1] // 12
    if ptr is None:
        ptr = radial_target_offsets(edges, nodes)
    if subset and reverse is None:
        reverse = reciprocal_indices(edges, nodes)
    strides = (
        (*gradient.stride(), *gradient1.stride(), *gradient2.stride())
        if gradient1 is not None
        else _UNUSED_MODAL_STRIDES
    )
    out = torch.empty((nodes, 9, c), device=radial.device, dtype=torch.float32)
    wrap_triton(_node_gradient)[(nodes * 3, triton.cdiv(c, channel_tile))](
        w,
        edges,
        radial,
        gradient,
        ptr,
        out,
        c,
        channel_tile,
        edge_tile,
        gradient if gradient1 is None else gradient1,
        gradient if gradient2 is None else gradient2,
        gradient1 is not None,
        ptr if reverse is None else reverse,
        reverse is not None,
        *strides,
        num_warps=4,
    )
    return out
