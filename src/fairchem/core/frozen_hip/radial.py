"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

Fuse frozen Wigner gathering with trainable radial message weights.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

from fairchem.core.frozen_hip.scatter import _m_order

_KERNEL_CONFIG = {"channel_tile": 64}
_UNUSED_MODAL_STRIDES = (0,) * 9


def configure_radial_tile(tile):
    """Select an FP32 channel tile without changing tensor layouts or weights."""
    if tile not in (64, 128, 256, 512):
        raise ValueError("Radial channel tile must be 64, 128, 256, or 512")
    _KERNEL_CONFIG["channel_tile"] = tile


@triton.jit
def _radial_row(m):
    return tl.where(m < 5, m, tl.where(m < 7, m - 2, 5))


@triton.jit
def _load_degree(
    X, atom, channel, mask, C: tl.constexpr, START: tl.constexpr, WIDTH: tl.constexpr
):
    values = ()
    for j in tl.static_range(WIDTH):
        x = tl.load(X + (atom * 9 + START + j) * C + channel, mask, 0)
        values += (x,)
    return values


@triton.jit
def _dot(values, W, edge, START: tl.constexpr, WIDTH: tl.constexpr, ROW):
    result = tl.full(values[0].shape, 0, tl.float32)
    for j in tl.static_range(WIDTH):
        w = tl.load(W + edge * 81 + ROW * 9 + START + j)
        result += w * values[j]
    return result


@triton.jit
def _forward(
    X,
    W,
    EDGES,
    R,
    OUT,
    E,
    C: tl.constexpr,
    BC: tl.constexpr,
    GRID: tl.constexpr,
    OUT1=None,
    OUT2=None,
    SPLIT: tl.constexpr = False,
):
    e = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    mask = c < 2 * C
    while e < E:
        source = tl.load(EDGES + e)
        target = tl.load(EDGES + E + e)
        atom = tl.where(c < C, source, target)
        channel = c % C
        for degree in tl.static_range(3):
            values = _load_degree(
                X, atom, channel, mask, C, (0, 1, 4)[degree], (1, 3, 5)[degree]
            )
            for row in tl.static_range((0, 1, 4)[degree], (1, 4, 9)[degree]):
                m = (0, 5, 1, 3, 8, 6, 2, 4, 7)[row]
                value = _dot(values, W, e, (0, 1, 4)[degree], (1, 3, 5)[degree], row)
                radial = tl.load(R + (e * 6 + _radial_row(m)) * (2 * C) + c, mask, 0)
                if SPLIT and m >= 7:
                    tl.store(OUT2 + (e * 2 + m - 7) * (2 * C) + c, value * radial, mask)
                elif SPLIT and m >= 3:
                    tl.store(OUT1 + (e * 4 + m - 3) * (2 * C) + c, value * radial, mask)
                else:
                    width = 3 if SPLIT else 9
                    tl.store(OUT + (e * width + m) * (2 * C) + c, value * radial, mask)
        e += GRID


@triton.jit
def _load_modal_gradient(
    G,
    G1,
    G2,
    edge,
    component,
    channel,
    mask,
    C: tl.constexpr,
    SPLIT: tl.constexpr,
    strides,
):
    if SPLIT:
        pointer = tl.where(component < 3, G, tl.where(component < 7, G1, G2))
        local = component - tl.where(component < 3, 0, tl.where(component < 7, 3, 7))
        se = tl.where(
            component < 3, strides[0], tl.where(component < 7, strides[3], strides[6])
        )
        sm = tl.where(
            component < 3, strides[1], tl.where(component < 7, strides[4], strides[7])
        )
        sc = tl.where(
            component < 3, strides[2], tl.where(component < 7, strides[5], strides[8])
        )
        offset = edge * se + local * sm + channel * sc
    else:
        pointer = G
        offset = (edge * 9 + component) * (2 * C) + channel
    return tl.load(pointer + offset, mask, 0)


@triton.jit
def _backward_radial(
    X,
    W,
    EDGES,
    G,
    DR,
    E,
    C: tl.constexpr,
    BC: tl.constexpr,
    GRID: tl.constexpr,
    G1,
    G2,
    SPLIT: tl.constexpr,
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
    e = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    mask = c < 2 * C
    while e < E:
        source = tl.load(EDGES + e)
        target = tl.load(EDGES + E + e)
        atom = tl.where(c < C, source, target)
        channel = c % C
        for degree in tl.static_range(3):
            values = _load_degree(
                X, atom, channel, mask, C, (0, 1, 4)[degree], (1, 3, 5)[degree]
            )
            # Keep the original order for the two terms sharing a radial weight.
            for mode in tl.static_range(degree + 1):
                row = ((0,), (2, 3), (6, 7, 8))[degree][mode]
                r = ((0,), (1, 3), (2, 4, 5))[degree][mode]
                value = _dot(values, W, e, (0, 1, 4)[degree], (1, 3, 5)[degree], row)
                m = _m_order(row)
                grad = _load_modal_gradient(G, G1, G2, e, m, c, mask, C, SPLIT, strides)
                result = value * grad
                if mode > 0:
                    other = ((0,), (0, 1), (0, 5, 4))[degree][mode]
                    value = _dot(
                        values, W, e, (0, 1, 4)[degree], (1, 3, 5)[degree], other
                    )
                    grad = _load_modal_gradient(
                        G, G1, G2, e, _m_order(other), c, mask, C, SPLIT, strides
                    )
                    result += value * grad
                tl.store(DR + (e * 6 + r) * (2 * C) + c, result, mask)
        e += GRID


@triton.jit
def _backward_node(
    W,
    EDGES,
    R,
    G,
    DX,
    E,
    C: tl.constexpr,
    BC: tl.constexpr,
    GRID: tl.constexpr,
    G1,
    G2,
    SPLIT: tl.constexpr,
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
    e = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    mask = c < 2 * C
    while e < E:
        source = tl.load(EDGES + e)
        target = tl.load(EDGES + E + e)
        atom = tl.where(c < C, source, target)
        channel = c % C
        for degree in tl.static_range(3):
            weighted = ()
            for row in tl.static_range((0, 1, 4)[degree], (1, 4, 9)[degree]):
                m = _m_order(row)
                radial = tl.load(
                    R + (e * 6 + _radial_row(m)) * (2 * C) + c, mask, 0
                ).to(tl.float32)
                grad = _load_modal_gradient(
                    G, G1, G2, e, m, c, mask, C, SPLIT, strides
                ).to(tl.float32)
                weighted += (radial * grad,)
            for column in tl.static_range((0, 1, 4)[degree], (1, 4, 9)[degree]):
                result = tl.full((BC,), 0, tl.float32)
                for j in tl.static_range((1, 3, 5)[degree]):
                    w = tl.load(W + e * 81 + ((0, 1, 4)[degree] + j) * 9 + column)
                    result += w * weighted[j]
                tl.atomic_add(
                    DX + (atom * 9 + column) * C + channel, result, mask, sem="relaxed"
                )
        e += GRID


@triton_op("fairchem::hip_radial_gather", mutates_args={})
def radial_gather(
    x: torch.Tensor, w: torch.Tensor, edges: torch.Tensor, radial: torch.Tensor
) -> torch.Tensor:
    e, c = edges.shape[1], x.shape[-1]
    out = x.new_empty((e, 9, 2 * c))
    tile = _KERNEL_CONFIG["channel_tile"]
    wrap_triton(_forward)[(min(max(e, 1), 8192), triton.cdiv(2 * c, tile))](
        x,
        w,
        edges,
        radial,
        out,
        e,
        c,
        tile,
        8192,
        None,
        None,
        False,
        num_warps=tile // 32,
    )
    return out


@triton_op("fairchem::hip_radial_gather_grad", mutates_args={})
def radial_gather_grad(
    x: torch.Tensor,
    w: torch.Tensor,
    edges: torch.Tensor,
    radial: torch.Tensor,
    gradient: torch.Tensor,
    need_x: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    e, c = edges.shape[1], x.shape[-1]
    dr = torch.empty_like(radial)
    dx = torch.zeros_like(x) if need_x else x.new_empty(0)
    tile = _KERNEL_CONFIG["channel_tile"]
    grid = (min(max(e, 1), 8192), triton.cdiv(2 * c, tile))
    wrap_triton(_backward_radial)[grid](
        x,
        w,
        edges,
        gradient,
        dr,
        e,
        c,
        tile,
        8192,
        gradient,
        gradient,
        False,
        *_UNUSED_MODAL_STRIDES,
        num_warps=tile // 32,
    )
    if need_x:
        wrap_triton(_backward_node)[grid](
            w,
            edges,
            radial,
            gradient,
            dx,
            e,
            c,
            tile,
            8192,
            gradient,
            gradient,
            False,
            *_UNUSED_MODAL_STRIDES,
            num_warps=tile // 32,
        )
    return dx, dr


class _RadialGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, edges, w, radial):
        ctx.save_for_backward(x, edges, w, radial)
        return radial_gather(x, w, edges, radial)

    @staticmethod
    def backward(ctx, gradient):
        x, edges, w, radial = ctx.saved_tensors
        dx, dr = radial_gather_grad(
            x, w, edges, radial, gradient.contiguous(), ctx.needs_input_grad[0]
        )
        return dx if ctx.needs_input_grad[0] else None, None, None, dr


def fused_radial_gather(x, edges, w, radial):
    """Recompute rotations in backward instead of saving a wide edge tensor."""
    if w.requires_grad or any(value.dtype != torch.float32 for value in (x, w, radial)):
        raise ValueError(
            "Fused radial gathering requires FP32 messages and frozen geometry"
        )
    if (
        x.ndim != 3
        or x.shape[1] != 9
        or edges.ndim != 2
        or edges.shape[0] != 2
        or w.shape != (edges.shape[1], 9, 9)
        or radial.shape != (edges.shape[1], 12 * x.shape[-1])
    ):
        raise ValueError("Fused radial gathering received incompatible tensor shapes")
    return _RadialGather.apply(
        x.contiguous(), edges.contiguous(), w.contiguous(), radial.contiguous()
    )


def radial_convolution(
    convolution,
    x,
    edges,
    w,
    edge_features,
    *,
    subset_graph=False,
    segments=None,
    modal=False,
):
    """Keep the original trainable convolution after fused radial gathering."""
    if getattr(convolution, "edge_mixed_precision", False):
        from fairchem.core.frozen_hip.edge_precision import radial_convolution as mixed

        return mixed(
            convolution,
            x,
            edges,
            w,
            edge_features,
            subset_graph=subset_graph,
            segments=segments,
            modal=modal,
        )
    radial = convolution.rad_func(edge_features)
    messages = fused_radial_gather(x, edges, w, radial)
    parts = messages.split(convolution.m_split_sizes, dim=1)
    e, channels = messages.shape[0], convolution.m_output_channels
    scalar = convolution.fc_m0(parts[0].flatten(1))
    extra = convolution.extra_m0_output_channels
    gates, scalar = scalar.split((extra, scalar.shape[-1] - extra), dim=-1)
    outputs = [scalar.reshape(e, convolution.lmax + 1, channels)]
    for m, block in enumerate(convolution.so2_m_conv, 1):
        inputs = parts[m].reshape(
            e, 2, (convolution.lmax + 1 - m) * convolution.sphere_channels
        )
        outputs.extend(block(inputs))
    return torch.cat(outputs, dim=1), gates


def enable_fused_radial(head, enabled=True):
    """Select dense FP32 HIP convolutions without changing their parameters."""
    from fairchem.core.models.uma.nn.so2_layers import SO2_Convolution

    blocks = [block.edge_wise for block in head.blocks] + [head.edge_readout]
    if enabled:
        for block in blocks:
            convolution = block.so2_conv_1
            if (
                not isinstance(convolution, SO2_Convolution)
                or convolution.lmax != 2
                or convolution.mmax != 2
                or convolution.rad_func is None
                or convolution.extra_m0_output_channels is None
            ):
                raise ValueError(
                    "Fused radial gathering requires dense gated lmax=mmax=2 HIP convolutions"
                )
    for block in blocks:
        block.fused_radial = enabled
    head.fused_radial = enabled
