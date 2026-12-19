"""Add the two element-table rows without materializing per-edge gathers."""

from __future__ import annotations

import torch  # noqa: TCH002 - triton_op evaluates these annotations.
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton


@triton.jit
def _add_species(H, S, T, SOURCE, TARGET, OUT, E, C: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, channel = i // C, i % C
    active = row < E
    source = tl.load(SOURCE + row, active, 0)
    target = tl.load(TARGET + row, active, 0)
    distance = tl.load(H + i, active, 0)
    src = tl.load(S + source * C + channel, active, 0)
    dst = tl.load(T + target * C + channel, active, 0)
    tl.store(OUT + i, (distance + src) + dst, active)


@triton_op("fairchem::hip_add_radial_species", mutates_args={})
def add_species(
    hidden: torch.Tensor,
    source_table: torch.Tensor,
    target_table: torch.Tensor,
    source: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    edges, channels = hidden.shape
    # Compiled GEMMs and gathers may pass views into larger buffers.
    out = hidden.new_empty((edges, channels))
    wrap_triton(_add_species)[(triton.cdiv(max(edges * channels, 1), 512),)](
        hidden.contiguous(),
        source_table.contiguous(),
        target_table.contiguous(),
        source.contiguous(),
        target.contiguous(),
        out,
        edges,
        channels,
        512,
    )
    return out


def _setup_context(ctx, inputs, output):
    _, source_table, target_table, source, target = inputs
    ctx.save_for_backward(source, target)
    ctx.source_shape, ctx.target_shape = source_table.shape, target_table.shape


def _backward(ctx, gradient):
    source, target = ctx.saved_tensors
    ds = gradient.new_zeros(ctx.source_shape).index_add_(0, source, gradient)
    dt = gradient.new_zeros(ctx.target_shape).index_add_(0, target, gradient)
    return gradient, ds, dt, None, None


add_species.register_autograd(_backward, setup_context=_setup_context)
