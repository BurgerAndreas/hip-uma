"""Bound compiled HIP graphs while retaining eager kernels for wide batches."""

from __future__ import annotations

from functools import wraps

import torch


def bounded_compile(function, *, max_edges=393216, mode="default", edge_arg_index=2):
    """Dispatch before tracing; large batches retain the same eager operation.

    Dense HIP blocks and readouts receive ``edge_index`` at position 2; chunked
    ``Edgewise.forward_chunk`` receives it at position 3. The eager path retains
    custom Triton operations and mixed precision.
    """
    if max_edges < 1:
        raise ValueError("Compiled edge limit must be positive")
    compiled = torch.compile(function, dynamic=True, mode=mode)

    @wraps(function)
    def forward(*args, **kwargs):
        edge_index = (
            args[edge_arg_index]
            if len(args) > edge_arg_index
            else kwargs["edge_index"]
        )
        operation = compiled if edge_index.shape[1] <= max_edges else function
        return operation(*args, **kwargs)

    return forward


def compile_chunked_head(head, *, max_edges=131072, mode="default"):
    """Compile the chunked message-passing and readout inner loops with dynamic shapes."""
    torch._dynamo.config.optimize_ddp = False
    torch._dynamo.config.recompile_limit = max(
        getattr(torch._dynamo.config, "recompile_limit", 8), 32
    )
    for block in head.blocks:
        block.edge_wise.forward_chunk = bounded_compile(
            block.edge_wise.forward_chunk,
            max_edges=max_edges,
            mode=mode,
            edge_arg_index=3,
        )
    if getattr(head, "projected_readout", False):
        head.projected_edge_irreps = bounded_compile(
            head.projected_edge_irreps,
            max_edges=max_edges,
            mode=mode,
            edge_arg_index=2,
        )
    else:
        head.edge_readout.forward_messages = bounded_compile(
            head.edge_readout.forward_messages,
            max_edges=max_edges,
            mode=mode,
            edge_arg_index=2,
        )
    head.compiled_chunked = True
    return head
