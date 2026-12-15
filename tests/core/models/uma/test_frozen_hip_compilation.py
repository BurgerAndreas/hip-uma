"""Check compiled dispatch boundaries without changing parameter ownership."""

from __future__ import annotations

import pytest
import torch

from fairchem.core.frozen_hip.compilation import bounded_compile


def test_wide_dispatch_uses_current_parameters_and_preserves_arguments(monkeypatch):
    calls = []
    weight = torch.nn.Parameter(torch.tensor(2.0))

    def original(x, x_edge, edge_index, *, offset):
        return x * weight + offset

    def compile_stub(function, **kwargs):
        def compiled(*args, **kwargs):
            calls.append("compiled")
            return function(*args, **kwargs)

        return compiled

    monkeypatch.setattr(torch, "compile", compile_stub)
    forward = bounded_compile(original, max_edges=4)
    for edges, value in [(4, 2.0), (5, 3.0), (3, 4.0)]:
        with torch.no_grad():
            weight.fill_(value)
        x = torch.tensor(3.0, requires_grad=True)
        result = forward(x, None, torch.empty(2, edges), offset=1)
        assert result == 3 * value + 1
        assert torch.autograd.grad(result, weight)[0] == 3
    assert calls == ["compiled", "compiled"]
    with pytest.raises(ValueError, match="positive"):
        bounded_compile(original, max_edges=0)


def test_bounded_compile_supports_custom_edge_arg_index(monkeypatch):
    calls = []

    def forward_chunk(x, num_nodes, x_edge, edge_index, wigner):
        return x + num_nodes + edge_index.shape[1]

    def compile_stub(function, **kwargs):
        def compiled(*args, **kwargs):
            calls.append("compiled")
            return function(*args, **kwargs)

        return compiled

    monkeypatch.setattr(torch, "compile", compile_stub)
    wrapped = bounded_compile(forward_chunk, max_edges=4, edge_arg_index=3)
    assert wrapped(1, 2, None, torch.empty(2, 4), None) == 7
    assert wrapped(1, 2, None, torch.empty(2, 5), None) == 8
    assert calls == ["compiled"]
