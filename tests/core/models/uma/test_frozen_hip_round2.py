"""Forward, backward, and resume parity for the Round 2 HIP paths."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from fairchem.core.frozen_hip.so2 import enable_block_so2
from fairchem.core.graph.compute import generate_graph
from fairchem.core.models.uma.nn.activation import GateActivation
from fairchem.core.models.uma.nn.radial import SpeciesRadialInput
from fairchem.core.models.uma.nn.so2_layers import SO2_Convolution


def convolutions(device):
    mapping = SimpleNamespace(m_size=[3, 2, 1])
    conv1 = SO2_Convolution(16, 8, 2, 2, mapping, False, [288, 32, 32], 16)
    conv2 = SO2_Convolution(8, 8, 2, 2, mapping)
    return torch.nn.ModuleList([conv1, conv2]).to(device)


@pytest.mark.parametrize("version", [1, 2])
def test_nonperiodic_host_flags_preserve_radius_graph(version):
    data = SimpleNamespace(
        pos=torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        ),
        batch=torch.tensor([0, 0, 0, 1, 1]),
        natoms=torch.tensor([3, 2]),
        cell=torch.eye(3).expand(2, -1, -1),
        pbc=torch.zeros((2, 3), dtype=torch.bool),
    )
    actual = generate_graph(data, 1.5, 30, False, version, False)
    expected = generate_graph(data, 1.5, 30, False, version, data.pbc)
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    assert actual["edge_index"].tolist() == [[1, 0, 4, 3], [0, 1, 3, 4]]
    assert actual["neighbors"].tolist() == [2, 2]


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
@pytest.mark.parametrize("edge_count", [0, 1024])
def test_factored_radial_and_modal_so2_forward_gradients_and_resume(device, edge_count):
    torch.manual_seed(73)
    baseline = convolutions(device)
    changed = deepcopy(baseline)
    enable_block_so2(baseline)
    enable_block_so2(changed)
    act = GateActivation(2, 2, 8, m_prime=True).to(device)
    edge_nodes = torch.randn(edge_count, 9, 16, device=device)
    gaussian = torch.rand(edge_count, 32, device=device)
    source = torch.randint(5, (edge_count,), device=device)
    target = torch.randint(5, (edge_count,), device=device)
    source_weight = torch.randn(100, 128, device=device)
    target_weight = torch.randn(100, 128, device=device)
    dense = torch.cat((gaussian, source_weight[source], target_weight[target]), -1)
    factored = SpeciesRadialInput(
        gaussian, source, target, source_weight, target_weight
    )
    labels = torch.randn(edge_count, 9, 8, device=device)

    def predict(model, optimized):
        conv1, conv2 = model
        if not optimized:
            messages, gates = conv1(edge_nodes, dense)
            return conv2(act(gates, messages))
        radial = conv1.rad_func(factored).split(conv1.edge_split_sizes, dim=1)
        scalar, m1, m2 = edge_nodes.split((3, 4, 2), dim=1)
        gates, scalar = conv1.fc_m0(scalar.flatten(1) * radial[0]).split((16, 24), -1)
        modes = (scalar.reshape(edge_count, 3, 8),) + tuple(
            block(
                group.reshape(edge_count, 2, block.fc.in_features) * r.unsqueeze(1),
                modal=True,
            )
            for block, group, r in zip(
                conv1.so2_m_conv, (m1, m2), radial[1:], strict=True
            )
        )
        packed = conv2.forward_modal(act.forward_modal(gates, modes), packed=True)
        return torch.cat(
            (packed[0], packed[1].flatten(1, 2), packed[2].flatten(1, 2)), dim=1
        )

    old_optimizer = torch.optim.AdamW(baseline.parameters())
    old_scaler = torch.amp.GradScaler(device, init_scale=64)
    old_scaler.scale(
        predict(baseline, False).square().sum() / max(labels.numel(), 1)
    ).backward()
    old_scaler.step(old_optimizer)
    old_scaler.update()
    old_optimizer.zero_grad()
    changed.load_state_dict(baseline.state_dict(), strict=True)
    new_optimizer = torch.optim.AdamW(changed.parameters())
    new_optimizer.load_state_dict(deepcopy(old_optimizer.state_dict()))
    new_scaler = torch.amp.GradScaler(device)
    new_scaler.load_state_dict(old_scaler.state_dict())

    actual, expected = predict(changed, True), predict(baseline, False)
    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=2e-6)
    loss = (actual - labels).square().sum() / max(labels.numel(), 1)
    ref_loss = (expected - labels).square().sum() / max(labels.numel(), 1)
    torch.testing.assert_close(loss, ref_loss, rtol=1e-6, atol=1e-7)
    new_scaler.scale(loss).backward()
    old_scaler.scale(ref_loss).backward()
    new_scaler.unscale_(new_optimizer)
    old_scaler.unscale_(old_optimizer)
    for (name, parameter), (ref_name, reference) in zip(
        changed.named_parameters(), baseline.named_parameters(), strict=True
    ):
        assert name == ref_name
        torch.testing.assert_close(parameter.grad, reference.grad, rtol=3e-5, atol=2e-7)
    new_scaler.step(new_optimizer)
    old_scaler.step(old_optimizer)
    new_scaler.update()
    old_scaler.update()
    assert new_scaler.state_dict() == old_scaler.state_dict()
    for name, parameter in changed.state_dict().items():
        torch.testing.assert_close(
            parameter, baseline.state_dict()[name], rtol=3e-5, atol=2e-6
        )
    baseline.load_state_dict(changed.state_dict(), strict=True)
    old_optimizer.load_state_dict(new_optimizer.state_dict())
    old_scaler.load_state_dict(new_scaler.state_dict())
