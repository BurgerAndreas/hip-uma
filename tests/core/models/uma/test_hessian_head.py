"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import pytest
import torch
from ase import Atoms

from fairchem.core.datasets.atomic_data import AtomicData, atomicdata_list_to_batch
from fairchem.core.frozen_hip.packed import block_rmse
from fairchem.core.frozen_hip.readout import enable_projected_readout
from fairchem.core.models.base import HydraModel
from fairchem.core.models.uma.escn_md import Hessian_Head, eSCNMDBackbone


def _sample(symbols: str, positions: list[list[float]]) -> AtomicData:
    return AtomicData.from_ase(
        Atoms(symbols=symbols, positions=positions),
        task_name="horm",
        r_edges=False,
        r_data_keys=["spin", "charge"],
    )


def _rotation_matrix(dtype: torch.dtype = torch.float32) -> torch.Tensor:
    axis = torch.tensor([0.3, -0.7, 0.2], dtype=dtype)
    axis = axis / axis.norm()
    angle = torch.tensor(0.71, dtype=dtype)
    cross = torch.tensor(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=dtype,
    )
    identity = torch.eye(3, dtype=dtype)
    return (
        identity + torch.sin(angle) * cross + (1.0 - torch.cos(angle)) * (cross @ cross)
    )


def _rotate_positions(
    positions: list[list[float]], rotation: torch.Tensor
) -> list[list[float]]:
    pos = torch.tensor(positions, dtype=rotation.dtype)
    return (pos @ rotation.T).tolist()


def _transform_hessian(
    hessian_flat: torch.Tensor, natoms: int, rotation: torch.Tensor
) -> torch.Tensor:
    transform = torch.kron(
        torch.eye(natoms, device=hessian_flat.device, dtype=hessian_flat.dtype),
        rotation.to(device=hessian_flat.device, dtype=hessian_flat.dtype),
    )
    hessian = hessian_flat.view(natoms * 3, natoms * 3)
    return (transform @ hessian @ transform.T).reshape(-1)


def _tiny_backbone(*, use_quaternion_wigner: bool = True) -> eSCNMDBackbone:
    return eSCNMDBackbone(
        max_num_elements=100,
        sphere_channels=4,
        lmax=2,
        mmax=2,
        otf_graph=True,
        edge_channels=5,
        num_distance_basis=7,
        num_layers=1,
        hidden_channels=4,
        use_dataset_embedding=False,
        always_use_pbc=False,
        use_quaternion_wigner=use_quaternion_wigner,
    )


def _tiny_hydra_model() -> HydraModel:
    return HydraModel(
        backbone={
            "model": "fairchem.core.models.uma.escn_md.eSCNMDBackbone",
            "max_num_elements": 100,
            "sphere_channels": 4,
            "lmax": 2,
            "mmax": 2,
            "otf_graph": True,
            "edge_channels": 5,
            "num_distance_basis": 7,
            "num_layers": 1,
            "hidden_channels": 4,
            "use_dataset_embedding": False,
            "always_use_pbc": False,
        },
        heads={
            "hessian": {
                "module": "fairchem.core.models.uma.escn_md.Hessian_Head",
                "num_layers_hessian": 1,
                "cutoff_hessian": 10.0,
                "fully_connected_hessian": True,
                "use_pbc_hessian": False,
            }
        },
    )


def test_hessian_head_forward_variable_natoms_batch():
    torch.manual_seed(5)
    backbone = _tiny_backbone()
    head = Hessian_Head(
        backbone,
        num_layers_hessian=1,
        cutoff_hessian=10.0,
        fully_connected_hessian=True,
        use_pbc_hessian=False,
    )
    batch = atomicdata_list_to_batch(
        [
            _sample("H2", [[0.0, 0.0, 0.0], [0.8, 0.0, 0.0]]),
            _sample(
                "H2O",
                [[0.0, 0.0, 0.0], [0.8, 0.0, 0.0], [0.0, 0.8, 0.0]],
            ),
        ]
    )

    emb = backbone(batch)
    out = head(batch, emb)

    assert len(head.blocks) == 1
    assert head.edge_readout is not backbone.blocks[-1].edge_wise
    assert head.blocks[0] is not backbone.blocks[-1]
    assert out["hessian"].shape == (117,)
    assert batch.edge_index_hessian.shape == (2, 8)
    assert batch.nedges_hessian.tolist() == [2, 6]
    for sample_idx, natoms in enumerate(batch.natoms.tolist()):
        start = batch.ptr_1d_hessian[sample_idx]
        stop = batch.ptr_1d_hessian[sample_idx + 1]
        hessian = out["hessian"][start:stop].view(natoms * 3, natoms * 3)
        assert torch.allclose(hessian, hessian.T)


@pytest.mark.parametrize(
    ("positions", "message_cutoff", "wigner_mode", "expected_active"),
    [
        pytest.param([0.0, 7.0, 20.0, 24.0], 12.0, "quaternion", 8, id="mixed"),
        pytest.param([0.0, 24.0, 50.0], 12.0, "quaternion", 0, id="all-far"),
        pytest.param([0.0, 5.0, 8.0], 12.0, "quaternion", 6, id="all-near"),
        pytest.param(
            [0.0, 7.0, 20.0, 24.0], 25.0, "euler", 8, id="longer-message-cutoff"
        ),
        pytest.param([0.0, 7.0, 20.0, 24.0], 20.0, "quaternion", 8, id="equal-cutoffs"),
        pytest.param([0.0, 7.0, 20.0, 24.0], None, "quaternion", 8, id="shared-graph"),
        pytest.param([0.0, 7.0, 20.0, 24.0], 12.0, "fused", 8, id="fused-mixed"),
        pytest.param([0.0, 24.0, 50.0], 12.0, "fused", 0, id="fused-all-far"),
        pytest.param([0.0, 24.0, 50.0], 12.0, "fused-fp16", 0, id="fp16-all-far"),
    ],
)
def test_sparse_readout_matches_dense_block_rmse_and_gradients(
    monkeypatch, positions, message_cutoff, wigner_mode, expected_active
):
    device = "cuda" if wigner_mode.startswith("fused") else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("Fused Wigner requires CUDA")
    torch.manual_seed(123)
    backbone = _tiny_backbone(use_quaternion_wigner=wigner_mode != "euler").to(device)
    head = Hessian_Head(
        backbone,
        cutoff_hessian=20.0,
        message_cutoff_hessian=message_cutoff,
        structural_asr=True,
    ).to(device)
    enable_projected_readout(head)
    if device == "cuda":
        from fairchem.core.frozen_hip.wigner import enable_fused_wigner

        enable_fused_wigner(head)
    if wigner_mode == "fused-fp16":
        from fairchem.core.frozen_hip.precision import configure_head_precision

        monkeypatch.setattr(
            torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction", False
        )
        configure_head_precision(head, "fp16-edge")

    n = len(positions)
    batch = atomicdata_list_to_batch(
        [_sample("H" * n, [[x, 0.0, 0.0] for x in positions])]
    ).to(device)
    batch.hip_sizes = [n]
    batch.hip_pair_targets = torch.randn(9 * n * (n - 1) // 2, device=device)
    batch.hip_diagonal_targets = torch.randn(6 * n, device=device)
    emb = {"node_embedding": torch.randn(n, 9, backbone.sphere_channels, device=device)}
    with torch.no_grad():
        head.edge_projection.bias.fill_(0.35)

    def run(sparse):
        monkeypatch.setenv("HIP_UMA_SPARSE_READOUT", sparse)
        backbone.zero_grad(set_to_none=True)
        head.zero_grad(set_to_none=True)
        torch.manual_seed(321)
        out = head(batch, emb)
        # A subsequent draw checks both the readout and message rolls.
        next_roll = torch.rand(8, device=device)
        loss = block_rmse(out["edge_blocks"], out["node_blocks"], batch)
        loss.backward()
        grads = {
            f"{prefix}.{name}": p.grad.clone() if p.grad is not None else None
            for prefix, module in (("backbone", backbone), ("head", head))
            for name, p in module.named_parameters()
        }
        return out, loss, grads, next_roll

    readout_sizes = []
    with (
        head.distance_expansion_hessian.register_forward_pre_hook(
            lambda _, args: readout_sizes.append(args[0].numel())
        ),
        head.node_projection.register_forward_pre_hook(
            lambda *_: pytest.fail("Structural ASR should skip the node projection")
        ),
    ):
        dense, dense_loss, dense_grads, dense_roll = run("0")
        sparse, sparse_loss, sparse_grads, sparse_roll = run("1")

    assert readout_sizes == [n * (n - 1), expected_active]
    assert dense["edge_blocks"].shape == (n * (n - 1), 3, 3)
    torch.testing.assert_close(sparse_roll, dense_roll, rtol=0, atol=0)
    torch.testing.assert_close(sparse, dense, rtol=2e-5, atol=2e-7)
    torch.testing.assert_close(sparse_loss, dense_loss, rtol=2e-5, atol=2e-7)
    torch.testing.assert_close(sparse_grads, dense_grads, rtol=2e-5, atol=2e-7)
    assert sparse_grads["head.edge_projection.bias"].abs().item() > 0
    assert sparse_grads["head.node_projection.weight"] is None


def test_hydra_model_hessian_head_forward():
    torch.manual_seed(5)
    model = _tiny_hydra_model()
    batch = atomicdata_list_to_batch(
        [
            _sample("H2", [[0.0, 0.0, 0.0], [0.8, 0.0, 0.0]]),
            _sample(
                "H2O",
                [[0.0, 0.0, 0.0], [0.8, 0.0, 0.0], [0.0, 0.8, 0.0]],
            ),
        ]
    )

    out = model(batch)

    assert out["hessian"]["hessian"].shape == (117,)
    assert batch.edge_index_hessian.shape == (2, 8)
    assert batch.nedges_hessian.tolist() == [2, 6]
    for sample_idx, natoms in enumerate(batch.natoms.tolist()):
        start = batch.ptr_1d_hessian[sample_idx]
        stop = batch.ptr_1d_hessian[sample_idx + 1]
        hessian = out["hessian"]["hessian"][start:stop].view(natoms * 3, natoms * 3)
        assert torch.allclose(hessian, hessian.T)


def test_hessian_head_rotation_equivariance():
    torch.manual_seed(5)
    positions = [[0.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.2, 0.8, 0.3]]
    rotation = _rotation_matrix()
    backbone = _tiny_backbone()
    head = Hessian_Head(
        backbone,
        cutoff_hessian=10.0,
        fully_connected_hessian=True,
        use_pbc_hessian=False,
    )
    batch = atomicdata_list_to_batch([_sample("H2O", positions)])
    rotated_batch = atomicdata_list_to_batch(
        [_sample("H2O", _rotate_positions(positions, rotation))]
    )

    hessian = head(batch, backbone(batch))["hessian"]
    rotated_hessian = head(rotated_batch, backbone(rotated_batch))["hessian"]

    expected = _transform_hessian(hessian, natoms=3, rotation=rotation)
    assert torch.allclose(rotated_hessian, expected, atol=2e-4, rtol=2e-4)


def test_hydra_model_hessian_head_rotation_equivariance():
    torch.manual_seed(5)
    positions = [[0.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.2, 0.8, 0.3]]
    rotation = _rotation_matrix()
    model = _tiny_hydra_model()
    batch = atomicdata_list_to_batch([_sample("H2O", positions)])
    rotated_batch = atomicdata_list_to_batch(
        [_sample("H2O", _rotate_positions(positions, rotation))]
    )

    hessian = model(batch)["hessian"]["hessian"]
    rotated_hessian = model(rotated_batch)["hessian"]["hessian"]

    expected = _transform_hessian(hessian, natoms=3, rotation=rotation)
    assert torch.allclose(rotated_hessian, expected, atol=2e-4, rtol=2e-4)
