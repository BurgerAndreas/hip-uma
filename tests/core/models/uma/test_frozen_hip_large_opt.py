"""CPU unit tests for Shared-Backbone HIP large-system geometry optimization."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from fairchem.core.frozen_hip.large_opt import (
    SparseBlockHessian,
    build_fast_csr_hessian,
    optimize_hip_lbfgs,
    rigid_basis_cartesian,
)


def _make_chain_sparse_hessian(n_atoms: int, k_spring: float = 12.0, csr_fp32: bool = False):
    """Build a symmetric sparse 3x3 block spring-chain Hessian with exact ASR."""
    src = torch.arange(n_atoms - 1, dtype=torch.long)
    dst = src + 1
    edge_index = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])], dim=0)
    eye3 = torch.eye(3, dtype=torch.float32)
    # Directed blocks: both s->t and t->s get -0.5 * k * I so coalesced pair block = -k * I
    block = -0.5 * k_spring * eye3
    edge_blocks = block.unsqueeze(0).expand(edge_index.shape[1], 3, 3).clone()
    node_blocks = torch.zeros((n_atoms, 3, 3), dtype=torch.float32)
    return build_fast_csr_hessian(
        n_atoms, edge_index, edge_blocks, node_blocks, asr=True, csr_fp32=csr_fp32
    )


@pytest.mark.parametrize("csr_fp32", [False, True])
def test_sparse_block_hessian_asr_and_matvec(csr_fp32: bool) -> None:
    n_atoms = 16
    sp = _make_chain_sparse_hessian(n_atoms, k_spring=8.0, csr_fp32=csr_fp32)
    # Translations must lie in the nullspace due to ASR
    for axis in range(3):
        t = torch.zeros((n_atoms, 3), dtype=torch.float64)
        t[:, axis] = 1.0
        hv = sp.matvec(t)
        assert float(torch.linalg.norm(hv)) < 1e-6

    # Check exact matvec against explicit spring differences
    rng = np.random.default_rng(0)
    v = torch.from_numpy(rng.standard_normal((n_atoms, 3)))
    hv = sp.matvec(v)
    expected = torch.zeros_like(v)
    for i in range(n_atoms - 1):
        diff = 8.0 * (v[i] - v[i + 1])
        expected[i] += diff
        expected[i + 1] -= diff
    tol = 1e-4 if csr_fp32 else 1e-10
    assert float(torch.max(torch.abs(hv - expected))) < tol


@pytest.mark.parametrize("preset", ["default", "rfo_wolfe", "simple", "knm"])
def test_optimize_hip_lbfgs_converges_on_ill_conditioned_spring_network(preset: str) -> None:
    """Verify both presets converge rapidly on an ill-conditioned harmonic + quartic network."""
    rng = np.random.default_rng(42)
    n_atoms = 24
    # Equilibrium 3D helix
    t = np.linspace(0.0, 4.0 * np.pi, n_atoms)
    pos_eq = np.stack([2.5 * np.cos(t), 2.5 * np.sin(t), 0.7 * t], axis=1)

    # Pairwise springs: stiff backbone (i, i+1) + soft long-range contacts (i, i+4)
    pairs: list[tuple[int, int, float]] = []
    for i in range(n_atoms - 1):
        pairs.append((i, i + 1, 25.0))
    for i in range(n_atoms - 4):
        pairs.append((i, i + 4, 0.35))
    r0 = [float(np.linalg.norm(pos_eq[j] - pos_eq[i])) for i, j, _ in pairs]

    def eval_ef(pos: np.ndarray) -> tuple[float, np.ndarray]:
        e = 0.0
        f = np.zeros_like(pos)
        for (i, j, k), req in zip(pairs, r0):
            d = pos[j] - pos[i]
            dist = float(np.linalg.norm(d))
            u = d / dist
            dr = dist - req
            e += 0.5 * k * dr * dr + 0.05 * k * (dr ** 4)
            fmag = k * dr + 0.2 * k * (dr ** 3)
            f[i] += fmag * u
            f[j] -= fmag * u
        return float(e), f

    def eval_sp_h(pos: np.ndarray, cutoff: float = 9.0):
        # Analytical sparse 3x3 pair Hessian blocks
        src, dst, blks = [], [], []
        eye3 = np.eye(3)
        for (i, j, k), req in zip(pairs, r0):
            d = pos[j] - pos[i]
            dist = float(np.linalg.norm(d))
            if dist > cutoff:
                continue
            u = d / dist
            dr = dist - req
            d2e = k + 0.6 * k * dr * dr
            de = k * dr + 0.2 * k * (dr ** 3)
            # Off-diagonal block H_{ij} = -(d2e * u u^T + (de / dist) * (I - u u^T))
            uu = np.outer(u, u)
            hij = -(d2e * uu + (de / dist) * (eye3 - uu))
            src.append(i)
            dst.append(j)
            blks.append(hij)
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_blocks = torch.tensor(np.asarray(blks), dtype=torch.float32)
        node_blocks = torch.zeros((n_atoms, 3, 3), dtype=torch.float32)
        sp = build_fast_csr_hessian(n_atoms, edge_index, edge_blocks, node_blocks, asr=True)
        return sp, {"cutoff": cutoff}

    pos0 = pos_eq + rng.normal(scale=0.18, size=pos_eq.shape)
    Q = rigid_basis_cartesian(pos0)
    assert Q.shape == (3 * n_atoms, 6)

    res = optimize_hip_lbfgs(
        eval_ef,
        eval_sp_h,
        pos0,
        preset=preset,
        fmax_tol=1e-3,
        switch_fmax=5.0,
        max_steps=80,
    )
    assert res["converged"] is True
    assert res["fmax_final"] <= 1e-3
    assert res["e_final"] < 1e-5
    assert res["n_ef"] < 60
