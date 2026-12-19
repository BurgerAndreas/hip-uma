"""High-level single-structure and batched inference for frozen-backbone HIP-UMA checkpoints."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from ase import Atoms
from ase.data import atomic_masses

# Conversion factor from sqrt(eV / (amu * A^2)) to cm^-1 (CODATA 2018 / ASE).
_EIG_TO_CM1 = 521.47083

LEGACY_HEAD_DEFAULTS = dict(
    head_charge_spin_mode="extensive",
    head_charge_spin_gain_scale=1.0,
    head_message_cutoff=None,
    head_readout_cutoff=100.0,
    head_readout_radial="gaussian",
    head_readout_envelope_scale=6.0,
    head_readout_taper_fraction=0.8,
    head_structural_asr=False,
)


def _resolve_charge_spin(atoms: Atoms, charge: int | None, spin: int | None) -> tuple[int, int]:
    q = int(atoms.info.get("charge", 0)) if charge is None else int(charge)
    s = int(atoms.info.get("spin", atoms.info.get("mult", 1))) if spin is None else int(spin)
    return q, s


def vibrational_frequencies_cm1(hessian: np.ndarray, atoms: Atoms) -> np.ndarray:
    """Compute signed harmonic vibrational frequencies (cm^-1) via mass-weighted Eckart projection.

    Negative values indicate imaginary modes (negative eigenvalues of the projected Hessian).
    """
    pos = np.asarray(atoms.get_positions(), dtype=np.float64)
    masses = np.asarray([atomic_masses[int(z)] for z in atoms.get_atomic_numbers()], dtype=np.float64)
    n = len(masses)
    h = np.asarray(hessian, dtype=np.float64).reshape(3 * n, 3 * n)
    h = 0.5 * (h + h.T)

    sqrt_m = np.sqrt(masses)
    com = (masses[:, None] * pos).sum(axis=0) / masses.sum()
    shifted = pos - com
    basis = []
    for axis in range(3):
        t = np.zeros((n, 3), dtype=np.float64)
        t[:, axis] = sqrt_m
        basis.append(t.reshape(-1))
        rot = np.cross(shifted, np.eye(3)[axis][None, :]) * sqrt_m[:, None]
        basis.append(rot.reshape(-1))
    u, s, _ = np.linalg.svd(np.stack(basis, axis=1), full_matrices=True)
    rank = int((s > 1e-8 * max(float(s[0]), 1.0)).sum())
    q = u[:, rank:]
    if q.shape[1] == 0:
        return np.zeros(0, dtype=np.float64)

    inv_sqrt_m = np.repeat(1.0 / sqrt_m, 3)
    mw = h * inv_sqrt_m[:, None] * inv_sqrt_m[None, :]
    reduced = q.T @ mw @ q
    reduced = 0.5 * (reduced + reduced.T)
    eigs = np.linalg.eigvalsh(reduced)
    return np.sign(eigs) * np.sqrt(np.abs(eigs)) * _EIG_TO_CM1


class HIPUMAPredictor:
    """Frozen-backbone HIP-UMA Hessian predictor supporting single, batched, and chunked inference."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        uma_path: str | Path | None = None,
        device: str = "cuda",
        *,
        backbone_precision: str | None = None,
        tf32: bool = False,
    ) -> None:
        if uma_path is not None:
            os.environ["HIP_UMA_BACKBONE_PATH"] = str(uma_path)
            from fairchem.core.calculate import pretrained_mlip

            bb_path = str(uma_path)
            orig = pretrained_mlip.pretrained_checkpoint_path_from_name
            pretrained_mlip.pretrained_checkpoint_path_from_name = (
                lambda name: bb_path if name == "uma-s-1p2" else orig(name)
            )

        from fairchem.core.frozen_hip.model import FrozenHIP, parameter_hash
        from fairchem.core.frozen_hip.readout import enable_projected_readout
        from fairchem.core.frozen_hip.so2 import enable_block_so2

        self.device = str(device)
        self.tf32 = bool(tf32)
        self.checkpoint_path = str(checkpoint_path)

        state = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        for k, v in LEGACY_HEAD_DEFAULTS.items():
            state.setdefault(k, v)
        self.state = state

        self.model = FrozenHIP(
            self.device,
            layers=state["head_layers"],
            head_width_multiplier=state["head_width_multiplier"],
            backbone_graph_version=state.get("backbone_graph_version", 2),
            head_experts=state.get("head_experts", 0),
            head_charge_spin=state.get("head_charge_spin", False),
            **{k: state[k] for k in LEGACY_HEAD_DEFAULTS},
        )
        bb_hash = parameter_hash(self.model.backbone)
        if state.get("backbone_sha256") not in (None, bb_hash):
            raise ValueError(
                f"Backbone hash mismatch: loaded {bb_hash} != checkpoint {state['backbone_sha256']}"
            )
        enable_block_so2(self.model.head, enabled=state.get("block_so2", False))
        enable_projected_readout(self.model.head, enabled=state.get("projected_readout", False))
        self.model.head.load_state_dict(state["head"], strict=True)
        self.model.head.eval().requires_grad_(False)

        self.backbone_precision = backbone_precision or state.get("backbone_precision", "fp16")

    def _make_batch(self, atoms_list: Sequence[Atoms], charges: Sequence[int], spins: Sequence[int]):
        from fairchem.core.frozen_hip.data import make_batch

        natoms = np.array([len(a) for a in atoms_list], dtype=np.int64)
        values = dict(
            natoms=natoms,
            atom_ptr=np.r_[0, np.cumsum(natoms)],
            atomic_numbers=np.concatenate([a.get_atomic_numbers().astype(np.int64) for a in atoms_list]),
            coords=np.concatenate([a.get_positions().astype(np.float32) for a in atoms_list]),
            charge=np.asarray(charges, dtype=np.int64),
            spin=np.asarray(spins, dtype=np.int64),
            omol_index=np.arange(len(atoms_list), dtype=np.int64),
        )
        data = make_batch(values, np.arange(len(atoms_list)), include_hessian=False)
        pbc = data.pbc
        data.apply(lambda v: v if v is pbc else v.to(self.device, non_blocking=True))
        data.hip_sizes = natoms.tolist()
        return data

    @torch.no_grad()
    def predict_batch(
        self,
        atoms_list: Sequence[Atoms],
        charges: Sequence[int | None] | None = None,
        spins: Sequence[int | None] | None = None,
        *,
        max_atoms: int = 2048,
        symmetrize: bool = True,
    ) -> list[np.ndarray]:
        """Predict Cartesian Hessians ``[(3N, 3N) float32]`` for a list of ASE ``Atoms``."""
        if not atoms_list:
            return []
        q_list, s_list = [], []
        for i, a in enumerate(atoms_list):
            q, s = _resolve_charge_spin(
                a,
                None if charges is None else charges[i],
                None if spins is None else spins[i],
            )
            q_list.append(q)
            s_list.append(s)

        results: list[np.ndarray] = []
        idx = 0
        prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
        prev_tf32_cn = torch.backends.cudnn.allow_tf32
        try:
            while idx < len(atoms_list):
                end = idx
                atom_sum = 0
                while end < len(atoms_list) and (end == idx or atom_sum + len(atoms_list[end]) <= max_atoms):
                    atom_sum += len(atoms_list[end])
                    end += 1
                sub_atoms = atoms_list[idx:end]
                sub_q = q_list[idx:end]
                sub_s = s_list[idx:end]
                data = self._make_batch(sub_atoms, sub_q, sub_s)
                torch.backends.cuda.matmul.allow_tf32 = self.tf32
                torch.backends.cudnn.allow_tf32 = self.tf32
                emb = self.model.features(data, self.backbone_precision)
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                flat = self.model.head(data, emb)["hessian"].float().reshape(-1).cpu().numpy()
                widths = [9 * len(a) * len(a) for a in sub_atoms]
                offs = np.r_[0, np.cumsum(widths)]
                for j, a in enumerate(sub_atoms):
                    n = len(a)
                    h = flat[offs[j] : offs[j + 1]].reshape(3 * n, 3 * n)
                    if not np.isfinite(h).all():
                        d1 = self._make_batch([a], [sub_q[j]], [sub_s[j]])
                        emb1 = self.model.features(d1, "fp32")
                        h = self.model.head(d1, emb1)["hessian"].float().reshape(3 * n, 3 * n).cpu().numpy()
                    if symmetrize:
                        h = (0.5 * (h + h.T)).astype(np.float32)
                    results.append(h)
                idx = end
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
            torch.backends.cudnn.allow_tf32 = prev_tf32_cn
        return results

    @torch.no_grad()
    def predict_atoms(
        self,
        atoms: Atoms,
        charge: int | None = None,
        spin: int | None = None,
        *,
        symmetrize: bool = True,
    ) -> np.ndarray:
        """Predict the ``(3N, 3N)`` float32 Cartesian Hessian for a single ASE ``Atoms``."""
        return self.predict_batch([atoms], [charge], [spin], symmetrize=symmetrize)[0]

    @torch.no_grad()
    def predict_chunked(
        self,
        atoms: Atoms,
        charge: int | None = None,
        spin: int | None = None,
        *,
        chunk_edges: int = 65536,
        cutoff: float | None = None,
        msg_cutoff: float | None = None,
        asr: bool = True,
        output_format: str = "dense",
    ):
        """Edge-chunked Hessian prediction for large molecules."""
        from fairchem.core.frozen_hip import chunked

        q, s = _resolve_charge_spin(atoms, charge, spin)
        data = self._make_batch([atoms], [q], [s])
        emb = self.model.features(data, self.backbone_precision)
        return chunked.predict(
            self.model.head,
            data,
            emb,
            chunk_edges=chunk_edges,
            cutoff=cutoff,
            msg_cutoff=msg_cutoff,
            asr=asr,
            output_format=output_format,
        )

    @torch.no_grad()
    def predict_hvp(
        self,
        atoms: Atoms,
        vector: np.ndarray | torch.Tensor,
        charge: int | None = None,
        spin: int | None = None,
        *,
        chunk_edges: int = 65536,
        cutoff: float | None = None,
        msg_cutoff: float | None = None,
        asr: bool = True,
    ) -> np.ndarray:
        """Matrix-free Hessian-vector product ``H @ vector`` without forming the full ``3N x 3N`` matrix."""
        from fairchem.core.frozen_hip import chunked

        q, s = _resolve_charge_spin(atoms, charge, spin)
        data = self._make_batch([atoms], [q], [s])
        emb = self.model.features(data, self.backbone_precision)
        vec = torch.as_tensor(vector, device=self.device, dtype=torch.float32)
        out = chunked.predict_hvp(
            self.model.head,
            data,
            emb,
            vec,
            chunk_edges=chunk_edges,
            cutoff=cutoff,
            msg_cutoff=msg_cutoff,
            asr=asr,
        )
        return out.float().cpu().numpy()
