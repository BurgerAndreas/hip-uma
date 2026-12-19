#!/usr/bin/env python3
"""Evaluate a HIP-UMA checkpoint against reference DFT Hessians.

Supports:
  - Packed DFT validation `.npz` files (arrays: natoms, atom_ptr, atomic_numbers,
    coords, charge, spin/mult, hessian_ptr, hessian_dft or hessian)
  - Individual `.npz` files (arrays: numbers/atomic_numbers, positions/coords, hessian)
  - HDF5 `.h5` shard files or directories containing `.h5` / `.npz` files

Reports the canonical mass-weighted Eckart-projected metrics:
  1. mass_weighted_eckart_eigenvalue_mae   [eV / (amu A^2)]
  2. mass_weighted_eckart_abs_cos_v1       [dimensionless]
  3. mass_weighted_eckart_relative_frobenius [dimensionless]
plus optional diagnostics (hessian_mae, hessian_rmse, low3_subspace_overlap).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from ase import Atoms

from fairchem.core.frozen_hip.inference import HIPUMAPredictor
from fairchem.core.frozen_hip.metrics import (
    PROJECTED_METRIC_NAMES,
    mass_weighted_eckart_totals,
)


def _load_npz(path: Path) -> list[dict]:
    z = np.load(path, allow_pickle=False)
    keys = set(z.files)
    if "natoms" in keys and "atom_ptr" in keys:
        natoms = np.asarray(z["natoms"], dtype=np.int64)
        aptr = np.asarray(z["atom_ptr"], dtype=np.int64)
        nums = np.asarray(z["atomic_numbers" if "atomic_numbers" in keys else "numbers"], dtype=np.int64)
        coords = np.asarray(z["coords" if "coords" in keys else "positions"], dtype=np.float64)
        charges = np.asarray(z["charge"], dtype=np.int64) if "charge" in keys else np.zeros(len(natoms), dtype=np.int64)
        spin_key = "spin" if "spin" in keys else ("mult" if "mult" in keys else None)
        spins = np.asarray(z[spin_key], dtype=np.int64) if spin_key else np.ones(len(natoms), dtype=np.int64)
        h_key = next((k for k in ("hessian_dft", "dft_hessian", "hessian") if k in keys), None)
        if h_key is None:
            raise KeyError(f"{path}: no Hessian array found in {sorted(keys)}")
        h_flat = np.asarray(z[h_key], dtype=np.float64).reshape(-1)
        hptr = np.asarray(z["hessian_ptr"], dtype=np.int64) if "hessian_ptr" in keys else np.r_[0, np.cumsum(9 * natoms * natoms)]
        ids = z["sample_id"] if "sample_id" in keys else (z["omol_index"] if "omol_index" in keys else np.arange(len(natoms)))
        items = []
        for i, n in enumerate(natoms):
            a0, a1 = int(aptr[i]), int(aptr[i + 1])
            h0, h1 = int(hptr[i]), int(hptr[i + 1])
            items.append(
                dict(
                    sample_id=str(ids[i]),
                    atoms=Atoms(numbers=nums[a0:a1], positions=coords[a0:a1]),
                    charge=int(charges[i]),
                    spin=int(spins[i]),
                    hessian=h_flat[h0:h1].reshape(3 * int(n), 3 * int(n)),
                )
            )
        return items

    nums = np.asarray(z["numbers" if "numbers" in keys else "atomic_numbers"], dtype=np.int64)
    pos = np.asarray(z["positions" if "positions" in keys else "coords"], dtype=np.float64)
    h_key = next((k for k in ("hessian", "hessian_dft", "dft_hessian") if k in keys), None)
    if h_key is None:
        raise KeyError(f"{path}: no Hessian array found in {sorted(keys)}")
    n = len(nums)
    return [
        dict(
            sample_id=path.stem,
            atoms=Atoms(numbers=nums, positions=pos),
            charge=int(z["charge"]) if "charge" in keys else 0,
            spin=int(z["spin"]) if "spin" in keys else (int(z["mult"]) if "mult" in keys else 1),
            hessian=np.asarray(z[h_key], dtype=np.float64).reshape(3 * n, 3 * n),
        )
    ]


def _load_h5(path: Path) -> list[dict]:
    import h5py

    items = []
    with h5py.File(path, "r") as f:
        if "natoms" in f and "atom_ptr" in f:
            natoms = np.asarray(f["natoms"], dtype=np.int64)
            aptr = np.asarray(f["atom_ptr"], dtype=np.int64)
            nums = np.asarray(f["atomic_numbers"], dtype=np.int64)
            coords = np.asarray(f["coords"], dtype=np.float64)
            charges = np.asarray(f["charge"], dtype=np.int64) if "charge" in f else np.zeros(len(natoms), dtype=np.int64)
            spins = np.asarray(f["spin" if "spin" in f else "mult"], dtype=np.int64) if ("spin" in f or "mult" in f) else np.ones(len(natoms), dtype=np.int64)
            h_key = next((k for k in ("hessian_dft", "dft_hessian", "hessian") if k in f), None)
            if h_key is None:
                raise KeyError(f"{path}: no Hessian dataset found")
            h_ds = f[h_key]
            hptr = np.asarray(f["hessian_ptr"], dtype=np.int64) if "hessian_ptr" in f else np.r_[0, np.cumsum(9 * natoms * natoms)]
            for i, n in enumerate(natoms):
                a0, a1 = int(aptr[i]), int(aptr[i + 1])
                h0, h1 = int(hptr[i]), int(hptr[i + 1])
                items.append(
                    dict(
                        sample_id=f"{path.stem}:{i}",
                        atoms=Atoms(numbers=nums[a0:a1], positions=coords[a0:a1]),
                        charge=int(charges[i]),
                        spin=int(spins[i]),
                        hessian=np.asarray(h_ds[h0:h1], dtype=np.float64).reshape(3 * int(n), 3 * int(n)),
                    )
                )
        else:
            for key in sorted(f.keys()):
                g = f[key]
                nums = np.asarray(g["atomic_numbers" if "atomic_numbers" in g else "numbers"], dtype=np.int64)
                pos = np.asarray(g["coords" if "coords" in g else "positions"], dtype=np.float64)
                h_key = next((k for k in ("hessian", "hessian_dft", "dft_hessian") if k in g), None)
                if h_key is None:
                    continue
                n = len(nums)
                items.append(
                    dict(
                        sample_id=f"{path.stem}:{key}",
                        atoms=Atoms(numbers=nums, positions=pos),
                        charge=int(g.attrs.get("charge", g["charge"][()] if "charge" in g else 0)),
                        spin=int(g.attrs.get("spin", g.attrs.get("mult", g["spin"][()] if "spin" in g else 1))),
                        hessian=np.asarray(g[h_key], dtype=np.float64).reshape(3 * n, 3 * n),
                    )
                )
    return items


def load_reference_dataset(path: Path) -> list[dict]:
    if path.is_dir():
        items: list[dict] = []
        for p in sorted(path.iterdir()):
            if p.suffix == ".npz":
                items.extend(_load_npz(p))
            elif p.suffix in (".h5", ".hdf5"):
                items.extend(_load_h5(p))
        return items
    if path.suffix == ".npz":
        return _load_npz(path)
    if path.suffix in (".h5", ".hdf5"):
        return _load_h5(path)
    raise ValueError(f"Unsupported reference format: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a HIP-UMA checkpoint on reference DFT Hessians.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to HIP-UMA checkpoint (.pt)")
    parser.add_argument("--uma-path", type=Path, default=None, help="Optional path to local uma-s-1p2.pt backbone")
    parser.add_argument("--ref", type=Path, required=True, help="Reference DFT .npz/.h5 file or directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-atoms", type=int, default=2048, help="Max atoms per inference batch")
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only the first N structures (0 = all)")
    parser.add_argument("--out-csv", type=Path, default=None, help="Optional per-structure CSV output path")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional summary JSON output path")
    args = parser.parse_args()

    items = load_reference_dataset(args.ref)
    if args.limit > 0:
        items = items[: args.limit]
    if not items:
        raise SystemExit(f"No structures loaded from {args.ref}")

    predictor = HIPUMAPredictor(args.checkpoint, uma_path=args.uma_path, device=args.device)
    preds = predictor.predict_batch(
        [it["atoms"] for it in items],
        charges=[it["charge"] for it in items],
        spins=[it["spin"] for it in items],
        max_atoms=args.max_atoms,
        symmetrize=True,
    )

    per_rows = []
    metric_cols = list(PROJECTED_METRIC_NAMES) + ["low3_subspace_overlap", "pred_n_imag", "ref_n_imag"]
    for it, h_pred in zip(items, preds, strict=True):
        atoms = it["atoms"]
        n = len(atoms)
        _, rows = mass_weighted_eckart_totals(
            torch.from_numpy(h_pred.astype(np.float64)).reshape(-1),
            torch.from_numpy(it["hessian"].astype(np.float64)).reshape(-1),
            torch.from_numpy(atoms.get_positions().astype(np.float64)),
            torch.from_numpy(atoms.get_atomic_numbers().astype(np.int64)),
            [n],
            per_structure=True,
        )
        row = {"sample_id": it["sample_id"], "natoms": n, "charge": it["charge"], "spin": it["spin"]}
        for col, val in zip(metric_cols, rows[0], strict=True):
            row[col] = float(val)
        per_rows.append(row)

    summary = {"n_structures": len(per_rows), "checkpoint": str(args.checkpoint), "ref": str(args.ref)}
    for col in PROJECTED_METRIC_NAMES + ("low3_subspace_overlap",):
        vals = np.array([r[col] for r in per_rows if np.isfinite(r[col])], dtype=np.float64)
        summary[f"{col}_mean"] = float(np.mean(vals)) if len(vals) else float("nan")
        summary[f"{col}_median"] = float(np.median(vals)) if len(vals) else float("nan")

    if args.out_csv is not None:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_rows)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
