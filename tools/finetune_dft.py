#!/usr/bin/env python3
"""Self-contained DFT Hessian fine-tuning for frozen-backbone HIP-UMA checkpoints.

Keeps the UMA-S-1.2 backbone frozen (zero energy/force drift) and fine-tunes the
HIP Hessian head on wB97M-D4/def2-TZVPD reference Hessians with:
  - Block-RMSE Hessian loss on DFT training shards (.h5 / .npz)
  - Optional OMol25 autograd teacher replay to prevent large-molecule forgetting
  - Optional L2-SP weight anchoring toward the initial distilled head weights
  - AdamW with linear warmup + cosine decay, gradient clipping, and EMA
  - Periodic dev evaluation using mass-weighted Eckart Relative Frobenius error

Checkpoints saved to --out (best.pt, last.pt, ema_last.pt) use the standard
HIP-UMA format directly loadable by ``HIPUMAPredictor`` and ``SharedUMAHIPBackend``.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from ase import Atoms

from fairchem.core.frozen_hip.data import make_batch
from fairchem.core.frozen_hip.inference import LEGACY_HEAD_DEFAULTS
from fairchem.core.frozen_hip.losses import block_rmse
from fairchem.core.frozen_hip.metrics import PROJECTED_METRIC_NAMES, mass_weighted_eckart_totals
from fairchem.core.frozen_hip.model import FrozenHIP, parameter_hash
from fairchem.core.frozen_hip.readout import enable_projected_readout
from fairchem.core.frozen_hip.so2 import enable_block_so2
from tools.eval_dft import load_reference_dataset


def _make_training_batch(items: list[dict], device: str):
    natoms = np.array([len(it["atoms"]) for it in items], dtype=np.int64)
    h_flat = np.concatenate([it["hessian"].astype(np.float32).reshape(-1) for it in items])
    values = dict(
        natoms=natoms,
        atom_ptr=np.r_[0, np.cumsum(natoms)],
        atomic_numbers=np.concatenate([it["atoms"].get_atomic_numbers().astype(np.int64) for it in items]),
        coords=np.concatenate([it["atoms"].get_positions().astype(np.float32) for it in items]),
        charge=np.array([it["charge"] for it in items], dtype=np.int64),
        spin=np.array([it["spin"] for it in items], dtype=np.int64),
        omol_index=np.arange(len(items), dtype=np.int64),
        hessian=h_flat,
        hessian_ptr=np.r_[0, np.cumsum(9 * natoms * natoms)],
    )
    data = make_batch(values, np.arange(len(items)), include_hessian=True)
    pbc = data.pbc
    data.apply(lambda v: v if v is pbc else v.to(device, non_blocking=True))
    data.hip_sizes = natoms.tolist()
    return data


def _sample_batch(items: list[dict], weights: np.ndarray, rng: np.random.Generator, max_atoms: int, max_batch: int):
    batch = []
    atoms_sum = 0
    for _ in range(max_batch * 4):
        idx = int(rng.choice(len(items), p=weights))
        it = items[idx]
        n = len(it["atoms"])
        if batch and (atoms_sum + n > max_atoms or len(batch) >= max_batch):
            break
        batch.append(it)
        atoms_sum += n
        if len(batch) >= max_batch:
            break
    return batch


@torch.no_grad()
def _evaluate_dev(model: FrozenHIP, head: torch.nn.Module, dev_items: list[dict], backbone_precision: str, device: str, max_atoms: int):
    head.eval()
    rel_frobs = []
    eig_maes = []
    cos_v1s = []
    idx = 0
    while idx < len(dev_items):
        end = idx
        atom_sum = 0
        while end < len(dev_items) and (end == idx or atom_sum + len(dev_items[end]["atoms"]) <= max_atoms):
            atom_sum += len(dev_items[end]["atoms"])
            end += 1
        sub = dev_items[idx:end]
        data = _make_training_batch(sub, device)
        emb = model.features(data, backbone_precision)
        pred = head(data, emb)["hessian"].float().reshape(-1)
        widths = [9 * len(it["atoms"]) ** 2 for it in sub]
        offs = np.r_[0, np.cumsum(widths)]
        for j, it in enumerate(sub):
            a = it["atoms"]
            n = len(a)
            p_h = pred[int(offs[j]) : int(offs[j + 1])].double().cpu()
            t_h = torch.from_numpy(it["hessian"].astype(np.float64)).reshape(-1)
            _, rows = mass_weighted_eckart_totals(
                p_h,
                t_h,
                torch.from_numpy(a.get_positions().astype(np.float64)),
                torch.from_numpy(a.get_atomic_numbers().astype(np.int64)),
                [n],
                per_structure=True,
            )
            r = rows[0]
            if np.isfinite(r[2]):
                cos_v1s.append(float(r[0]))
                eig_maes.append(float(r[1]))
                rel_frobs.append(float(r[2]))
        idx = end
    return dict(
        n=len(rel_frobs),
        median_rel_frob=float(np.median(rel_frobs)) if rel_frobs else float("inf"),
        mean_rel_frob=float(np.mean(rel_frobs)) if rel_frobs else float("inf"),
        mean_eig_mae=float(np.mean(eig_maes)) if eig_maes else float("inf"),
        mean_abs_cos_v1=float(np.mean(cos_v1s)) if cos_v1s else 0.0,
    )


def _save_checkpoint(path: Path, base_state: dict, head: torch.nn.Module, step: int, meta: dict) -> None:
    payload = dict(base_state)
    payload["head"] = {k: v.detach().cpu() for k, v in head.state_dict().items()}
    payload["step"] = int(step)
    payload["finetune"] = meta
    torch.save(payload, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a frozen-backbone HIP-UMA head on DFT Hessians.")
    parser.add_argument("--config", type=Path, default=None, help="Optional JSON config providing default arguments")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Initial distilled HIP-UMA checkpoint (.pt)")
    parser.add_argument("--uma-path", type=Path, default=None, help="Optional local uma-s-1p2.pt backbone path")
    parser.add_argument("--train-data", type=Path, required=True, help="DFT training .h5/.npz file or directory")
    parser.add_argument("--dev-data", type=Path, required=True, help="DFT validation/dev .npz/.h5 file or directory")
    parser.add_argument("--replay-data", type=Path, default=None, help="Optional OMol25 autograd replay .h5/.npz file/dir")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for checkpoints and metrics.jsonl")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--l2sp", type=float, default=1e-4, help="L2-SP anchor strength toward initial head weights")
    parser.add_argument("--replay-weight", type=float, default=0.25, help="Weight on OMol25 teacher replay loss")
    parser.add_argument("--dft-size-power", type=float, default=0.5, help="Sample DFT structures proportional to min(N,80)^p")
    parser.add_argument("--ema", type=float, default=0.995)
    parser.add_argument("--max-atoms", type=int, default=512)
    parser.add_argument("--max-batch", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=125)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.config is not None:
        cfg = json.loads(args.config.read_text())
        for k, v in cfg.items():
            if hasattr(args, k):
                setattr(args, k, v)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.uma_path is not None:
        os.environ["HIP_UMA_BACKBONE_PATH"] = str(args.uma_path)
        from fairchem.core.calculate import pretrained_mlip

        bb_path = str(args.uma_path)
        orig = pretrained_mlip.pretrained_checkpoint_path_from_name
        pretrained_mlip.pretrained_checkpoint_path_from_name = (
            lambda name: bb_path if name == "uma-s-1p2" else orig(name)
        )

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    for k, v in LEGACY_HEAD_DEFAULTS.items():
        state.setdefault(k, v)

    model = FrozenHIP(
        args.device,
        layers=state["head_layers"],
        head_width_multiplier=state["head_width_multiplier"],
        backbone_graph_version=state.get("backbone_graph_version", 2),
        head_experts=state.get("head_experts", 0),
        head_charge_spin=state.get("head_charge_spin", False),
        **{k: state[k] for k in LEGACY_HEAD_DEFAULTS},
    )
    bb_hash = parameter_hash(model.backbone)
    if state.get("backbone_sha256") not in (None, bb_hash):
        raise ValueError(f"Backbone hash mismatch: {bb_hash} != {state['backbone_sha256']}")

    enable_block_so2(model.head, enabled=state.get("block_so2", False))
    enable_projected_readout(model.head, enabled=state.get("projected_readout", False))
    model.head.load_state_dict(state["head"], strict=True)
    model.head.train().requires_grad_(True)

    init_params = {k: v.detach().clone() for k, v in model.head.named_parameters()}
    ema_head = copy.deepcopy(model.head).eval().requires_grad_(False) if args.ema > 0 else None
    backbone_precision = state.get("backbone_precision", "fp16")

    train_items = load_reference_dataset(args.train_data)
    dev_items = load_reference_dataset(args.dev_data)
    replay_items = load_reference_dataset(args.replay_data) if args.replay_data is not None else []
    if not train_items or not dev_items:
        raise SystemExit("Both --train-data and --dev-data must contain at least one structure")

    sizes = np.array([min(len(it["atoms"]), 80) for it in train_items], dtype=np.float64)
    train_weights = np.power(sizes, args.dft_size_power)
    train_weights /= train_weights.sum()
    replay_weights = np.full(len(replay_items), 1.0 / len(replay_items)) if replay_items else None

    opt = torch.optim.AdamW(model.head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out / "metrics.jsonl"

    best_score = float("inf")
    finetune_meta = dict(
        source_checkpoint=str(args.checkpoint),
        steps=args.steps,
        lr=args.lr,
        l2sp=args.l2sp,
        replay_weight=args.replay_weight if replay_items else 0.0,
        ema=args.ema,
    )

    for step in range(1, args.steps + 1):
        if step <= args.warmup:
            lr_scale = step / max(args.warmup, 1)
        else:
            prog = (step - args.warmup) / max(args.steps - args.warmup, 1)
            lr_scale = args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = args.lr * lr_scale

        model.head.train()
        opt.zero_grad(set_to_none=True)

        batch = _sample_batch(train_items, train_weights, rng, args.max_atoms, args.max_batch)
        data = _make_training_batch(batch, args.device)
        with torch.no_grad():
            emb = model.features(data, backbone_precision)
        pred = model.head(data, emb)["hessian"].float().reshape(-1)
        loss_dft = block_rmse(pred, data.hessian.float().reshape(-1), data.hip_sizes)
        loss = loss_dft

        loss_replay_val = 0.0
        if replay_items and args.replay_weight > 0.0:
            rbatch = _sample_batch(replay_items, replay_weights, rng, args.max_atoms, args.max_batch)
            rdata = _make_training_batch(rbatch, args.device)
            with torch.no_grad():
                remb = model.features(rdata, backbone_precision)
            rpred = model.head(rdata, remb)["hessian"].float().reshape(-1)
            loss_rep = block_rmse(rpred, rdata.hessian.float().reshape(-1), rdata.hip_sizes)
            loss = loss + args.replay_weight * loss_rep
            loss_replay_val = float(loss_rep.detach().item())

        if args.l2sp > 0.0:
            l2sp_term = sum(((p - init_params[n]).square().sum() for n, p in model.head.named_parameters()))
            loss = loss + args.l2sp * l2sp_term

        loss.backward()
        if args.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.head.parameters(), args.grad_clip)
        opt.step()

        if ema_head is not None:
            with torch.no_grad():
                for p_ema, p in zip(ema_head.parameters(), model.head.parameters(), strict=True):
                    p_ema.lerp_(p.detach(), 1.0 - args.ema)

        if step % args.log_every == 0 or step == 1:
            rec = dict(
                event="train",
                step=step,
                lr=args.lr * lr_scale,
                loss_dft=float(loss_dft.detach().item()),
                loss_replay=loss_replay_val,
                loss_total=float(loss.detach().item()),
            )
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

        if step % args.eval_every == 0 or step == args.steps:
            eval_head = ema_head if ema_head is not None else model.head
            dev = _evaluate_dev(model, eval_head, dev_items, backbone_precision, args.device, args.max_atoms)
            rec = dict(event="dev", step=step, **dev)
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
            if dev["median_rel_frob"] < best_score:
                best_score = dev["median_rel_frob"]
                _save_checkpoint(args.out / "best.pt", state, eval_head, step, {**finetune_meta, "dev": dev})

    _save_checkpoint(args.out / "last.pt", state, model.head, args.steps, finetune_meta)
    if ema_head is not None:
        _save_checkpoint(args.out / "ema_last.pt", state, ema_head, args.steps, finetune_meta)


if __name__ == "__main__":
    main()
