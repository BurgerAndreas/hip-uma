"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

Train a frozen UMA-s-1.2 plus HIP head with resumable distributed checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import signal
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from fairchem.core.frozen_hip.cache import AsyncFeatureCacheWriter, feature_namespace
from fairchem.core.frozen_hip.loss_scaling import (
    AsyncScaledUpdate,
    restore_loss_scale,
    scaled_update,
)
from fairchem.core.frozen_hip.losses import structure_block_rmse, structure_mae
from fairchem.core.frozen_hip.model import FrozenHIP, parameter_hash, structure_mse
from fairchem.core.frozen_hip.packed import (
    PackedHessianStream,
    block_mae,
    block_mse,
    block_rmse,
)
from fairchem.core.frozen_hip.precision import configure_head_precision
from fairchem.core.frozen_hip.rotations import enable_fused_rotations
from fairchem.core.frozen_hip.sequence import (
    PackedSequence,
    PlannedPackedDataset,
    capture_rng,
    digest_json,
    fixed_rng,
    pin_manifest,
    pin_validation_order,
    restore_rng,
    seed_rng,
    seed_update,
)
from fairchem.core.frozen_hip.tf32 import SCOPES, TF32Scope
from fairchem.core.frozen_hip.validation import (
    EvaluationStream,
    append_evaluation,
    load_last_head,
    load_manifest,
    monitoring_complete,
    sample_fingerprint,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=200000)
    p.add_argument("--duration", type=float, default=13200)
    p.add_argument("--python-switch-interval", type=float)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--compile-edge-limit", type=int, default=393216)
    p.add_argument("--fused-range-pack", action="store_true")
    p.add_argument("--split-radial", action="store_true")
    p.add_argument("--compiler-cache", type=Path)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument(
        "--loss", choices=("mse", "mae", "block-rmse", "mass-block-rmse"), default="mse"
    )
    p.add_argument("--profile-steps", type=int, default=0)
    p.add_argument("--profile-after", type=int, default=100)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--prefetch-factor", type=int, default=8)
    p.add_argument("--device-prefetch", action="store_true")
    p.add_argument("--threaded-prefetch", action="store_true")
    p.add_argument("--fast-packed-loader", action="store_true")
    p.add_argument("--packed-window-prefetch", action="store_true")
    p.add_argument("--packed-window-memory-gb", type=float, default=0.0)
    p.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--pair-budget",
        type=int,
        default=1000000000,
        help="Optional per-rank pair limit for the optimizer batch",
    )
    p.add_argument(
        "--microbatch-pairs",
        type=int,
        default=196608,
        help="Per-GPU quadratic work limit before gradient accumulation",
    )
    p.add_argument(
        "--max-batch", type=int, default=64, help="Global molecule cap across all ranks"
    )
    p.add_argument(
        "--max-atoms",
        type=int,
        default=2560,
        help="Global target atom budget across all ranks",
    )
    p.add_argument("--window-shards", type=int, default=8)
    p.add_argument("--layers", type=int, default=1)
    p.add_argument("--head-width-multiplier", type=int, default=1)
    p.add_argument("--cuda-graphs", action="store_true")
    p.add_argument("--cuda-graph-cache", type=int, default=2)
    p.add_argument("--final-validation-manifest", type=Path)
    p.add_argument(
        "--dataset-revision", default="7ce83e7425649619c9f85dad485bb2cfd7ee12bd"
    )
    p.add_argument("--head-experts", type=int, default=0)
    p.add_argument(
        "--head-charge-spin",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument(
        "--head-charge-spin-mode",
        choices=("extensive", "intensive_bounded"),
        default="intensive_bounded",
    )
    p.add_argument("--head-charge-spin-gain-scale", type=float, default=1.0)
    p.add_argument("--head-message-cutoff", type=float, default=12.0)
    p.add_argument("--head-readout-cutoff", type=float, default=20.0)
    p.add_argument(
        "--head-readout-radial",
        choices=("gaussian", "inverse_distance", "tapered_inverse_distance"),
        default="tapered_inverse_distance",
    )
    p.add_argument("--head-readout-envelope-scale", type=float, default=8.0)
    p.add_argument("--head-readout-taper-fraction", type=float, default=0.8)
    p.add_argument(
        "--head-structural-asr",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument("--checkpoint-every", type=int, default=500)
    p.add_argument("--validate-every", type=int, default=400000)
    p.add_argument("--validation-manifest", type=Path)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--per-structure-metrics", action="store_true")
    p.add_argument("--translation-projection", action="store_true")
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--data-seed", type=int, default=7)
    p.add_argument("--adopt-data-sequence", action="store_true")
    p.add_argument("--code-revision")
    p.add_argument("--execution-mode", choices=("general",), default="general")
    p.add_argument(
        "--head-precision",
        choices=("fp32", "bf16", "bf16-mlp", "fp16-edge"),
        default="fp32",
    )
    p.add_argument("--loss-scale", type=float)
    p.add_argument("--dynamic-loss-scale", action="store_true")
    p.add_argument("--loss-scale-growth-interval", type=int, default=2000)
    p.add_argument("--diagnose-gradients", action="store_true")
    p.add_argument("--replay-gradients", type=Path)
    p.add_argument("--benchmark-updates", type=int, default=0)
    p.add_argument(
        "--checkpoint-edges",
        type=int,
        help="Defaults to the microbatch pair limit plus one",
    )
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--resume", type=Path)
    p.add_argument("--feature-cache", type=Path)
    p.add_argument("--feature-cache-read-only", action="store_true")
    p.add_argument("--cache-memory-gb", type=float, default=16.0)
    p.add_argument("--packed-data", type=Path)
    p.add_argument("--fused-rotations", action="store_true")
    p.add_argument("--grouped-mole", action="store_true")
    p.add_argument("--fused-backbone", action="store_true")
    p.add_argument("--block-so2", action="store_true")
    p.add_argument("--projected-readout", action="store_true")
    p.add_argument("--backbone-precision", choices=("fp32", "fp16", "bf16"), default="fp32")
    p.add_argument("--train-base", action="store_true")
    p.add_argument("--base-lr", type=float, default=None)
    p.add_argument("--init-weights", type=Path, default=None)
    p.add_argument("--backbone-graph-version", type=int, choices=(1, 2, 4), default=2)
    p.add_argument("--tf32", action="store_true")
    p.add_argument(
        "--tf32-scope",
        choices=SCOPES,
        default="head-fp32",
        help=(
            "Region of --tf32. head-fp32 keeps the forward pass of the HIP head "
            "in strict FP32 and permits TF32 in the frozen backbone and in the "
            "backward pass. scoped also permits TF32 inside the head modules, "
            "but not in the radial MLPs and not in the code of the head forward "
            "itself; it needs an uncompiled head. full permits TF32 in the "
            "whole step. TF32 in the radial MLPs and in the projected readout "
            "changes the predicted Hessian, so a head trained with full needs "
            "TF32 at inference."
        ),
    )
    p.add_argument(
        "--radial-fp32-layers",
        type=int,
        choices=(0, 1, 2, 3),
        default=2,
        help=(
            "With --head-precision fp16-edge: first Linear layers of each "
            "radial MLP kept in FP32. FP16 in the first layer, which reads the "
            "Gaussian distance basis, changes the predicted Hessian. 0 is the "
            "mode of all runs before 2026-11-28."
        ),
    )
    p.add_argument(
        "--complete-message-graph",
        action="store_true",
        help=(
            "Head with a message cut-off: keep every pair in the message "
            "blocks, with a zero envelope beyond the cut-off. The default "
            "skips these pairs. Both forms give the same function."
        ),
    )
    p.add_argument("--compile-head", action="store_true")
    p.add_argument("--scaled-linear", action="store_true")
    p.add_argument("--fused-scatter", action="store_true")
    p.add_argument("--fused-wigner", action="store_true")
    p.add_argument("--fused-radial", action="store_true")
    p.add_argument("--radial-tile", type=int, choices=(64, 128, 256, 512), default=64)
    p.add_argument("--skinny-readout", action="store_true")
    p.add_argument("--tuned-edge-kernels", action="store_true")
    p.add_argument("--allow-fp16-cache", action="store_true")
    p.add_argument("--pack-features-fp16", action="store_true")
    p.add_argument(
        "--compile-mode",
        choices=("default", "max-autotune-no-cudagraphs"),
        default="default",
    )
    p.add_argument("--segmented-scatter", action="store_true")
    p.add_argument("--async-grad-check", action="store_true")
    p.add_argument("--stop-file", type=Path)
    # Resume a checkpoint that was saved for a smaller step target.
    p.add_argument("--extend-steps", action="store_true")
    p.add_argument("--refresh-data-every", type=int, default=0)
    args = p.parse_args()
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        p.error("--weight-decay must be finite and nonnegative")
    if args.tf32 and args.tf32_scope == "scoped" and args.compile_head:
        p.error("--tf32-scope scoped needs an uncompiled head; use head-fp32")
    if (
        not math.isfinite(args.packed_window_memory_gb)
        or args.packed_window_memory_gb < 0
    ):
        p.error("Packed window memory must be finite and nonnegative")
    if args.loss_scale is None:
        args.loss_scale = 1024.0 if args.head_precision == "fp16-edge" else 1.0
    if not math.isfinite(args.loss_scale) or args.loss_scale <= 0:
        p.error("Loss scale must be finite and positive")
    if args.loss_scale_growth_interval < 1:
        p.error("Loss scale growth interval must be positive")
    if args.dynamic_loss_scale and args.cuda_graphs:
        p.error("Dynamic loss scaling requires CUDA graphs disabled")
    if args.benchmark_updates and (not args.benchmark or args.benchmark_updates < 1):
        p.error("Benchmark update limit requires benchmark mode and a positive limit")
    if args.head_precision == "fp16-edge" and not all(
        (
            args.fused_rotations,
            args.fused_radial,
            args.block_so2,
            args.projected_readout,
            args.segmented_scatter,
        )
    ):
        p.error(
            "FP16 edge mode requires fused rotations, radial operations, block SO2, "
            "projected readout, and segmented scatter"
        )
    if args.skinny_readout and args.compile_head:
        p.error(
            "The skinny readout kernel cannot be compiled: use it without "
            "--compile-head"
        )
    if args.head_precision == "fp16-edge" and args.scaled_linear:
        p.error("FP16 edge mode cannot use adaptive scaled linear operations")
    if args.python_switch_interval is not None and (
        not math.isfinite(args.python_switch_interval)
        or args.python_switch_interval <= 0
    ):
        p.error("Python switch interval must be finite and positive")
    if args.split_radial and args.head_precision != "fp16-edge":
        p.error("Split radial gradients require FP16 edge precision")
    if args.fused_range_pack and args.head_precision != "fp16-edge":
        p.error("Fused range packing requires FP16 edge precision")
    if args.skinny_readout and args.head_precision != "fp16-edge":
        p.error("Skinny readout requires FP16 edge precision")
    if args.tuned_edge_kernels and args.head_precision != "fp16-edge":
        p.error("Tuned edge kernels require FP16 edge precision")
    if args.allow_fp16_cache and not args.packed_data:
        p.error("FP16 feature caches require packed targets")
    if args.pack_features_fp16 and not (args.packed_data and args.fast_packed_loader):
        p.error("FP16 feature packing requires the fast packed loader")
    if args.data_seed < 0:
        p.error("Data seed must be nonnegative")
    if args.refresh_data_every:
        p.error("Fixed training sequences require an immutable data inventory")
    if args.threaded_prefetch and not args.device_prefetch:
        p.error("Threaded prefetch requires device prefetch")
    if args.prefetch_factor < 1:
        p.error("Prefetch count must be positive")
    if args.segmented_scatter:
        args.fused_scatter = True
    if args.scaled_linear and args.head_precision != "fp32":
        p.error("Scaled linear operations require FP32 head precision")
    if args.fused_wigner and not args.fused_rotations:
        p.error("Fused Wigner geometry requires fused rotations")
    if args.fused_scatter and not args.fused_rotations:
        p.error("Fused scatter requires fused rotations")
    if args.fused_radial and (
        not args.fused_rotations or args.head_precision not in ("fp32", "fp16-edge")
    ):
        p.error(
            "Fused radial operations require fused rotations and FP32 or FP16 edge precision"
        )
    if args.head_width_multiplier < 1:
        p.error("Head width multiplier must be positive")
    if args.cuda_graphs and (not args.packed_data or not args.feature_cache_read_only):
        p.error("Training graphs require packed data and read-only cached features")
    if args.checkpoint_edges is None:
        args.checkpoint_edges = args.microbatch_pairs + 1
    if args.head_experts == 1 or args.head_experts < 0:
        p.error("Head experts must be zero (dense) or at least two")
    if args.head_experts and (
        args.layers < 1 or args.head_precision not in ("fp32", "fp16-edge")
    ):
        p.error("HIP MoLE needs a message block and FP32 or FP16 edge precision")
    return args


def main():
    args = parse_args()
    if args.python_switch_interval is not None:
        sys.setswitchinterval(args.python_switch_interval)
    cohort_path = args.validation_manifest or args.data / "validation_10000.json"
    cohort = load_manifest(cohort_path)
    final_cohort = (
        load_manifest(args.final_validation_manifest)
        if args.final_validation_manifest
        else cohort
    )
    if args.eval_only and not (args.output / "latest.pt").exists():
        raise FileNotFoundError("Final evaluation requires the last saved checkpoint")
    evaluation_state = None
    if args.eval_only:
        evaluation_state = torch.load(
            args.output / "latest.pt", map_location="cpu", weights_only=False
        )
        args.layers = evaluation_state.get("head_layers", args.layers)
        args.head_width_multiplier = evaluation_state.get("head_width_multiplier", 1)
        for key, default in (
            ("loss_name", "mse"),
            ("data_seed", 7),
            ("translation_projection", False),
            ("head_experts", 0),
            ("head_charge_spin", False),
            ("head_charge_spin_mode", "extensive"),
            ("head_charge_spin_gain_scale", 1.0),
            ("head_message_cutoff", None),
            ("head_readout_cutoff", 100.0),
            ("head_readout_radial", "gaussian"),
            ("head_readout_envelope_scale", 6.0),
            ("head_readout_taper_fraction", 0.8),
            ("head_structural_asr", False),
            ("head_precision", "fp32"),
            ("loss_scale", 1.0),
            ("backbone_precision", "fp32"),
            ("backbone_graph_version", 2),
            ("tf32", False),
            ("tf32_scope", "full"),
            ("radial_fp32_layers", 0),
            ("grouped_mole", False),
            ("block_so2", False),
            ("projected_readout", False),
            ("skinny_readout", False),
            ("tuned_edge_kernels", False),
            ("allow_fp16_cache", False),
            ("pack_features_fp16", False),
            ("compile_mode", "default"),
            ("fused_rotations", False),
            ("fused_backbone", False),
            ("scaled_linear", False),
            ("fused_scatter", False),
            ("fused_wigner", False),
            ("fused_radial", False),
            ("radial_tile", 64),
            ("segmented_scatter", False),
            ("fused_range_pack", False),
            ("split_radial", False),
        ):
            setattr(
                args,
                "loss" if key == "loss_name" else key,
                evaluation_state.get(key, default),
            )
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    if args.cache_memory_gb <= 0:
        raise ValueError("Feature cache memory budget must be positive")
    if args.microbatch_pairs < 1 or args.window_shards < 1:
        raise ValueError("Microbatch and shard-window limits must be positive")
    if args.max_batch < world or args.max_atoms < world:
        raise ValueError("Global batch limits must allow at least one item per rank")
    if args.max_batch % world or args.max_atoms % world:
        raise ValueError("Global batch limits must be divisible by the rank count")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    cache_namespace = ":".join(
        str(value)
        for value in (
            args.code_revision,
            args.layers,
            args.head_width_multiplier,
            args.head_precision,
            args.fused_range_pack,
            args.split_radial,
            args.compile_mode,
        )
    )
    if args.compiler_cache:
        from fairchem.core.frozen_hip.compiler_cache import load_compiler_cache

        loaded = load_compiler_cache(args.compiler_cache, cache_namespace)
        print(json.dumps(dict(event="compiler_cache_load", loaded=loaded)), flush=True)
    if args.cuda_graphs:
        # Older autograd versions retain a node's first CUDA stream. Keep that
        # stream capturable when later backward passes enter a CUDA graph.
        training_stream = torch.cuda.Stream(device=device)
        training_stream.wait_stream(torch.cuda.current_stream(device))
        torch.cuda.set_stream(training_stream)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.output.mkdir(parents=True, exist_ok=True)
    model = FrozenHIP(
        device,
        layers=args.layers,
        head_width_multiplier=args.head_width_multiplier,
        execution_mode=args.execution_mode,
        checkpoint_edges=args.checkpoint_edges,
        backbone_graph_version=args.backbone_graph_version,
        head_experts=args.head_experts,
        head_charge_spin=args.head_charge_spin,
        head_charge_spin_mode=args.head_charge_spin_mode,
        head_charge_spin_gain_scale=args.head_charge_spin_gain_scale,
        head_message_cutoff=args.head_message_cutoff,
        head_readout_cutoff=args.head_readout_cutoff,
        head_readout_radial=args.head_readout_radial,
        head_readout_envelope_scale=args.head_readout_envelope_scale,
        head_readout_taper_fraction=args.head_readout_taper_fraction,
        head_structural_asr=args.head_structural_asr,
        train_base=args.train_base,
    )
    frozen_hash = parameter_hash(model.backbone)
    for manifest in (cohort, final_cohort):
        if manifest.get("backbone_sha256") not in (None, frozen_hash):
            raise ValueError("Evaluation manifest uses another frozen backbone")
    if args.fused_backbone and not args.train_base:
        enable_fused_rotations(model.backbone)
    if args.grouped_mole and not args.train_base:
        from fairchem.core.frozen_hip.grouped_mole import enable_grouped_mole

        enable_grouped_mole(model.backbone)
    if args.block_so2:
        from fairchem.core.frozen_hip.so2 import enable_block_so2

        enable_block_so2(model.head)
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    cache_root = (
        args.feature_cache
        / feature_namespace(
            frozen_hash,
            tf32=args.tf32,
            backbone_precision=args.backbone_precision,
            grouped_mole=args.grouped_mole,
            backbone_graph_version=args.backbone_graph_version,
            fused_backbone=args.fused_backbone,
        )
        if args.feature_cache
        else None
    )
    cache_writer = (
        AsyncFeatureCacheWriter(
            cache_root, max_bytes=int(args.cache_memory_gb * (1 << 30))
        )
        if cache_root and not args.feature_cache_read_only
        else None
    )
    if args.fused_rotations:
        enable_fused_rotations(model.head)
    if args.projected_readout:
        from fairchem.core.frozen_hip.readout import enable_projected_readout

        enable_projected_readout(model.head)
    if args.fused_wigner:
        from fairchem.core.frozen_hip.wigner import enable_fused_wigner

        enable_fused_wigner(model.head)
    if args.fused_scatter:
        from fairchem.core.frozen_hip.rotations import enable_fused_scatter

        enable_fused_scatter(model.head, segmented=args.segmented_scatter)
    if args.scaled_linear:
        from fairchem.core.frozen_hip.linear import enable_scaled_linear

        enable_scaled_linear(model.head)
    if args.fused_radial:
        from fairchem.core.frozen_hip.radial import (
            configure_radial_tile,
            enable_fused_radial,
        )

        configure_radial_tile(args.radial_tile)
        enable_fused_radial(model.head)
    head = model.head
    tf32_scope = TF32Scope(head, args.tf32_scope)
    head.skip_message_pairs = not args.complete_message_graph
    configure_head_precision(
        head, args.head_precision, radial_fp32_layers=args.radial_fp32_layers
    )
    from fairchem.core.frozen_hip.edge_precision import enable_fused_range_pack

    enable_fused_range_pack(head, enabled=args.fused_range_pack)
    from fairchem.core.frozen_hip.edge_precision import enable_split_radial

    enable_split_radial(head, enabled=args.split_radial)
    if args.skinny_readout:
        from fairchem.core.frozen_hip.edge_precision import enable_skinny_readout

        enable_skinny_readout(head)
    if args.tuned_edge_kernels:
        from fairchem.core.frozen_hip.edge_precision import enable_tuned_edge_kernels

        enable_tuned_edge_kernels(head)
    if args.compile_head:
        from fairchem.core.frozen_hip.compilation import bounded_compile

        # The small head fits one gradient bucket. Avoid DDP graph splitting,
        # whose symbolic reshape handling fails for variable molecular graphs.
        torch._dynamo.config.optimize_ddp = False
        torch._dynamo.config.recompile_limit = 16
        for block in head.blocks:
            if not args.head_experts:
                block.forward = bounded_compile(
                    block.forward,
                    max_edges=args.compile_edge_limit,
                    mode=args.compile_mode,
                )
        if args.projected_readout:
            head.projected_edge_irreps = bounded_compile(
                head.projected_edge_irreps,
                max_edges=args.compile_edge_limit,
                mode=args.compile_mode,
            )
        else:
            head.edge_readout.forward_messages = bounded_compile(
                head.edge_readout.forward_messages,
                max_edges=args.compile_edge_limit,
                mode=args.compile_mode,
            )
    if args.train_base:
        base_lr = args.base_lr if args.base_lr is not None else args.lr * 0.1
        head_params = list(head.parameters())
        base_params = list(model.backbone.parameters())
        trainable_params = head_params + base_params
        optimizer = torch.optim.AdamW(
            [
                {"params": head_params, "lr": args.lr, "lr_scale": 1.0},
                {
                    "params": base_params,
                    "lr": base_lr,
                    "lr_scale": base_lr / args.lr if args.lr > 0 else 0.0,
                },
            ],
            lr=args.lr,
            weight_decay=args.weight_decay,
            fused=True,
        )
    else:
        trainable_params = list(head.parameters())
        optimizer = torch.optim.AdamW(
            trainable_params, lr=args.lr, weight_decay=args.weight_decay, fused=True
        )
    scaler = torch.amp.GradScaler(
        "cuda",
        init_scale=args.loss_scale,
        growth_interval=args.loss_scale_growth_interval,
        enabled=args.dynamic_loss_scale,
    )
    async_scaled_update = (
        AsyncScaledUpdate(optimizer, scaler, trainable_params)
        if args.dynamic_loss_scale
        and os.environ.get("HIP_UMA_ASYNC_AMP", "1") != "0"
        else None
    )
    skipped_updates = 0
    consecutive_overflows = 0
    initial_head_hash = parameter_hash(head)
    step = 0
    resume = (
        args.output / "latest.pt"
        if args.eval_only
        else args.resume or args.output / "latest.pt"
    )
    state = None
    if resume.exists():
        state = (
            evaluation_state
            if args.eval_only
            else torch.load(resume, map_location=device, weights_only=False)
        )
        if not args.train_base and not state.get("train_base", False):
            if state["backbone_sha256"] != frozen_hash:
                raise ValueError("Checkpoint backbone differs from the frozen UMA model")
        if not args.eval_only and state.get("validation_sample_ids_sha256") not in (
            None,
            cohort["sample_ids_sha256"],
        ):
            raise ValueError("Checkpoint evaluation cohort differs from this run")
        if state.get("final_validation_sample_ids_sha256") not in (
            None,
            final_cohort["sample_ids_sha256"],
        ):
            raise ValueError("Checkpoint final evaluation cohort differs")
        if state.get("translation_projection", False) != args.translation_projection:
            raise ValueError("Resume requires the same translation projection")
        if (
            args.head_precision == "fp16-edge"
            and state.get("head_precision", "fp32") == "fp16-edge"
            and state.get("radial_fp32_layers", 0) != args.radial_fp32_layers
        ):
            raise ValueError(
                "Resume requires the same radial precision: the checkpoint used "
                f"--radial-fp32-layers {state.get('radial_fp32_layers', 0)}"
            )
        if (
            args.tf32
            and state.get("tf32", False)
            and state.get("tf32_scope", "full") != args.tf32_scope
        ):
            raise ValueError(
                "Resume requires the same TF32 scope: the checkpoint used "
                f"--tf32-scope {state.get('tf32_scope', 'full')}"
            )
        if state.get("head_width_multiplier", 1) != args.head_width_multiplier:
            raise ValueError("Resume requires the same head width")
        if state.get("dataset_revision") != args.dataset_revision:
            raise ValueError("Resume requires the same dataset revision")
        if state.get("allow_fp16_cache", False) != args.allow_fp16_cache:
            raise ValueError("Resume requires the same feature cache storage precision")
        if state.get("pack_features_fp16", False) != args.pack_features_fp16:
            raise ValueError("Resume requires the same feature packing precision")
        if state.get("head_experts", 0) != args.head_experts:
            raise ValueError("Resume requires the same HIP expert count")
        if state.get("head_charge_spin", False) != args.head_charge_spin:
            raise ValueError("Resume requires the same charge/spin conditioning")
        if (
            state.get("head_charge_spin_mode", "extensive")
            != args.head_charge_spin_mode
        ):
            raise ValueError("Resume requires the same charge/spin conditioning mode")
        if state.get("head_message_cutoff") != args.head_message_cutoff:
            raise ValueError("Resume requires the same head message cutoff")
        if state.get("head_readout_cutoff", 100.0) != args.head_readout_cutoff:
            raise ValueError("Resume requires the same head readout cutoff")
        if state.get("head_readout_radial", "gaussian") != args.head_readout_radial:
            raise ValueError("Resume requires the same head readout radial mode")
        if (
            state.get("head_readout_taper_fraction", 0.8)
            != args.head_readout_taper_fraction
        ):
            raise ValueError("Resume requires the same head readout taper fraction")
        saved_loss = state.get("loss_name", "mse")
        if args.eval_only:
            args.loss = saved_loss
        elif saved_loss != args.loss and not args.benchmark:
            raise ValueError(
                "Checkpoint loss differs; use a separate output for a new loss"
            )
        head.load_state_dict(state["head"])
        if "backbone_state" in state:
            model.backbone.load_state_dict(state["backbone_state"])
        initial_head_hash = state.get("initial_head_sha256")
        if (
            not args.eval_only
            and not args.benchmark
            and state.get("target_steps") not in (None, args.steps)
            and not (args.extend_steps and state["target_steps"] < args.steps)
        ):
            raise ValueError("Checkpoint step target differs from this experiment")
        if not args.eval_only:
            if state.get("dynamic_loss_scale", False) != args.dynamic_loss_scale:
                raise ValueError("Resume requires the same loss scaling policy")
            if args.dynamic_loss_scale:
                reset_scale = getattr(
                    head, "edge_range_scaling", False
                ) and not state.get("edge_range_scaling", False)
                restore_loss_scale(
                    scaler,
                    state["grad_scaler"],
                    initial_scale=args.loss_scale if reset_scale else None,
                )
                if reset_scale and rank == 0:
                    print(
                        json.dumps(
                            dict(
                                event="precision_recovery",
                                step=state["step"],
                                previous_scale=state["grad_scaler"]["scale"],
                                loss_scale=args.loss_scale,
                                edge_range_scaling=True,
                            )
                        ),
                        flush=True,
                    )
            skipped_updates = state.get("skipped_updates", 0)
            optimizer.load_state_dict(state["optimizer"])
            if any(
                group["weight_decay"] != args.weight_decay
                for group in optimizer.param_groups
            ):
                raise ValueError("Checkpoint weight decay differs from this experiment")
        step = state["step"]
    elif args.init_weights is not None:
        init_state = torch.load(args.init_weights, map_location=device, weights_only=False)
        head.load_state_dict(init_state["head"])
        if "backbone_state" in init_state:
            model.backbone.load_state_dict(init_state["backbone_state"])
        if rank == 0:
            print(
                json.dumps(
                    dict(
                        event="init_weights",
                        path=str(args.init_weights),
                        source_step=init_state.get("step"),
                        has_backbone_state="backbone_state" in init_state,
                    )
                ),
                flush=True,
            )
    if world > 1:
        # Synchronize the small trainable head, never the frozen backbone.
        model.head = DistributedDataParallel(
            head, device_ids=[local], broadcast_buffers=False
        )

    def synchronized_inventory():
        inventory_root = args.packed_data or args.data
        pattern = "*.hip" if args.packed_data else "shards/*/*.verified.json"
        # Partition one immutable list on every rank while downloads add files.
        entries = (
            [
                str(p.relative_to(inventory_root))
                for p in sorted(inventory_root.glob(pattern))
            ]
            if rank == 0
            else None
        )
        message = [entries]
        if world > 1:
            dist.broadcast_object_list(message, src=0, device=device)
        return message[0]

    inventory = synchronized_inventory()

    sequence = None
    consumed_cursor = (0, 0, 0)
    sequence_updates = step
    sequence_prefix = None
    legacy_prefix_unverified = False
    last_batch_sha256 = None

    if rank == 0:
        pin_manifest(args.output, "monitor", cohort)
        pin_manifest(args.output, "final", final_cohort)
    if world > 1:
        dist.barrier()

    def loader():
        nonlocal \
            sequence, \
            consumed_cursor, \
            sequence_prefix, \
            legacy_prefix_unverified, \
            last_batch_sha256
        if not args.packed_data:
            raise ValueError("Restartable training requires prepared packed data")
        stream = PackedHessianStream(
            args.packed_data,
            rank=rank,
            world=world,
            seed=args.data_seed,
            max_batch=args.max_batch // world,
            max_atoms=args.max_atoms // world,
            pair_budget=args.microbatch_pairs,
            logical_pair_budget=args.pair_budget,
            markers=inventory,
            backbone_sha256=frozen_hash,
            backbone_precision=args.backbone_precision,
            backbone_graph_version=args.backbone_graph_version,
            fused_backbone=args.fused_backbone,
            tf32=args.tf32,
            grouped_mole=args.grouped_mole,
            feature_cache=cache_root,
            allow_fp16_cache=args.allow_fp16_cache,
            pack_features_fp16=args.pack_features_fp16,
            include_cache_metadata=not args.feature_cache_read_only,
            fast_packing=args.fast_packed_loader,
            prefetch_window=args.packed_window_prefetch,
            window_files=args.window_shards,
            window_memory_bytes=int(args.packed_window_memory_gb * 1024**3),
            ignore_packed_features=args.train_base,
        )
        sequence = PackedSequence(stream, seed=args.data_seed)
        saved = state.get("training_sequences") if state is not None else None
        if saved is not None:
            if len(saved) != world:
                raise ValueError("Resume requires the saved data rank topology")
            sequence.validate_state(saved[rank])
            if saved[rank]["updates"] != step:
                raise ValueError("Training cursor and optimizer step differ")
            sequence_prefix = saved[rank]["prefix_sha256"]
            last_batch_sha256 = saved[rank].get("last_batch_sha256")
            legacy_prefix_unverified = saved[rank].get(
                "legacy_prefix_unverified", False
            )
        elif step:
            if not args.adopt_data_sequence:
                raise ValueError(
                    "Legacy checkpoint has no data cursor; explicitly use --adopt-data-sequence once"
                )
            sequence.seek_updates(step)
            legacy_prefix_unverified = True
            if rank == 0:
                print(
                    json.dumps(
                        dict(
                            event="legacy_sequence_adoption",
                            step=step,
                            previous_order_unrecoverable=True,
                        )
                    ),
                    flush=True,
                )
        consumed_cursor = sequence.cursor
        if sequence_prefix is None:
            sequence_prefix = digest_json(
                dict(plan=sequence.plan_sha256, rank=rank, adopted_step=step)
            )
        kw = (
            {
                "multiprocessing_context": "spawn",
                "prefetch_factor": args.prefetch_factor,
                "persistent_workers": True,
            }
            if args.workers
            else {}
        )
        return DataLoader(
            PlannedPackedDataset(stream),
            sampler=sequence,
            batch_size=None,
            num_workers=args.workers,
            pin_memory=args.pin_memory,
            generator=torch.Generator().manual_seed(args.data_seed),
            **kw,
        )

    train_loader = None if args.eval_only else loader()
    train_iter = iter(train_loader) if train_loader is not None else None
    if not args.eval_only:
        if state is not None and state.get("rng_states") is not None:
            if len(state["rng_states"]) != world:
                raise ValueError("Resume requires the saved RNG rank topology")
            restore_rng(state["rng_states"][rank], device)
        else:
            seed_rng(args.data_seed)
    attempt_rng = None
    optimizer_in_progress = False
    stopping = False

    def stop_requested(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop_requested)
    signal.signal(signal.SIGUSR1, stop_requested)
    started = time.monotonic()
    window = started
    window_updates = 0
    metrics = torch.zeros(5, device=device, dtype=torch.float64)
    host_metrics = [0, 0, 0, 0]
    total_samples = 0
    retry_batches = None
    staged_batches = None
    staged_error = None
    model.train()

    profiler = None
    phase = nullcontext
    if args.profile_steps:
        if args.profile_steps < 0 or args.profile_after < 0:
            raise ValueError("Profile step limits must be nonnegative")
        from torch.profiler import ProfilerActivity, profile, record_function, schedule

        def write_trace(trace):
            trace.export_chrome_trace(str(args.output / f"profile-rank{rank}.json"))
            (args.output / f"profile-rank{rank}.txt").write_text(
                trace.key_averages().table(sort_by="self_cpu_time_total", row_limit=80)
            )

        profiler = profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            schedule=schedule(
                wait=args.profile_after, warmup=1, active=args.profile_steps, repeat=1
            ),
            on_trace_ready=write_trace,
        )
        phase = record_function
        profiler.start()

    def move(data):
        sizes = data.natoms.tolist()
        pbc = data.pbc
        # Record the uniform nonperiodic case before any device transfer.
        data.hip_nonperiodic = not bool(pbc.any())
        if args.packed_data and hasattr(data, "hip_features"):
            # Cached, complete HIP graphs need neither periodic cells nor CSD
            # inputs. Keep unused bookkeeping off the device transfer stream.
            for name in (
                "pos",
                "atomic_numbers",
                "charge",
                "spin",
                "atomic_numbers_full",
                "natoms",
                "batch",
                "batch_full",
                "hip_features",
                "hip_feature_scale",
                "hip_atom_ptr",
                "hip_edge_ptr",
                "hip_pair_ptr",
                "hip_pair_targets",
                "hip_diagonal_targets",
                "hip_asymmetry_mse",
                "hessian",
            ):
                value = getattr(data, name, None)
                if torch.is_tensor(value):
                    setattr(data, name, value.to(device, non_blocking=True))
        else:
            # Boolean periodic flags control Python branches in graph generation.
            data.apply(
                lambda value: (
                    value if value is pbc else value.to(device, non_blocking=True)
                )
            )
        data.hip_sizes = sizes
        data.hip_fused_loss = args.fused_rotations
        return data

    def device_iterator(source):
        if not args.device_prefetch:
            return source
        from fairchem.core.frozen_hip.prefetch import (
            DeviceBatchPrefetcher,
            ThreadedDeviceBatchPrefetcher,
        )

        if args.threaded_prefetch:
            return ThreadedDeviceBatchPrefetcher(source, move, device)
        return DeviceBatchPrefetcher(
            source, move, device, preload_next=async_scaled_update is None
        )

    if train_iter is not None:
        train_iter = device_iterator(train_iter)

    def predict(data):
        # Frozen inference can use FP16; trainable backbone keeps autograd enabled.
        backbone_grad_ctx = (
            nullcontext()
            if (args.train_base and model.training)
            else torch.no_grad()
        )
        with phase("frozen_backbone"), backbone_grad_ctx:
            if hasattr(data, "hip_features") and not (args.train_base and model.training):
                features = data.hip_features.float()
                scale = getattr(data, "hip_feature_scale", 1.0)
                if not isinstance(scale, (float, int)) or scale != 1.0:
                    features = features * scale
                emb = {
                    "node_embedding": features,
                    "batch": data.batch,
                }
            else:
                emb = model.features(data, args.backbone_precision)
                if cache_writer and model.training and not args.train_base:
                    with phase("feature_cache_store"):
                        cache_writer.store(data, emb["node_embedding"])
        from torch.utils.checkpoint import checkpoint

        def forward(x):
            # Activation checkpointing calls this again in the backward pass,
            # so the scope is set here and not around the first call.
            with (
                phase("hip_head"),
                tf32_scope.forward(strict=not model.training),
                torch.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=args.head_precision == "bf16"
                ),
            ):
                module = model.head if model.training else head
                result = module(data, {**emb, "node_embedding": x})
                return (
                    result if hasattr(data, "hip_pair_targets") else result["hessian"]
                )

        edges = sum(n * (n - 1) for n in data.hip_sizes)
        if model.training and edges >= args.checkpoint_edges:
            result = checkpoint(forward, emb["node_embedding"], use_reentrant=False)
        else:
            result = forward(emb["node_embedding"])
        if args.translation_projection:
            from fairchem.core.frozen_hip.translation import (
                project_blocks,
                project_dense,
            )

            if hasattr(data, "hip_pair_targets"):
                edge, node = project_blocks(
                    result["edge_blocks"], result["node_blocks"], data
                )
                result = {"edge_blocks": edge, "node_blocks": node}
            else:
                result = project_dense(result, data.hip_sizes)
        return result

    def training_loss(data):
        prediction = predict(data)
        if not hasattr(data, "hip_pair_targets"):
            raise ValueError("CUDA graphs require packed Hessian targets")
        function = {
            "mse": block_mse,
            "mae": block_mae,
            "block-rmse": block_rmse,
            "mass-block-rmse": block_rmse,
        }[args.loss]
        return function(
            prediction["edge_blocks"],
            prediction["node_blocks"],
            data,
            **({"mass_weighted": True} if args.loss == "mass-block-rmse" else {}),
        )

    if args.replay_gradients:
        if world != 1:
            raise ValueError("Gradient replay requires one GPU")
        state = torch.load(
            args.replay_gradients, map_location=device, weights_only=False
        )
        head.load_state_dict(state["head"])
        if "backbone_state" in state:
            model.backbone.load_state_dict(state["backbone_state"])
        reports = []
        for scale in (1024.0, 256.0, 64.0, 16.0, 1.0):
            optimizer.zero_grad(set_to_none=True)
            torch.set_rng_state(state["cpu_rng"].cpu())
            torch.cuda.set_rng_state(state["cuda_rng"].cpu())
            losses = []
            for data in state["batches"]:
                loss = training_loss(data)
                losses.append(float(loss.detach()))
                (loss * (len(data.hip_sizes) * scale / state["count"])).backward()
            gradients = {
                name: p.grad / scale
                for name, p in head.named_parameters()
                if p.grad is not None
            }
            bad = [name for name, g in gradients.items() if not torch.isfinite(g).all()]
            report = dict(
                scale=scale,
                head_precision=args.head_precision,
                losses=losses,
                nonfinite_parameters=bad,
                norm=float(
                    torch.linalg.vector_norm(
                        torch.stack([g.norm() for g in gradients.values()])
                    )
                ),
            )
            reports.append(report)
            print(json.dumps({"event": "gradient_replay", **report}), flush=True)
        (args.output / "gradient-replay.json").write_text(json.dumps(reports, indent=2))
        return

    graph_runner = None
    if args.cuda_graphs:
        if world != 1 or args.head_experts or args.profile_steps:
            raise ValueError(
                "Training graphs require one GPU, a dense head, and no profiler"
            )
        from fairchem.core.frozen_hip.graphs import TrainingGraphs

        graph_runner = TrainingGraphs(
            head.parameters(), training_loss, capacity=args.cuda_graph_cache
        )

    def save():
        if args.benchmark:
            return
        local_sequence = sequence.state(
            consumed_cursor, sequence_updates, sequence_prefix
        )
        local_sequence["legacy_prefix_unverified"] = legacy_prefix_unverified
        local_sequence["last_batch_sha256"] = last_batch_sha256
        sequence_states, rng_states = [local_sequence], [capture_rng(device)]
        if world > 1:
            sequence_states, rng_states = [None] * world, [None] * world
            dist.all_gather_object(sequence_states, local_sequence)
            dist.all_gather_object(rng_states, capture_rng(device))
        if rank != 0:
            return
        if not args.train_base:
            current_hash = parameter_hash(model.backbone)
            assert current_hash == frozen_hash
            assert all(p.grad is None for p in model.backbone.parameters())
        checkpoint = {
            "step": step,
            "training_sequences": sequence_states,
            "rng_states": rng_states,
            "data_seed": args.data_seed,
            "target_steps": args.steps,
            "weight_decay": args.weight_decay,
            "initial_head_sha256": initial_head_hash,
            "code_revision": args.code_revision,
            "head": head.state_dict(),
            "train_base": args.train_base,
            "optimizer": optimizer.state_dict(),
            "backbone": "uma-s-1p2",
            "backbone_sha256": parameter_hash(model.backbone) if args.train_base else frozen_hash,
            "head_layers": args.layers,
            "head_width_multiplier": args.head_width_multiplier,
            "final_validation_sample_ids_sha256": final_cohort["sample_ids_sha256"],
            "cuda_graphs": args.cuda_graphs,
            "dataset_revision": args.dataset_revision,
            "head_precision": args.head_precision,
            "edge_range_scaling": getattr(head, "edge_range_scaling", False),
            "translation_projection": args.translation_projection,
            "head_experts": args.head_experts,
            "head_charge_spin": args.head_charge_spin,
            "head_charge_spin_mode": args.head_charge_spin_mode,
            "head_charge_spin_gain_scale": args.head_charge_spin_gain_scale,
            "head_message_cutoff": args.head_message_cutoff,
            "head_readout_cutoff": args.head_readout_cutoff,
            "head_readout_radial": args.head_readout_radial,
            "head_readout_envelope_scale": args.head_readout_envelope_scale,
            "head_readout_taper_fraction": args.head_readout_taper_fraction,
            "head_structural_asr": args.head_structural_asr,
            "loss_scale": args.loss_scale,
            "dynamic_loss_scale": args.dynamic_loss_scale,
            "grad_scaler": scaler.state_dict(),
            "skipped_updates": skipped_updates,
            "tf32": args.tf32,
            "tf32_scope": args.tf32_scope,
            "radial_fp32_layers": args.radial_fp32_layers,
            "complete_message_graph": args.complete_message_graph,
            "backbone_precision": args.backbone_precision,
            "backbone_graph_version": args.backbone_graph_version,
            "fused_backbone": args.fused_backbone,
            "grouped_mole": args.grouped_mole,
            "expert_fp32_output": args.grouped_mole
            and args.backbone_precision == "fp16",
            "block_so2": args.block_so2,
            "projected_readout": args.projected_readout,
            "skinny_readout": args.skinny_readout,
            "tuned_edge_kernels": args.tuned_edge_kernels,
            "allow_fp16_cache": args.allow_fp16_cache,
            "pack_features_fp16": args.pack_features_fp16,
            "compile_mode": args.compile_mode,
            "compile_edge_limit": args.compile_edge_limit,
            "fused_rotations": args.fused_rotations,
            "fused_scatter": args.fused_scatter,
            "fused_wigner": args.fused_wigner,
            "fused_radial": args.fused_radial,
            "radial_tile": args.radial_tile,
            "segmented_scatter": args.segmented_scatter,
            "scaled_linear": args.scaled_linear,
            "available_shards": len(inventory),
            "inventory_sha256": hashlib.sha256(
                "\n".join(inventory).encode()
            ).hexdigest(),
            "seed": args.seed,
            "world_size": world,
            "loss_name": args.loss,
            "fused_range_pack": args.fused_range_pack,
            "split_radial": args.split_radial,
            "python_switch_interval": args.python_switch_interval,
            "loss": (
                "structure_mean_mse_eV2_Angstrom4"
                if args.loss == "mse"
                else "structure_mean_mae_symmetrized_eV_Angstrom2"
                if args.loss == "mae"
                else "structure_mean_mass_block_rmse_symmetrized_eV_Angstrom2_amu"
                if args.loss == "mass-block-rmse"
                else "structure_mean_block_rmse_symmetrized_eV_Angstrom2"
            ),
            "training_targets": "symmetrized"
            if args.loss != "mse"
            else "dense_original_mse",
            "global_batch_cap": args.max_batch,
            "global_atom_target": args.max_atoms,
            "sampler": "windowed_best_fit_atoms",
            "microbatch_pairs": args.microbatch_pairs,
            "validation_sample_ids_sha256": cohort["sample_ids_sha256"],
            "validation_samples": cohort["samples"],
            "validate_every": args.validate_every,
            "checkpoint_every": args.checkpoint_every,
        }
        if args.train_base:
            checkpoint["backbone_state"] = model.backbone.state_dict()
        temporary = args.output / "checkpoint.tmp"
        torch.save(checkpoint, temporary)
        temporary.replace(args.output / "latest.pt")
        print(
            json.dumps(
                {
                    "event": "checkpoint",
                    "step": step,
                    "frozen_backbone_verified": not args.train_base,
                }
            ),
            flush=True,
        )

    def evaluate_fixed(*, final=False):
        cohort = (
            load_manifest(args.final_validation_manifest)
            if final and args.final_validation_manifest
            else load_manifest(cohort_path)
        )
        if rank == 0:
            pin_manifest(args.output, "final" if final else "monitor", cohort)
        if world > 1:
            dist.barrier()
        if final and not cohort.get("complete", True):
            if rank == 0:
                row = dict(
                    event="final_evaluation_pending",
                    step=step,
                    reason="missing_labels",
                    required_samples=cohort["samples"],
                    available_samples=cohort.get("available_samples", 0),
                    sample_ids_sha256=cohort["sample_ids_sha256"],
                    from_last_checkpoint=True,
                )
                (args.output / "final_evaluation_pending.json").write_text(
                    json.dumps(row, indent=2) + "\n"
                )
                print(json.dumps(row), flush=True)
            return
        from fairchem.core.frozen_hip.metrics import (
            mass_weighted_eckart_totals,
            projected_metric_record,
        )

        model.eval()
        stream = EvaluationStream(
            args.data,
            cohort,
            rank=rank,
            world=world,
            max_batch=max(1, 32 // world),
            max_atoms=max(1, 1280 // world),
            pair_budget=196608,
        )
        val = torch.zeros(4, device=device, dtype=torch.float64)
        projected = torch.zeros(6, device=device, dtype=torch.float64)
        seen = []
        structure_rows = []
        with torch.no_grad():
            val_loader = DataLoader(
                stream,
                batch_size=None,
                num_workers=0,
                pin_memory=args.pin_memory,
                generator=torch.Generator().manual_seed(args.data_seed),
            )
            for host_data in val_loader:
                seen.extend(int(sid) for sid in host_data.sid)
                data = move(host_data)
                prediction = predict(data).float().reshape(-1)
                metric_result = mass_weighted_eckart_totals(
                    prediction,
                    data.hessian,
                    data.pos,
                    data.atomic_numbers,
                    data.hip_sizes,
                    per_structure=final and args.per_structure_metrics,
                )
                if final and args.per_structure_metrics:
                    batch_totals, batch_rows = metric_result
                    projected += batch_totals
                    structure_rows.extend(
                        [int(sid), int(n), *row]
                        for sid, n, row in zip(
                            host_data.sid, data.hip_sizes, batch_rows, strict=True
                        )
                    )
                else:
                    projected += metric_result
                error = prediction - data.hessian
                parts = error.split([9 * n * n for n in data.hip_sizes])
                val += torch.stack(
                    (
                        torch.stack([part.square().mean() for part in parts]).sum(),
                        torch.stack([part.abs().mean() for part in parts]).sum(),
                        error.new_tensor(len(data.hip_sizes)),
                        structure_block_rmse(prediction, data.hessian, data.hip_sizes)
                        * len(data.hip_sizes),
                    )
                ).double()
        identities = [seen]
        if world > 1:
            dist.all_reduce(val)
            dist.all_reduce(projected)
            identities = [None] * world
            dist.all_gather_object(identities, seen)
        ids = [value for partition in identities for value in partition]
        fingerprint = sample_fingerprint(ids)
        if (
            len(ids) != cohort["samples"]
            or len(set(ids)) != len(ids)
            or fingerprint != cohort["sample_ids_sha256"]
        ):
            raise ValueError("Evaluated samples differ from the fixed cohort")
        projected_record = projected_metric_record(projected, cohort["samples"])
        values = val.cpu().tolist()
        if final and args.per_structure_metrics:
            temporary = args.output / f"per_structure_rank{rank:04d}.csv.tmp"
            destination = args.output / f"per_structure_rank{rank:04d}.csv"
            with temporary.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    (
                        "sample_id",
                        "natoms",
                        "mass_weighted_eckart_abs_cos_v1",
                        "mass_weighted_eckart_eigenvalue_mae",
                        "mass_weighted_eckart_hessian_mae",
                        "mass_weighted_eckart_hessian_rmse",
                        "low3_overlap",
                        "prediction_negative_count",
                        "target_negative_count",
                    )
                )
                writer.writerows(structure_rows)
            temporary.replace(destination)
            if world > 1:
                dist.barrier()
        if rank == 0:
            order_hash = pin_validation_order(
                args.output, "final" if final else "monitor", ids
            )
            row = dict(
                validation_order_sha256=order_hash,
                validation_sequence_version=1,
                event="final_evaluation" if final else "validation",
                step=step,
                loss_name=args.loss,
                mse=values[0] / values[2],
                mae=values[1] / values[2],
                block_rmse=values[3] / values[2],
                samples=int(values[2]),
                sample_ids_sha256=fingerprint,
                from_last_checkpoint=final,
            )
            row.update(projected_record)
            if final:
                row["checkpoint"] = "latest.pt"
                row["checkpoint_sha256"] = hashlib.sha256(
                    (args.output / "latest.pt").read_bytes()
                ).hexdigest()
                temporary = args.output / "final_evaluation.tmp"
                temporary.write_text(json.dumps(row, indent=2) + "\n")
                temporary.replace(args.output / "final_evaluation.json")
                (args.output / "final_evaluation_pending.json").unlink(missing_ok=True)
            print(json.dumps(row), flush=True)
            append_evaluation(args.output / "evaluation.jsonl", row)
        model.train()

    def evaluate(*, final=False):
        with fixed_rng(args.data_seed, device):
            return evaluate_fixed(final=final)

    if rank == 0:
        public_config = {k: v for k, v in vars(args).items() if not isinstance(v, Path)}
        public_config.update(
            backbone="uma-s-1p2",
            backbone_sha256=frozen_hash,
            initial_head_sha256=initial_head_hash,
            head_parameters=sum(p.numel() for p in head.parameters()),
            world_size=world,
            validation=cohort["selection"],
            final_validation_samples=final_cohort["samples"],
            final_validation_sample_ids_sha256=final_cohort["sample_ids_sha256"],
            validation_samples=cohort["samples"],
            validation_sample_ids_sha256=cohort["sample_ids_sha256"],
            available_shards_at_start=len(inventory),
            training_samples=sequence.samples if sequence else None,
            training_sample_ids_sha256=sequence.contract["training_sample_ids_sha256"]
            if sequence
            else None,
            training_sequence_version=1,
            training_sequence_sha256=sequence.plan_sha256 if sequence else None,
            canonical_training_order_sha256=sequence.order_sha256 if sequence else None,
        )
        (args.output / "config.json").write_text(
            json.dumps(public_config, indent=2) + "\n"
        )
        print(json.dumps({"event": "training_start", **public_config}), flush=True)
    try:
        if (
            not args.eval_only
            and not args.benchmark
            and not stopping
            and step > 0
            and step % args.validate_every == 0
            and (step < args.steps or args.final_validation_manifest is not None)
        ):
            recorded = [
                monitoring_complete(args.output / "evaluation.jsonl", step, cohort)
                if rank == 0
                else None
            ]
            if world > 1:
                dist.broadcast_object_list(recorded, src=0, device=device)
            if not recorded[0]:
                evaluate()
                window = time.monotonic()
        while (
            not args.eval_only
            and step < args.steps
            and (not args.benchmark_updates or step < args.benchmark_updates)
        ):
            if time.monotonic() - started >= args.duration:
                stopping = True
            if (
                rank == 0
                and step % args.log_every == 0
                and args.stop_file
                and args.stop_file.exists()
            ):
                stopping = True
            if world > 1:
                stop = torch.tensor(int(stopping), device=device)
                dist.all_reduce(stop, op=dist.ReduceOp.MAX)
                should_stop = bool(stop.item())
            else:
                should_stop = stopping
            if should_stop:
                break
            with phase("data_load"):
                if retry_batches is not None:
                    host_batches, retry_batches = retry_batches, None
                elif staged_batches is not None:
                    host_batches, staged_batches = staged_batches, None
                elif staged_error is not None:
                    raise staged_error
                else:
                    host_batches = next(train_iter)
            if any(
                int(data.hip_sequence_update) != sequence_updates
                for data in host_batches
            ):
                raise ValueError("Training batches arrived outside the fixed sequence")
            next_cursor = tuple(int(x) for x in host_batches[0].hip_sequence_after)
            sample_ids = [int(sid) for data in host_batches for sid in data.sid]
            seed_update(args.data_seed, step)
            attempt_rng = capture_rng(device)
            local_count = sum(len(data.natoms) for data in host_batches)
            count = local_count
            if world > 1:
                count = torch.tensor(local_count, device=device, dtype=torch.float32)
                dist.all_reduce(count)
            optimizer.zero_grad(set_to_none=True)
            diagnostic_rng = (
                (torch.get_rng_state(), torch.cuda.get_rng_state())
                if args.diagnose_gradients
                or (args.dynamic_loss_scale and consecutive_overflows >= 15)
                else None
            )
            batch_losses = []
            update_loss = metrics[0].new_zeros(())
            update_counts = [0, 0, 0, 0]
            for micro_index, host_data in enumerate(host_batches):
                with phase("device_transfer"):
                    data = host_data if args.device_prefetch else move(host_data)
                b = len(data.hip_sizes)
                graph_loss = (
                    graph_runner.backward(data, b * args.loss_scale / count)
                    if graph_runner is not None
                    else None
                )
                if graph_loss is not None:
                    update_loss.add_(graph_loss, alpha=b)
                    update_counts[0] += b
                    update_counts[1] += sum(data.hip_sizes)
                    update_counts[2] += b
                    update_counts[3] += 1
                    host_batches[micro_index] = None
                    continue
                # Only the last microbatch synchronizes gradients. Every molecule
                # keeps its weight in the same global optimizer batch.
                context = (
                    model.head.no_sync()
                    if world > 1 and micro_index + 1 < len(host_batches)
                    else nullcontext()
                )
                with context:
                    prediction = predict(data)
                    with phase("hessian_loss"):
                        if hasattr(data, "hip_pair_targets"):
                            loss_function = {
                                "mse": block_mse,
                                "mae": block_mae,
                                "block-rmse": block_rmse,
                                "mass-block-rmse": block_rmse,
                            }[args.loss]
                            loss = loss_function(
                                prediction["edge_blocks"],
                                prediction["node_blocks"],
                                data,
                                **(
                                    {"mass_weighted": True}
                                    if args.loss == "mass-block-rmse"
                                    else {}
                                ),
                            )
                        else:
                            loss_function = {
                                "mse": structure_mse,
                                "mae": structure_mae,
                                "block-rmse": structure_block_rmse,
                                "mass-block-rmse": structure_block_rmse,
                            }[args.loss]
                            loss = loss_function(
                                prediction,
                                data.hessian,
                                data.hip_sizes,
                                **(
                                    {"numbers": data.atomic_numbers}
                                    if args.loss == "mass-block-rmse"
                                    else {}
                                ),
                            )
                    with phase("head_backward"):
                        weighted_loss = loss * (b * world / count)
                        if args.dynamic_loss_scale:
                            scaler.scale(weighted_loss).backward()
                        else:
                            (weighted_loss * args.loss_scale).backward()
                with phase("batch_metrics"):
                    update_loss.add_(loss.detach(), alpha=b)
                    update_counts[0] += b
                    update_counts[1] += sum(data.hip_sizes)
                    update_counts[2] += b if hasattr(data, "hip_features") else 0
                    update_counts[3] += 1
                if args.diagnose_gradients:
                    batch_losses.append(loss.detach())
                if not (args.diagnose_gradients or args.dynamic_loss_scale):
                    host_batches[micro_index] = None
                del prediction, loss, data, host_data
            warmup = min(1.0, (step + 1) / 500)
            progress = max(0.0, (step - 500) / max(1, args.steps - 500))
            lr = args.lr * warmup * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)
            for group in optimizer.param_groups:
                group["lr"] = lr * group.get("lr_scale", 1.0)
            if not args.dynamic_loss_scale and args.loss_scale != 1.0:
                torch._foreach_div_(
                    [p.grad for p in trainable_params if p.grad is not None],
                    args.loss_scale,
                )
            with phase("grad_clip"):
                if args.dynamic_loss_scale:
                    optimizer_in_progress = True
                    if async_scaled_update is None:
                        norm, finite = scaled_update(
                            optimizer, scaler, trainable_params
                        )
                    else:
                        norm = async_scaled_update.launch()
                        # Stage one batch while the update and status copy run.
                        next_step = step + 1
                        if (
                            staged_batches is None
                            and staged_error is None
                            and next_step < args.steps
                            and (
                                not args.benchmark_updates
                                or next_step < args.benchmark_updates
                            )
                            and (
                                not args.refresh_data_every
                                or next_step % args.refresh_data_every
                            )
                        ):
                            with phase("data_load"):
                                try:
                                    staged_batches = next(train_iter)
                                except Exception as error:
                                    # Resolve and commit this update before
                                    # surfacing a failure to load the next one.
                                    staged_error = error
                        finite = async_scaled_update.resolve()
                    optimizer_in_progress = finite
                else:
                    norm = torch.nn.utils.clip_grad_norm_(
                        trainable_params,
                        max_norm=10.0,
                        error_if_nonfinite=not (
                            args.diagnose_gradients or args.async_grad_check
                        ),
                    )
                if args.dynamic_loss_scale or args.diagnose_gradients:
                    if not args.dynamic_loss_scale:
                        finite = bool(torch.isfinite(norm))
                    if not finite:
                        if (
                            args.diagnose_gradients
                            and not (args.output / "overflow.pt").exists()
                        ):
                            torch.save(
                                dict(
                                    head=head.state_dict(),
                                    batches=host_batches,
                                    cpu_rng=diagnostic_rng[0],
                                    cuda_rng=diagnostic_rng[1],
                                    count=local_count,
                                    step=step,
                                    losses=[float(v) for v in batch_losses],
                                ),
                                args.output / "overflow.pt",
                            )
                        if not args.dynamic_loss_scale:
                            raise FloatingPointError(
                                f"Nonfinite HIP gradient at update {step + 1}"
                            )
                        old_scale = scaler.get_scale() * 2
                        skipped_updates += 1
                        consecutive_overflows += 1
                        event = dict(
                            event="gradient_overflow",
                            step=step,
                            skipped_updates=skipped_updates,
                            loss_scale=old_scale,
                            next_loss_scale=old_scale * 0.5,
                            retry_same_batch=True,
                            sample_ids=[
                                int(sid) for batch in host_batches for sid in batch.sid
                            ],
                        )
                        print(json.dumps(event), flush=True)
                        if consecutive_overflows >= 16 or old_scale < 1e-6:
                            # Retain the exact failed attempt for a numerical replay.
                            # Ordinary AMP retries need no extra RNG synchronization.
                            if diagnostic_rng is not None:
                                torch.save(
                                    dict(
                                        head=head.state_dict(),
                                        batches=host_batches,
                                        cpu_rng=diagnostic_rng[0],
                                        cuda_rng=diagnostic_rng[1],
                                        count=local_count,
                                        step=step,
                                    ),
                                    args.output / "terminal-overflow.pt",
                                )
                            raise FloatingPointError(
                                "Repeated nonfinite gradients at reduced loss scale"
                            )
                        optimizer.zero_grad(set_to_none=True)
                        retry_batches = host_batches
                        restore_rng(attempt_rng, device)
                        attempt_rng = None
                        del host_batches
                        continue
                elif args.async_grad_check:
                    torch._assert_async(torch.isfinite(norm), "Nonfinite HIP gradient")
            consecutive_overflows = 0
            metrics[0].add_(update_loss)
            host_metrics = [a + b for a, b in zip(host_metrics, update_counts)]
            del host_batches
            with phase("optimizer_step"):
                if not args.dynamic_loss_scale:
                    optimizer_in_progress = True
                    optimizer.step()
            if profiler is not None:
                profiler.step()
            step += 1
            consumed_cursor = next_cursor
            sequence_updates += 1
            sequence_prefix = digest_json([sequence_prefix, sample_ids])
            last_batch_sha256 = digest_json(sample_ids)
            attempt_rng = None
            optimizer_in_progress = False
            window_updates += 1
            total_samples += local_count
            if step % args.log_every == 0:
                torch.cuda.synchronize()
                metrics[1:].copy_(torch.tensor(host_metrics, dtype=torch.float64))
                if world > 1:
                    dist.all_reduce(metrics)
                elapsed = time.monotonic() - window
                values = metrics.cpu().tolist()
                if rank == 0:
                    row = {
                        "event": "train",
                        "wall_time": time.time(),
                        "step_seconds": elapsed / window_updates,
                        "window_updates": window_updates,
                        "training_sequence_sha256": sequence.plan_sha256,
                        "training_sequence_prefix_sha256": sequence_prefix,
                        "training_batch_sha256": last_batch_sha256,
                        "training_next_cursor": list(consumed_cursor),
                        "mean_microbatches_per_gpu_step": values[4]
                        / (window_updates * world),
                        "mean_global_batch": values[1] / window_updates,
                        "mean_global_atoms": values[2] / window_updates,
                        "step": step,
                        "loss_scale": scaler.get_scale()
                        if args.dynamic_loss_scale
                        else args.loss_scale,
                        "skipped_updates": skipped_updates,
                        "cuda_graph_hits": graph_runner.hits if graph_runner else 0,
                        "cuda_graph_captures": graph_runner.captures
                        if graph_runner
                        else 0,
                        "loss_name": args.loss,
                        args.loss.replace("-", "_"): values[0] / values[1],
                        "samples_s": values[1] / elapsed,
                        "atoms_s": values[2] / elapsed,
                        "lr": lr,
                        "peak_GB": torch.cuda.max_memory_allocated() / 1e9,
                        "peak_reserved_GB": torch.cuda.max_memory_reserved() / 1e9,
                        "cached_feature_fraction": values[3] / values[1],
                    }
                    print(json.dumps(row), flush=True)
                    with (args.output / "metrics.jsonl").open("a") as f:
                        f.write(json.dumps(row) + "\n")
                metrics.zero_()
                host_metrics = [0, 0, 0, 0]
                window_updates = 0
                window = time.monotonic()
            if step % args.checkpoint_every == 0:
                save()
                if world > 1:
                    dist.barrier()
            if (
                not args.benchmark
                and step % args.validate_every == 0
                and (step < args.steps or args.final_validation_manifest is not None)
            ):
                evaluate()
                window = time.monotonic()
            if args.refresh_data_every and step % args.refresh_data_every == 0:
                updated = synchronized_inventory()
                if updated != inventory:
                    if args.workers:
                        train_iter._shutdown_workers()
                    inventory = updated
                    train_loader = loader()
                    train_iter = device_iterator(iter(train_loader))
                    if rank == 0:
                        print(
                            json.dumps(
                                {
                                    "event": "data_inventory_refresh",
                                    "step": step,
                                    "verified_shards": len(inventory),
                                }
                            ),
                            flush=True,
                        )
    finally:
        if profiler is not None:
            profiler.stop()
        # Stop the infinite loader before interpreter and CUDA teardown. Held-out
        # evaluation is bounded and uses the main process rather than abandoned
        # multiprocessing prefetch queues.
        if not args.benchmark and not args.eval_only and not optimizer_in_progress:
            if attempt_rng is not None:
                restore_rng(attempt_rng, device)
            save()
        if (args.workers or args.device_prefetch) and train_iter is not None:
            try:
                train_iter._shutdown_workers()
            except RuntimeError as error:
                # Workers can abort while discarding queued tensor transfers.
                # Only tolerate that failure after intentional loader shutdown.
                # Exceptions raised during training still propagate normally.
                if "DataLoader worker" not in str(error):
                    raise
                print(
                    json.dumps(
                        {"event": "loader_shutdown_warning", "error": str(error)}
                    ),
                    flush=True,
                )
        if cache_writer is not None:
            cache_writer.close()
    # Allocation timeouts only checkpoint. Final evaluation happens at the
    # training target, or through an explicit evaluation-only invocation.
    if not args.benchmark and (step >= args.steps or args.eval_only):
        if world > 1:
            dist.barrier()
        if args.train_base:
            state = torch.load(
                args.output / "latest.pt", map_location=device, weights_only=False
            )
            head.load_state_dict(state["head"])
            if "backbone_state" in state:
                model.backbone.load_state_dict(state["backbone_state"])
        else:
            state = load_last_head(head, args.output / "latest.pt", frozen_hash, device)
        step = state["step"]
        torch.backends.cuda.matmul.allow_tf32 = state.get("tf32", False)
        args.data_seed = state.get("data_seed", 7)
        args.head_precision = state.get("head_precision", "fp32")
        args.translation_projection = state.get("translation_projection", False)
        args.head_experts = state.get("head_experts", 0)
        args.head_charge_spin = state.get("head_charge_spin", False)
        args.head_charge_spin_mode = state.get("head_charge_spin_mode", "extensive")
        args.head_charge_spin_gain_scale = state.get("head_charge_spin_gain_scale", 1.0)
        args.head_message_cutoff = state.get("head_message_cutoff")
        args.head_readout_cutoff = state.get("head_readout_cutoff", 100.0)
        args.head_readout_radial = state.get("head_readout_radial", "gaussian")
        args.head_readout_envelope_scale = state.get("head_readout_envelope_scale", 6.0)
        args.head_readout_taper_fraction = state.get("head_readout_taper_fraction", 0.8)
        args.head_structural_asr = state.get("head_structural_asr", False)
        args.backbone_precision = state.get("backbone_precision", "fp32")
        args.backbone_graph_version = state.get("backbone_graph_version", 2)
        model.backbone.radius_pbc_version = args.backbone_graph_version
        enable_fused_rotations(
            model.backbone, enabled=state.get("fused_backbone", False)
        )
        if state.get("grouped_mole", False) or args.grouped_mole:
            from fairchem.core.frozen_hip.grouped_mole import enable_grouped_mole

            enable_grouped_mole(
                model.backbone, enabled=state.get("grouped_mole", False)
            )
        enable_fused_rotations(head, enabled=state.get("fused_rotations", False))
        from fairchem.core.frozen_hip.so2 import enable_block_so2

        enable_block_so2(head, enabled=state.get("block_so2", False))
        from fairchem.core.frozen_hip.readout import enable_projected_readout

        enable_projected_readout(head, enabled=state.get("projected_readout", False))
        from fairchem.core.frozen_hip.linear import enable_scaled_linear
        from fairchem.core.frozen_hip.rotations import enable_fused_scatter

        enable_scaled_linear(head, enabled=state.get("scaled_linear", False))
        if state.get("fused_scatter", False):
            enable_fused_scatter(head, segmented=state.get("segmented_scatter", False))
        from fairchem.core.frozen_hip.wigner import enable_fused_wigner

        enable_fused_wigner(head, enabled=state.get("fused_wigner", False))
        from fairchem.core.frozen_hip.radial import (
            configure_radial_tile,
            enable_fused_radial,
        )

        configure_radial_tile(state.get("radial_tile", 64))
        enable_fused_radial(head, enabled=state.get("fused_radial", False))
        configure_head_precision(
            head,
            args.head_precision,
            radial_fp32_layers=state.get("radial_fp32_layers", 0),
        )
        enable_fused_range_pack(head, enabled=state.get("fused_range_pack", False))
        enable_split_radial(head, enabled=state.get("split_radial", False))
        from fairchem.core.frozen_hip.edge_precision import enable_skinny_readout

        enable_skinny_readout(head, enabled=state.get("skinny_readout", False))
        from fairchem.core.frozen_hip.edge_precision import enable_tuned_edge_kernels

        enable_tuned_edge_kernels(head, enabled=state.get("tuned_edge_kernels", False))
        evaluate(final=True)
    if rank == 0:
        if not args.train_base:
            assert parameter_hash(model.backbone) == frozen_hash
        summary = {
            "step": step,
            "samples_rank0": total_samples,
            "seconds": time.monotonic() - started,
            "frozen_backbone_verified": not args.train_base,
            "train_base": args.train_base,
            "world_size": world,
        }
        (args.output / "session.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({"event": "session_complete", **summary}), flush=True)
        if args.compiler_cache:
            from fairchem.core.frozen_hip.compiler_cache import save_compiler_cache

            saved = save_compiler_cache(args.compiler_cache, cache_namespace)
            print(
                json.dumps(dict(event="compiler_cache_save", saved=saved)), flush=True
            )
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
