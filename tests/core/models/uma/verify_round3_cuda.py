"""Compare the Round-3 CUDA path with the pre-change training code.

Run with python tests/core/models/uma/verify_round3_cuda.py from the checkout.
For a memory-access check, run under compute-sanitizer --target-processes all.
"""

from __future__ import annotations

import argparse
import copy
import logging
import os
import subprocess
import sys
import tarfile
import tempfile
import warnings
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
VARIANTS = {"v2-cut20": (20.0, "gaussian"), "v2-invr": (100.0, "inverse_distance")}


def make_batch(case):
    from fairchem.core.frozen_hip.packed import make_packed_batch

    rng = np.random.default_rng(31)
    if case == "dense":
        sizes = np.array([183])
        coords = rng.uniform(-1.5, 1.5, (183, 3)).astype(np.float32)
    else:
        lengths = np.array(
            [11.999, 12.001, 19.999, 20.001, 99.999, 100.001]
            if case == "cutoffs"
            else [25.0, 101.0],
            dtype=np.float32,
        )
        sizes = np.full(len(lengths), 2)
        coords = np.zeros((2 * len(lengths), 3), dtype=np.float32)
        coords[1::2, 0] = lengths
    n = len(coords)
    pairs = np.r_[0, np.cumsum(9 * sizes * (sizes - 1) // 2)]
    data = make_packed_batch(
        dict(
            natoms=sizes,
            atom_ptr=np.r_[0, np.cumsum(sizes)],
            pair_ptr=pairs,
            omol_index=np.arange(len(sizes)),
            atomic_numbers=rng.choice([1, 6, 7, 8, 9, 16], size=n),
            coords=coords,
            charge=np.zeros(len(sizes), dtype=np.int64),
            spin=np.ones(len(sizes), dtype=np.int64),
            features=rng.normal(0, 0.1, (n, 9, 128)).astype(np.float32),
            pair_targets=rng.normal(0, 0.05, pairs[-1]).astype(np.float32),
            diagonal_targets=rng.normal(0, 0.05, 6 * n).astype(np.float32),
            asymmetry_mse=np.zeros(len(sizes), np.float32),
        ),
        np.arange(len(sizes)),
    ).cuda()
    data.hip_sizes = sizes.tolist()
    data.hip_fused_graph = True
    data.hip_fused_loss = True
    return data


def make_head(cutoff, radial):
    from fairchem.core.frozen_hip.conditioning import enable_charge_spin_conditioning
    from fairchem.core.frozen_hip.edge_precision import (
        enable_fused_range_pack,
        enable_split_radial,
        enable_tuned_edge_kernels,
    )
    from fairchem.core.frozen_hip.precision import configure_head_precision
    from fairchem.core.frozen_hip.radial import (
        configure_radial_tile,
        enable_fused_radial,
    )
    from fairchem.core.frozen_hip.readout import enable_projected_readout
    from fairchem.core.frozen_hip.rotations import enable_fused_scatter
    from fairchem.core.frozen_hip.wigner import enable_fused_wigner
    from fairchem.core.models.uma.escn_md import Hessian_Head, eSCNMDBackbone

    torch.manual_seed(17)
    backbone = (
        eSCNMDBackbone(
            max_num_elements=100,
            sphere_channels=128,
            lmax=2,
            mmax=2,
            otf_graph=True,
            edge_channels=128,
            num_distance_basis=32,
            num_layers=1,
            hidden_channels=128,
            ff_type="spectral",
            norm_type="rms_norm_sh",
            act_type="gate",
            use_dataset_embedding=False,
            always_use_pbc=False,
            use_quaternion_wigner=True,
        )
        .cuda()
        .eval()
        .requires_grad_(False)
    )
    head = Hessian_Head(
        backbone,
        cutoff_hessian=cutoff,
        num_layers_hessian=2,
        width_multiplier=2,
        message_cutoff_hessian=12.0,
        readout_radial_mode=radial,
        structural_asr=True,
    ).cuda()
    head.requires_mole_routing = False
    head.skip_message_pairs = True
    enable_charge_spin_conditioning(head, mode="intensive_bounded")
    enable_projected_readout(head)
    enable_fused_scatter(head, segmented=True)
    configure_radial_tile(512)
    enable_fused_radial(head)
    enable_fused_wigner(head)
    configure_head_precision(head, "fp16-edge", radial_fp32_layers=2)
    enable_fused_range_pack(head)
    enable_split_radial(head)
    enable_tuned_edge_kernels(head)
    return backbone, head


def head_results():
    from fairchem.core.frozen_hip.packed import block_rmse

    results = {}
    for variant, (cutoff, radial) in VARIANTS.items():
        backbone, head = make_head(cutoff, radial)
        results[variant, "parameters"] = {
            name: (parameter.shape, parameter.dtype)
            for name, parameter in head.named_parameters()
        }
        for compiled in (False, True):
            if compiled:
                for block in head.blocks:
                    block.forward = torch.compile(
                        block.forward, fullgraph=True, dynamic=True
                    )
                head.projected_edge_irreps = torch.compile(
                    head.projected_edge_irreps, fullgraph=True, dynamic=True
                )
            for case in ("dense", "cutoffs", "empty"):
                os.environ["HIP_UMA_SPARSE_READOUT"] = str(int(case != "dense"))
                data = make_batch(case)
                torch.cuda.manual_seed(71)
                with torch.no_grad():
                    readout, message, _ = head._hessian_edge_features(data.clone())
                if case != "dense":
                    expected_message = 2 if case == "cutoffs" else 0
                    expected_readout = (
                        (6 if case == "cutoffs" else 0)
                        if radial == "gaussian"
                        else (12 if case == "cutoffs" else 4)
                    )
                    assert message[0].shape[1] == expected_message
                    assert readout[0].shape[1] == expected_readout
                geometry = tuple(
                    t.cpu()
                    for graph in (readout, message)
                    for t in (graph[0], *graph[2:])
                )
                roll_state = torch.cuda.get_rng_state()
                head.zero_grad(set_to_none=True)
                inputs = data.hip_features.detach().requires_grad_()
                torch.cuda.manual_seed(71)
                output = head(data, {"node_embedding": inputs, "batch": data.batch})
                loss = block_rmse(output["edge_blocks"], output["node_blocks"], data)
                loss.backward()
                results[variant, compiled, case] = {
                    "geometry": geometry,
                    "rng": roll_state,
                    "output": {k: v.detach().cpu() for k, v in output.items()},
                    "loss": loss.detach().cpu(),
                    "input_gradient": inputs.grad.cpu(),
                    "parameter_gradients": {
                        name: None if p.grad is None else p.grad.cpu()
                        for name, p in head.named_parameters()
                    },
                }
        del backbone, head
    return results


def grouped_results():
    from fairchem.core.frozen_hip.grouped_mole import grouped_linear
    from fairchem.core.models.uma.escn_moe import eSCNMDMoeBackbone
    from fairchem.core.models.uma.nn.mole import MOLEGlobals

    sizes = torch.tensor([0, 7, 63, 2, 97, 0], device="cuda")
    groups = torch.repeat_interleave(
        torch.arange(len(sizes), device="cuda"), sizes, output_size=169
    )
    edges = torch.arange(169, device="cuda").expand(2, -1)
    globals_ = MOLEGlobals(None, None)
    backbone = SimpleNamespace(
        num_experts=len(sizes), global_mole_tensors=globals_, hip_grouped_mole=True
    )
    weights = torch.randn(len(sizes), 128, 256, device="cuda")
    bias = torch.randn(128, device="cuda")
    outputs = {}
    with torch.no_grad():
        for half in (False, True):
            with torch.autocast("cuda", dtype=torch.float16, enabled=half):
                eSCNMDMoeBackbone.set_MOLE_sizes(backbone, len(sizes), groups, edges)
                for factor in (1, 2):
                    shape = (169, 256) if factor == 1 else (169, factor, 256)
                    x = torch.randn(shape, device="cuda")
                    outputs[half, factor] = grouped_linear(
                        x, weights, bias, globals_
                    ).cpu()
    return outputs


def verify_amp():
    from fairchem.core.frozen_hip.loss_scaling import AsyncScaledUpdate, scaled_update

    def setup():
        p = torch.nn.Parameter(torch.tensor([1.0, -2.0], device="cuda"))
        opt = torch.optim.AdamW([p], lr=0.01, fused=True)
        scaler = torch.amp.GradScaler("cuda", init_scale=1024, growth_interval=2)
        return p, opt, scaler

    p, optimizer, scaler = setup()
    ref, ref_optimizer, ref_scaler = setup()
    update = AsyncScaledUpdate(optimizer, scaler, [p])
    attempts = ("inf", "normal", "normal", "norm", "inf", "normal")
    for attempt in attempts:
        before = (p.detach().clone(), copy.deepcopy(optimizer.state_dict()))
        for param, opt, scale in (
            (p, optimizer, scaler),
            (ref, ref_optimizer, ref_scaler),
        ):
            opt.zero_grad(set_to_none=True)
            scale.scale(param.square().sum() * 9).backward()
            if attempt != "normal":
                param.grad.fill_(1e30 if attempt == "norm" else float("inf"))
        old_debug = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            norm = update.launch()
        finally:
            torch.cuda.set_sync_debug_mode(old_debug)
        # Queue a transfer before resolving the update, as the training loop does.
        torch.ones(2, pin_memory=True).to("cuda", non_blocking=True)
        accepted = update.resolve()
        ref_norm, ref_accepted = scaled_update(ref_optimizer, ref_scaler, [ref])
        assert accepted == ref_accepted == (attempt == "normal")
        torch.testing.assert_close(norm, ref_norm, rtol=0, atol=0, equal_nan=True)
        if not accepted:
            check_exact((p, optimizer.state_dict()), before, attempt)
        check_exact(
            (p, optimizer.state_dict(), scaler.state_dict()),
            (ref, ref_optimizer.state_dict(), ref_scaler.state_dict()),
            attempt,
        )


def check_exact(actual, expected, label, rtol=0, atol=0):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(
            actual, expected, rtol=rtol, atol=atol, msg=lambda msg: f"{label}\n{msg}"
        )
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys(), label
        for key, value in expected.items():
            check_exact(actual[key], value, f"{label}/{key}", rtol=rtol, atol=atol)
    elif isinstance(expected, (list, tuple)):
        for index, (a, b) in enumerate(zip(actual, expected, strict=True)):
            check_exact(a, b, f"{label}/{index}", rtol=rtol, atol=atol)
    else:
        assert actual == expected, f"{label}: {actual!r} != {expected!r}"


def verify_compiled_wigner():
    from fairchem.core.frozen_hip.wigner import (
        pack_enveloped_rotations,
        rotations,
    )

    l1 = torch.randn(73, 3, 3, device="cuda")
    l2 = torch.randn(73, 5, 5, device="cuda")
    env = torch.rand(73, device="cuda")
    ids = torch.arange(0, 73, 2, device="cuda")
    pack = torch.compile(pack_enveloped_rotations, fullgraph=True, dynamic=True)
    for selected in (None, ids, ids[:0]):
        weight = env if selected is None else env[selected]
        check_exact(
            pack(l1, l2, weight, selected),
            pack_enveloped_rotations(l1, l2, weight, selected),
            "compiled invr Wigner",
        )
    args = (
        torch.randn(73, 3, device="cuda"),
        env,
        env,
        torch.zeros(35, 4, device="cuda", dtype=torch.int32),
        torch.randn(35, 25, device="cuda"),
        20.0,
    )
    compiled = torch.compile(rotations, fullgraph=True, dynamic=True)
    check_exact(compiled(*args), rotations(*args), "compiled gaussian Wigner")


class CompileWarnings(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages = []

    def emit(self, record):
        msg = record.getMessage()
        if "record_function" in msg:
            return
        if record.name.startswith(
            ("torch._dynamo", "torch._inductor", "torch._higher_order_ops")
        ):
            self.messages.append(msg)


def worker(output, baseline):
    from verify_round2_cuda import test_radial, test_scatter

    torch.manual_seed(391)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    os.environ["HIP_UMA_FUSED_INVR_WIGNER"] = "1"
    os.environ["HIP_UMA_FACTOR_RADIAL"] = "0"
    loggers = [
        logging.getLogger(name)
        for name in (
            "torch._dynamo",
            "torch._inductor",
            "torch._higher_order_ops.triton_kernel_wrap",
        )
    ]
    handler = CompileWarnings()
    for logger in loggers:
        logger.addHandler(handler)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            results = head_results()
            results["grouped_mole"] = grouped_results()
            if not baseline:
                verify_amp()
                verify_compiled_wigner()
                for dtype, tol in ((torch.float16, 1e-3), (torch.float32, 1e-5)):
                    test_radial(dtype, tol, compiled=False)
                    test_scatter(dtype, tol, compiled=False)
        if not baseline:
            compiler_warnings = [
                str(w.message)
                for w in caught
                if any(
                    part in w.filename
                    for part in ("_dynamo", "_inductor", "triton_kernel_wrap")
                )
            ]
            if handler.messages or compiler_warnings:
                raise AssertionError("\n".join(handler.messages + compiler_warnings))
    finally:
        for logger in loggers:
            logger.removeHandler(handler)
    torch.save(results, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference", default="c95370e5", help="Git revision to compare"
    )
    parser.add_argument(
        "--baseline-src",
        type=Path,
        default=None,
        help="Optional pre-extracted baseline src/ directory (avoids git archive)",
    )
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--baseline", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("Round-3 verification requires CUDA")
    if args.worker:
        worker(args.worker, args.baseline)
        return

    with tempfile.TemporaryDirectory(prefix="hip-round3-") as tmp:
        path = Path(tmp)
        if args.baseline_src is not None:
            baseline_src = args.baseline_src
        else:
            archive = path / "baseline.tar"
            subprocess.run(
                ["git", "archive", "-o", str(archive), args.reference, "src"],
                cwd=ROOT,
                check=True,
            )
            with tarfile.open(archive) as source:
                source.extractall(path, filter="data")
            baseline_src = path / "src"
        for name, src, flags in (
            ("baseline", baseline_src, ["--baseline"]),
            ("round3", ROOT / "src", []),
        ):
            env = dict(os.environ)
            env["PYTHONPATH"] = os.pathsep.join(
                filter(None, (str(src), env.get("PYTHONPATH")))
            )
            subprocess.run(
                [sys.executable, __file__, "--worker", str(path / name), *flags],
                env=env,
                check=True,
            )
        actual = torch.load(path / "round3")
        expected = torch.load(path / "baseline")
        check_exact(actual, expected, "Round-3 CUDA parity", rtol=1e-4, atol=1e-5)
    print(
        "Both v2 variants matched the reference exactly. AMP and compile checks passed."
    )


if __name__ == "__main__":
    main()
