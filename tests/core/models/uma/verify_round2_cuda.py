"""Check the Round 2 HIP-UMA CUDA kernels and training step without pytest."""

from __future__ import annotations

import logging
import os
from unittest.mock import patch

import numpy as np
import torch

DEVICE = "cuda"
MODES = (3, 4, 2)
M_TO_L = (0, 5, 1, 3, 8, 6, 2, 4, 7)
L_TO_M = (0, 2, 6, 3, 7, 1, 5, 8, 4)
RADIAL_ROWS = (0, 1, 2, 3, 4, 3, 4, 5, 5)


def random_tensor(*shape, dtype=torch.float32, scale=0.125):
    return (torch.randn(shape, device=DEVICE) * scale).to(dtype)


def check(label, actual, expected, tol):
    if actual.shape != expected.shape:
        raise AssertionError(f"{label}: {actual.shape} != {expected.shape}")
    error = (actual.float() - expected.float()).abs().amax().item()
    if not error < tol:
        raise AssertionError(f"{label}: max abs diff {error:.6g} >= {tol:g}")


def compile_if_requested(operation, compiled):
    return (
        torch.compile(operation, fullgraph=True, dynamic=True)
        if compiled
        else operation
    )


def make_edges(nodes, subset=False):
    ids = torch.arange(nodes, device=DEVICE)
    source = ids.repeat(nodes)
    target = ids.repeat_interleave(nodes)
    keep = source != target
    if subset:
        keep &= ((source + target) % 7 != 0) & (source > 0) & (target > 0)
    return torch.stack((source[keep], target[keep]))


def rotations(edges):
    degrees = torch.tensor((0, 1, 1, 1, 2, 2, 2, 2, 2), device=DEVICE)
    return random_tensor(edges, 9, 9) * (degrees[:, None] == degrees)


def dense_radial(x, w, edges, radial):
    pair = torch.cat((x[edges[0]], x[edges[1]]), dim=-1)
    rotated = (w @ pair)[:, L_TO_M, :]
    return (
        rotated * radial.reshape(edges.shape[1], 6, 2 * x.shape[-1])[:, RADIAL_ROWS, :]
    )


def test_radial(dtype, tol, compiled):
    import triton
    from torch.library import wrap_triton

    from fairchem.core.frozen_hip.edge_precision import (
        split_mixed_radial,
        split_mixed_radial_grad,
    )
    from fairchem.core.frozen_hip.radial import _forward
    from fairchem.core.frozen_hip.radial_segmented import (
        radial_target_offsets,
        reciprocal_indices,
        segmented_radial_dx,
    )

    def split_forward(x, w, edges, radial):
        if dtype == torch.float16:
            return split_mixed_radial(x, w, edges, radial)
        e, c = edges.shape[1], x.shape[-1]
        out0, out1, out2 = (x.new_empty((e, m, 2 * c)) for m in MODES)
        wrap_triton(_forward)[(min(e, 8192), triton.cdiv(2 * c, 64))](
            x, w, edges, radial, out0, e, c, 64, 8192, out1, out2, True, num_warps=2
        )
        return out0, out1, out2

    def split_backward(x, w, edges, radial, g0, g1, g2):
        return split_mixed_radial_grad(x, w, edges, radial, g0, g1, g2, True, False)

    def segmented(w, edges, radial, g0, g1, g2, ptr, reverse, nodes):
        return segmented_radial_dx(
            w,
            edges,
            radial,
            g0,
            nodes,
            128,
            8,
            g1,
            g2,
            ptr=ptr,
            reverse=reverse,
        )

    forward = compile_if_requested(split_forward, compiled)
    backward = compile_if_requested(split_backward, compiled)
    segmented_backward = compile_if_requested(segmented, compiled)
    channels = 129
    for nodes, subset in ((32, False), (101, True)):
        edges = make_edges(nodes, subset)
        e = edges.shape[1]
        w = rotations(e)
        x = random_tensor(nodes, 9, channels)
        radial = random_tensor(e, 12 * channels, dtype=dtype)
        # Also exercise a mode stride that depends on the runtime edge count.
        d_modes = random_tensor(9, e, 4 * channels, dtype=dtype).transpose(0, 1)
        d_modes = d_modes[..., ::2]
        g0, g1, g2 = d_modes.split(MODES, dim=1)
        g1 = g1.contiguous()
        x_ref, r_ref = (
            x.detach().requires_grad_(),
            radial.float().detach().requires_grad_(),
        )
        reference = dense_radial(x_ref, w, edges, r_ref)
        dx_ref, dr_ref = torch.autograd.grad(reference, (x_ref, r_ref), d_modes.float())
        check(
            "modal radial forward",
            torch.cat(forward(x, w, edges, radial), 1),
            reference.to(dtype),
            tol,
        )
        dx, dr = backward(x, w, edges, radial, g0, g1, g2)
        check("modal radial dX (atomic)", dx, dx_ref, tol)
        check("modal radial dR", dr, dr_ref.to(dtype), tol)
        ptr = radial_target_offsets(edges, nodes)
        reverse = reciprocal_indices(edges, nodes) if subset else None
        dx = segmented_backward(w, edges, radial, g0, g1, g2, ptr, reverse, nodes)
        check("modal radial dX (segmented)", dx, dx_ref, tol)


def test_scatter(dtype, tol, compiled):
    from fairchem.core.frozen_hip.edge_precision import MixedBackend
    from fairchem.core.frozen_hip.scatter import rotate_gather
    from fairchem.core.models.uma.triton.custom_ops import (
        _kernel_permute_wigner_inv_edge_to_node_bwd_dx,
    )

    def scatter(g0, g1, g2, w, edges, nodes, offset):
        return backend.permute_wigner_inv_edge_to_node(
            (g0, g1, g2), w, edges, nodes, offset
        )

    def inverse_edge_gradient(g, w):
        output = torch.empty_like(g)
        _kernel_permute_wigner_inv_edge_to_node_bwd_dx(g, w, output)
        return output

    backend = MixedBackend(segmented=True)
    nodes, c, offset = 101, 129, 3
    edges = make_edges(nodes, subset=True) + offset
    target = edges[1] - offset
    w = rotations(edges.shape[1])
    # Keep the groups as slices of an edge-major buffer with interleaved channels.
    messages = random_tensor(edges.shape[1], 9, 2 * c, dtype=dtype)[..., ::2]
    g0, g1, g2 = messages.split(MODES, dim=1)
    modes = tuple(
        mode.detach().requires_grad_()
        for mode in (g0, g1.unflatten(1, (2, 2)), g2.unflatten(1, (2, 1)))
    )
    actual = compile_if_requested(scatter, compiled)(*modes, w, edges, nodes, offset)
    reference = actual.new_zeros(actual.shape).index_add(
        0, target, w @ messages[:, M_TO_L, :].float()
    )
    check("modal scatter forward", actual, reference, tol)
    gradient = random_tensor(nodes, 9, c)
    grad_modes = torch.autograd.grad(actual, modes, gradient)
    grad_m = torch.cat(
        (grad_modes[0], grad_modes[1].flatten(1, 2), grad_modes[2].flatten(1, 2)), 1
    )
    edge_grad = gradient[target].contiguous()
    grad_ref = (w.transpose(1, 2) @ edge_grad)[:, L_TO_M, :]
    check("Wigner backward SPLIT=True", grad_m, grad_ref.to(dtype), tol)
    gradient = gradient.to(dtype)
    edge_grad = gradient[target].contiguous()
    grad_ref = (w.transpose(1, 2) @ edge_grad.float())[:, L_TO_M, :].to(dtype)
    gathered = compile_if_requested(rotate_gather, compiled)(gradient, w, edges, offset)
    check("Wigner backward SPLIT=False GATHER=True", gathered, grad_ref, tol)
    rotated = compile_if_requested(inverse_edge_gradient, compiled)(edge_grad, w)
    check("Wigner backward SPLIT=False GATHER=False", rotated, grad_ref, tol)


def test_species(dtype, tol, compiled):
    from fairchem.core.frozen_hip.radial_species import add_species
    from fairchem.core.models.uma.nn.radial import (
        RadialMLP,
        SpeciesRadialInput,
    )

    e, n_species, c = 257, 19, 128
    source = torch.arange(2 * e, device=DEVICE)[::2] % n_species
    target = (source.square() + 3) % n_species
    # Stride the indices and transpose the table storage independently of the values.
    source, target = (
        torch.stack((ids, torch.zeros_like(ids)), dim=1)[:, 0]
        for ids in (source, target)
    )
    hidden, src, dst = (
        random_tensor(c, n, dtype=dtype).t().detach().requires_grad_()
        for n in (e, n_species, n_species)
    )
    grad = random_tensor(e, c, dtype=dtype, scale=0.03125)
    got = compile_if_requested(add_species, compiled)(hidden, src, dst, source, target)
    # The intermediate addition in the reference rounds in the input dtype.
    ref = hidden + src[source] + dst[target]
    check("species addition", got, ref, tol)
    got_grads = torch.autograd.grad(got, (hidden, src, dst), grad)
    ref_grads = torch.autograd.grad(ref, (hidden, src, dst), grad)
    for name, a, b in zip(
        ("dH", "dSource", "dTarget"), got_grads, ref_grads, strict=True
    ):
        check(f"species {name}", a, b, tol)

    if dtype != torch.float32:
        return
    # Production factorization keeps the first GEMM in FP32. Use unequal slice widths,
    # repeated species and a learned bias, and compare every slice of first.weight.grad.
    model = RadialMLP([32 + 13 + 21, c, 48]).to(DEVICE)
    gaussian = random_tensor(e, 32).requires_grad_()
    src_embed = random_tensor(n_species, 13).requires_grad_()
    dst_embed = random_tensor(n_species, 21).requires_grad_()
    inputs = SpeciesRadialInput(gaussian, source, target, src_embed, dst_embed)
    operands = (gaussian, src_embed, dst_embed, *model.parameters())
    ref = model(torch.cat((gaussian, src_embed[source], dst_embed[target]), dim=1))
    got = compile_if_requested(model, compiled)(inputs)
    check("factored radial MLP", got, ref, 1e-5)
    gradient = random_tensor(e, 48, scale=0.00390625)
    actual = torch.autograd.grad(got, operands, gradient)
    expected = torch.autograd.grad(ref, operands, gradient)
    names = (
        "gaussian",
        "source embedding",
        "target embedding",
        *dict(model.named_parameters()),
    )
    for name, a, b in zip(names, actual, expected, strict=True):
        check(f"factored radial MLP d/{name}", a, b, 1e-5)


def make_batch(channels):
    from fairchem.core.frozen_hip.packed import make_packed_batch

    sizes = np.array([11, 19, 24])
    atoms = int(sizes.sum())
    pair_ptr = np.r_[0, np.cumsum(9 * sizes * (sizes - 1) // 2)]
    rng = np.random.default_rng(87)
    data = make_packed_batch(
        dict(
            natoms=sizes,
            atom_ptr=np.r_[0, np.cumsum(sizes)],
            pair_ptr=pair_ptr,
            omol_index=np.arange(len(sizes)),
            atomic_numbers=rng.choice([1, 6, 7, 8, 9, 16], size=atoms),
            coords=rng.uniform(-0.75, 0.75, (atoms, 3)),
            charge=np.zeros(len(sizes)),
            spin=np.ones(len(sizes)),
            features=rng.normal(0, 0.25, (atoms, 9, channels)).astype(np.float32),
            pair_targets=rng.normal(0, 0.125, pair_ptr[-1]).astype(np.float32),
            diagonal_targets=rng.normal(0, 0.125, 6 * atoms).astype(np.float32),
            asymmetry_mse=np.zeros(len(sizes), np.float32),
        ),
        np.arange(len(sizes)),
    )
    data.hip_sizes = sizes.tolist()
    return data.cuda()


def test_head(compiled):
    from fairchem.core.frozen_hip.edge_precision import (
        enable_split_radial,
    )
    from fairchem.core.frozen_hip.packed import block_rmse
    from fairchem.core.frozen_hip.precision import (
        configure_head_precision,
    )
    from fairchem.core.frozen_hip.radial import enable_fused_radial
    from fairchem.core.frozen_hip.readout import (
        enable_projected_readout,
    )
    from fairchem.core.frozen_hip.rotations import (
        enable_fused_rotations,
        enable_fused_scatter,
    )
    from fairchem.core.frozen_hip.wigner import enable_fused_wigner
    from fairchem.core.models.uma.escn_md import (
        Hessian_Head,
        eSCNMDBackbone,
    )
    from fairchem.core.models.uma.nn.radial import SpeciesRadialInput

    channels = 32
    backbone = (
        eSCNMDBackbone(
            max_num_elements=100,
            sphere_channels=channels,
            lmax=2,
            mmax=2,
            otf_graph=True,
            edge_channels=32,
            num_distance_basis=32,
            num_layers=1,
            hidden_channels=64,
            use_dataset_embedding=False,
            always_use_pbc=False,
            use_quaternion_wigner=True,
        )
        .cuda()
        .eval()
        .requires_grad_(False)
    )
    dense = Hessian_Head(backbone, cutoff_hessian=4.5, width_multiplier=2).cuda()
    optimized = Hessian_Head(backbone, cutoff_hessian=4.5, width_multiplier=2).cuda()
    optimized.load_state_dict(dense.state_dict())
    for head in (dense, optimized):
        head.requires_mole_routing = False
    enable_fused_rotations(optimized)
    enable_fused_scatter(optimized, segmented=True)
    enable_fused_radial(optimized)
    enable_fused_wigner(optimized)
    enable_projected_readout(optimized)
    configure_head_precision(optimized, "fp16-edge", radial_fp32_layers=2)

    data = make_batch(channels)

    def run(head, *, fused):
        head.zero_grad(set_to_none=True)
        batch = data.clone()
        batch.hip_fused_graph = fused
        batch.hip_fused_loss = fused
        features = batch.hip_features.detach().requires_grad_()
        torch.cuda.manual_seed(31)
        result = head(batch, {"node_embedding": features, "batch": batch.batch})
        outputs = result["edge_blocks"], result["node_blocks"]
        loss = block_rmse(*outputs, batch)
        loss.backward()
        grads = {"node embedding": features.grad.detach()}
        grads.update(
            (name, parameter.grad.detach())
            for name, parameter in head.named_parameters()
            if parameter.requires_grad
        )
        return tuple(value.detach() for value in (*outputs, loss)), grads

    with patch.dict(
        os.environ, {"HIP_UMA_SPARSE_READOUT": "0", "HIP_UMA_FACTOR_RADIAL": "0"}
    ):
        dense_values, dense_grads = run(dense, fused=False)
        mixed_values, mixed_grads = run(optimized, fused=True)
        enable_split_radial(optimized)
        # Keep the same compile boundaries as frozen_hip.train.
        for block in optimized.blocks:
            block.forward = compile_if_requested(block.forward, compiled)
        optimized.projected_edge_irreps = compile_if_requested(
            optimized.projected_edge_irreps, compiled
        )

        for factor in (False, True):
            os.environ["HIP_UMA_FACTOR_RADIAL"] = str(int(factor))
            batch = data.clone()
            torch.cuda.manual_seed(31)
            readout, messages, _ = optimized._hessian_edge_features(batch)
            if any(
                isinstance(graph[1], SpeciesRadialInput) != factor
                for graph in (readout, messages)
            ):
                raise AssertionError(
                    f"Species factorization did not dispatch as requested ({factor=})"
                )
            values, grads = run(optimized, fused=True)
            for name, value, dense_ref, mixed_ref in zip(
                ("edge blocks", "node blocks", "block_rmse"),
                values,
                dense_values,
                mixed_values,
                strict=True,
            ):
                torch.testing.assert_close(
                    value, dense_ref, rtol=1e-2, atol=2e-3, msg=f"{factor=} {name}"
                )
                check(
                    f"head {factor=} {name} vs unfactored FP16-edge",
                    value,
                    mixed_ref,
                    1e-3,
                )

            for reference, label, limit in (
                (dense_grads, "dense FP32", 0.02),
                (mixed_grads, "unfactored FP16-edge", 0.01),
            ):
                if grads.keys() != reference.keys():
                    raise AssertionError(f"{label}: different gradient keys")
                for name, grad in grads.items():
                    torch.testing.assert_close(
                        grad,
                        reference[name],
                        rtol=0.02,
                        atol=0.002,
                        msg=f"{factor=} {name} gradient vs {label}",
                    )
                delta = sum(
                    (grad - reference[name]).square().sum()
                    for name, grad in grads.items()
                )
                norm = sum(grad.square().sum() for grad in reference.values())
                relative = (delta / norm).sqrt().item()
                if not relative < limit:
                    raise AssertionError(
                        f"{factor=} gradient error vs {label}: {relative:.4%} >= {limit:.0%}"
                    )


class MutationWarnings(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages = []

    def emit(self, record):
        message = record.getMessage()
        if (
            "identify_mutated_tensors" in message
            or "Incorrect number of arguments passed to kernel" in message
        ):
            self.messages.append(message)


def main():
    if not torch.cuda.is_available():
        raise SystemExit("Round 2 verification requires CUDA")

    torch.manual_seed(391)
    torch.set_float32_matmul_precision("highest")
    logger = logging.getLogger("torch._higher_order_ops.triton_kernel_wrap")
    warnings = MutationWarnings()
    logger.addHandler(warnings)
    try:
        for compiled in (False, True):
            mode = "compiled" if compiled else "eager"
            for dtype, tol in ((torch.float16, 1e-3), (torch.float32, 1e-5)):
                test_radial(dtype, tol, compiled)
                test_scatter(dtype, tol, compiled)
                test_species(dtype, tol, compiled)
                print(
                    f"{mode} {dtype}: radial, segmented dX, scatter, Wigner and species passed",
                    flush=True,
                )
            test_head(compiled)
            print(
                f"{mode}: Hessian_Head blocks, block_rmse and gradients passed for factor=0 and factor=1",
                flush=True,
            )
    finally:
        logger.removeHandler(warnings)
    if warnings.messages:
        raise AssertionError("\n".join(warnings.messages))


if __name__ == "__main__":
    main()
