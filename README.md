# HIP-UMA

Direct molecular Hessian prediction heads on top of the frozen **UMA-S-1.2** foundation model, following [Hessian Interatomic Potentials (HIP)](https://arxiv.org/abs/2509.21624).

Because the UMA-S-1.2 backbone is kept frozen, **energies and forces are bit-exact with UMA-S-1.2 (zero drift)** while molecular Hessians and Hessian-vector products are predicted directly in a single forward pass with edge-tiled/chunked inference and custom Triton/CUDA kernels.

## Checkpoints (OMol25 / UMA-S-1.2)

Checkpoints are hosted at [`andreasburger/hip`](https://huggingface.co/andreasburger/hip/tree/main/hip-uma/omol25) and store `head_message_cutoff = 12.0` Å and `head_readout_cutoff = 20.0` Å in the checkpoint metadata:

| Model | Description | Hugging Face path | SHA-256 |
|---|---|---|---|
| **HIP-UMA-DFT** *(Recommended default)* | 2M OMol25 autograd distilled + $\omega$B97M-D4/def2-TZVPD DFT fine-tuned | `hip-uma/omol25/hip-uma-dft/checkpoint.pt` | `2bc501b00e5fd707eb30080e60e29937610364fac242fac3b3fb0f46417682c8` |
| **HIP-UMA** | 2M OMol25 UMA-S-1.2 autograd Hessian surrogate (no DFT fine-tuning) | `hip-uma/omol25/hip-uma/checkpoint.pt` | `f78916e2812d538f0756805720362cad02422bffb5a30900930b16dd035e08ab` |

Download a checkpoint with `huggingface_hub`:

```python
from huggingface_hub import hf_hub_download

hip_ckpt = hf_hub_download(
    repo_id="andreasburger/hip",
    filename="hip-uma/omol25/hip-uma-dft/checkpoint.pt",
)
```

## Installation

```bash
pip install -e packages/fairchem-core
```

For CUDA environments on clusters where PyTorch/CuPy wheels live in a local `.venv`, see `setup_cuda.sh`.

## Quick Start

### Shared-Backbone Inference & Large-System HIP-L-BFGS Optimization

`SharedUMAHIPBackend` loads `uma-s-1p2` once, caches detached backbone node embeddings during exact energy/force evaluation, and builds GPU-resident $O(N)$ sparse 3×3 block Hessians with exact Acoustic Sum Rule (ASR) for second-order geometry optimization via `optimize_hip_lbfgs`:

```python
from ase.build import molecule
from fairchem.core.frozen_hip.large_opt import (
    SharedUMAHIPBackend,
    optimize_hip_lbfgs,
)

atoms = molecule("CH3COOH")
numbers = atoms.get_atomic_numbers()
charge, spin = 0, 1

backend = SharedUMAHIPBackend(
    uma_path="/path/to/uma-s-1p2.pt",
    hip_ckpt_path=hip_ckpt,
    device="cuda",
)

result = optimize_hip_lbfgs(
    eval_ef=lambda pos: backend.eval_ef(numbers, pos, charge, spin),
    eval_sparse_hessian=lambda pos, cutoff=6.0: backend.eval_sparse_hessian(
        numbers, pos, charge, spin, readout_cutoff=cutoff
    ),
    pos0=atoms.get_positions(),
    preset="default",
    fmax_tol=0.02,
)
```

### Edge-Chunked Hessian & HVP Prediction

For standalone dense Hessians or Hessian-vector products on large molecules, use `fairchem.core.frozen_hip.chunked`:

- `predict(head, data, emb, ...)` — edge-chunked Hessian prediction (`output_format="dense"` or sparse blocks, with optional `msg_cutoff` and `asr=True`).
- `predict_hvp(head, data, emb, vec, ...)` — matrix-free Hessian-vector product without materializing the full $3N \times 3N$ matrix.

## Training (OMol25 Autograd Distillation)

The canonical 2M-step OMol25 distillation configuration is in [`configs/frozen_hip/hip_uma_omol25_distill.json`](configs/frozen_hip/hip_uma_omol25_distill.json).

- **Trainer:** `python -m fairchem.core.frozen_hip.train`
- **Segment launcher (SLURM/bounded allocations):** `scripts/train_frozen_hip_segment.sh`
- **Dataset staging tools (`tools/`):** `download_verified_snapshot.py`, `stage_frozen_hip_release.py`, `prepare_frozen_hip_release.py`, `cache_packed_hip_features.py`, `convert_frozen_hip_cache.py`, `build_hdf5_validation_manifest.py`
- **Dataset:** [`andreasburger/HIP-UMA-OMol25`](https://huggingface.co/datasets/andreasburger/HIP-UMA-OMol25)

To fine-tune with an unfrozen backbone, pass `--train-base --base-lr <lr> --init-weights <ckpt>`.

## Testing

```bash
pytest tests/core/models/uma/ -c packages/fairchem-core/pyproject.toml -m "not gpu"
```

## Legacy HORM-T1x Checkpoints & Branch History

- The earlier HORM-T1x checkpoints (`hip-uma/hip-uma-hessian.pt`, `hip-uma/hip-uma-energy-force.pt`) and scripts are preserved on tag [`v0.1.0`](../../tree/v0.1.0) and the [`architecture-size-charge`](../../tree/architecture-size-charge) branch.

## Acknowledgements & License

Built on [FAIRChem (`fairchem-core`)](https://github.com/facebookresearch/fairchem) by Meta FAIR Chemistry. Licensed under the MIT License — see [LICENSE.md](LICENSE.md).
