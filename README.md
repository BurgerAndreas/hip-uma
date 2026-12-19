# HIP-UMA

Direct molecular Hessian prediction heads on top of the frozen **UMA-S-1.2** foundation model, following [Hessian Interatomic Potentials (HIP)](https://arxiv.org/abs/2509.21624).

Because the UMA-S-1.2 backbone is kept frozen, **energies and forces are bit-exact with UMA-S-1.2 (zero drift)** while molecular Hessians and Hessian-vector products are predicted directly in a single forward pass with edge-tiled/chunked inference and custom Triton/CUDA kernels.

## Hugging Face Resources

### Checkpoints ([`andreasburger/hip`](https://huggingface.co/andreasburger/hip/tree/main/hip-uma/omol25))

Both checkpoints store `head_message_cutoff = 12.0` Å and `head_readout_cutoff = 20.0` Å in their metadata:

| Model | Description | Hugging Face path | SHA-256 |
|---|---|---|---|
| **HIP-UMA-DFT** *(Recommended default)* | 2M OMol25 autograd distilled + ωB97M-D4/def2-TZVPD DFT fine-tuned | `hip-uma/omol25/hip-uma-dft/checkpoint.pt` | `2bc501b00e5fd707eb30080e60e29937610364fac242fac3b3fb0f46417682c8` |
| **HIP-UMA** | 2M OMol25 UMA-S-1.2 autograd Hessian surrogate (no DFT fine-tuning) | `hip-uma/omol25/hip-uma/checkpoint.pt` | `f78916e2812d538f0756805720362cad02422bffb5a30900930b16dd035e08ab` |

### Datasets & Benchmarks

- **[`andreasburger/HIP-UMA-OMol25`](https://huggingface.co/datasets/andreasburger/HIP-UMA-OMol25):**
  - `packed/` — 10.8M OMol25 UMA-S-1.2 autograd Hessian distillation shards
  - `validation_200k/` — 200k OMol25 autograd Hessian validation set (`val200k`)
  - `dft_validation/` & `training_additions/` — ωB97M-D4/def2-TZVPD DFT reference Hessians
  - `evaluation/` — DFT accuracy, finite-difference, large-system observable, physical curvature, and reaction-search probes
- **[`andreasburger/Hessians-LoT`](https://huggingface.co/datasets/andreasburger/Hessians-LoT):** Multi-level-of-theory Hessian benchmark (DFT, UMA, xTB vs ωB97M-D4/def2-QZVPPD).

## Installation

```bash
pip install -e packages/fairchem-core
```

The frozen `uma-s-1p2` backbone is loaded automatically via Hugging Face (requires access to [`facebook/UMA`](https://huggingface.co/facebook/UMA) and `hf auth login`), or pass `uma_path="/path/to/uma-s-1p2.pt"` / set `HIP_UMA_BACKBONE_PATH` to use a local file. For CUDA environments where PyTorch/CuPy wheels live in a local `.venv`, see `setup_cuda.sh`.

## Usage Examples

### 1. Single-Molecule Hessian & Vibrational Frequencies

```python
from ase.build import molecule
from huggingface_hub import hf_hub_download
from fairchem.core.frozen_hip.inference import (
    HIPUMAPredictor,
    vibrational_frequencies_cm1,
)

ckpt = hf_hub_download(
    repo_id="andreasburger/hip",
    filename="hip-uma/omol25/hip-uma-dft/checkpoint.pt",
)
predictor = HIPUMAPredictor(ckpt, device="cuda")

atoms = molecule("CH3COOH")
hessian = predictor.predict_atoms(atoms, charge=0, spin=1)  # (3N, 3N) eV/A^2
freqs = vibrational_frequencies_cm1(hessian, atoms)         # cm^-1
```

### 2. Simple Batched Inference

`predict_batch` packs multiple molecules into a single frozen UMA-S-1.2 backbone + HIP head pass (automatically splitting by `max_atoms` and falling back to FP32 if any small ion overflows FP16 backbone features):

```python
from ase.build import molecule
from fairchem.core.frozen_hip.inference import HIPUMAPredictor

predictor = HIPUMAPredictor(ckpt, device="cuda")

mols = [molecule("H2O"), molecule("CH4"), molecule("C6H6"), molecule("CH3COOH")]
charges = [0, 0, 0, 0]
spins = [1, 1, 1, 1]

hessians = predictor.predict_batch(mols, charges=charges, spins=spins, max_atoms=2048)
# hessians[i] has shape (3 * len(mols[i]), 3 * len(mols[i])) in eV/A^2
```

### 3. Large-Molecule Chunked Hessian & Matrix-Free HVP

For large systems (500–5,000+ atoms), avoid materializing all directed pairs or the full $3N \times 3N$ matrix at once:

```python
import numpy as np

# Edge-chunked Hessian prediction
h_large = predictor.predict_chunked(atoms, charge=0, spin=1, chunk_edges=65536, asr=True)

# Matrix-free Hessian-vector product H @ v
v = np.random.default_rng(0).standard_normal(3 * len(atoms)).astype(np.float32)
hv = predictor.predict_hvp(atoms, v, charge=0, spin=1, chunk_edges=65536, asr=True)
```

### 4. Second-Order Geometry Optimization & Transition-State Search

For HIP-preconditioned geometry optimization (HIP-L-BFGS / KNM / RFO) and transition-state search workflows built on HIP-UMA, see the dedicated **[HIPO](https://github.com/BurgerAndreas/HIPO)** repository.

## Training & Evaluation

### Autograd Distillation (OMol25)

The canonical 2M-step OMol25 distillation configuration is in [`configs/frozen_hip/hip_uma_omol25_distill.json`](configs/frozen_hip/hip_uma_omol25_distill.json).

```bash
python -m fairchem.core.frozen_hip.train \
  --data /path/to/staged_omol25_packed \
  --output /path/to/run_dir \
  --steps 2000000
```

For bounded SLURM allocations, see `scripts/train_frozen_hip_segment.sh` and the dataset staging helpers in `tools/`.

### Evaluate on 200k Autograd Hessians (`val200k`)

Stage `validation_200k/` from [`andreasburger/HIP-UMA-OMol25`](https://huggingface.co/datasets/andreasburger/HIP-UMA-OMol25), build the fixed-cohort manifest with `tools/build_hdf5_validation_manifest.py`, and run the trainer in `--eval-only` mode:

```bash
python -m fairchem.core.frozen_hip.train \
  --eval-only \
  --data /path/to/staged_omol25 \
  --output /path/to/run_dir_with_latest_pt
```

### Fine-Tune HIP-UMA on DFT Hessians

Fine-tunes the HIP head on ωB97M-D4/def2-TZVPD DFT Hessians while keeping UMA-S-1.2 frozen (with optional OMol25 autograd replay and L2-SP anchoring; defaults in [`configs/frozen_hip/hip_uma_omol25_dft_finetune.json`](configs/frozen_hip/hip_uma_omol25_dft_finetune.json)):

```bash
python tools/finetune_dft.py \
  --config configs/frozen_hip/hip_uma_omol25_dft_finetune.json \
  --checkpoint /path/to/hip-uma-distilled.pt \
  --train-data /path/to/dft_train_shards \
  --dev-data /path/to/dft_dev.npz \
  --replay-data /path/to/omol25_replay_shards \
  --out /path/to/dft_finetune_out
```

### Evaluate on DFT Reference Hessians

Computes the canonical mass-weighted Eckart-projected metrics (**Eigenvalue MAE**, **Abs cos v1**, **Relative Frobenius**, plus Hessian MAE/RMSE and low-3 subspace overlap):

```bash
python tools/eval_dft.py \
  --checkpoint /path/to/hip-uma-dft.pt \
  --ref /path/to/dft_validation.npz \
  --out-csv results_dft.csv \
  --out-json summary_dft.json
```

## Testing

```bash
pytest tests/core/models/uma/ -c packages/fairchem-core/pyproject.toml -m "not gpu"
```

## Legacy HORM-T1x Checkpoints & Branch History

Earlier HORM-T1x checkpoints (`hip-uma/hip-uma-hessian.pt`, `hip-uma/hip-uma-energy-force.pt`) and full development history are preserved on tag [`v0.1.0`](https://github.com/BurgerAndreas/hip-uma/tree/v0.1.0) and the [`architecture-size-charge`](https://github.com/BurgerAndreas/hip-uma/tree/architecture-size-charge) branch.

## Acknowledgements & License

Built on [FAIRChem (`fairchem-core`)](https://github.com/facebookresearch/fairchem) by Meta FAIR Chemistry. Licensed under the MIT License — see [LICENSE.md](LICENSE.md).
