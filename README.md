# HIP-UMA

Computing molecular Hessians from foundation interatomic potentials by automatic differentiation is slow and memory-intensive. We attach a Hessian prediction head to the frozen **UMA-S-1.2** backbone, following [Hessian Interatomic Potentials (HIP)](https://arxiv.org/abs/2509.21624). Because the backbone stays frozen, energies and forces remain identical to UMA-S-1.2, while Hessians and Hessian-vector products come from a single forward pass with edge-chunked inference and custom Triton and CUDA kernels.

## Checkpoints and Datasets

### Checkpoints ([`andreasburger/HIP-UMA-OMol25`](https://huggingface.co/datasets/andreasburger/HIP-UMA-OMol25/tree/main/checkpoints))

Both checkpoints store their graph cutoffs and radial readout settings in checkpoint metadata (`12.0` Å message cutoff, `16.0` Å tapered $1/r$ readout for **HIP-UMA-DFT**, and `20.0` Å $1/r$ readout for **HIP-UMA**).

| Model | Intended use | Training | Hugging Face dataset path | SHA-256 |
|---|---|---|---|---|
| **HIP-UMA-DFT** *(Default)* | General chemistry, frequencies, and DFT-grade curvature | OMol25 autograd distillation, then ωB97M-D4/def2-TZVPD fine-tuning | `checkpoints/hip-uma-dft/checkpoint.pt` | `d50d572d6a56e9db0faebd79011cd71fa6c94a028a6c44179f39f49e14bda6fb` |
| **HIP-UMA** | Fast surrogate matching UMA-S-1.2 autograd Hessians | 2M OMol25 autograd steps | `checkpoints/hip-uma/checkpoint.pt` | `f78916e2812d538f0756805720362cad02422bffb5a30900930b16dd035e08ab` |

### Datasets on Hugging Face

| Dataset | Contents |
|---|---|
| [`andreasburger/HIP-UMA-OMol25`](https://huggingface.co/datasets/andreasburger/HIP-UMA-OMol25) | `packed/` (10.8M OMol25 autograd training shards), `validation_200k/` (200k autograd validation set), `dft_validation/` and `training_additions/` (ωB97M-D4/def2-TZVPD DFT Hessians), and `evaluation/` (accuracy, finite-difference, large-system, curvature, and reaction probes) |
| [`andreasburger/Hessians-LoT`](https://huggingface.co/datasets/andreasburger/Hessians-LoT) | Hessians from DFT, UMA, and xTB compared against ωB97M-D4/def2-QZVPPD |

## Installation

```bash
pip install -e packages/fairchem-core
```

The frozen `uma-s-1p2` backbone and HIP checkpoints download from Hugging Face once you have access to [`facebook/UMA`](https://huggingface.co/facebook/UMA) and [`andreasburger/HIP-UMA-OMol25`](https://huggingface.co/datasets/andreasburger/HIP-UMA-OMol25) and run `hf auth login`. To use a local backbone file instead, pass `uma_path="/path/to/uma-s-1p2.pt"` or set `HIP_UMA_BACKBONE_PATH`.

## Usage Examples

### Hessian and Vibrational Frequencies for One Molecule

```python
from ase.build import molecule
from huggingface_hub import hf_hub_download
from fairchem.core.frozen_hip.inference import (
    HIPUMAPredictor,
    vibrational_frequencies_cm1,
)

ckpt = hf_hub_download(
    repo_id="andreasburger/HIP-UMA-OMol25",
    filename="checkpoints/hip-uma-dft/checkpoint.pt",
    repo_type="dataset",
)
predictor = HIPUMAPredictor(ckpt, device="cuda")

atoms = molecule("CH3COOH")
hessian = predictor.predict_atoms(atoms, charge=0, spin=1)  # (3N, 3N) eV/A^2
freqs = vibrational_frequencies_cm1(hessian, atoms)         # cm^-1
```

### Batched Inference

`predict_batch` packs multiple molecules into one backbone and head forward pass. It splits large lists by `max_atoms` and falls back to FP32 if a small ion overflows FP16 backbone features.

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

### Chunked Hessians and Hessian-Vector Products for Large Molecules

For systems with 500 to 5,000+ atoms, `predict_chunked` and `predict_hvp` bound peak memory without materializing all directed pairs or the full $3N \times 3N$ matrix at once.

```python
import numpy as np

h_large = predictor.predict_chunked(atoms, charge=0, spin=1, chunk_edges=65536, asr=True)

v = np.random.default_rng(0).standard_normal(3 * len(atoms)).astype(np.float32)
hv = predictor.predict_hvp(atoms, v, charge=0, spin=1, chunk_edges=65536, asr=True)
```

### Geometry Optimization and Transition-State Search

For HIP-preconditioned geometry optimization (HIP-L-BFGS, KNM, and RFO) and transition-state search built on HIP-UMA, see the **[HIPO](https://github.com/BurgerAndreas/HIPO)** repository.

## Training and Evaluation

### Autograd Distillation on OMol25

The 2M-step distillation configuration lives in [`configs/frozen_hip/hip_uma_omol25_distill.json`](configs/frozen_hip/hip_uma_omol25_distill.json).

```bash
python -m fairchem.core.frozen_hip.train \
  --data /path/to/staged_omol25_packed \
  --output /path/to/run_dir \
  --steps 2000000
```

To download verified Hugging Face shards, see `tools/download_verified_snapshot.py`.

### Evaluation on 200k Autograd Hessians

Stage `validation_200k/` from [`andreasburger/HIP-UMA-OMol25`](https://huggingface.co/datasets/andreasburger/HIP-UMA-OMol25), build the fixed-cohort manifest with `tools/build_hdf5_validation_manifest.py`, and run the trainer in `--eval-only` mode.

```bash
python -m fairchem.core.frozen_hip.train \
  --eval-only \
  --data /path/to/staged_omol25 \
  --output /path/to/run_dir_with_latest_pt
```

### Fine-Tuning on DFT Hessians

`tools/finetune_dft.py` fine-tunes the HIP head on ωB97M-D4/def2-TZVPD Hessians while keeping UMA-S-1.2 frozen. It supports OMol25 autograd replay and L2-SP anchoring, with defaults in [`configs/frozen_hip/hip_uma_omol25_dft_finetune.json`](configs/frozen_hip/hip_uma_omol25_dft_finetune.json).

```bash
python tools/finetune_dft.py \
  --config configs/frozen_hip/hip_uma_omol25_dft_finetune.json \
  --checkpoint /path/to/hip-uma-distilled.pt \
  --train-data /path/to/dft_train_shards \
  --dev-data /path/to/dft_dev.npz \
  --replay-data /path/to/omol25_replay_shards \
  --out /path/to/dft_finetune_out
```

### Evaluation on DFT Reference Hessians

`tools/eval_dft.py` evaluates by default on `ref_ok` structures in the reasonable-chemistry subset (`|Q| <= 2 + N/50`, `2S + 1 <= 6`, and `fmax <= 10 eV/A` when forces are present; pass `--filter ref-ok` or `--filter all` to widen). It computes the mass-weighted Eckart-projected eigenvalue MAE, lowest-eigenvector cosine similarity, and relative Frobenius error, along with Hessian MAE, RMSE, and low-3 subspace overlap.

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

## Legacy Checkpoints and Branch History

Earlier HORM-T1x checkpoints live under `checkpoints/horm-ts1x/` in [`andreasburger/HIP-UMA-OMol25`](https://huggingface.co/datasets/andreasburger/HIP-UMA-OMol25/tree/main/checkpoints/horm-ts1x), with code on tag [`v0.1.0`](https://github.com/BurgerAndreas/hip-uma/tree/v0.1.0) and the [`architecture-size-charge`](https://github.com/BurgerAndreas/hip-uma/tree/architecture-size-charge) branch.

## Acknowledgements and License

Built on [FAIRChem (`fairchem-core`)](https://github.com/facebookresearch/fairchem) by Meta FAIR Chemistry. The `hip-uma` code is released under the MIT License (see [LICENSE.md](LICENSE.md)), while the frozen UMA-S-1.2 backbone weights remain subject to Meta's [`facebook/UMA`](https://huggingface.co/facebook/UMA) model license.
