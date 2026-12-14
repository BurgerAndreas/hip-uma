# HIP-UMA

This fork adds direct Hessian prediction heads to UMA, following [Hessian Interatomic Potentials (HIP)](https://arxiv.org/abs/2509.21624).

## OMol25 Frozen-Backbone Checkpoints (UMA-S-1.2)

The OMol25 frozen-backbone checkpoints are hosted in [`andreasburger/hip`](https://huggingface.co/andreasburger/hip/tree/main/hip-uma/omol25). They preserve exact UMA-S-1.2 energies and forces (zero energy/force drift) and store `head_message_cutoff = 12.0` and `head_readout_cutoff = 20.0` directly in the checkpoint:

| Model | Description | Hugging Face path | SHA-256 |
|---|---|---|---|
| **HIP-UMA-DFT** *(Recommended default)* | 2M distilled + 1k tail-anchored replay $\omega$B97M-D4 DFT fine-tuned | `hip-uma/omol25/hip-uma-dft/checkpoint.pt` | `2bc501b00e5fd707eb30080e60e29937610364fac242fac3b3fb0f46417682c8` |
| **HIP-UMA** | Pure 2M UMA-S-1.2 autograd Hessian surrogate (no DFT fine-tuning) | `hip-uma/omol25/hip-uma/checkpoint.pt` | `f78916e2812d538f0756805720362cad02422bffb5a30900930b16dd035e08ab` |

## Legacy HORM-T1x Checkpoints

Example run: https://api.wandb.ai/links/andreas-burger/ckdi5mnn

The earlier HORM-T1x models are hosted in the
[`andreasburger/hip`](https://huggingface.co/andreasburger/hip/tree/main/hip-uma)
Hugging Face repository:

| Model | Training targets | Hugging Face file | SHA-256 |
|---|---|---|---|
| HIP-UMA | Energy, forces, and Hessian | `hip-uma/hip-uma-hessian.pt` | `799e59b09e821cda471fb888505668dce7f23e8f49f83b474266d7c04923375e` |
| UMA baseline | Energy and forces | `hip-uma/hip-uma-energy-force.pt` | `8337538d633aaf70f1c5eb873ad435662f6576496e1f7902d0da49e8a8765341` |

### HORM-TS1x Validation

Metrics use the EMA weights and the first 10,000 validation structures in
LMDB order. Errors are averaged per structure, following
`scripts/eval_horm.py` from the HIP repository. HIP-UMA uses its learned
Hessian head; the baseline Hessian is computed by twice differentiating its
learned energy.

| Model | Energy MAE (eV) | Force MAE (eV/Å) | Hessian MAE (eV/Å²) | Hessian RMSE (eV/Å²) |
|---|---:|---:|---:|---:|
| HIP-UMA (predicted Hessian) | 0.138652 | 0.024973 | 0.050384 | 0.263295 |
| UMA energy/force baseline (autograd Hessian) | TBD | TBD | TBD | TBD |

Download both FAIRChem inference checkpoints:

```bash
uv run python - <<'PY'
from huggingface_hub import hf_hub_download

for filename in (
    "hip-uma/hip-uma-hessian.pt",
    "hip-uma/hip-uma-energy-force.pt",
):
    path = hf_hub_download(
        repo_id="andreasburger/hip",
        filename=filename,
        local_dir="checkpoints",
    )
    print(path)
PY
```

Evaluate energy, forces, and Hessians on the first 10,000 HORM-TS1x
validation structures. HIP-UMA uses its learned Hessian head; the baseline
uses the Hessian obtained by twice differentiating its learned energy:

```bash
uv run python tools/eval_horm_uma.py \
  --checkpoint checkpoints/hip-uma/hip-uma-hessian.pt \
  --hessian-method predict \
  --max-samples 10000 \
  --output results_evalhorm/hip-uma-hessian.csv

uv run python tools/eval_horm_uma.py \
  --checkpoint checkpoints/hip-uma/hip-uma-energy-force.pt \
  --hessian-method autograd \
  --max-samples 10000 \
  --output results_evalhorm/hip-uma-energy-force.csv
```

These are GPU workloads. On SLURM, submit them with the repo's local
environment wrapper, for example:

```bash
scripts/submit_with_env.sh eval hip_uma_eval_10k \
  scripts/submit_eval_horm_uma_10k.sh \
  checkpoints/hip-uma/hip-uma-hessian.pt predict \
  results_evalhorm/hip-uma-hessian.csv 10000
```

## HIP-UMA Installation

Create a local `uv` environment from the repo root:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -e "packages/fairchem-core[dev,extras]"
uv pip install kagglehub torch-geometric
source setup_cuda.sh
```

`setup_cuda.sh` is needed on the cluster so CUDA libraries installed inside
`.venv` are visible to PyTorch, CuPy, and related packages.

## Local Environment Configuration

Machine-, cluster-, and account-specific settings live in a local `.env` file.
It is gitignored and must not be committed. Create it from the tracked template:

```bash
cp .env.example .env
```

Edit `.env` for your environment:

- `SLURM_ACCOUNT`: your allocation/account; it may be empty if your cluster
  supplies a default.
- `SLURM_GPU_PARTITION`, `SLURM_EVAL_PARTITION`, and `SLURM_CPU_PARTITION`:
  the corresponding partitions on your cluster.
- `WANDB_ENTITY`, `WANDB_PROJECT`, and `WANDB_MODE`: W&B ownership and logging
  behavior. Use `WANDB_MODE=disabled` to train without W&B.
- `FAIRCHEM_CACHE_DIR` and `KAGGLEHUB_CACHE`: local writable cache locations.
- `UMA_MODEL_ROOT` and `OMOL25_MODEL_ROOT`: local Hugging Face snapshot roots
  used only by the generated YAMLs under `configs/pretrained/model_configs/`.

The HORM training and validation LMDB paths are intentionally repo-relative
under `data/`; they do not need machine-specific configuration. Some untouched
upstream FAIR/EScAIP example profiles still contain their authors' internal
`/checkpoint/...` paths and are not used by the HIP-UMA workflow.

SLURM reads `#SBATCH` directives before a job script can load `.env`, so submit
repo jobs through `scripts/submit_with_env.sh`. Its profiles map `gpu`, `eval`,
and `cpu` to the partitions in `.env`. The wrapper loads `.env` automatically;
before non-SLURM commands that need these variables, run
`source scripts/load_local_env.sh`.

## HORM Dataset

The HORM source data was downloaded from KaggleHub:

```bash
source scripts/load_local_env.sh
uv run python - <<'PY'
import kagglehub

path = kagglehub.dataset_download(
    "yunhonghan/hessian-dataset-for-optimizing-reactive-mliphorm"
)
print(path)
PY
```

That creates the source LMDBs under:

```text
data/kagglehub/datasets/yunhonghan/hessian-dataset-for-optimizing-reactive-mliphorm/versions/6/
```

Convert the HIP/PyG-pickled LMDBs to FAIRChem `AtomicData` LMDBs:

```bash
scripts/submit_with_env.sh cpu convert_horm_ts1x_train \
  scripts/submit_convert_horm_ts1x_train.sh

uv run python tools/convert_hip_lmdb_to_atomic_lmdb.py \
  --input data/kagglehub/datasets/yunhonghan/hessian-dataset-for-optimizing-reactive-mliphorm/versions/6/ts1x-val.lmdb \
  --output data/horm_atomic/ts1x-val.atomic.lmdb \
  --metadata data/horm_atomic/ts1x-val.atomic.metadata.npz \
  --dataset-name ts1x_val

uv run python tools/convert_hip_lmdb_to_atomic_lmdb.py \
  --input data/kagglehub/datasets/yunhonghan/hessian-dataset-for-optimizing-reactive-mliphorm/versions/6/RGD1.lmdb \
  --output data/horm_atomic/RGD1.atomic.lmdb \
  --metadata data/horm_atomic/RGD1.atomic.metadata.npz \
  --dataset-name RGD1
```

Validate the converted TS1x train LMDB:

```bash
scripts/submit_with_env.sh cpu validate_horm_ts1x_train \
  scripts/validate_horm_ts1x_train.sh
```

## W&B

W&B is enabled in the training YAMLs via `job.logger`. The entity and project
are read from `WANDB_ENTITY` and `WANDB_PROJECT` in `.env`; no tracked YAML
needs to be edited for another user. Authenticate separately with `wandb login`,
or set `WANDB_MODE=disabled` locally.

## Training Jobs

Use the generic SLURM wrapper for HIP-UMA jobs. It requests one GPU, 16 CPUs,
128G memory, and a 4 hour allocation. Full-training configs run uncapped train
epochs and cap validation to a few batches per epoch.

```bash
scripts/submit_with_env.sh gpu horm_uma_ef_100 \
  scripts/submit_horm_uma_gpu.sh \
  configs/uma/training_release/horm_uma_energy_force_100.yaml

scripts/submit_with_env.sh gpu horm_uma_ef_full \
  scripts/submit_horm_uma_gpu.sh \
  configs/uma/training_release/horm_uma_energy_force_full.yaml

scripts/submit_with_env.sh gpu horm_uma_hip_100 \
  scripts/submit_horm_uma_gpu.sh \
  configs/uma/training_release/horm_uma_hip_100.yaml

scripts/submit_with_env.sh gpu horm_uma_hip_full \
  scripts/submit_horm_uma_gpu.sh \
  configs/uma/training_release/horm_uma_hip_full.yaml
```

Optional Hydra overrides can be appended after the config path, for example:

```bash
scripts/submit_with_env.sh gpu horm_uma_hip_full \
  scripts/submit_horm_uma_gpu.sh \
  configs/uma/training_release/horm_uma_hip_full.yaml \
  steps=50000 train_max_batches=500 eval_max_batches=4
```

[//]: # (<h1 align="center">)

[//]: # ()
[//]: # (<p align="center">)

[//]: # (  <img width="559" height="200" src="https://github.com/user-attachments/assets/25cd752c-3c56-469d-8524-4e493646f6b2"?)

[//]: # (</p>)

[//]: # ()
[//]: # (</h1>)

<h4 align="center">

![tests](https://github.com/facebookresearch/fairchem/actions/workflows/test.yml/badge.svg?branch=main&event=push)
![PyPI - Version](https://img.shields.io/pypi/v/fairchem-core)
![Static Badge](https://img.shields.io/badge/python-3.10%2B-blue)
[![codecov](https://codecov.io/gh/facebookresearch/fairchem/graph/badge.svg)](https://codecov.io/gh/facebookresearch/fairchem)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.15587498.svg)](https://doi.org/10.5281/zenodo.15587498)

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://github.com/codespaces/new/facebookresearch/fairchem?quickstart=1)

</h4>

# `fairchem` by the FAIR Chemistry team

`fairchem` is the [FAIR](https://ai.meta.com/research/) Chemistry's centralized repository of all its data, models,
demos, and application efforts for materials science and quantum chemistry.

> :warning: **FAIRChem version 2 is a breaking change from version 1 and is not compatible with our previous pretrained models and code.**
> If you want to use an older model or code from version 1 you will need to install [version 1](https://pypi.org/project/fairchem-core/1.10.0/),
> as detailed [here](#looking-for-fairchem-v1-models-and-code).

> [!CAUTION]
> UMA models and legacy inorganic bulk models trained using OMat24 are trained with DFT and DFT+U total energy labels.
> These are not compatible with Materials Project calculations. If you are using UMA or models trained on OMat24 only
> for such calculations, you can find a OMat24 specific calculations of reference unary compounds and MP2020-style
> anion and GGA/GGA+U mixing corrections in the [OMat24 Hugging Face repo](https://huggingface.co/datasets/facebook/OMAT24).
> Do not use MP2020 corrections or use the MP references compounds when using OMat24 trained models. Additional care
> must be taken when computing energy differences, such as formation and energy above hull and comparing with calculations
> in the Materials Project since DFT pseudopotentials are different and magnetic ground states may differ as well.


## Latest news
March 2026 - UMA-1.2 released! ~50% faster, ~40% more accurate on Open Molecules test set, and expanded data coverage for catalysts (oxides and interfaces), molecules, and polymers!

Oct 2025 - [check out our seamless Multi-node, Multi-GPU and LAMMPs interfaces to run large scale dynamics!](#multi-gpu-inference-and-lammps)

## Read our latest release post!
Read about the [UMA model and OMol25 dataset](https://ai.meta.com/blog/meta-fair-science-new-open-source-releases/) release.

[![Meta FAIR Science Release](https://github.com/user-attachments/assets/acddd09b-ed6f-4d05-9a4b-9ba5e2301150)](https://ai.meta.com/blog/meta-fair-science-new-open-source-releases/?ref=shareable)

## Try the demo!
If you want to explore model capabilities check out our
[educational demo](https://facebook-fairchem-uma-demo.hf.space/)

[![Educational Demo](https://github.com/user-attachments/assets/7005d1bb-4459-403d-b299-d41fdd8c48ec)](https://facebook-fairchem-uma-demo.hf.space/)

## Installation
Although not required, we highly recommend installing using a package manager and virtualenv such as [uv](https://docs.astral.sh/uv/getting-started/installation/#standalone-installer), it is much faster and better at resolving dependencies than standalone pip.

Install fairchem-core using pip
```bash
pip install fairchem-core
```

If you want to contribute or make modifications to the code, clone the repo and install in edit mode
```bash
git clone git@github.com:facebookresearch/fairchem.git

pip install -e fairchem/packages/fairchem-core[dev]
```

## Quick Start
The easiest way to use pretrained models is via the [ASE](https://wiki.fysik.dtu.dk/ase/) `FAIRChemCalculator`.
A single uma model can be used for a wide range of applications in chemistry and materials science by picking the
appropriate task name for domain specific prediction.

### Instantiate a calculator from a pretrained model
Make sure you have a Hugging Face account, have already applied for model access to the
[UMA model repository](https://huggingface.co/facebook/UMA), and have logged in to Hugging Face using an access token.
You can use the following to save an auth token,
```bash
huggingface-cli login
```

Models are referenced by their name, below are the currently supported models:

| Model Name | Description |
|---|---|
| uma-s-1p2 | Latest version of the UMA small model, fastest of the UMA models while still SOTA on most benchmarks (6.6M/290M active/total params) |
| uma-s-1p1 | Early version of the UMA small model while still SOTA on most benchmarks (6.6M/150M active/total params) |
| uma-m-1p1 | Best in class UMA model across all metrics, but slower and more memory intensive than uma-s (50M/1.4B active/total params) |

### Set the task for your application and calculate

- **oc20:** use this for catalysis
- **oc22:** use this for oxide catalysis (1p2 only)
- **oc25:** use this for (electro)catalysis (1p2 only)
- **omat:** use this for inorganic materials
- **omol:** use this for molecules+polymers
- **odac:** use this for MOFs
- **omc:** use this for molecular crystals

#### Relax an adsorbate on a catalytic surface,
```python
from ase.build import fcc100, add_adsorbate, molecule
from ase.optimize import LBFGS
from fairchem.core import pretrained_mlip, FAIRChemCalculator

predictor = pretrained_mlip.get_predict_unit("uma-s-1p2", device="cuda")
calc = FAIRChemCalculator(predictor, task_name="oc20")

# Set up your system as an ASE atoms object
slab = fcc100("Cu", (3, 3, 3), vacuum=8, periodic=True)
adsorbate = molecule("CO")
add_adsorbate(slab, adsorbate, 2.0, "bridge")

slab.calc = calc

# Set up LBFGS dynamics object
opt = LBFGS(slab)
opt.run(0.05, 100)
```

#### Relax an inorganic crystal,
```python
from ase.build import bulk
from ase.optimize import FIRE
from ase.filters import FrechetCellFilter
from fairchem.core import pretrained_mlip, FAIRChemCalculator

predictor = pretrained_mlip.get_predict_unit("uma-s-1p2", device="cuda")
calc = FAIRChemCalculator(predictor, task_name="omat")

atoms = bulk("Fe")
atoms.calc = calc

opt = FIRE(FrechetCellFilter(atoms))
opt.run(0.05, 100)
```

#### Run Molecular Dynamics (MD)
Note: `pretrained_mlip.get_predict_unit()` currently uses a seed to set the global state of the numpy RNG. In order to obtain different trajectories for different runs of the following code, we have to set a random seed as shown below:
```python
from ase import units
from ase.io import Trajectory
from ase.md.langevin import Langevin
from ase.build import molecule
from fairchem.core import pretrained_mlip, FAIRChemCalculator

seed = np.random.randint(0, np.iinfo(np.int32).max, dtype=int)
predictor = pretrained_mlip.get_predict_unit("uma-s-1p2", device="cuda", seed=seed)
calc = FAIRChemCalculator(predictor, task_name="omol")

atoms = molecule("H2O")
atoms.calc = calc

dyn = Langevin(
    atoms,
    timestep=0.1 * units.fs,
    temperature_K=400,
    friction=0.001 / units.fs,
)
trajectory = Trajectory("my_md.traj", "w", atoms)
dyn.attach(trajectory.write, interval=1)
dyn.run(steps=1000)
```

#### Calculate a spin gap,
```python
from ase.build import molecule
from fairchem.core import pretrained_mlip, FAIRChemCalculator

predictor = pretrained_mlip.get_predict_unit("uma-s-1p2", device="cuda")

#  singlet CH2
singlet = molecule("CH2_s1A1d")
singlet.info.update({"spin": 1, "charge": 0})
singlet.calc = FAIRChemCalculator(predictor, task_name="omol")

#  triplet CH2
triplet = molecule("CH2_s3B1d")
triplet.info.update({"spin": 3, "charge": 0})
triplet.calc = FAIRChemCalculator(predictor, task_name="omol")

triplet.get_potential_energy() - singlet.get_potential_energy()
```

#### Multi-GPU Inference and LAMMPs
If you have multiple gpus (or multiple nodes), we handle all the parallelism for you under the hood by a single flag (workers=N). For example, you can run the following 8000 atom md simulation with ~10 qps (8x H100 GPU), ~10x faster than single-gpu inference! Current benchmarks show we can run uma-s @ ~1 ns/per day with 100k+ atoms systems in real MD scenarios (more on this to come!). This is also compatible with LAMMPs to perform large scale MD. See our [docs](https://fair-chem.github.io/core/common_tasks/summary.html) for more details. This requires the Ray package to be installed and comes with the extras bundle.
```
pip install fairchem-core[extras]
```

```python
from ase import units
from ase.md.langevin import Langevin
from fairchem.core import pretrained_mlip, FAIRChemCalculator
import time

from fairchem.core.datasets.common_structures import get_fcc_crystal_by_num_atoms

seed = np.random.randint(0, np.iinfo(np.int32).max, dtype=int)
predictor = pretrained_mlip.get_predict_unit(
    "uma-s-1p2", inference_settings="turbo", device="cuda", workers=8, seed=seed,
)
calc = FAIRChemCalculator(predictor, task_name="omat")

atoms = get_fcc_crystal_by_num_atoms(8000)
atoms.calc = calc

dyn = Langevin(
    atoms,
    timestep=0.1 * units.fs,
    temperature_K=400,
    friction=0.001 / units.fs,
)
# warmup 10 steps
dyn.run(steps=10)
start_time = time.time()
dyn.attach(
    lambda: print(
        f"Step: {dyn.get_number_of_steps()}, E: {atoms.get_potential_energy():.3f} eV, "
        f"QPS: {dyn.get_number_of_steps()/(time.time()-start_time):.2f}"
    ),
    interval=1,
)
dyn.run(steps=1000)
```

### LICENSE
`fairchem` is available under a [MIT License](LICENSE.md). Models/checkpoint licenses vary by application area.
