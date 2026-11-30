# HIP precision measurements

Measured on one NVIDIA A100 80 GB GPU with a frozen UMA-s-1.2 backbone.
The head starts from the same trained parameters for each precision mode.
Numerical comparisons use identical FP32 frozen features and dense labels.
Throughput includes forward, backward, gradient clipping, and AdamW updates.
Each timing uses two warmup updates and six measured updates.

| Atoms | Molecules | TF32 speedup over FP32 | BF16 speedup over TF32 | TF32 output error | BF16 output error | BF16 gradient error | TF32 peak GB | BF16 peak GB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 32 | 1.09x | 1.00x | 0.038% | 0.492% | 18.7% | 2.15 | 1.77 |
| 72 | 32 | 1.23x | 1.04x | 0.041% | 0.465% | 26.1% | 19.18 | 11.00 |
| 124 | 12 | 1.28x | 1.04x | 0.037% | 0.573% | 9.4% | 21.25 | 12.10 |
| 350 | 1 | 1.67x | 1.01x | 0.019% | 1.647% | 53.2% | 14.57 | 8.48 |

Output and gradient errors are relative L2 errors against strict FP32.
Speedups use end-to-end training throughput, including the frozen backbone.
Peak memory uses allocated GPU bytes and decimal GB.

BF16 across the head reduces memory, but gradient errors reach 53%.
Its end-to-end speed gain over TF32 stays below 5% in these cases.
BF16 only in scalar MLPs gives no consistent speed or memory gain.
The main training setting therefore keeps FP32 tensors and permits TF32 GEMMs.
Geometry, normalization, Hessian assembly, loss, parameters, and optimizer state
retain FP32. Smaller physical batches control memory through gradient accumulation.

Frozen backbone parameter hashes match before and after all measurements.
These numerical checks do not establish final validation accuracy equivalence.
Use held-out validation to assess a complete training run.

Reproduce with `tools/benchmark_hip_precision.py`.
Use `--checkpoint` to compare modes at the same head checkpoint.
Select representative molecule sizes with `--sizes`.

## Fused FP16 range packing

`--head-precision fp16-edge --fused-range-pack` selects an optional training path.
It retains FP32 parameters, matrix-product accumulations, reductions, and outputs.
The kernels reduce coalesced tiles, then pack normalized operands into FP16.
Already-FP16 inputs can bypass normalization and retain their original values.

The scalar convolution returns gates and messages separately.
Backward kernels read these gradients without a full concatenation buffer.
They compute FP32 bias sums during the range scan.
Complex convolutions also avoid concatenation buffers and fold weight gradients directly.
Parameter names and checkpoint tensor shapes remain unchanged.
Checkpoint metadata records the selected path for evaluation.

The path is optional. The H200 measurements below qualify its speed and accuracy in these tests.
These checks must include the complete head and activation checkpoint recomputation.
Short numerical tests do not establish final validation accuracy.

## Compiler artifacts across allocations

`--compiler-cache DIRECTORY` saves supported PyTorch compiler artifacts after a session.
The next process loads compatible artifacts before compiling the head.
The cache key includes source contents, runtime versions, GPU type, and head settings.
Missing, corrupt, incompatible, or shared writable artifacts cause a cache miss.
Normal compilation remains available, with compiler guards enabled.
Use a private directory. The cache contains executable compiler artifacts.

The segment wrapper accepts `FUSED_RANGE_PACK=1` and `COMPILER_CACHE_ROOT=DIRECTORY`.
Measure restart time separately from steady training time.

### H200 packing benchmark

The final dispatch uses the compiler path for contiguous FP32 operands.
Custom kernels handle strided operands and virtual concatenations.
Reproduce the component measurements with `tools/benchmark_hip_range_pack.py`.

The complete training test uses two conditioned head blocks with twice the standard width.
It retains the same checkpoint, optimizer, batch order, batch limits, and two loader workers.
Each replay runs 600 updates. Timing excludes the first 300 updates because compilation continues there.

| Measurement | Repeated baseline | Fused packing |
|---|---:|---:|
| Update time, matched updates 301–600 | 72.64 ms | 58.17 ms |
| Update time, matched updates 101–200 | 96.15 ms | 75.51 ms |
| Peak allocated GPU memory | 58.87 GB | 63.58 GB |
| Peak reserved GPU memory | 65.14 GB | 66.31 GB |

Throughput increases by 24.9% over the repeated baseline in the primary timing window.
These short windows do not establish throughput across the complete training distribution.
Peak allocated GPU memory increases by 4.71 GB.

The 100-update profile measures 20.41 ms of matrix products and 11.39 ms of layout copies per update.
Range packing and associated reductions now take about 8.58 ms, including casts and scaling.
The previous profile measured about 31.24 ms for range, bias, and scaling kernels.
The new trace contains about 919 kernels per update and about 16.5 ms of GPU gaps.
Remaining layout copies and kernel launch overhead therefore remain useful targets.
Profiler overhead is about 5.5% for the matched window.

A separate compiler-cache control uses the earlier packing variant.
Its session duration falls from 223.49 seconds with fresh compiler directories to 110.16 seconds with restored artifacts.
These durations include compilation and 600 updates. They do not measure steady training throughput.

See [the benchmark record](frozen_hip_range_pack_benchmark.json) for numerical differences and component timings.

The 39 focused GPU tests pass, including compiled backward and checkpoint recomputation.
A fixed 1,024-sample subset of the monitoring cohort also checks all four projected metrics.
These metrics use mass weighting and Eckart projection. Error units are eV/(Å²·amu).

| Metric | Repeated baseline | Optimized training endpoint |
|---|---:|---:|
| abs cos(v₁) | 0.848064 | 0.849662 |
| Eigenvalue MAE | 0.0277160 | 0.0276210 |
| Hessian MAE | 0.00295851 | 0.00295968 |
| Hessian RMSE | 0.00855436 | 0.00856813 |

The initial maximum-parameter gate failed, so qualification also used direct accuracy checks.
A two-sided endpoint v₁ check also failed because its score improved.
The final accuracy criterion checks degradation on trained endpoints and absolute agreement with identical weights.
It retains the original baseline-repeat tolerances. All eight checks pass.
The original probe used independent random local-frame rolls between heads.
Its identical-weight differences therefore include roll variation.
The paired-roll probe below supersedes that comparison for implementation qualification.
The accuracy probe uses eager evaluation; throughput measurements use compiled training.
Full-run accuracy still needs validation.

Cache artifacts also pass a GPU test across two nodes and two source directories.
The restored process records two graph-cache hits. Outputs and gradients match.

### Direct radial gradient reads

`--split-radial` keeps the three angular gradient groups separate during radial backward.
The kernels read each group directly, including reciprocal-edge node reductions.
This removes the full radial gradient concatenation buffer.
The forward values, FP16 operand storage, and FP32 reductions retain their existing definitions.
The dataset and Hessian targets retain their packed representation.

The flag requires `--head-precision fp16-edge`.
The segment wrapper accepts `SPLIT_RADIAL=1`.
Checkpoint metadata records the flag for resumed training and evaluation.
The combined configuration below qualifies this optional path for future training allocations.

The trainer also accepts `--python-switch-interval SECONDS` for controlled host scheduling tests.
The segment wrapper accepts `PYTHON_SWITCH_INTERVAL=SECONDS`.
The default retains the interpreter setting.
AMP reuses the finite result from its update helper and avoids two duplicate GPU scalar reads.
Overflow checks, loss scaling, retries, and checkpoint commit rules remain active.


### Layout copies and launch gaps

Use `FUSED_RANGE_PACK=1`, `SPLIT_RADIAL=1`, `FUSED_WIGNER=1`, and `PYTHON_SWITCH_INTERVAL=.001` together.
Keep `LOADER_WORKERS=2` and the existing private loader memory setup.

The next optimization keeps the radial backward groups separate through their consumers.
It avoids rebuilding the complete radial gradient tensor from the 3/4/2 angular groups.
Fused Wigner setup reduces the number of small rotation kernels.
A 1 ms Python switch interval helps the loader and GPU submission threads share the interpreter.
The trainer also removes two duplicate finite-result GPU reads per update.
It retains the original AMP checks and retries the same batch after overflow.

A matched 600-update replay compares the combined configuration with fused range packing alone.
The primary window uses accepted updates 301–600 and excludes compilation.
The reference takes 61.44 ms per update. The combined configuration takes 56.37 ms.
This increases throughput by 9.0%. Updates 101–200 improve by 4.3%.
Peak allocated and reserved GPU memory remain 63.58 GB and 66.31 GB.
A second replay includes the final duplicate finite-read cleanup in both paths.
It measures 61.91 ms for the reference and 56.93 ms for the combined path.
This confirms an 8.8% throughput increase on identical accepted batch sequences.
Final peak allocated memory is 63.58 GB. Reserved memory rises from 66.31 to 66.82 GB.
These short windows do not predict throughput for every molecule size.
Explicit cuBLAS selection and a larger heuristic cache show no consistent benefit.

The full CPU/CUDA trace reduces layout kernels with fused epilogues from 11.76 to 7.33 ms per update.
Those kernels also perform arithmetic and casts; this category is not pure memory copying.
Kernel count falls from about 919 to 778 per update.
Matrix products still take about 20.4 ms in that traced window.
CPU tracing increases host scheduling overhead, especially with the shorter switch interval.
Its apparent launch gaps therefore cannot establish the unprofiled improvement.
CPU use stays below the four allocated cores. Serial launch work can still delay GPU submission.

A second trace records CUDA activity alone for matched updates 301–400.
Its overhead is 4.0% for the reference and 2.6% for the combined path.
Layout kernels with fused epilogues fall from 12.57 to 7.94 ms per update.
Kernel count falls from 907 to 774 per update.
Gaps between kernels fall from 14.79 to 11.28 ms per update.
Conservative late host submissions explain 11.54 ms before and 8.96 ms after the change.
Kernel activity rises from 82.2% to 85.7% of the captured GPU time envelope.
Including GPU copies and memory initialization gives 82.5% before and 86.0% after.
The remaining device idle time is 11.05 ms per update.
These values measure trace activity, rather than sampled GPU utilization.
Both traces have complete launch correlations and no compilation events.
Matrix products still take 22.35 ms per update in this window.
Host submission, remaining layout work, and range reductions remain useful targets.


All 53 focused GPU tests pass, including compiled backward, checkpoint recomputation, and rotation edge cases.
A complete-head gradient check uses the same weights, batch, and random local-frame roll.
Eager gradients match exactly. Compiled relative L2 difference is 2.372e-5.
The repeated compiled baseline differs by 2.346e-5.
Both paths retain FP16 operand storage and FP32 products and reductions.

The paired accuracy probe uses 1,024 fixed monitoring samples and FP64 projected metrics.
It restores the same random local-frame roll before each head evaluation.
The combined trained endpoint and identical-weight comparisons pass the stated degradation limits.
Identical-weight Cartesian outputs differ by 0.0235% in relative L2 norm.
The radial-only trained endpoint fails three projected error limits despite matching eager gradients exactly.
That isolated endpoint is not accuracy-qualified. The combined package passes the separate check.
The short probes do not establish final training accuracy. Full validation remains necessary.

See [the layout benchmark record](frozen_hip_layout_benchmark.json) for paired metrics and gradient checks.

## TF32 scope

TF32 in the forward pass of the head changes the predicted Hessian.
A probe on the `step4000000` head (96 `validation_200k` structures, 2 to 35 atoms, A100) compared each setting with the strict FP32 output of the same weights.
Metrics use mass weighting and Eckart projection, in eV/(amu A^2).

| TF32 in | Eigenvalue MAE | Hessian MAE | Gradient relative error |
| --- | ---: | ---: | ---: |
| Nowhere (FP32 repeat) | 0.00018 | 0.000029 | 0.3% |
| Whole step | 0.00998 | 0.000844 | 36% |
| Frozen backbone only | 0.00020 | 0.000031 | 0.5% |
| Backward pass only | 0.00019 | 0.000030 | 0.4% |
| Radial MLPs (`rad_func`) only | 0.01010 | 0.000812 | 61% |
| Code of the head forward outside its modules only | 0.00058 | 0.000133 | 12% |

A fine-tune of this head for 20,000 steps with TF32 in the whole step and FP32 evaluation gave eigenvalue MAE 0.0187 on 500 held-out structures.
The matched strict FP32 fine-tune gave 0.0115, and the start checkpoint 0.0160.

`--tf32-scope` selects the region (`frozen_hip/tf32.py`). TF32 stays on in the frozen backbone and in the backward pass in each scope.

| Scope | Head forward | Compiled head |
| --- | --- | --- |
| `head-fp32` (default) | Strict FP32 | Yes |
| `scoped` | TF32 inside the head modules, strict FP32 in the radial MLPs and in the code of the head forward itself | No |
| `full` | TF32, as all runs before 2026-11-28 | Yes |

The same probe, with TF32 on in the process and the scope around the head forward:

| Scope | Compiled | Eigenvalue MAE | Hessian MAE | Gradient relative error |
| --- | --- | ---: | ---: | ---: |
| `head-fp32` | No | 0.00019 | 0.000032 | 0.4% |
| `scoped` | No | 0.00032 | 0.000047 | 1.7% |
| `full` | No | 0.01014 | 0.000839 | 40% |
| Strict FP32 | Yes | 0.00019 | 0.000030 | 0.4% |
| `head-fp32` | Yes | 0.00018 | 0.000031 | 0.6% |
| `full` | Yes | 0.01024 | 0.000826 | 39% |

In the probe the backward pass carried 0.063 s of the 0.093 s per batch that TF32 saves, and `scoped` recovered 0.018 s of the forward part.
Evaluation uses the strict FP32 head forward for `head-fp32` and `scoped`.
A head trained with `full` needs TF32 at inference to reproduce its training-time output.
The probe ran the head with FP32 head precision. It did not run `train.py` end to end, and it did not cover `--head-precision fp16-edge`.
`tools/benchmark_hip_precision.py` compares the scopes on trainer-format shards, with `--compile-head` for the compiled head.

## Training configuration against FP32 inference

The `step4000000` checkpoint records `head_precision: fp16-edge`, `tf32: True`, and fused kernels.
A forward comparison with the same weights and backbone features on 200 `validation_200k` structures (2 to 328 atoms) gives:

| Head forward | Eigenvalue MAE vs FP32 head | Eigenvalue MAE vs autograd | Lowest-mode cosine vs autograd |
| --- | ---: | ---: | ---: |
| FP32 head, no TF32 | 0.00012 | 0.0157 | 0.881 |
| FP32 head with TF32 | 0.00934 | 0.0164 | 0.878 |
| `fp16-edge` training configuration with TF32 | 0.01013 | 0.0161 | 0.880 |
| `fp16-edge` training configuration without TF32 | 0.01009 | 0.0160 | 0.877 |

The reduced-precision forward differs from the FP32 forward by eigenvalue MAE 0.010, with or without TF32.
FP32 inference is not worse against the autograd reference than the training configuration.


## Radial MLP precision in the FP16 edge mode

The difference between the `fp16-edge` forward and the FP32 forward comes from the radial MLPs (`rad_func`) of the head blocks.
`--radial-fp32-layers k` keeps the first `k` `Linear` layers of each radial MLP in FP32. The default is 2.
Runs before 2026-11-28 used 0; a resume of such a run needs `--radial-fp32-layers 0` (`RADIAL_FP32_LAYERS=0` in the segment launcher).

Forward and gradient against the FP32 head, `step4000000`, 160 `validation_200k` structures, A100 80 GB:

| Head | Eigenvalue MAE vs FP32 head | Gradient error | Gradient cosine | Forward + backward per batch |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 0 | 0 | 1 | 0.292 s + 0.526 s |
| FP32, TF32 in backward | | | | 0.292 s + 0.206 s |
| `fp16-edge`, k = 0 | 0.0112 | 124% | -0.72 | 0.097 s + 0.104 s |
| `fp16-edge`, k = 1 | 0.00066 | 6% | 0.9995 | 0.097 s + 0.099 s |
| `fp16-edge`, k = 2 | 0.00039 | 9% | 0.9993 | 0.099 s + 0.101 s |
| `fp16-edge`, k = 3 | 0.00028 | 4% | 0.9998 | 0.118 s + 0.147 s |

Matched fine-tunes of `step4000000` on `validation_200k` teacher Hessians (block loss, 20,000-step cosine schedule, seed 7, same data order, 500 dev structures, EMA weights, FP32 dev evaluation, step 10,000).
Metrics use mass-weighted, Eckart-projected Hessians.

| Head in training steps | Eigenvalue MAE | Lowest-mode cosine | Hessian MAE | s/step |
| --- | ---: | ---: | ---: | ---: |
| Start checkpoint | 0.0160 | 0.872 | 0.00122 | |
| FP32, no TF32 | 0.0118 | 0.881 | 0.00118 | 1.19 |
| FP32 head, `--tf32-scope scoped` | 0.0117 | 0.881 | 0.00118 | 0.61 |
| `fp16-edge`, k = 2, `--tf32-scope head-fp32` | 0.0117 | 0.880 | 0.00118 | 0.30 |
| `fp16-edge`, k = 3, `--tf32-scope head-fp32` | 0.0117 | 0.880 | 0.00118 | 0.34 |
| `fp16-edge`, k = 0, `--tf32-scope head-fp32` | 0.0181 | 0.870 | 0.00122 | 0.30 |

These fine-tunes ran with the evaluation trainer (`hipeval/finetune_sub.py`), which applies the same `enable_edge_precision` code.
The end-to-end test of `train.py` is in the next section.

## Launcher default and end-to-end test (2026-11-28)

`scripts/train_frozen_hip_segment.sh` now selects `HEAD_PRECISION=fp16-edge` with its required kernels for heads on complete graphs.
`train.py` ran end to end through the launcher on 16 training shards (6,337 samples, 12 to 45 atoms, A100 80 GB, torch 2.8.0+cu128, 300 updates, same data order):

| Head | Block RMSE at update 100 / 200 / 300 | Steady s/update | Result |
| --- | --- | ---: | --- |
| `fp16-edge`, 2 FP32 radial layers, not compiled | 2.0463 / 1.1455 / 0.9963 | 0.052 | pass |
| Same, stopped at update 153 and resumed | 2.0463 / 1.0746 / 0.9971 | 0.052 | pass |
| FP32, compiled | 2.0463 / 1.1836 / 0.9920 | 0.054 | pass |
| `fp16-edge` resumed with `RADIAL_FP32_LAYERS=0` | | | stops: "Resume requires the same radial precision" |
| `fp16-edge` with `--compile-head` (0, 2 or 3 FP32 radial layers; 1 or 2 head layers) | | | CUDA illegal memory access in the first backward pass |
| `fp16-edge` with a 12 Å message and 20 Å readout cut-off | | | nonfinite gradients |

Rules that follow:

- The launcher passes `--compile-head` only for the FP32 head (`COMPILE_HEAD=1` forces it).
- A head with a message or readout cut-off keeps the FP32 head. `train.py` rejects `fp16-edge` with a cut-off.
- `TF32_SCOPE` selects the TF32 scope in the launcher.

The size- and charge-invariant head (`HEAD_LAYERS=2`, `HEAD_WIDTH_MULTIPLIER=2`, 12 Å and 20 Å cut-offs, structural sum rule, bounded charge and spin input) ran 300 updates on the same data:

| TF32 scope | Compiled | Block RMSE at update 100 / 200 / 300 | Steady s/update |
| --- | --- | --- | ---: |
| `head-fp32` | yes | 1.3514 / 0.6586 / 0.5712 | 0.193 |
| `head-fp32` | no | 1.3514 / 0.6668 / 0.5402 | 0.219 |
| `scoped` | no | 1.3514 / 0.6555 / 0.5792 | 0.167 |
| `full` | no | 1.3520 / 0.6402 / 0.6406 | 0.137 |

The two `head-fp32` rows use the same arithmetic and differ by 5% at update 300, so these short runs do not rank the scopes by accuracy.

## FP16 edge kernels for cut-off heads, and the compiled FP16 head (2026-11-28)

This section replaces the two rules of the section above (no compilation and FP32 for cut-off heads).

**Cause of the cut-off failure.** With `--head-message-cutoff` the message blocks ran on the pairs inside the cut-off, a masked subset of the Hessian graph. The FP16 kernels index complete graphs and read wrong memory on a subset.
**Fix.** `enable_edge_precision` sets `head.complete_message_graph`. The message blocks then keep every pair, and the message envelope is zero at and beyond the cut-off. In FP32 this gives the same Hessians and gradients as the masked graph (difference 0 on 160 structures).

**Cause of the compile failure.** Only `--skinny-readout`. Its Triton kernels receive column slices with the row stride of the parent tensor. The compiled graph copies each slice into a smaller buffer, and the kernel reads past its end. The launcher now compiles the head and leaves the skinny readout off; `train.py` rejects both together.

Probe on a trained cut-off head (2 layers, width 2, 12 Å and 20 Å cut-offs, structural sum rule, bounded charge and spin input; 6,000 training updates; 160 `validation_200k` structures up to 345 atoms; one training step per setting, compared with the FP32 step):

| Setting | Forward + backward | Eigenvalue MAE vs FP32 (mean / p99) | Gradient error |
| --- | --- | --- | ---: |
| FP32 | 5.2 s + 10.3 s | 0 | 0 |
| FP32 forward, TF32 backward (`head-fp32`) | 5.2 s + 3.1 s | 0 | 0.01% |
| `scoped` TF32 | 3.2 s + 3.1 s | 0.00004 / 0.00007 | 0.01% |
| Full TF32 | 1.7 s + 3.1 s | 0.00333 / 0.00665 | 0.65% |
| `bf16-mlp` | 4.8 s + 3.1 s | 0.02282 / 0.03840 | 4.7% |
| `fp16-edge`, 2 FP32 radial layers | 2.0 s + 2.8 s | 0.00038 / 0.00087 | 0.12% |
| `fp16-edge`, 3 FP32 radial layers | 2.3 s + 3.5 s | 0.00016 / 0.00024 | 0.02% |
| `fp16-edge`, 0 FP32 radial layers | 1.7 s + 2.6 s | 0.00342 / 0.00640 | 0.61% |

Matched continuations of that head from update 6,000 to 9,000 (same seed and data order, FP32 evaluation of the EMA head on 200 dev structures):

| Head in training steps | Updates/s | Dev eigenvalue MAE | Low-3 overlap |
| --- | ---: | ---: | ---: |
| FP32 forward, TF32 backward | 1.64 | 0.0483 | 0.660 |
| `scoped` TF32 | 1.97 | 0.0469 | 0.664 |
| `fp16-edge`, 2 FP32 radial layers | 3.23 | 0.0475 | 0.661 |

`train.py` through the launcher on 20 shards over the size range (2,802 samples, 10 to 298 atoms, batches of about 2,150 atoms, A100 80 GB, 300 updates, same data order; large molecules are over-represented against the training set):

| Head | Pairs per microbatch | Compiled | Seconds per update | Block RMSE at update 300 | Peak GPU memory |
| --- | ---: | --- | ---: | ---: | ---: |
| Cut-off head, FP32 forward | 393,216 | yes | out of memory | | |
| Cut-off head, `scoped` TF32 | 393,216 | no | out of memory | | |
| Cut-off head, `fp16-edge`, skinny readout | 393,216 | no | 0.539 | 0.5381 | 64.3 GB |
| Cut-off head, `fp16-edge` | 393,216 | no | 0.541 | 0.5379 | 64.3 GB |
| Cut-off head, `fp16-edge` | 393,216 | yes | 0.419 | 0.5391 | 56.8 GB |
| Cut-off head, FP32 forward | 262,144 | yes | 0.956 | 0.5863 | 65.1 GB |
| Cut-off head, `scoped` TF32 | 262,144 | no | 0.807 | 0.5632 | 71.9 GB |
| Cut-off head, `fp16-edge` | 262,144 | yes | 0.421 | 0.5394 | 38.5 GB |
| One-layer head, FP32 forward | 524,288 | yes | 0.268 | 0.7918 | 52.9 GB |
| One-layer head, `fp16-edge`, skinny readout | 524,288 | no | 0.166 | 0.7815 | 31.4 GB |
| One-layer head, `fp16-edge` | 524,288 | yes | 0.145 | 0.7864 | 31.4 GB |

Launcher default for every head: `fp16-edge`, 2 FP32 radial layers, TF32 in the backbone and the backward pass, compiled head, no skinny readout.
Chunked inference on large systems still uses the FP32 head with the masked message graph.

## Pair skipping for cut-off heads (2026-11-30)

This section replaces the complete-message-graph rule of the section above.

**Finding.** Only the segmented radial backward kernel (`segmented_radial_dx`) used the complete-graph layout: it computed the address of the reciprocal pair (j,i) from the per-atom pointer. All forward kernels and the unsegmented backward kernel work on a target-sorted subset of pairs.
**Change.** With `subset=True` the kernel reads the reciprocal address from `searchsorted(target * N + source, source * N + target)`. `set_message_pair_skipping` selects this path, and a head with a message cut-off now runs its message blocks only on the pairs inside the cut-off. `--complete-message-graph` (launcher: `COMPLETE_MESSAGE_GRAPH=1`) restores the form with every pair.

Probe on the trained cut-off head (6,000 updates), `fp16-edge` with 2 FP32 radial layers, one training step, A100 80 GB:

| Structures | Pairs beyond 12 Å | Message pairs | Forward + backward | Peak memory | Eigenvalue MAE vs FP32 | Gradient error |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| 160, all sizes | 27% | all | 1.80 s + 2.63 s | 23.5 GB | 0.00050 | 1.8% |
| 160, all sizes | 27% | inside cut-off | 1.47 s + 2.16 s | 20.9 GB | 0.00050 | 1.8% |
| 96, 150 atoms or more | 31% | all | not clean + 9.51 s | 23.1 GB | 0.00070 | 2.0% |
| 96, 150 atoms or more | 31% | inside cut-off | 2.61 s + 4.91 s | 20.8 GB | 0.00070 | 2.0% |

The forward time of the third row includes kernel compilation. With 3 FP32 radial layers the gradient error is 0.3% and the eigenvalue MAE 0.00017 to 0.00019, with or without skipping.

Compiled launcher, v2 head, 393,216 pairs per microbatch, 400 updates (mean of updates 201 to 400):

| Data | All pairs | Pairs inside cut-off | Block RMSE at 300 / 400 (all, skipped) |
| --- | ---: | ---: | --- |
| 10 to 298 atoms (planned training mix) | 0.457 s/update | **0.383 s/update** (16% faster) | 0.529 / 0.579, 0.537 / 0.599 |
| 12 to 45 atoms (no pair beyond 12 Å; 300 updates, updates 201 to 300) | 0.088 s/update | 0.095 s/update (8% slower) | not compared |

The loss difference is inside the 5% run-to-run spread of two runs with the same arithmetic. Default: skip pairs. Use `COMPLETE_MESSAGE_GRAPH=1` only for data with no structure larger than the message cut-off.

**Readout pairs.** A readout limited to pairs inside the 20 Å cut-off (`fully_connected_hessian = False`) is rejected: 4% of pairs lie beyond 20 Å, the FP32 training gradient changes by 1 to 4%, and the FP16 readout kernels fail with an illegal memory access.

**Inference.** `hipeval` fast mode (`fp16-edge`, 3 FP32 radial layers, fused FP16 backbone, pairs inside the cut-off) on 1,000 `validation_200k` structures: 15.9 s against 40.3 s in FP32 (2.5 times), eigenvalue MAE against FP32 0.00030 (a second FP32 run: 0.00022), eigenvalue MAE against the teacher 0.0797 against 0.0796.

Results: `eval_hessians/results/cutskip_20261130/` (per-structure files) and `backups/` plus `evaluation/cutskip_20261130/` in the private evaluation dataset.
