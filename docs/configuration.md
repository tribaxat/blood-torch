# Training configuration

## Model shapes

Use `small`, `medium` or `large` as before, or give `LAYERSxWIDTH` in decimal. For example, `2x64` and `small` have the same layout and initialization. This opt-in syntax is available in v0.4.0. The released v0.3.1 package still uses preset names.

```powershell
./bloodtorch.exe config 1x32
./bloodtorch.exe config 8x320 512 768 memory
./gpu/run.ps1 check 1x32
```

`config SIZE [CONTEXT [VOCAB [memory]]]` prints JSON without allocating weights. In Blood call `let g = bloodtorch.model("8x320")?` and `let count = g.validate(128,false)?` before allocation. For custom vocabulary or memory use `bloodtorch.GPT { layers: 8, width: 320, vocab: 768, memory: true }`. The second argument of `validate` selects CUDA constraints. Use `g.config_error(context,cuda)` for a diagnostic, `g.describe(context)` for resolved JSON, and `TrainingState.configured` with a matching tokenizer to start a session.

- Training uses 1–128 blocks and width 32–4,096 divisible by 32. Each 32-channel head uses rotary positions. The MLP width is four times the model width. Epsilon is 1e-5. The frozen absolute-position importer remains inference-only.
- Presets use 2×64, 4×128 and 6×192 with 257 byte/marker IDs and memory off by default. The [portable preset](portable-preset.md) fixes 2×64 at context 128 in versioned BT03 and BTR3 files for converters. Vocabulary ranges from 257 to 32,768 on CPU and CUDA. A worker learns up to 32,511 merges. See [BPE and the measured vocabulary sweep](../benchmarks/vocabulary/README.md) for corpus limits, output memory and replay checks.
- Training supports multiples of 32 from 128 (default) through 4,096. Default [rows](../runtime/README.md#batch-geometry) for 128, 256, 512, 1,024, 2,048 and 4,096 are 16, 8, 4, 2, 1 and 1 respectively. Auxiliary memory remains restricted to 128, 256 and 512. See [attention](attention.md) for the square and tiled paths.
- For width W, layers L and vocabulary V, tied embeddings give V×W + L×(12×W² + 13×W) + 2×W parameters. Memory adds 17×W. Bounds are checked before multiplication, with a ceiling of 1,400,000,000 parameters ([#133](https://github.com/tribaxat/blood-torch/issues/133), formerly 150,000,000; see [the model ceiling](memory.md#model-ceiling)). This is a geometry check. It does not guarantee enough RAM or VRAM: the worker checks the plan against the device before it builds any state.
- Use the [versioned format](snapshots.md) for non-preset models via the worker or CPU `train-v3`. Legacy checkpoint writes and the standalone GPU train and benchmark commands require a preset geometry. Use `verify/config.ps1` after the CPU builds and add `-Gpu` after building the CUDA worker to verify the interface and refusal paths.

Use the [FP32 memory planner](memory.md) to estimate host and device tensor storage before training.

## Historical settings

These are the settings for the published December 2026 runs. They describe the tested machine. The CPU trainer does not need a CUDA installation.

## Machine and software

| Component | Measured or pinned version |
| --- | --- |
| CPU | AMD Ryzen 7 5700X, 8 cores and 16 logical processors |
| RAM | 64 GiB, two 32 GiB modules configured at 3200 MT/s |
| GPU | NVIDIA GeForce RTX 3090, 24,576 MiB, compute capability 8.6, 350 W power limit |
| OS | Windows 11 Pro x64, build 26300, WDDM |
| NVIDIA | Driver 621.14, CUDA runtime 13.2.86, cuBLAS 13.4.1.3 |
| Build | Blood 0.0.25 (02fef4fd), LLVM-MinGW 20261215 UCRT x64, Clang 23.1.8, release builds |
| Windows tools | MSVC 14.44.35207, SDK 10.0.26100.0, PowerShell 7.7.0 |
| Comparators only | LibTorch and PyTorch 2.16.0+cu132, cuDNN 9.28.1, CPython 3.14.6, four CPU threads for Python and two for LibTorch |

[Device reading before the native comparison](../benchmarks/rtx3090/gpu.csv). The PC also drove desktop workloads. The test did not lock GPU clocks, isolate the CPU or measure energy consumption. The configured power limit is not a measurement of power draw.

## Model

| Preset | Blocks | Width | Heads | MLP width | Parameters | GPU workspace bytes | Generated kernels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| small | 2 | 64 | 2 | 256 | 116,544 | 56,448,768 | 47 |
| medium | 4 | 128 | 4 | 512 | 826,240 | 220,896,000 | 87 |
| large | 6 | 192 | 6 | 768 | 2,718,912 | 504,934,144 | 127 |

The workspace is the explicit model and scratch allocation. Total VRAM use also includes the driver, context, library and graph allocations. Each decoder block applies pre-layer normalization (epsilon 1e-5), causal self-attention with 32 channels per head, a residual connection, another pre-normalization and a fourfold GELU MLP with a second residual. Rotary positions use adjacent channel pairs in Q and K, base 10,000. The final normalization feeds a projection tied to the input embedding. No dropout, learned position table, auxiliary memory or external lookup index is used.

Weights start from a normal distribution with standard deviation 0.02. Attention output and MLP contraction weights use 0.02 divided by the square root of twice the block count. Normalization scales start at one and biases at zero. [Initialization](../gpt.blood) uses [Park-Miller draws and Box-Muller sampling](../random.blood). Seed 42 initializes two local generators for weights and training windows. The comparison fixtures supply the actual initial weights and batches to every backend.

## Data and optimizer

| Setting | Value |
| --- | --- |
| Corpus | [Synthetic stories](../stories.blood) generated locally, 2,048 training documents and 32 validation documents |
| Data seeds | 38,179 for validation first, 51,037 for training. A shared map excludes exact duplicates. |
| Vocabulary | Bytes 0 to 255 and document marker 256. No BPE merges. |
| Training stream | 532,623 tokens including document markers. Windows start at random offsets and may span documents. |
| Batch | 16 sequences, 128 positions each, 2,048 next-token targets per update |
| Loss | Mean cross-entropy in nats per target, no label smoothing |
| Validation | 65 complete windows with stride 128, 8,320 targets. The incomplete tail is omitted. |
| Math | FP32 network and moments, no mixed precision. CPU loss and gradient norm accumulate in FP64. |
| Optimizer | AdamW, fixed learning rate 0.003, betas 0.9 and 0.95, epsilon 1e-8, weight decay 0.05 on all parameters |
| Clipping | Global gradient L2 norm capped at 1 before updating either moment, denominator offset 1e-6 |
| Sampling | Start at 256, seed 91, temperature 0.8, up to 240 tokens or the next marker. Display replaces nonprintable bytes with question marks. |

Held-out documents share the story generator, grammar and vocabulary with training. Exact duplicate exclusion does not prevent similar sentences. Validation describes compression on this generated distribution.

## Small GPT from initialization to step 1,000

The two [CPU](../benchmarks/stories-42.log) and [GPU](../benchmarks/gpu-stories-42.log) runs used the same seed and 2,048,000 training targets, about 3.85 times the stream length in randomly sampled windows. Each row below is a training minibatch measured before its update.

| Step | CPU loss | GPU loss |
| ---: | ---: | ---: |
| 1 | 5.5597 | 5.5597 |
| 25 | 2.7171 | 2.7176 |
| 100 | 1.3634 | 1.3648 |
| 200 | 0.6086 | 0.6184 |
| 500 | 0.3684 | 0.3724 |
| 1,000 | 0.2970 | 0.2933 |

Initial validation was **5.5541** on the identical starting weights. Final validation was **0.2893 on CPU** and **0.2903 on GPU**, a drop of about 94.8% on each backend. The GPU score corresponds to 0.419 bits per target, including document markers. A [second CPU smoke run](../benchmarks/stories-73.log) with seed 73 reduced loss from 5.5003 to 1.4844 in 100 steps.

The CPU command took 184.55 s and the GPU command took 2.04 s. The resulting roughly 91-fold wall-time ratio includes different work. CPU training also did initial evaluation, a second validation after reload and text sampling. Other compilation and testing overlapped the CPU run. The GPU command included initialization, CPU validation and a checkpoint round-trip. Its timed training loop alone took 829.26 ms including batch selection, about 2.47 million targets/s. The separate [steady-state benchmark](../GPU.md) used precomputed inputs.

To repeat the CPU experiment after building, choose a fresh path.

```powershell
.\bloodtorch.exe train small 1000 small-cpu.bt 42
.\bloodtorch.exe eval small-cpu.bt
```

See the [GPU commands](../GPU.md#gpu-setup) for the corresponding GPU run.
