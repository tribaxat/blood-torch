# BloodTorch on the RTX 3090

This comparison records the standalone **v0.2.0** byte trainer. Use the [v0.2.0 source](https://github.com/tribaxat/blood-torch/tree/v0.2.0) to reproduce it. The [v0.3.0 worker measurements](runtime/README.md#worker-benchmark) include a request and reply for every training update and have no PyTorch baseline.

On 28 December 2026 the small GPT took **0.811 ms per training update** with BloodTorch, **1.097 ms** with Python using CUDA Graphs and fused AdamW, and **1.078 ms** with the native LibTorch graph. Compared with the optimized Python run, BloodTorch processed 35% more tokens per second on small, 18% more on medium and 4% more on large. These are measurements of this implementation on one Windows PC.

[Full hardware and training configuration](docs/configuration.md) · [Native trials](benchmarks/rtx3090/results.csv) · [Native timing windows](benchmarks/rtx3090/windows.csv) · [Python trials and windows](benchmarks/rtx3090/python.csv)

## Median time per complete training update

Milliseconds per update, lower is faster. Each update has 2,048 training targets. The two optimized baselines use graph replay, as does BloodTorch.

| GPT | BloodTorch | Python eager | Python graph + fused | LibTorch eager | LibTorch graph |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small | 0.811 | 8.608 | 1.097 | 8.089 | 1.078 |
| Medium | 2.529 | 16.655 | 2.983 | 17.524 | 3.031 |
| Large | 6.072 | 25.079 | 6.290 | 23.625 | 6.503 |

| GPT | BloodTorch targets/s | vs Python eager | vs Python graph | vs LibTorch graph |
| --- | ---: | ---: | ---: | ---: |
| Small | 2,525,427 | 10.61x | 1.35x | 1.33x |
| Medium | 809,728 | 6.58x | 1.18x | 1.20x |
| Large | 337,271 | 4.13x | 1.04x | 1.07x |

Eager execution incurs scheduling and dispatch overhead that graph replay avoids. The eager Python baseline also uses default AdamW settings for kernel selection. These differences make the graph comparisons more informative. The implementation, data layout, optimizer kernels and math approximations differ, so these figures cannot isolate the performance of a programming language.

## Accuracy and checks

Median held-out cross-entropy in nats per token after 525 updates, lower is better. The [native summary](benchmarks/rtx3090/summary.csv) reports the range of process medians and the validation median. The Python timing script reports first and last training minibatch losses only.

| GPT | BloodTorch | LibTorch graph | LibTorch eager |
| --- | ---: | ---: | ---: |
| Small | 0.3457 | 0.3499 | 0.3499 |
| Medium | 0.3940 | 0.3737 | 0.3888 |
| Large | 0.3428 | 0.3558 | 0.3558 |

BloodTorch was faster on medium, but its median validation loss was higher. Its three medium scores ranged from 0.3718 to 0.4319. Repeats share one seed. Floating-point atomic reductions and the GPU GELU approximation can change a training trajectory. This test measures throughput at fixed update count. It does not determine the time to equal quality.

The first-step checks compare loss, gradient norm, every gradient and every updated parameter against the CPU path. The largest absolute gradient difference was 6.56e-7 and the largest post-update weight difference was 6.59e-5. See [small](benchmarks/rtx3090/small-check.log), [medium](benchmarks/rtx3090/medium-check.log), [large](benchmarks/rtx3090/large-check.log) and [CPU versus LibTorch](benchmarks/parity.log). This checks the first update independently of long-run loss.

## GPU setup

Run the [CPU setup](README.md#quick-start) first. The Windows CUDA 13 toolkit root should contain `lib\x64\cuda.lib` and the two runtime files `cublas64_13.dll` and `cublasLt64_13.dll` under `bin\x86_64` or `bin`. Set `BLOODTORCH_CUDA` explicitly if your CUDA installer did not set `CUDA_PATH`. Without the variable the scripts look in `.tools\cu13`. The PTX target is sm_86.

```powershell
$env:BLOODTORCH_CUDA = $env:CUDA_PATH
pwsh -NoProfile -File gpu/build.ps1
pwsh -NoProfile -File gpu/run.ps1 check small
pwsh -NoProfile -File gpu/run.ps1 train small 1000 new-gpu.bt 42
.\bloodtorch.exe score new-gpu.bt
.\bloodtorch.exe eval new-gpu.bt
```

The GPU build stages shared Blood sources under `runs\gpu-build` and generates the cuBLAS import library there. The launcher sets DLL search paths for its own process. CUDA device 0 runs the training graph. Validation and sampling use the CPU.

[Graph construction](gpu/train.blood) uses the CPU model's weight layout, initialization and input batches. [Blood generates PTX](gpu/emit.blood) for [normalization, pointwise operations and AdamW](gpu/ops.blood) and [attention](gpu/attention_gpu.blood). The driver compiles the generated instructions. [The CUDA interface](gpu/cuda.blood) calls the driver and cuBLAS. [The execution plan](gpu/plan.blood) uses FP32 SGEMM and strided batched matrix products. Weights, moments and scratch space remain on device.

## Reproduce the comparison

**BloodTorch alone.** Generate a starting checkpoint and batch fixture while timing 525 updates. The first path receives the trained weights. The second receives the starting weights and inputs. Both must be new files.

```powershell
pwsh -NoProfile -File gpu/run.ps1 bench small timed.bt small.bin
```

**Optional Python baseline.** Use a CUDA-enabled PyTorch environment. The reference requires only PyTorch and the Python standard library. It prints CSV to stdout. Repeat the previous command with new paths for medium and large if desired.

```powershell
python verify/python_gpu.py small.bin --rounds 3 > python-results.csv
```

**Optional native baseline.** Set `$Torch` to a native PyTorch root containing `include` and `lib`. Set `$Nvidia` to the companion directory containing `cu13`, `cudnn` and `cusparselt` with their Windows DLLs. These examples use the directory layout from the measured PyTorch 2.16.0+cu132 installation. The native comparison scripts invoke MSVC and link LibTorch directly. The GPU script fetches the digest-checked NVIDIA CRT header archive 13.2.86 if missing. Other versions may require changes to the LibTorch APIs or Windows import symbols.

```powershell
$Torch = Join-Path $env:VIRTUAL_ENV 'Lib\site-packages\torch'
$Nvidia = Join-Path $env:VIRTUAL_ENV 'Lib\site-packages\nvidia'
pwsh -File verify/parity.ps1 -Torch $Torch -Support "$Nvidia\cu13\bin\x86_64"
pwsh -File verify/benchmark.ps1 -Torch $Torch -Nvidia $Nvidia
```

Pass `-Size small` for the smallest comparison. Each run creates a timestamped folder under `runs`. The files named `small-1.bin`, `medium-1.bin` and `large-1.bin` also work as inputs to the Python comparator. No comparator is required to train a model.

## Timing protocol

1. Each backend starts with the same seed-42 weights, content and 525 pairs of input and target batches. Compare the fixture SHA-256 columns in the native and Python CSV files. A fixture starts with a [BT01 model](docs/library.md#bt01-file-format), followed by 525 rows of 4,098 float32 values. Each row contains 2,048 inputs, 2,048 targets and two Adam bias-correction factors. PyTorch computes its own correction factors.
2. The native harness rotates the execution order of BloodTorch, LibTorch graph and LibTorch eager over three rounds. Each runs in a fresh process. A common CPU evaluator reloads every native checkpoint. The separate Python sweep alternates mode order over three rounds in a single process with a fresh model and optimizer per run. The [C++](verify/torch_gpu.cpp) and [Python](verify/python_gpu.py) programs use PyTorch autograd and scaled dot-product attention.
3. The first 25 updates warm up the system. The PyTorch graph variants capture at update 11. Every timed update includes a host input transfer, forward and backward computation, clipping, AdamW and synchronized loss readback. Setup, data generation, validation and checkpoint I/O are outside the timer. No mixed precision or gradient accumulation is used.
4. Each run times five consecutive intervals of 100 training updates. Divide the time of each interval by 100, take its run's median, then take the median of the three runs. Throughput is 2,048,000 divided by milliseconds per update. The native suite contributes 27 runs and 135 intervals. The Python comparison contributes 18 runs and 90 intervals. The **45 runs cover 23,625 updates**, of which 22,500 were timed.
5. The [standalone 1,000-step experiment](docs/configuration.md#small-gpt-from-initialization-to-step-1000) additionally times batch selection inside the training loop. Its complete-command time also includes startup and evaluation. Keep those measurements separate from the steady-state numbers.
