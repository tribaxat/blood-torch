# BloodTorch

[![CPU tests](https://github.com/tribaxat/blood-torch/actions/workflows/cpu.yml/badge.svg)](https://github.com/tribaxat/blood-torch/actions/workflows/cpu.yml)
[![License MIT](https://img.shields.io/badge/license-MIT-27785d)](LICENSE)
[![Blood 0.0.25](https://img.shields.io/badge/Blood-0.0.25-a33143)](https://github.com/anomalyco/blood/releases/tag/v0.0.25)

Machine learning in [Blood](https://github.com/anomalyco/blood) on CPU or CUDA. Build models from tensors, a reverse-mode tape, layers and optimizers, or train GPTs with the specialized trainer. Use the library in your own program, run the command-line trainer or stream requests to a worker that keeps the model and optimizer in memory. **Training needs no Python or PyTorch.**

**BloodTorch 0.5.0** adds CPU and CUDA tensors, a reverse-mode tape, named parameters, optimizers, layers and a way to extend them, on top of the unchanged GPT library, workers and model, checkpoint and resume file formats. It adds two new byte formats for named parameters (BTPS) and optimizer state (BTOP). [Migration, v0.4.0 file recheck and limits](docs/release-0.5.0.md) · [Operator and dtype matrix](docs/compatibility.md) · [Changelog](CHANGELOG.md).

**BloodTorch 0.4.0** configured GPTs, streamed UTF-8 documents, trained on CPU or CUDA and resumed from optimizer snapshots. All of it is unchanged in 0.5.0. [Tested combinations and limits](docs/release-0.4.0.md). The [worker guide](runtime/README.md) includes a complete example.

[Quick start](#quick-start) · [Library example](#use-the-library) · [Worker benchmarks](runtime/README.md#worker-benchmark) · [PyTorch comparison](GPU.md) · [Configuration](docs/configuration.md)

## BloodTorch ecosystem

BloodTorch provides the native training library. Five companion projects have separate roadmaps for [graph compilation](https://github.com/tribaxat/fusekiln), [model conversion](https://github.com/tribaxat/glyphraft), [local inference](https://github.com/tribaxat/hearthwit), [application packaging](https://github.com/tribaxat/stowfinch) and [serving](https://github.com/tribaxat/queuehelm). They are in planning. The current installation and CLI remain self-contained.

See [project responsibilities and dependencies](docs/ecosystem.md) or start with the [v1.0 roadmap](https://github.com/tribaxat/blood-torch/issues/2).

## Try the tensor API

See the [unreleased fixes](CHANGELOG.md#unreleased) and their
[regression cases](docs/test-coverage.md#regression-cases-added-after-the-operator-profiles)
for changes to parameter validation, gradient arithmetic, CUDA ownership
and worker replay. The performance profiles below identify their measured
revisions and predate the latest correctness fixes.

[Unreleased](CHANGELOG.md#unreleased) builds report a failed [CUDA tape](docs/cuda-tensors.md#gradients) cache eviction before writing gradients.

Three example packages use only public functions, each from its own project. The [classifier](docs/classifier.md) trains a multilayer model on generated rings, saves it and reloads it bit for bit in a second process. The [GPT example](docs/composable-gpt.md#running-it-from-your-own-project) builds the byte GPT from layers and matches the specialized trainer. The [custom layer](docs/extending.md) adds its own operator and backward rule and passes a numerical gradient check. Check what each operation supports in the [compatibility matrix](docs/compatibility.md).

```powershell
pwsh -NoProfile -File verify/classifier.ps1
pwsh -NoProfile -File verify/custom-layer.ps1
pwsh -NoProfile -File verify/examples.ps1 -Local
```

## Try the GPT trainer

From the [v0.5.0 source](https://github.com/tribaxat/blood-torch/tree/v0.5.0), follow the quick start and try a [custom GPT shape](docs/configuration.md#model-shapes), [estimate its memory](docs/memory.md) and train it with a [versioned file](docs/snapshots.md).

```powershell
./bloodtorch.exe config 1x32
./bloodtorch.exe plan 1x32 16 128 257 4
./bloodtorch.exe train-v3 1x32 5 custom.bt 42
./bloodtorch.exe score custom.bt
```

The [worker protocol](runtime/README.md#batch-geometry) supports explicit row counts. The original presets, batch defaults and checkpoint readers remain available. See the [reference measurements](benchmarks/v0.3.1/README.md) and [v0.4 tracker](https://github.com/tribaxat/blood-torch/issues/3) for tested cases and remaining experiments.

A [9,946,560-parameter pilot](benchmarks/pilot/README.md) trained for 32 updates on one RTX 3090, resumed from a checkpoint and reloaded the exported model. The report includes the initial failed check and the repeat from a clean clone.

Additional opt-in features include [masked accumulation](docs/accumulation.md), [bounded streaming](docs/stream.md), [wider vocabularies](benchmarks/vocabulary/README.md), [longer contexts](docs/attention.md), [mixed-precision products](docs/precision.md) and [cached CUDA decoding](docs/decode.md). Check the individual limits before combining features.

The largest [scale trial](benchmarks/ladder/README.md) trained 123,253,600 parameters for 32 updates with a byte vocabulary and context 128. The [matched comparison](benchmarks/matched/README.md) reports time to the same held-out score for two sizes, including the slower results.

## Training on your own data

Build the CPU worker after the [quick start](#quick-start) with `pwsh -File runtime/build.ps1`. Send JSON lines on standard input to control each update. A [CUDA library example](runtime/README.md#in-process-cuda-api) shows how to call the GPU directly from Blood.

The v0.3.0 worker measured **2.12 million targets/s** on an RTX 3090 and **64,760 targets/s** on a Ryzen 7 5700X with eight CPU groups, **4.00×** the one-group throughput. This [short benchmark](runtime/README.md#worker-benchmark) includes one request and reply per update on the 116,544-parameter byte model.

## Quick start

The tested platform is **Windows x64** with PowerShell 7, Visual Studio 2022 Build Tools or Visual Studio 2022 with the C++ desktop workload, and a Windows SDK. The bootstrap downloads pinned Blood and LLVM-MinGW archives, checks SHA-256 digests and extracts build tools into `.tools`. It leaves the system PATH unchanged.

```powershell
git clone --branch v0.5.0 https://github.com/tribaxat/blood-torch.git
cd blood-torch
pwsh -NoProfile -File bootstrap.ps1
pwsh -NoProfile -File build.ps1
.\bloodtorch.exe train small 5 smoke.bt 42
.\bloodtorch.exe score smoke.bt
```

The build runs the test suite and a separate consumer program. The five-step CPU smoke test should give a validation loss near **4.14**. Choose a new filename on each run. The trainer refuses existing files.

In a development checkout, use [the root build](docs/stack.md#components) to keep scratch sources in `runs/` out of compiler discovery. Save tracked text as UTF-8 for the distribution checks.

### Train on an NVIDIA GPU

Install CUDA 13 with cuBLAS. Point `BLOODTORCH_CUDA` at the toolkit root. The code generator targets **sm_86** and has been tested on an RTX 3090. [GPU requirements and checks](GPU.md#gpu-setup) include the expected file layout.

```powershell
$env:BLOODTORCH_CUDA = $env:CUDA_PATH
pwsh -NoProfile -File gpu/build.ps1
pwsh -NoProfile -File gpu/run.ps1 check small
pwsh -NoProfile -File gpu/run.ps1 train small 1000 stories.bt 42
.\bloodtorch.exe eval stories.bt
```

For CPU training, use `.\bloodtorch.exe train small 1000 stories-cpu.bt 42`. Both backends save BT01 weights. The CPU evaluator reloads either file, scores the same 8,320 targets and generates a sample.

### What the model learned

![Small GPT minibatch loss fell from 5.560 to 0.293 over 1,000 updates](docs/training.svg)

The chart connects [12 logged training batches](benchmarks/gpu-stories-42.log) from v0.2.0. In this separate experiment, training took 0.829 s and the command took 2.04 s in total. Validation loss reached 0.290 nats per token on different stories drawn from the same templates.

The [1,000-step GPU run](benchmarks/gpu-stories-42.log) produced this sample after a fresh reload.

> Ana was a curious child. Ana had a yellow drum and a red drum. Felix went to the bakery with Oscar. Owen liked the brown ring. Leo told a black book. Zoe was very happy.

The model picked up sentence structure. It still switches characters and confuses objects. The example uses generated data and no pretrained weights.

## RTX 3090 results

This **v0.2.0 standalone benchmark** compares the byte trainer with PyTorch. The table shows median milliseconds per full update, lower is faster. Each update trains on 16 sequences of 128 tokens in FP32. All implementations received identical initial weights and batches.

| Model | Parameters | BloodTorch | Python eager | Python graph + fused AdamW | LibTorch graph |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small | 116,544 | **0.811** | 8.608 | 1.097 | 1.078 |
| Medium | 826,240 | **2.529** | 16.655 | 2.983 | 3.031 |
| Large | 2,718,912 | **6.072** | 25.079 | 6.290 | 6.503 |

Small processed **1.35×** as many tokens per second as graph-optimized Python and **10.61×** as many as eager Python. The graph comparison better isolates the cost of the training implementation. On large, the advantage over graph-optimized Python narrowed to about 4%. LibTorch Graphs achieved lower median validation loss on medium.

These results cover one machine and one fixed workload. The [benchmark report](GPU.md) includes hardware, software, timing boundaries, loss comparisons, all 45 trials and instructions to rerun them. The optional Python and C++ programs in `verify/` serve only as comparison implementations.

## Development branch against PyTorch

In [two protocol v3 runs at d5e579f](benchmarks/pytorch-comparison-91-101/README.md) on a Ryzen 7 5700X, the four-layer CPU trainer took **54.77 and 52.97 ms** per update at defaults. PyTorch eager took 38.35 and 38.73 ms. The [paired CPU experiment](benchmarks/pytorch-comparison-91-101/cpu/README.md) found that reusing matrix tiles in backward reduced the complete step by 27–30% with exact replay.

Both runs on the Ryzen and one RTX 3090 had 11 faster, 3 equal and 82 slower verdicts across the 96 common comparisons. The [six-way table](benchmarks/pytorch-comparison-91-101/before-after.csv) also covers the parallel and caller-allocated variants. These are fixed workloads. They do not measure time to a quality target.

## v0.5.0 tensor API against PyTorch

For new runs use [protocol v3](docs/pytorch-comparison.md#version-3) and the matching report script. The v0.5.0 and #85–#86 runs used version 1. The #87–#90 runs used version 2.

The [#91 CPU profile](benchmarks/matmul-91/README.md) compares matrix layouts before and after blocking on the development branch.
The [#92 allocation profile](benchmarks/elementwise-92/README.md) compares first-write costs and end-to-end parallel addition before and after the change.
The [#98 CUDA profile](benchmarks/cuda-loss-98/README.md) measures scalar sums and complete forward passes on one RTX 3090.
The [#99 composed GPT profile](benchmarks/gpt-allocations-99/README.md) separates forward, backward and optimizer allocations.
The [#94 GPT rerun](benchmarks/composable-gpt-88/README.md) compares update times, heap traffic and resident peaks with the original measurements.
The [#100 threshold measurements](benchmarks/thresholds-100/README.md) cover the eight multithreaded CPU operators.
The [#95 alternating rebuilds](benchmarks/specialized-95/README.md) did not reproduce the earlier specialized trainer speedup.

This **v0.5.0 baseline** times the tensor operators, a GPT training update and the CUDA tensors against PyTorch 2.16 on the same fixtures. Every case passed its correctness checks before timing. Ratio is BloodTorch time divided by PyTorch time, so above 1 BloodTorch is slower.

| Workload | One thread on both sides | Each library's default threads |
| --- | ---: | ---: |
| Elementwise add and mul | 2.9 to 11.0 | 2.7 to 19.7 |
| Matrix product | 6.3 to 98.4 | 14.3 to 326.6 |
| GPT update, specialized trainer against eager PyTorch | 3.1 to 4.8 | 0.98 to 2.7 |
| GPT update, composed GPT against eager PyTorch | 4.1 to 6.0 | 4.5 to 12.4 |

Of 96 comparisons, BloodTorch 0.5.0 was faster in 2, equal in 3 and slower in 91. It was faster only on the small CUDA forward pass. It was equal on the small CUDA matrix product and on the specialized trainer at context 32. The CPU operators use one thread, and a product of two transposed operands runs a scalar loop. The [report](benchmarks/pytorch-comparison-v0.5.0/README.md) has every case, the conditions and the limits, under the [protocol](docs/pytorch-comparison.md) written before the run. These numbers are the starting point for the speed work. On main after #85 and #86 (not yet released), a product of two transposed operands takes 23.4 ms instead of 398 ms, sums take 0.20 to 0.31 of their v0.5.0 time and one large sum is faster than PyTorch ([before and after](benchmarks/pytorch-comparison-85-86/README.md)). After #87 to #90, also not yet released, the CUDA forward and backward take 0.24 to 0.35 of their v0.5.0 time and are faster than PyTorch at the small size, the composed GPT takes 0.58 to 0.74 of its time, and new `_parallel` and `_into` operators are available ([before and after](benchmarks/pytorch-comparison-87-90/README.md)). The v0.2.0 table above uses a different protocol and a specialized CUDA trainer, so the two cannot be compared.

## Use the library

From another Blood 0.0.25 package with Git available, install the tagged CPU library. See the [v0.5.0 migration guide](docs/release-0.5.0.md#upgrade-from-v040) for existing projects. The scheduler grant lets the library run parallel CPU tasks. Blood checks this grant even when your program only calls the sequential API.

```powershell
blood pkg add github:tribaxat/blood-torch@v0.5.0 --name bloodtorch --caps Scheduler
blood check
```

A project on v0.4.0 keeps working with `@v0.4.0`.

The [one-step example](examples/one-step/main.blood) is a second package in the [workspace](workspace.blood). It imports `bloodtorch`, trains on the bytes of `ABCD` and checks that the loss on the same sequence decreases. Run it after building with `.\runs\one-step.exe`.

```blood
let g = bloodtorch.model("small")?
let weights = g.init(42)
let optimizer = bloodtorch.AdamW.new(g.count())
let x: [u64; 4] = [256, 65, 66, 67]
let y: [u64; 4] = [65, 66, 67, 68]
let pred = g.forward(weights,x,4)
let loss = bloodtorch.cross_entropy(mut pred.logits,y,g.vocab)
let grad = g.backward(weights,x,4,pred)
let norm = optimizer.update(mut weights,grad,0.0001)
```

See the [library guide](docs/library.md) for the manifest, tensor layout and checkpoint format. BloodTorch implements the gradients for this GPT architecture. The session worker supports custom corpora and checkpoint resume. The opt-in [reverse-mode tape](docs/autograd.md) differentiates the listed tensor operators. Distributed training remains outside this version.

## Inside the implementation

| File | What to look for |
| --- | --- |
| [gpt.blood](gpt.blood) | Weight layout, residual blocks, tied readout and reverse pass |
| [kernels.blood](kernels.blood) and [attention.blood](attention.blood) | CPU SIMD, layer norm, GELU, RoPE and masked attention |
| [adamw.blood](adamw.blood) | Gradient clipping, bias correction and weight decay |
| [stories.blood](stories.blood) | Generated corpus, duplicate exclusion and next-token batches |
| [gpu/train.blood](gpu/train.blood) and [gpu/plan.blood](gpu/plan.blood) | Training graph, scratch memory, cuBLAS and graph replay |
| [gpu/emit.blood](gpu/emit.blood) | Blood code that emits PTX for the NVIDIA driver |

BloodTorch started as an experiment to train Um's base GPT in Blood. It is an independent, experimental project. Blood is pre-alpha, so the bootstrap pins the compiler. [Contributions](CONTRIBUTING.md) and [reproducible issue reports](https://github.com/tribaxat/blood-torch/issues) are welcome.

## License

[MIT](LICENSE). The Blood compiler, LLVM, NVIDIA libraries and optional PyTorch comparison dependencies retain their own licenses.
