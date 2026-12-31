# Vulkan matrix products against PyTorch on a Radeon 780M (#108)

On the integrated Radeon 780M of a laptop, the Vulkan product of [`vulkan/`](../../vulkan/AGENTS.md) was faster than PyTorch 2.15.0 with ROCm 10.2.0 on the dense products of training at width 320, taking 0.37 to 0.71 times as long. At width 128 it took 0.54 to 0.97 times as long, and the closest of these products change sides between runs. On the batched attention products it took 0.99 to 1.65 times as long, so PyTorch was faster on most of them. Summed over the products of one layer, the head and one row's attention, Vulkan took 0.74 times as long at width 128 and 0.51 times at width 320.

Both sides ran on the same GPU, with the same memory layouts and random values from the same range. Figures are medians of three runs of [`verify/vulkan-benchmark.ps1`](../../verify/vulkan-benchmark.ps1) at the clean revision `31103dd` on 31 December 2026, unless stated otherwise.

This compares single matrix products, not training. The Vulkan backend cannot train yet.

## Results

Microseconds per product by the wall clock, lower is better. Shapes are m × n × k × batch. A ratio below 1 means that Vulkan was faster. The last two columns give the ratios of the single runs, and of one more run in reversed order.

| Product | Shape | Vulkan | PyTorch | Vulkan / PyTorch | Single runs | Reversed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| w128 forward 128→384 | 1024×384×128 | 83.8 | 153.3 | 0.55 | 0.54 to 0.57 | 0.60 |
| w128 weight gradient 128×384 | 384×128×1024 | 108.0 | 134.2 | 0.80 | 0.78 to 0.81 | 0.91 |
| w128 input gradient 512→128 | 1024×128×512 | 198.3 | 204.1 | 0.97 | 0.91 to 1.06 | 1.11 |
| w128 attention scores | 128×128×32×4 | 17.0 | 17.1 | 0.99 | 0.92 to 1.05 | 1.15 |
| w128 attention values | 128×32×128×4 | 26.7 | 17.3 | 1.55 | 1.52 to 1.65 | 1.75 |
| w320 forward 320→1280 | 1024×1280×320 | 538.4 | 1,364.5 | 0.39 | 0.37 to 0.39 | 0.40 |
| w320 input gradient 960→320 | 1024×320×960 | 500.2 | 918.1 | 0.54 | 0.52 to 0.55 | 0.54 |
| w320 weight gradient 1280×320 | 320×1280×1024 | 615.2 | 1,069.5 | 0.58 | 0.53 to 0.58 | 0.59 |
| w320 attention scores | 128×128×32×10 | 29.8 | 24.4 | 1.22 | 1.19 to 1.24 | 1.18 |
| w320 attention values | 128×32×128×10 | 37.9 | 23.0 | 1.65 | 1.48 to 1.86 | 1.57 |
| 1024 cube | 1024×1024×1024 | 1,319.4 | 3,016.9 | 0.44 | 0.39 to 0.44 | 0.44 |
| 4096 cube | 4096×4096×4096 | 84,718.6 | 199,634.5 | 0.42 | 0.38 to 0.43 | 0.43 |

All 32 products are in [summary.csv](summary.csv) with the range of the three runs. Every run timed Vulkan first and PyTorch second. In the [reversed run](reversed/raw-torch.txt), with the same programs, the ratios at width 320 and of the cubes changed by at most 0.09. At width 128 the sum rose from 0.74 to 0.82, and Vulkan was slower on two dense products, the input gradient 512→128 and the weight gradient 128×128. Treat ratios from about 0.9 to 1.1 as ties.

Dense products reached 0.64 to 1.20 TFLOPS on Vulkan and 0.52 to 0.75 on PyTorch at width 128, and 0.91 to 1.61 against 0.50 to 0.79 at width 320. The raw output, table and metadata of each run are in `run-1`, `run-2` and `run-3`, for example [run-1/results.json](run-1/results.json). In the results.csv of a run, `vulkan_ns` and `vulkan_gflops` come from GPU timestamps, and the PyTorch columns and `vulkan_over_torch` from the wall clock. The GFLOPS in summary.csv use the wall clock on both sides.

For the attention products, recording and submitting is a visible part of the Vulkan time. The width-128 scores took 12.8 µs on the GPU and 17.0 µs by the wall clock.

## Method

The [timing protocol](../../docs/vulkan.md#timing-protocol) was committed before the runs. PyTorch computed all 32 products within the bound of `check` before it was timed, on at most 128 rows of each, with the largest error at 0.07 of its bound. On Vulkan, `check` at `31103dd` covers every timed product except the two cubes. Both passed in a later build with the same matrix product and an extended check, whose output is [check-cubes.txt](check-cubes.txt): 71 products, 0 failed.

Three trials shaped the protocol:

- **Slow start.** After 5 s of idle time, PyTorch's first round took about 3 times as long per product as later ones, and the speed settled after 0.15 to 0.2 s in all six attempts of [vulkan-torch-ramp.py](../../verify/vulkan-torch-ramp.py), listed in [ramp.txt](method/ramp.txt). This trace was taken after the runs, to record what earlier trials had shown. One discarded round of 20 products was too short for that. Both sides now work for 0.5 s first.
- **Unfilled buffers.** The Vulkan side did not fill its buffers. Products of random values took up to 1.14 times as long, from the sums of two alternating runs each: [unfilled](method/vulkan-plain1.txt), [filled](method/vulkan-fill1.txt), [unfilled](method/vulkan-plain2.txt), [filled](method/vulkan-fill2.txt). These are GPU times with the program of `619d72a`, in rounds of 20 products after one discarded round. The filled one had an uncommitted change that uploads random values into the three buffers.
- **GPU events.** For small products PyTorch's GPU events gave times far below the wall clock, such as 0.2 against 14.8 µs in [torch-events.txt](method/torch-events.txt), the output of a script that was not kept. Only the wall clock is used for the comparison.

To see whether the layouts hold PyTorch back, [vulkan-torch-variants.py](../../verify/vulkan-torch-variants.py) timed it once with [plain row-major operands](raw-contiguous.txt) and once with [hipBLASLt requested](raw-hipblaslt.txt) as its BLAS library. PyTorch reports that as not supported on Windows and kept its default library, as the first line of the file shows. That file is therefore a repeat of the comparison, `torch_repeat_ns` in summary.csv, and hipBLASLt was not measured. Compared with this repeat, plain operands took about 12 percent less time on the width-320 forward products, whose weights are transposed in training, and the same time on the cubes. Against the fastest of the three PyTorch times, Vulkan took 0.39 to 0.97 times as long on the dense products and 0.99 to 1.65 times on attention.

## Machine

The laptop, driver and memory of the [first record](../vulkan-gemm-780m-108/README.md#machine): Ryzen 7 7840S, Radeon 780M with Adrenalin 26.12.1, 32 GiB shared memory, Windows 11 Pro. It ran on mains with the battery at 98 percent, in the Windows power mode Best performance. [state.jsonl](state.jsonl) has the power state and load around each run, and [packages.txt](packages.txt) the Python packages. PyTorch ran on Python 3.12.7.

## Limits

- One laptop, one driver and one PyTorch build. AMD's libraries may be tuned better for other GPUs and on Linux, so this says nothing about PyTorch elsewhere.
- PyTorch runs eagerly, so its time includes dispatch from Python. That matters most for the attention products. There its rounds differed by up to 1.71 times within a run.
- The rounds measure sustained speed. In the filled trials above, which ran only 120 products in all, the 1024 cube took 1,069 and 1,079 µs of GPU time on Vulkan, against 1,266 µs here.
- PyTorch's third run was up to about 1.3 times as slow as its first on some width-128 products and the width-320 attention values, and about 1.1 times on the largest. Vulkan's runs stayed within 1.08 times. GPU clocks and temperature were not recorded.
- The sums count the attention of one row of 128 tokens, as in the [cuBLAS record](../vulkan-gemm-107/README.md). With the attention of all eight rows of 1,024 tokens, Vulkan took 0.80 times as long at width 128 and 0.53 times at width 320.
- Do not compare these times with the first record or the cuBLAS record. They used other rounds and unfilled buffers.

## Repeat

At the revision that added this record or later, on an idle machine, after installing PyTorch as in the [timing protocol](../../docs/vulkan.md#timing-protocol):

```powershell
pwsh -NoProfile -File verify/vulkan-benchmark.ps1
.tools/torch-rocm/Scripts/python.exe verify/vulkan-torch-variants.py contiguous
.tools/torch-rocm/Scripts/python.exe verify/vulkan-torch-variants.py hipblaslt
```
