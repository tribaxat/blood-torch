# Vulkan matrix products against cuBLAS (#107)

On one RTX 3090, the Vulkan product of [`vulkan/`](../../vulkan/AGENTS.md) took 1.49 to 2.91 times as long as cuBLAS on the dense products of training, and 0.79 to 0.90 times on the batched attention products. Summed over the listed products of one layer, the head and one row's attention, Vulkan took 1.69 times as long at width 128 and 2.11 times at width 320. One run of [`verify/vulkan-benchmark.ps1`](../../verify/vulkan-benchmark.ps1) at the clean revision `07d478b` on 31 December 2026.

## Results

From [results.csv](results.csv). Times are the median of 5 rounds of 20 back-to-back products, from GPU timers, in microseconds per product. Shapes are m × n × k × batch with 1,024 rows. The Vulkan side uses the layouts of training, for example the weights stored as [outputs][inputs]. The cuBLAS side times every shape as a plain row-major product.

| Product | Shape | Vulkan | cuBLAS | Vulkan / cuBLAS |
| --- | --- | ---: | ---: | ---: |
| w128 forward 128→384 | 1024×384×128 | 31.9 | 15.8 | 2.02 |
| w128 weight gradient 128×384 | 384×128×1024 | 35.6 | 22.1 | 1.61 |
| w128 attention scores | 128×128×32×4 | 10.6 | 12.5 | 0.84 |
| w320 forward 320→1280 | 1024×1280×320 | 130.7 | 47.2 | 2.77 |
| w320 input gradient 960→320 | 1024×320×960 | 110.7 | 42.5 | 2.60 |
| w320 weight gradient 1280×320 | 320×1280×1024 | 129.1 | 67.4 | 1.91 |
| w320 attention scores | 128×128×32×10 | 9.4 | 11.6 | 0.81 |
| 4096 cube | 4096×4096×4096 | 15,815.0 | 5,438.2 | 2.91 |

All 32 rows are in [results.csv](results.csv), with the raw output of [Vulkan](raw-vulkan.txt) and [cuBLAS](raw-cublas.txt) and the metadata in [results.json](results.json).

## Limits

- One run on one machine: Ryzen 7 5700X, RTX 3090 with driver 621.14 (Windows version 32.0.16.2114), Vulkan 1.4.357, Windows 11, Blood 0.0.25. Not repeated, so the spread between runs is unknown.
- The weight gradients split the sum over k into chunks with a second pass. cuBLAS chooses its own method.
- Layouts differ between the two sides for transposed products, so a row compares shapes. The products are checked for correctness by `bloodtorch-vulkan.exe check`, not here.
- FP32 only. cuBLAS can use other paths on this GPU that this protocol does not enable.
- Neither side filled its buffers, and each discarded only one round of 20 products. On a Radeon 780M both [changed the times](../vulkan-torch-780m-108/README.md#method). The effect on the RTX 3090 and on these ratios was not measured.

## Repeat

At `07d478b`, on an idle machine with the CUDA 13 toolkit in `.tools/cu13` or `BLOODTORCH_CUDA`. From `31103dd` on, the script times the Vulkan side with [another protocol](../../docs/vulkan.md#timing-protocol), so its times are not comparable with this record.

```powershell
pwsh -NoProfile -File verify/vulkan-benchmark.ps1
```
