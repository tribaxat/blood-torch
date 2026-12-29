# Scalar reduction on one RTX 3090, #98

The 262,144-element resident sum fell from 193.71 to 63.98 µs per
call on one RTX 3090. A full forward pass of the large linear model
went from 712.33 to 609.73 µs. The sum of the small model still
takes the single-block path. The driver was 621.14 and the benchmark
used Blood 0.0.25, CUDA 13 and a Ryzen 7 5700X.

The [before](before-results.json) run at `b757902` and
[after](after-results.json) run at `1c4cc24` used clean checkouts and
identical [before](before-fixtures.csv) and [after](after-fixtures.csv)
input hashes. Results below are estimated median microseconds per call,
from [before windows](before-windows.csv) and [after windows](after-windows.csv).
The last column is a separate [diagnostic repeat](repeat-windows.csv).

| Geometry | CUDA case | Before | After | Repeat |
| --- | --- | ---: | ---: | ---: |
| Small | Resident scalar sum | 25.72 | 25.65 | 25.60 |
| Small | Axis 0 sum | 19.07 | 18.75 | 18.82 |
| Small | Forward | 114.09 | 111.53 | 116.35 |
| Small | Backward | 164.55 | 164.79 | 161.97 |
| Large | Resident scalar sum | 193.71 | 63.98 | 63.79 |
| Large | Axis 0 sum | 28.96 | 85.87 | 28.78 |
| Large | Forward | 712.33 | 609.73 | 643.77 |
| Large | Backward | 890.53 | 873.77 | 1326.97 |

The large axis 0 slowdown did not repeat. The [repeat](repeat-results.json)
was marked dirty because untracked benchmark evidence was present.
The program, tensor library, tape and [input hashes](repeat-fixtures.csv)
match the clean after run. Noise includes two after samples near 120 µs
for the large scalar sum, a 573.95 µs small backward sample and a much
slower large backward on the repeat. The cause is unknown. No window
was removed. These runs do not establish a backward improvement.

## What ran

The [scalar path](../../docs/cuda-tensors.md#scalar-sums) splits the
same 1,024 FP64 lanes across 16 blocks, retaining their addition tree.
A first attempt with a different tree failed the zero and one cancellation
cases in [the test program](../../verify/cuda-tensors.blood.txt). The
corrected version passed all 208 cases with zero live bytes at close.
The synchronous API and parameter upload are unchanged. Before timing,
each run checks exact forward activations and the scalar sum, relative
loss error at most 1e-5 and gradient errors at most 1e-4 of the largest
reference magnitude. This is a fixed linear model with no training run.

## Repeat

Run the [benchmark](../../verify/cuda-tensors-benchmark.ps1) alone at each
revision with the pinned toolkit.

```powershell
pwsh -NoProfile -File verify/cuda-tensors-benchmark.ps1
```

Use the [timing protocol](../../docs/cuda-tensors.md#measuring). Divide
`ns` by `reps` within each window and take the median of the five sample
windows. The resident case sums `z`. The full forward includes the
transfers, product, bias, square and loss sum. Each prefix retains all
252 CPU and CUDA windows, two warmups per case and variant, raw transcript,
dispatch counts, memory readings, fixture manifest and hardware record.
