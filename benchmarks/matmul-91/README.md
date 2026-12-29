# Large CPU products before and after #91

On one Ryzen 7 5700X, a 512×1024 by 1024×512 product took less time
in all four layouts. Both runs used Blood 0.0.25 and a release build.
[Before](before-environment.json) is clean commit `4d8d2f7` and
[after](after-environment.json) is clean commit `a30b301`.
The [four inputs](before-fixtures.csv) have [matching hashes](after-fixtures.csv).
This CPU diagnostic has no training loss, GPU or PyTorch side.

Median milliseconds per product from the [before](before-windows.csv) and
[after](after-windows.csv) windows. Letters indicate normal or transposed
storage of A and B. Effective GB/s divides 5 MiB by the single-thread
median and counts each operand and the output once. It does not measure
DRAM or cache traffic.

| Layout | Single before | Single after | GB/s before | GB/s after | 8 workers before | 8 workers after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| nn | 22.842 | 10.726 | 0.230 | 0.489 | 7.974 | 2.057 |
| nt | 29.850 | 12.753 | 0.176 | 0.411 | 6.334 | 3.853 |
| tn | 23.101 | 10.822 | 0.227 | 0.484 | 4.922 | 2.595 |
| tt | 24.924 | 12.033 | 0.210 | 0.436 | 13.208 | 3.520 |

Before the change, zeroing the output in isolation took 0.259 ms.
Allocating and gathering a transposed B took 1.151 ms. Only `tt` needed
that copy here. The longest single-thread median, `nt`, came from the
dot path which made no copy. The other layouts repeatedly read and wrote
a row of the output. These isolated costs are estimates and need not add
up to the total. The new row kernel holds 4×16 values across 128 inner
positions. The dot kernel computes 2×4 independent dots. The parallel
`tt` case now shares one packed B across chunks. Heap counters in the
raw windows apply to the calling thread.

The first [development run](tile128-windows.csv) routed large `nt`
products through the sequential row kernel. That passed the exact
lattice but lost small terms in the [leading-one test](../../operators_tests.blood).
The [revised attempt](dot2x4-windows.csv) kept the original eight lanes.
Both [first](tile128-environment.json) and [revised](dot2x4-environment.json)
development runs used uncommitted changes. The table uses only clean runs.
Noise remains visible. For example, the slowest single-thread `nt` sample windows
took 47.394 ms before and 28.698 ms after. No window was removed.

## Repeat

At each revision with the pinned tools run this command alone.

```powershell
pwsh -NoProfile -File verify/operator-profile.ps1 -Suite matmul
```

Follow the [profile protocol](../../docs/operators.md#large-matrix-profile).
Each layout and worker setting must match the complete scalar product
exactly before timing. The first two windows are warmups. Compute each
remaining time as `ns / reps` and take the median of five. Keep the
[before](before-raw.txt) and [after](after-raw.txt) transcripts, including
the sink. Fractional inputs, partial tiles and rounding are tested separately
by `blood test -k matmul -k "blocked dot"`.
