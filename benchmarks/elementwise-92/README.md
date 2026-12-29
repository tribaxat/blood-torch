# Parallel addition and result storage, #92

On one Ryzen 7 5700X with eight workers, the median 4096×2048 add fell
from 8.366 to 7.559 ms. The 256×1024 add rose from 0.219 to 0.228 ms.
Its sample ranges overlap and it still uses the old allocation path.
These are single-machine diagnostics for contiguous addition. There is
no training loss, GPU or PyTorch side. Full results are compared with
ordinary add before timing. The [operator tests](../../operators_tests.blood)
check all four operations bit for bit, including tails and strided views.

The [before run](before-environment.json) at `59ac1ce` and
[after run](after-environment.json) at `bb100ca` used clean trees,
the same release compiler and [identical](before-fixtures.csv)
[input hashes](after-fixtures.csv). Times below are milliseconds per call,
from [before windows](before-windows.csv) and [after windows](after-windows.csv).

| Operation | Small before | Small after | Large before | Large after |
| --- | ---: | ---: | ---: | ---: |
| Reserve capacity | 0.0066 | 0.0056 | 0.0180 | 0.0170 |
| First write | 0.1590 | 0.1646 | 3.9431 | 4.2293 |
| Repeat write | 0.0198 | 0.0149 | 1.4635 | 1.4591 |
| Create and release a zero tensor | 0.1822 | 0.1868 | 4.6953 | 4.7577 |
| Original parallel compute into existing storage | 0.0352 | 0.0311 | 3.5596 | 3.4105 |
| Whole parallel add | 0.2190 | 0.2277 | 8.3656 | 7.5588 |

Before the change, the separate zero tensor timing was about 83% and
56% of whole-call time, respectively. Compute into existing storage
was 16% and 43%. The first write exceeded the repeat by 0.139 and
2.480 ms (64% and 30% of whole-call time). These probes overlap.
Reserve uses a different allocator entry point. Its counters include
both writes, which have placeholder zeros in the allocation columns.
The repeat interval includes a sink read and addition. These numbers
cannot isolate page faults or prove allocator policy.

The new large path reserves result capacity once, reuses a 1 MiB work
block across dispatches and appends initialized values. The caller
still copies all results. Heap calls on the caller went from one to two.
The additional storage is independent of the size of the large result.

## Trials and reproduction

The initial uncommitted trials used stack buffers of [128 KiB](tile32-windows.csv),
[256 KiB](tile-windows.csv) and [512 KiB](tile128-windows.csv).
Small medians rose to 0.334, 0.270 and 0.239 ms. The first two also
increased the large time. The [512 KiB](heap128-windows.csv) and
[1 MiB](heap256-windows.csv) heap trials kept the old path below
524,288 elements and took 7.757 and 7.602 ms for the large case.
These trials informed the implementation. Only the two clean runs
appear in the main table. Each prefix has its own raw transcript,
environment, fixtures and windows. No samples were removed.

Run the [elementwise profile](../../docs/operators.md#elementwise-profile)
alone at each revision. Divide each window's nanoseconds by its call
count. Keep warmups 0 and 1 in the record and report the median of 2–6.

```powershell
pwsh -NoProfile -File verify/operator-profile.ps1 -Suite elementwise
```
