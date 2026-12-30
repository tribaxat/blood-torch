# Composed GPT updates split across task groups (#99)

On one Ryzen 7 5700X, `GptTape.parallel_backward` made the composed
update 2.86–4.41 times faster than the composed update on one tape.
With the same group count it took 0.88–1.14 times as long as the
specialized trainer's `parallel_gradient`. Two runs at the clean
revision `c4a20de` used [`verify/gpt-benchmark.ps1`](../../verify/gpt-benchmark.ps1).

## Results

Median ms per update over five sample windows. The first number is
[run 1](run-1/results.json), the second [run 2](run-2/results.json).
`spec` and `comp` run on one thread. `spec8` and `comp8` split the rows
into the group count shown, on a `PoolTasks` pool of width 16.

| Case | Groups | spec | comp | spec8 | comp8 | comp8 / spec8 | comp / comp8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 layer, width 32, 8 rows of 32 | 8 | 2.522 / 2.487 | 2.317 / 2.343 | 0.708 / 0.720 | 0.809 / 0.804 | 1.14 / 1.12 | 2.86 / 2.91 |
| 2 layers, width 64, 16 rows of 128 | 8 | 102.264 / 97.084 | 94.797 / 87.981 | 20.927 / 19.365 | 22.913 / 19.931 | 1.09 / 1.03 | 4.14 / 4.41 |
| 2 layers, width 64, 4 rows of 512 | 4 | 145.041 / 148.414 | 132.069 / 135.873 | 43.594 / 43.954 | 39.024 / 38.899 | 0.90 / 0.88 | 3.38 / 3.49 |

The sample ranges are in the [run 1](run-1/windows.csv) and
[run 2](run-2/windows.csv) windows. The widest was `comp8` at context
128 in run 2, from 15.803 to 22.387 ms. The group counts and pool width
are in `meta.task_groups` and `meta.pool_width` of each `results.json`.

Peak resident MB, the larger of two processes, decimal MB, including
setup ([run 1](run-1/peaks.csv), [run 2](run-2/peaks.csv)):

| Case | comp | comp8 |
| --- | ---: | ---: |
| Context 32 | 7.53 / 7.53 | 10.59 / 10.38 |
| Context 128 | 58.27 / 58.25 | 61.97 / 61.46 |
| Context 512 | 64.56 / 64.57 | 66.51 / 67.23 |

## Correctness before timing

Each run compared the first update of `comp` with `spec`, and the first
gradient of `comp8` with `comp`, before timing ([run 1 checks](run-1/checks.csv),
[run 2 checks](run-2/checks.csv)). The split loss differed from one tape
by at most 4.7683716e-7, and was equal at contexts 128 and 512. The
largest per-parameter split gradient ratio was 1.7609938e-6 in both runs. The bounds
are 1e-5 and 1e-4. All 27 input hash records of both runs match those of
the [#88 record](../composable-gpt-88/hashes.csv).

## Heap records

The heap counters see only the calling thread, so only `spec` and
`comp` have [heap records](run-1/allocations.csv). A warm `comp` update
requested 172, 287 and 287 calls, one more than the 171, 286 and 286 of
the [#88 record](../composable-gpt-88/allocations.csv). The extra call is
the list of parts that `backward_parts` returns. Bytes rose by 4,104 at
context 32 and by 5,608 at contexts 128 and 512.

## Limits

- One machine, two runs of five sample windows per variant. This is not
  a time-to-quality result.
- The group count is part of the recipe. With more than one group the
  bits differ from one tape by roundings.
- The four-layer width-128 case of the [PyTorch comparison](../../docs/pytorch-comparison.md)
  was not measured with `parallel_backward`. That protocol does not call it.
- The window order now rotates over four variants. Compare the `spec`
  and `comp` rows with earlier records by their numbers only. Their
  neighbours differ. At contexts 128 and 512 the specialized trainer
  measured 102.264 / 97.084 and 145.041 / 148.414 ms here, against 132.505
  and 181.979 ms in the [#88 record](../composable-gpt-88/README.md).
  #104 changed its gradient products in between.
- CPU load read 15% before and 54% after run 1, and 14% and 9% for run 2.
  The program's own pool may still have been busy at the first reading
  after the run. No other `blood`, `clang` or `bloodtorch` process ran
  (`meta.other_processes_before` and `after`).

## Repeat

At the current revision run `pwsh -NoProfile -File verify/gpt-benchmark.ps1`
alone with the pinned tools, on a machine with a pool wider than one.
The [protocol](../../docs/composable-gpt.md#measuring) describes the
windows, checks and peak processes. The raw output of each run is in
`raw.txt` and `raw-peak.txt`.
