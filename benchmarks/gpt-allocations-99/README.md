# Composed update heap traffic, #99

On one Ryzen 7 5700X the two-layer composed model requested 286 heap
allocations per warm update, down from 702. Both runs used Blood 0.0.25
in release mode, one CPU thread, identical [before](before-hashes.csv)
and [after](after-hashes.csv) inputs and no GPU. Both revisions were
clean. The [before](before-results.json) revision was `fb146fd` and the
[after](after-results.json) revision was `1d78266`. The benchmark
program hash matches. The later script checks the stage record count
and consistency of node counts more strictly.

| Context | Nodes | Forward calls | Backward calls | Optimizer calls | Warm update bytes | Median ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 36 | 55 → 46 | 80 → 77 | 234 → 48 | 4,755,044 → 3,860,948 | 2.274 → 2.224 |
| 128 | 62 | 80 → 71 | 136 → 131 | 486 → 84 | 97,368,576 → 86,166,720 | 89.262 → 86.621 |
| 512 | 62 | 80 → 71 | 136 → 131 | 486 → 84 | 103,859,712 → 92,657,856 | 132.820 → 131.677 |

The [first-update](before-stages.csv) [stage counters](after-stages.csv)
separate tape construction and forward, backward and optimizer. The
tape reserves space after the embedding check. Backward can adopt the first
custom gradient's storage while preserving the addition to positive zero.
At context 128, backward requested 40,973,596 bytes after the change,
down from 50,419,172. Moving checked parameter storage into the set and
reusing the clipped-gradient vector reduced optimizer traffic from
3,201,328 to 1,467,296 bytes. Candidate moments still require storage
until the entire step passes validation.

The separate [before](before-allocations.csv) and [after](after-allocations.csv)
warm totals count requested bytes. Resident peaks are in the [before](before-peaks.csv)
and [after](after-peaks.csv) process records. Timing sample ranges overlap
at contexts 32 and 512. This pair of runs gives limited evidence for
a timing difference. The [before](before-checks.csv) and [after](after-checks.csv)
control results agree. All first-update loss differences are zero and
the largest per-parameter gradient ratio is below 0.000002. This fixed
workload does not measure training to a quality target.

## Repeat

At each revision run `pwsh -NoProfile -File verify/gpt-benchmark.ps1` alone.
Use the [protocol](../../docs/composable-gpt.md#measuring) with two warmups
and five samples. Divide window time by updates and take the median. The
[before windows](before-windows.csv) and [after windows](after-windows.csv)
include both trainers and every window. The matching raw and raw-peak
transcripts are retained.
