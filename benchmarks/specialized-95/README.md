# The specialized trainer speedup did not repeat

The [earlier comparison](../pytorch-comparison-87-90/README.md) showed
the specialized trainer taking 0.74–0.80 of its previous time with the
default number of groups. In this alternating run, the original version 2
build took **0.98–1.04** of the baseline time at that setting. The
current build took **0.98–1.09**. None of the four cases reproduced
the earlier reduction. Its cause remains unknown.

The [environment](environment.json) records the exact sources, binary
hashes, Blood version, Ryzen 7 5700X and Balanced power plan.
`BLOOD_THREADS` was unset. The three builds had identical hashes for
`gpt.blood`, `kernels.blood`, `training.blood` and `adamw.blood`.
The historical and current comparison programs share their source hash.
The baseline has a different comparison program. All three binary hashes
differ. Each process also runs composed updates
in the original alternating order. This test does not separate inlining,
layout, scheduling, temperature or changes in background load.

## Specialized milliseconds per update

Median of 15 sample windows for each revision and setting, from the
[full windows](windows.csv) and [per-round and pooled medians](summary.csv).
The first two numbers in each case denote layers and width, followed by
rows and context. The default uses eight groups, or four for four rows.

| Model · rows × context | Groups | Baseline 1c0a091 | Historical a488aa8 | Current e0148d3 |
| --- | ---: | ---: | ---: | ---: |
| 2×64 · 16×32 | 1 | 30.25 | 30.41 | 30.64 |
| 2×64 · 16×32 | 8 | 6.11 | 6.36 | 6.67 |
| 2×64 · 16×128 | 1 | 132.81 | 132.61 | 133.08 |
| 2×64 · 16×128 | 8 | 24.60 | 24.31 | 25.17 |
| 2×64 · 4×512 | 1 | 182.31 | 181.55 | 182.66 |
| 2×64 · 4×512 | 4 | 49.35 | 50.53 | 49.57 |
| 4×128 · 8×128 | 1 | 390.52 | 394.31 | 394.47 |
| 4×128 · 8×128 | 8 | 76.78 | 75.48 | 74.90 |

The default-thread timings varied. For example, individual sample
windows across the three builds at context 32 ranged from 4.95 to
8.15 ms. At context 512 the historical build's default-thread round
medians were 50.53, 55.31 and 48.39 ms. All samples remain in the record.

## Controls and reproduction

Run `pwsh -NoProfile -File verify/specialized-comparison.ps1` on a clean
checkout at `e0148d3` with the pinned tools. The [protocol](../../docs/pytorch-comparison.md#specialized-trainer-diagnostic)
uses three builds, four cases, two settings and three rounds. The first
revision rotates each round. The [guard](load.csv) recorded 25 sets of
CPU readings, including setup. All 72 processes completed. Each produced
two warmup and five sample windows per variant. Divide nanoseconds by
repetitions and use the specialized sample windows to reconstruct the
table. The [raw logs](raw/) include the composed control windows too.

All 38 [fixtures](fixtures.csv) matched the [historical manifest](../pytorch-comparison-87-90/run-2/fixtures.csv).
The [specialized output hashes](checks.csv) matched across builds and
rounds within each case and setting. The [four losses and norms](scalars.csv)
are positive and finite in every process. This CPU experiment does not
measure time to a quality target or compare with PyTorch.
