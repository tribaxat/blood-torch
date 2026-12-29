# Composed and specialized GPT updates after #88

On one Ryzen 7 5700X the composed model took 0.65–0.72 times the
specialized model's time for one CPU update. It still made more heap
requests and had higher resident peaks in every case. This is the
combined branch including [blocked products](../matmul-91/README.md)
and [allocation changes](../gpt-allocations-99/README.md). It cannot
isolate the effect of fusion alone.

The [original run](../composable-gpt/results.json) at `04adfb4` and
[this run](results.json) at `4e80dcb` both used clean checkouts.
All 27 [old](../composable-gpt/hashes.csv) and [new](hashes.csv) input
hash records match. The new program records extra heap counters during
the untimed correctness check. The window boundaries are unchanged.

## Results by trainer

Arrows go from the earlier to the current run. Times are median ms per
update. Heap counters cover one warm update. Peak MB is the larger of
two process peaks in decimal MB, including setup. The [comparison CSV](before-after.csv)
has both readings in bytes and the sample ranges. The slowest composed
sample at context 32 took 2.494 ms, 10.8% above the 2.251 ms median.

| Context | Trainer | ms | Heap calls | Requested bytes | Peak MB |
| --- | --- | ---: | ---: | ---: | ---: |
| 32 | Specialized | 3.374 → 3.344 | 33 → 33 | 1,670,952 → 1,670,952 | 5.90 → 5.85 |
| 32 | Composed | 4.732 → 2.251 | 392 → 171 | 5,109,364 → 3,860,948 | 7.23 → 7.16 |
| 128 | Specialized | 132.525 → 132.505 | 56 → 56 | 45,147,392 → 45,147,392 | 35.93 → 35.88 |
| 128 | Composed | 189.202 → 86.196 | 754 → 286 | 151,006,280 → 86,166,720 | 80.42 → 57.94 |
| 512 | Specialized | 185.671 → 181.979 | 56 → 56 | 57,926,864 → 57,926,864 | 48.48 → 48.44 |
| 512 | Composed | 296.652 → 130.825 | 754 → 286 | 278,211,656 → 92,657,856 | 150.56 → 64.20 |

[Windows](windows.csv), [allocations](allocations.csv), [peaks](peaks.csv)
and [first-update stage counts](stages.csv) accompany the [old record](../composable-gpt/README.md).
The [new checks](checks.csv) show zero initial loss difference across
all three cases. The largest per-parameter gradient ratio was below
0.000002 and the largest weight ratio was below 0.000056. The control
checks one update. This evidence does not measure time to a target loss.

## Repeat

At the current revision run `pwsh -NoProfile -File verify/gpt-benchmark.ps1`
alone with the pinned tools. The [protocol](../../docs/composable-gpt.md#measuring)
uses one CPU thread and no GPU. The context 32 model has one layer, width
32 and eight rows. Contexts 128 and 512 use two layers, width 64 and
16 or four rows respectively. Divide each window time by its update
count, then take the median of five samples after two warmups. The
[raw output](raw.txt) includes all windows. The [peak records](raw-peak.txt)
come from two independent processes per case and trainer, seven updates
per process.
