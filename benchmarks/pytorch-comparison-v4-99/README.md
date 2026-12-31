# The composed GPT split into task groups against PyTorch (#99)

On a Ryzen 7 5700X, the four-layer composed update split into eight task groups took **54.93 and 55.74 ms**. PyTorch eager with eight threads took **39.66 and 40.31 ms**, so the split composed update was slower. It was faster than compiled PyTorch, at 60.20 and 60.92 ms, with overlapping ranges. On one tape in the same setting the composed update took 230.20 and 231.20 ms. Both runs used protocol version 4 at the clean revision `714ffee` on 30 and 31 December 2026 (UTC).

[Run 1](run-1/README.md) · [Run 2](run-2/README.md) · [Protocol v4](../../docs/pytorch-comparison.md#version-4)

## GPT updates with default threads

Medians in milliseconds per update from the [first report](run-1/report.csv) and the [second report](run-2/report.csv), run 1 / run 2. `composed_groups` and `specialized` use the same group count. PyTorch has eight CPU threads.

| Layers × width | Rows × context | Groups | composed_groups | specialized | PyTorch eager | PyTorch compiled |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4 × 128 | 8 × 128 | 8 | 54.93 / 55.74 | 51.44 / 53.95 | 39.66 / 40.31 | 60.20 / 60.92 |
| 2 × 64 | 4 × 512 | 4 | 39.83 / 40.57 | 43.23 / 41.55 | 25.88 / 24.96 | 41.05 / 40.01 |
| 2 × 64 | 16 × 128 | 8 | 19.59 / 19.51 | 17.84 / 18.23 | 18.81 / 18.73 | 29.14 / 29.38 |
| 2 × 64 | 16 × 32 | 8 | 4.91 / 4.66 | 4.19 / 4.15 | 7.91 / 8.12 | 8.67 / 8.66 |

Verdicts of `composed_groups`, the same in both runs:

| Layers × width | Rows × context | Against eager | Against compiled |
| --- | --- | --- | --- |
| 4 × 128 | 8 × 128 | Slower, ratio 1.385 / 1.383 (ranges overlap in run 2) | Faster, 0.913 / 0.915, ranges overlap |
| 2 × 64 | 4 × 512 | Slower, 1.539 / 1.626 | Equal, 0.970 / 1.014 |
| 2 × 64 | 16 × 128 | Equal, 1.041 / 1.042 | Faster, 0.672 / 0.664 |
| 2 × 64 | 16 × 32 | Faster, 0.621 / 0.575 | Faster, 0.567 / 0.539 |

The split composed update took 0.92 to 1.17 times the specialized one, which splits the same rows. Each step includes forward, loss, backward, clipping and AdamW.

## Correctness and the whole run

Each run passed all 2,256 checks before and during timing ([run 1 checks](run-1/checks.csv), [run 2 checks](run-2/checks.csv)). They include the update-0 loss, norm and per-parameter gradients and the losses and norms of updates 1 to 3 of `composed_groups` against both PyTorch variants, with the bounds of version 1. Both reports have 160 rows.

| Run | Faster | Equal | Slower | Rows with a round-spread note |
| --- | ---: | ---: | ---: | ---: |
| 1 | 16 | 3 | 141 | 23 |
| 2 | 19 | 6 | 135 | 14 |

No GPT row has a round-spread note. Seven verdicts differ between the runs, none of them `composed_groups`: `specialized` against eager at 16 × 128 (faster with overlapping ranges, then equal), `specialized` against compiled at 4 × 512 (slower with overlapping ranges, then equal), and five CUDA rows, three of them with spread notes in run 1. The single-thread rows and the other variants are unchanged from version 3 and are not discussed here. The [d5e579f runs](../pytorch-comparison-91-101/README.md) cover them.

## Limits

- One machine, two runs of three rounds. This times equal updates from equal weights and does not train to a quality target.
- With more than one group, `composed_groups` gives other roundings than one tape. The checks hold it to the same bounds as the other variants.
- In `all`, the three BloodTorch GPT variants now share each process, so the `composed` and `specialized` windows have other neighbours than in version 3.
- A third attempt, between the two runs, was refused by the driver's idle guard after 3,177 s with `CPU idle check failed (31,10,16,26%) for 30 s`. Its folder held only `environment.json` and `fixtures.csv` and stays under `runs/`. The source of the load was not identified. The two recorded runs needed 2 and 5 idle-guard retries.
- The raw process output is kept without its `stderr` files, which hold local paths. Each run's `info.csv`, `windows.csv` and `checks.csv` are complete.

## Repeat

At `714ffee` or later on version 4, run on an idle machine:

```powershell
pwsh -NoProfile -File verify/pytorch-comparison.ps1
pwsh -NoProfile -File verify/pytorch-comparison-report.ps1 -Run runs/<folder>
```

The driver needs the PyTorch reference environment and, for the CUDA cases, a CUDA 13 toolkit, as the [protocol](../../docs/pytorch-comparison.md#running-it) describes.
