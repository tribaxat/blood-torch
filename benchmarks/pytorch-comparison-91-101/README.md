# CPU and CUDA against PyTorch after #91–#101 and the CPU gradient change

On a Ryzen 7 5700X, the dedicated four-layer CPU trainer took **54.77 and 52.97 ms per update** at its default setting. PyTorch eager took **38.35 and 38.73 ms**. BloodTorch beat compiled PyTorch in both runs, with overlapping ranges in the first. Both runs used the same clean [d5e579f](https://github.com/tribaxat/blood-torch/commit/d5e579f2b4dbed140e53bdda714eeceea067b26b) on 29 December 2026.

[Run 1](run-1/README.md) · [Run 2](run-2/README.md) · [All six historical and current measurements](before-after.csv) · [Isolated CPU experiment](cpu/README.md) · [Protocol v3](../../docs/pytorch-comparison.md#version-3)

## Full training updates

Medians in milliseconds for the dedicated CPU path with defaults. BloodTorch uses one group per row up to eight groups. PyTorch has eight CPU threads. Each entry shows run 1 / run 2 from the [first report](run-1/report.csv) and [second report](run-2/report.csv).

| Layers × width | Rows × context | Groups | BloodTorch | PyTorch eager | Eager verdict |
| --- | --- | ---: | ---: | ---: | --- |
| 4 × 128 | 8 × 128 | 8 | 54.77 / 52.97 | 38.35 / 38.73 | Slower |
| 2 × 64 | 4 × 512 | 4 | 40.47 / 40.90 | 24.63 / 24.75 | Slower |
| 2 × 64 | 16 × 128 | 8 | 19.01 / 19.26 | 18.61 / 18.69 | Equal |
| 2 × 64 | 16 × 32 | 8 | 5.11 / 4.62 | 8.09 / 7.89 | Faster |

The four-layer compiled reference took 59.90 / 59.47 ms. PyTorch eager was the faster reference here. On one thread the dedicated trainer took 270.62 / 270.42 ms, the composed trainer 237.08 / 237.53 ms and eager PyTorch 82.53 / 83.86 ms. Only the dedicated BloodTorch trainer divides a batch among groups.

The [isolated comparison](cpu/README.md) alternated the parent and candidate builds. Reusing matrix tiles for the backward projections reduced the four-layer default median by 27.4% and 30.0% while preserving exact CPU state. Historical times below include other differences. The [earlier specialized speedup](../specialized-95/README.md) did not reproduce when the old programs were rebuilt together.

## All workloads

Both runs agree on every verdict. The [joined table](before-after.csv) keys on case, thread setting and the two variants. It gives both medians in nanoseconds, their ratio and the verdict from each source report. The last columns divide current BloodTorch time by earlier BloodTorch time. Blanks denote absent variants.

| Revision and protocol | Common rows | Faster | Equal | Slower |
| --- | ---: | ---: | ---: | ---: |
| [v0.5.0, v1](../pytorch-comparison-v0.5.0/report.csv) | 96 | 2 | 3 | 91 |
| [#85–#86, v1](../pytorch-comparison-85-86/report.csv) | 96 | 3 | 2 | 91 |
| [#87–#90 first, v2](../pytorch-comparison-87-90/run-1/report.csv) | 96 | 9 | 0 | 87 |
| [#87–#90 second, v2](../pytorch-comparison-87-90/run-2/report.csv) | 96 | 9 | 2 | 85 |
| [d5e579f first, v3](run-1/report.csv) | 96 | 11 | 3 | 82 |
| [d5e579f second, v3](run-2/report.csv) | 96 | 11 | 3 | 82 |

The [first v2 run had GPU noise](../pytorch-comparison-87-90/README.md). The two extra sets present from v2 onward are counted separately below. On all 152 rows each v3 run had 12 faster, 4 equal and 136 slower.

- **Parallel CPU operators.** All 24 were slower than PyTorch. The large plain matrix product took 2.66 / 2.56 ms with eight workers, against 11.77 / 11.71 ms for the single-thread library in the same default-setting jobs. The PyTorch median was 1.22 / 1.19 ms, with a spread warning in run 2.
- **Caller-allocated CPU operators.** One of 32 was faster, one equal and 30 slower. BloodTorch allocated before the clock and PyTorch allocated inside the window. At defaults the large contiguous addition took 3.26 / 3.25 ms into an existing output and 8.11 / 8.03 ms with fresh output. The existing-output case was equal to PyTorch under the protocol.
- **Linear CUDA model.** On one RTX 3090 the large forward pass took 0.587 / 0.587 ms against the PyTorch library's 0.655 / 0.657 ms. Backward took 0.880 / 0.925 ms against 0.518 / 0.577 ms. Small forward and backward were faster than both references, but the small backward had a 3.40× round spread in run 2. These times include transfers and synchronization. They describe a linear model, not GPT training on CUDA.

## Correctness and scope

Each run passed 492 initial checks and 1,968 overall, with all variants available. In both initial four-layer default comparisons with eager PyTorch, the loss difference at step zero was zero and the maximum per-parameter gradient ratio was about 0.00000422 against a limit of 0.0001. [First checks](run-1/checks.csv) · [Second checks](run-2/checks.csv). The four rotating batches and optimizer are timed in memory. Worker requests, held-out scoring and time to a quality target are outside this protocol.

The [standard checks](standard.csv) and [supplemental checks](supplemental.csv) on this revision passed before timing. [Selected verification output](verification.txt) includes 234 Blood tests, 73 compatibility rows, 228 CUDA tensor cases with zero live bytes at close, trainer comparisons, checkpoint tests and the comparison validator's negative controls.

## Reproduction and variation

Use a clean checkout of the measured commit, Blood 0.0.25, Python 3.14.6, PyTorch 2.16.0+cu132 and the CUDA 13 tools. The [protocol](../../docs/pytorch-comparison.md) describes the optional environment and verdicts. Run the following from PowerShell 7 with no competing builds, tests or training. After successful completion, run the reporter separately with the folder the driver printed. Repeat in a fresh folder on the same commit.

```powershell
pwsh -NoProfile -File verify/pytorch-comparison.ps1
pwsh -NoProfile -File verify/pytorch-comparison-report.ps1 -Run runs/<printed-folder>
```

The driver refused three attempts for CPU load before the first completed run, one before creating a results folder. Those attempts and an interrupted comparison on an older revision contribute no results. The successful attempts retried the load guard seven and six times. Neither run removed outliers. The reports flag 18 and 14 rows respectively where a side's largest round median exceeded 1.6 times its smallest. A flag can appear on multiple rows sharing one series. Device samples cover the entire GPU and do not identify a cause.

All 38 input sizes and SHA-256 digests matched the four historical manifests in each run. A separate check matched the program and library hashes to the measured source tree, reconstructed all 4,452 windows from process output, verified device samples against the raw logs and recomputed all 152 verdicts and spread flags in each run. Raw stdout and GPU timestamps are retained. Machine-local stderr, compiled programs, caches and binary inputs stay outside the archive.
