# CUDA path, composed GPT, multithreaded and caller-supplied operators against PyTorch, issues 87 to 90

Two runs of [protocol version 2](../../docs/pytorch-comparison.md#version-2) at revision `a488aa8`.

| Issue | What it adds or changes |
| --- | --- |
| [#87](https://github.com/tribaxat/blood-torch/issues/87) | Fewer allocations, host copies and gradient kernels on the CUDA path, with a bounded device block cache |
| [#88](https://github.com/tribaxat/blood-torch/issues/88) | Attention, GELU and the loss of the composed GPT fused into one tape node each |
| [#89](https://github.com/tribaxat/blood-torch/issues/89) | `_parallel` operators |
| [#90](https://github.com/tribaxat/blood-torch/issues/90) | `_into` operators that write into a caller-supplied tensor |

Version 2 keeps every case, size, window and bound of version 1, and adds two BloodTorch variants of the CPU operators:
- `parallel`, with 8 workers, in the `all` setting only.
- `into`, in both settings, with no matmul.

The fixtures are identical to those of the [v0.5.0 baseline](../pytorch-comparison-v0.5.0/README.md) and of the [run after #85 and #86](../pytorch-comparison-85-86/README.md). The hashes are in `run-1/fixtures.csv` and `run-2/fixtures.csv`. Rows that also exist in version 1 can therefore be compared with both earlier runs.

## Result

Both runs passed all 1,968 checks ([`run-1/checks.csv`](run-1/checks.csv), [`run-2/checks.csv`](run-2/checks.csv)). No case was unavailable. The two runs agree on 149 of 152 verdicts.

The figures below come from run 2, which saw less outside load: the idle guard retried 3 times, against 8 in run 1. [`before-after.csv`](before-after.csv) lists every row with the BloodTorch median of v0.5.0, of the run after #85 and #86, and of both runs here. It also gives the ratio to PyTorch for each. The file is computed from the four `report.csv` files.

Of the 96 rows that version 1 also has, 9 are now faster than PyTorch, 2 equal and 85 slower. In v0.5.0 they were 2, 3 and 91. With the new variants, run 2 has 152 rows: 10 faster, 2 equal and 140 slower ([`run-2/report.md`](run-2/report.md)).

| Workload | Now / v0.5.0 | Ratio to PyTorch, v0.5.0 → now |
| --- | ---: | --- |
| CUDA forward and backward, large | 0.24 to 0.35 | 4.0–6.2 → 1.35–1.57 |
| CUDA forward and backward, small | 0.37 to 0.70 | 0.73–1.36 → 0.40–0.63, faster than eager and compiled |
| CUDA operators | 0.68 to 0.88 | 1.02–1.88 → 0.78–1.69 |
| Composed GPT update | 0.58 to 0.74 | against eager: 4.1–6.0 → 3.0–4.4 on one thread, 4.5–12.4 → 3.5–9.5 with default threads |

- **CUDA (#87).** The small product is faster than PyTorch: 19.1 µs against 24.4 µs, ratio 0.78. The large broadcast add equals PyTorch (0.97). The large forward takes 0.71 ms instead of 2.00 ms, and the large backward 0.86 ms instead of 3.65 ms.
- **Composed GPT (#88).** The update now takes less time than the specialized trainer on one thread at every size, for example 128 ms against 133 ms at context 128. It still runs on one thread with default threads.

`parallel` and `into`, against BloodTorch `library` in the same run:

| Variant | Time against `library` | Ratio to PyTorch |
| --- | ---: | --- |
| `matmul_parallel`, 8 workers | 0.22 to 0.74 | 3.2 to 18.8 |
| `sum_parallel`, 8 workers | 0.20 to 0.45 | 1.3 to 1.9 |
| `add_parallel` and `mul_parallel`, 8 workers | 0.96 to 1.04 | unchanged |
| `add_into` and `mul_into` | 0.15 to 0.40 | 1.06 to 4.1 |
| `sum_into` | 0.90 to 1.14 | unchanged |

- `matmul_parallel` gains least on `tt`, 0.74 for the large size. Every chunk copies `b` into its own scratch.
- `add_parallel` and `mul_parallel` gain nothing. The calling thread still allocates and first writes the result, and #86 measured that this dominates.
- `add_into` and `mul_into` remove that cost. The large ones take 1.06 to 1.4 times as long as PyTorch.
- `sum_into` gains nothing. A sum result is small, so there was little to remove.
- The `into` rows carry a note: their result exists before the window, while PyTorch allocates its result inside it. They are not like for like.

## Not from these issues

- **Specialized trainer with default threads.** It took 0.74 to 0.80 of its time in the run after #85 and #86, in both runs here. On one thread it took 0.99. No file of the specialized trainer changed (`gpt.blood`, `training.blood`, `kernels.blood`, `adamw.blood`), and the GPT case of the comparison program did not change either. The cause is not known, and this README credits the gain to no issue. The [alternating rebuilds in #95](../specialized-95/README.md) did not reproduce this change. The context 32 and 128 verdicts apply only to these historical runs and do not establish a durable advantage over PyTorch.
- **Run 1 GPU noise.** Some CUDA processes of run 1 ran 2.5 to 4 times slower than the same case in the other rounds, on both sides. Examples: BloodTorch `cuda_large_add_bcast` was 73 µs in rounds 1 and 2 and 19 µs in round 3, and PyTorch's `cuda_small_sum_axis0` was 29 µs and then 14 µs. The SM clock at process start does not explain it ([`run-1/info.csv`](run-1/info.csv)). Run 2 shows no such split: `cuda_large_add_bcast` took 23 µs. The source was outside load, which the idle guard only samples between processes.

## Attempts

An earlier measured attempt at the same revision stopped in round 2 with "The CPU is busy (load 42,23,60,32%) for 30 s", during a web check run by another program on the machine. Its partial results are not in this directory and no number here comes from it. Both runs here are complete and clean.

## Limits

- **One machine, two runs.** Cross-run comparisons with the earlier directories use medians from different days. Unchanged paths move by up to about 15% between runs, mostly on the PyTorch side: PyTorch's 8-thread large matmul took 0.79 to 1.32 ms across the four runs.
- **Rounding.** The composed GPT's gradients now differ from v0.5.0 by a rounding: 2e-8 to 6e-8 of the largest gradient, within the bounds of [composable GPT](../../docs/composable-gpt.md). Its forward attention differs by about 2 ulp.
- **Still well behind PyTorch.** On one thread, matmul is 5 to 7.7 times slower. With default threads, small elementwise operators are 17 to 25 times slower, and the composed GPT 3.2 to 9.5 times.
- **Not run.** No GPT runs on the CUDA tape.

## Repeat

As for the [baseline](../pytorch-comparison-v0.5.0/README.md#repeat), at the revision above: `pwsh -NoProfile -File verify/pytorch-comparison.ps1`, then the report script on its folder.
