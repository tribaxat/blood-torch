# Composed GPT against the specialized trainer, CPU, issue 32

One training update of the byte GPT built from the tape, layers, `ParamSet` and `Optimizer` ([`gpt_tape.blood`](../../gpt_tape.blood)), against the specialized CPU trainer (`gradient` and `AdamW`) on the same weights, ids and targets. The protocol is in [composable GPT](../../docs/composable-gpt.md#measuring) and in [`verify/gpt-benchmark.ps1`](../../verify/gpt-benchmark.ps1). It was committed in revision `04adfb4` before this run.

## Result

The composed update took 1.40 to 1.60 times as long as the specialized one, and the gap grows with context. Median of 5 sample windows per case, after 2 warm-up windows, from [`windows.csv`](windows.csv):

| Case | Specialized, ms per update | Composed, ms per update | Composed / specialized |
| --- | --- | --- | --- |
| 1 layer, width 32, 8 rows, context 32 | 3.374 | 4.732 | 1.40 |
| 2 layers, width 64, 16 rows, context 128 | 132.5 | 189.2 | 1.43 |
| 2 layers, width 64, 4 rows, context 512 | 185.7 | 296.7 | 1.60 |

Memory, from [`allocations.csv`](allocations.csv) (heap requests by one warm update) and [`peaks.csv`](peaks.csv) (peak resident size of a process that ran one trainer for 7 updates, two processes each):

| Case | Heap calls, spec / comp | Heap bytes requested, spec / comp | Peak resident MB, spec / comp |
| --- | --- | --- | --- |
| context 32 | 33 / 392 | 1.67 / 5.11 MB | 5.9 / 7.2 |
| context 128 | 56 / 754 | 45.1 / 151.0 MB | 35.9 / 80.4 |
| context 512 | 56 / 754 | 57.9 / 278.2 MB | 48.5 / 150.6 |

Before timing, the program compared the first update of both from equal weights ([`checks.csv`](checks.csv)). The loss difference was 0 in every case. The largest gradient difference was below 2e-6 of the largest gradient of the same named parameter, against a bound of 1e-4.

Quality is the same by construction: both trainers compute the same model and the check above holds. This run does not measure loss over many updates.

## Conditions

From [`results.json`](results.json): revision `04adfb4a460b8dae17479669b092d16faae10722`, clean checkout. AMD Ryzen 7 5700X, 16 logical cores, 64 GiB, Windows 11 (NT 10.0.26300), Blood 0.0.25, clang 23.1.8, `blood build --release` for the default CPU target, one thread, FP32, no GPU and no Python. The CPU load was 3% before the run with no other BloodTorch program running. The run took 31 s. Input and source hashes are in [`hashes.csv`](hashes.csv) and `results.json`. The raw program output is in [`raw.txt`](raw.txt) and [`raw-peak.txt`](raw-peak.txt).

The timing boundary is the updates of one window: forward, loss, backward, clipping and AdamW, with tape allocation and release. Batch and weight setup are outside it.

## Limits

- One machine, one run. The windows of each case are within 10% of their median. The largest spread is the composed case at context 128: 187.4 to 207.0 ms.
- The CPU load after the run reads 30%. It was sampled as the script finished, so it may include the script's own work. It was not investigated.
- A peak resident size includes the program, the weights and allocator slack. The heap counter only counts up, so heap bytes are traffic, not a live peak.
- The causes listed in [composable GPT](../../docs/composable-gpt.md) are not separated here. They include attention as a full square, view nodes that copy, and every forward value held on the tape.
- The CUDA path is not part of this comparison.

## Repeat

```powershell
pwsh -NoProfile -File verify/gpt-benchmark.ps1
```

Run it on an idle machine. It writes a new folder in `runs/` and makes no claim itself.
