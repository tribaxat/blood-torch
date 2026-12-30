# Scoring on the GPU during training

[Protocol](../../docs/matched.md#worker-with-gpu-scoring) · before: [manifest](before/manifest.json), [trials](before/trials.csv) · after: [manifest](after/manifest.json), [trials](after/trials.csv)

With `"cuda":true` the worker scores whole windows in one GPU pass ([#106](https://github.com/tribaxat/blood-torch/issues/106)). On the 8×320 model it reached 4 bits per byte in a median 113 ms, against 441 ms with the previous GPU path and 1,034 ms with the default CPU scorer. On the small model it took 25.4 ms, against 41.0 ms with the default CPU scorer.

PyTorch with CUDA Graphs took 379 ms on 8×320 in the same run. That includes its first-use costs and graph capture, while the worker prepares its graphs before the timed period. Without them PyTorch would need [about 169 ms](#pytorch-start-up-costs).

Measured on 30 December 2026 on one RTX 3090 (driver 621.14) and Ryzen 7 5700X, Blood 0.0.25, CPython 3.14.6 and PyTorch 2.16.0+cu132. FP32, seeds 42, 73 and 91, one score of 128 targets after every four updates. *Before* is [a5ca165](https://github.com/tribaxat/blood-torch/commit/a5ca165b09ce3a16056b0f2cfebb9ca1724d8f88), which has the runtime of v0.6.0. *After* is [7cbf5ef](https://github.com/tribaxat/blood-torch/commit/7cbf5efbb35ade9fe9940301ba718083e4a1cde0). Both checkouts were clean. A first *after* run used the code before review fixes. It is not recorded here.

## Time to 4 bits per byte

Median and range across the three seeds, in milliseconds.

| Model | Mode | Scores on | Before | After |
| --- | --- | --- | ---: | ---: |
| small | Worker, default | CPU | 45.8 (44–48) | 41.0 (41–41) |
| small | Worker, `"cuda":true` | GPU | 134.8 (131–140) | 25.4 (25–26) |
| small | PyTorch graph | GPU | 187.6 (161–268) | 162.9 (162–164) |
| small | PyTorch eager | GPU | 308.8 (246–331) | 242.7 (242–244) |
| 8×320 | Worker, default | CPU | 1,032.1 (814–1,530) | 1,034.3 (810–1,263) |
| 8×320 | Worker, `"cuda":true` | GPU | 441.3 (346–529) | 113.0 (90–135) |
| 8×320 | PyTorch graph | GPU | 431.3 (381–436) | 379.4 (342–415) |
| 8×320 | PyTorch eager | GPU | 636.5 (519–855) | 643.4 (514–727) |

All 48 trials reached the target. In every mode it was crossed at the same update: 20 on the small model, and 20, 16 and 24 for the three seeds on 8×320.

## PyTorch start-up costs

The [protocol](../../docs/matched.md#boundaries) counts everything after the initial score. PyTorch runs its first eager updates in that period and captures its training graph during updates 5–8. Its scoring stays eager in every mode. Its first four updates on 8×320 took 188 ms in graph mode, against 24 ms later. The worker builds its training graph when the session opens and its scoring graph at the initial score, so its first four updates took 21 ms.

This estimate removes the difference. For each seed it multiplies the number of windows up to the target by the median training and scoring time of updates 9–32. It was added after the runs and is not part of the protocol.

| Model | Mode | Measured, after | Estimate without start-up |
| --- | --- | ---: | ---: |
| small | Worker, default | 41.0 | 39.4 |
| small | Worker, `"cuda":true` | 25.4 | 24.0 |
| small | PyTorch graph | 162.9 | 38.8 |
| small | PyTorch eager | 242.7 | 159.2 |
| 8×320 | Worker, default | 1,034.3 | 1,058.8 |
| 8×320 | Worker, `"cuda":true` | 113.0 | 112.7 |
| 8×320 | PyTorch graph | 379.4 | 168.9 |
| 8×320 | PyTorch eager | 643.4 | 531.1 |

## Time per score

Median over 24 scores (three seeds, eight windows), in milliseconds, including the request and reply. It is `eval_inclusive_ms` of a window minus the previous one and minus `train_ms`. The last column is the median of the excluded initial scores in the *after* run. For the GPU row it includes opening the scoring graph.

| Model | Mode | Before | After | Initial score, after |
| --- | --- | ---: | ---: | ---: |
| small | Worker, default | 4.07 | 3.48 | 4.0 |
| small | Worker, `"cuda":true` | 21.72 | 0.39 | 3.6 |
| small | PyTorch graph | 2.79 | 2.77 | 142.7 |
| small | PyTorch eager | 2.54 | 2.50 | 143.1 |
| 8×320 | Worker, default | 188.28 | 185.39 | 177.9 |
| 8×320 | Worker, `"cuda":true` | 65.93 | 1.81 | 11.1 |
| 8×320 | PyTorch graph | 9.98 | 9.71 | 149.4 |
| 8×320 | PyTorch eager | 9.31 | 9.31 | 148.8 |

## Training time, quality and memory

`Train` is the median `train_ms` of four updates without the first window of each trial. `GPU delta` is the median sampled device memory above idle.

| Model | Mode | Train ms, before | Train ms, after | Final bits/byte, after | GPU delta MiB, before | GPU delta MiB, after |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| small | Worker, default | 4.55 | 4.39 | 2.6692 (2.6185–2.8028) | 324 | 324 |
| small | Worker, `"cuda":true` | 4.89 | 4.39 | 2.6692 (2.6185–2.8028) | 332 | 350 |
| small | PyTorch graph | 5.00 | 4.99 | 2.6692 (2.6185–2.8022) | 378 | 378 |
| small | PyTorch eager | 30.77 | 29.23 | 2.6692 (2.6185–2.8022) | 352 | 352 |
| 8×320 | Worker, default | 20.78 | 20.78 | 3.4136 (3.3304–3.8819) | 668 | 668 |
| 8×320 | Worker, `"cuda":true` | 20.39 | 20.72 | 3.4160 (3.3289–3.8068) | 720 | 736 |
| 8×320 | PyTorch graph | 24.21 | 24.08 | 3.4367 (3.4337–3.6082) | 636 | 636 |
| 8×320 | PyTorch eager | 97.32 | 96.69 | 3.4367 (3.4337–3.6082) | 534 | 534 |

With GPU scoring, updates now take as long as with the default worker. The previous GPU path was slower on the small model and about 2% faster on 8×320. The cause of that difference was not investigated.

## Limits

- This is a short run on synthetic text with a score after every four updates. The gain shrinks when scores are rarer.
- CUDA reductions are not bit-exact, so 8×320 trajectories of the same seed differ between runs and the final scores of the two worker modes differ in both directions. On equal weights `verify/decode.ps1` requires the GPU and CPU scores to agree within 0.0001 bits per byte.
- The measured PyTorch times include start-up costs that a longer run would spread over more updates. Use the estimate to compare steady speed.
- Time to 4 bits per byte excludes the initial score in every mode. The first GPU score after the driver's kernel cache is cleared also compiles the graph. That case was not measured here.
- The worker replays its whole batch of four or 16 rows even though the text fills one. PyTorch scores a single row.
- The [v0.4.0 record](../matched/README.md) used other revisions and has no GPU-scored worker row. Do not mix its numbers with these.
- One GPU and one host. Memory is a device-wide sample and can miss short peaks.

## Repeat

Install the optional PyTorch environment from the [v0.4.0 record](../matched/README.md#repeat) and run the driver on an idle machine.

```powershell
pwsh -NoProfile -File runtime/build.ps1 -Gpu
pwsh -NoProfile -File verify/matched.ps1 -ReferencePython "$PWD/.tools/torch-reference/Scripts/python.exe"
```
