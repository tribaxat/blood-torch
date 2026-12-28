# Matched worker and PyTorch runs

[Protocol fixed before training](https://github.com/tribaxat/blood-torch/blob/bd6670416843555f1c2ed415ea1f6839c1c4d0ef/docs/matched.md) · [Manifest](manifest.json) · [Every trial](trials.csv)

The two models gave different answers to the time-to-quality question. The small worker reached 4 bits per original byte sooner than PyTorch with CUDA Graphs. The 8×320 worker trained more targets per second but reached that score later. The default worker score call transfers weights to a CPU evaluator. PyTorch evaluated on the GPU. The difference matters on a run with only four updates between evaluations.

## Medians across three seeds

Measured on 28 December 2026 on one RTX 3090 (driver 621.14) and Ryzen 7 5700X, Blood 0.0.25, CPython 3.14.6 and PyTorch 2.16.0+cu132. All trials used FP32, fused AdamW for both PyTorch variants, and synchronous loss readback. Training rates cover steps 9–32. Device rates use CUDA events around each graph or eager step. The quality check includes validation, training and graph capture, starting after the initial score. Command times include process launch, initialization, probes and teardown. Memory is the largest observed per-process increase over the prelaunch whole-device reading, summarized by the median. Short spikes can be missed.

| Model | Backend | Training targets/s (range) | Device targets/s | Time to 4 bits/byte, ms (range) | Final bits/byte | Command ms | GPU delta MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| small | Worker | 1,844,650 (1,826,703–1,851,362) | 2,569,507 | 43.5 (41–47) | 2.6692 | 943 | 323 |
| small | PyTorch graph | 1,575,698 (221,287–1,631,206) | 1,763,075 | 212.0 (164–484) | 2.6692 | 10,474 | 377 |
| small | PyTorch eager | 272,954 (257,596–276,611) | 278,234 | 243.9 (243–292) | 2.6692 | 9,996 | 351 |
| 8×320 | Worker | 98,247 (97,650–98,314) | 102,458 | 1,182.2 (826–1,237) | 3.4477 | 2,979 | 667 |
| 8×320 | PyTorch graph | 84,003 (83,720–84,122) | 85,663 | 379.6 (367–419) | 3.4367 | 10,367 | 635 |
| 8×320 | PyTorch eager | 20,895 (20,853–20,908) | 21,040 | 664.7 (520–742) | 3.4367 | 10,545 | 533 |

All 18 runs reached the target within 32 updates. The small graph run for seed 42 was unusually slow even inside the CUDA events. Its cause is unresolved. It remains in the results. Do not extrapolate these short medians to another GPU or to long training.

The small worker missed the proposed 3–5M targets/s. Its median end-to-end training interval corresponds to about 1.11 ms per update compared with about 0.80 ms of device replay. The remainder includes transfer, JSON, host preparation, synchronization and event instrumentation. Even the measured device rate is below 3M. Reducing pipe overhead alone would be insufficient on this fixture. This is a different workload from the [v0.2 standalone LibTorch and Python experiment](../../GPU.md).

## All 144 windows

Each per-mode JSON file contains eight windows, initial loss, held-out measurements, peak samples and hashes. The worker generated the exact initial model for both references, so it ran first within each case. The Python order alternated. The PyTorch import warned about missing optional NumPy. No conversion used it.

| Case | Worker | Graph | Eager |
| --- | --- | --- | --- |
| small seed 42 | [worker](small-42/worker.json) | [graph](small-42/graph.json) | [eager](small-42/eager.json) |
| small seed 73 | [worker](small-73/worker.json) | [graph](small-73/graph.json) | [eager](small-73/eager.json) |
| small seed 91 | [worker](small-91/worker.json) | [graph](small-91/graph.json) | [eager](small-91/eager.json) |
| 8x320 seed 42 | [worker](8x320-42/worker.json) | [graph](8x320-42/graph.json) | [eager](8x320-42/eager.json) |
| 8x320 seed 73 | [worker](8x320-73/worker.json) | [graph](8x320-73/graph.json) | [eager](8x320-73/eager.json) |
| 8x320 seed 91 | [worker](8x320-91/worker.json) | [graph](8x320-91/graph.json) | [eager](8x320-91/eager.json) |

## Repeat

Build the CUDA worker with `./runtime/build.ps1 -Gpu` at bd66704. Use an isolated CUDA-enabled PyTorch installation only for this comparison. On the measured host the optional environment was created with the following commands. No Python dependencies are required by the native library.

```powershell
uv venv --python 3.14 .tools/torch-reference
uv pip install --python .tools/torch-reference/Scripts/python.exe --index https://download.pytorch.org/whl/cu132 'torch==2.16.0+cu132'
pwsh -NoProfile -File verify/matched.ps1 -ReferencePython "$PWD/.tools/torch-reference/Scripts/python.exe"
```
