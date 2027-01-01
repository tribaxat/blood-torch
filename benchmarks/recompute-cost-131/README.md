# Recompute step-time cost (protocol)

Protocol for the last open criterion of issue [#131](https://github.com/tribaxat/blood-torch/issues/131): the measured step-time cost of [recompute](../../docs/memory.md#recompute). This file was written before the measurement. The result follows the protocol; it was added after the run.

## Question and expectation

How much longer is one FP32 CUDA training step at 24 layers, width 512 (`24x512`), 2 rows, context 512 (1,024 targets) with `"recompute":true` than without? The extra forward pass is about 33 percent more arithmetic for the layers. Expected: the step takes about 20 to 35 percent longer, less than 33 percent if the step has fixed costs (optimizer, loss, launch gaps) that do not grow. A result outside 10 to 40 percent would be a finding. Both modes must also report the same loss for the same steps within the CUDA tolerance.

## Protocol

- Driver: [`verify/recompute_timing.ps1`](../../verify/recompute_timing.ps1), run alone on the RTX 3090 with the CUDA worker from `runtime/build.ps1 -Gpu`. The lock `gpu` is held.
- Each process opens `24x512`, seed 42, FP32, `rows=2`, `context=512`, `workers=1`, one synthetic text document, then runs a `plan`, 5 warmup steps and 3 windows of 20 steps at rate 0.002. Every step is sent with `profile:true`.
- Six processes, three per mode, in the order plain, recompute, recompute, plain, plain, recompute. One process holds one mode, so the allocation of the other mode never shares the device.
- Before each process the driver stops if a bloodtorch process or `check` runs, if CPU load is 25 percent or more in any of four samples, or GPU utilization is 40 percent or more. It retries for 30 seconds, counts retries and then stops. It is never bypassed.
- Timing boundary: `compute_ms` is the worker's own device time of the step (`profile`). `wall_ms` is the driver's time from sending the request to reading the reply. Both are means over a 20-step window. The result is the ratio recompute over plain of the window means, per pair of processes and over all.
- Recorded per run: revision and whether the checkout was clean, driver, GPU and CPU, GPU clocks, power and temperature before and after every process, the worker hash, every reply, refused or failed processes and the guard retries.
- A smoke run (`-Smoke`) only shows that the driver works. It is never evidence.

## Limits

One GPU, one driver, one shape, FP32 only, one seed. The step time of other shapes, BF16 and FP16, accumulation and the 24x2048 case are not measured. The shape 24x2048 does not fit without recompute, so no ratio exists for it.

## Result

Measured at revision `4a352b27acba085088af02700061b16f7a4e6bc1` (the protocol commit, clean tree) on one NVIDIA GeForce RTX 3090 (driver 621.14, 24,576 MiB) with an AMD Ryzen 7 5700X, Blood 0.0.25 and worker 0.6.2 (SHA-256 in [`manifest.json`](manifest.json)). All six processes completed. No process was refused or discarded, and the load guard was not bypassed. The manifest counts 3 guard retries. The console showed one of them (CPU readings 23, 37, 32, 32 before process 5). A smoke run before the measurement only proved the driver and is not kept.

| Mode | Device time per step, mean of 9 windows | Range of the window means | Wall time per step |
| --- | --- | --- | --- |
| plain | 59.09 ms | 58.18 to 60.86 ms | 59.39 ms |
| recompute | 78.10 ms | 77.65 to 78.55 ms | 78.38 ms |

Recompute takes **1.322 times** the device time of the plain step (+32.2 percent) and 1.320 times the wall time. That is inside the expected 20 to 35 percent and close to the one third of extra arithmetic, so the fixed parts of the step are small at this shape. The slowest plain window (60.86 ms) is the first window of process 5, which followed the guard retry. It is kept. Plan of the same shape ([`process-1`](process-1-recompute-False.jsonl) and [`process-2`](process-2-recompute-True.jsonl), second reply): activations 2,021,654,528 against 140,509,184 bytes, attention 1,610,612,736 against 67,108,864 and workspace 4,847,153,920 against 1,422,504,704 bytes. Recompute therefore costs a third more time for 29 percent of the plain workspace at this shape.

Losses: step 1 is 5.7101 in all four re-runs of the two modes and the spread at step 3 is 4e-6. The spread reaches 1.8e-3 at step 4 and 5e-4 at step 5. From about step 40 the runs drift apart, plain from plain as well as plain from recompute (step 65: plain 0.215 and 0.227, recompute 0.465 and 0.739). The model memorizes one short repeated document and floating-point atomics make runs not bit-exact, so late losses are not evidence about recompute. Equal gradients and next loss are checked by `verify/recompute.ps1 -Gpu`, not here. The later windows of one mode also differ between processes for the same reason.

Files: [`windows.csv`](windows.csv) (one row per window with clocks, loss and bytes; `clocks_before` and `clocks_after` are SM MHz, memory MHz, watts, Celsius and used MiB), [`manifest.json`](manifest.json), `process-N-recompute-*.jsonl` (every reply), `*.stderr.txt` (empty) and [`summarize.ps1`](summarize.ps1), which computes the means, the ratios and the loss rows above (`pwsh -File summarize.ps1 <this folder>`). The order of the processes was plain, recompute, recompute, plain, plain, recompute. The files were searched for the user name and drive paths: none.

## Repeat

```powershell
pwsh -NoProfile -File runtime/build.ps1 -Gpu
pwsh -NoProfile -File verify/recompute_timing.ps1
```

The driver writes a new folder in `runs/`. Run it alone on the GPU.
