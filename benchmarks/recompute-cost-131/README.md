# Recompute step-time cost (protocol)

Protocol for the last open criterion of issue [#131](https://github.com/tribaxat/blood-torch/issues/131): the measured step-time cost of [recompute](../../docs/memory.md#recompute). This file was written before the measurement. The result is added below it after the run.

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
