# Reproducing the v0.3.1 baseline

[Issue #4](https://github.com/tribaxat/blood-torch/issues/4) measures the [v0.3.1 training sources](https://github.com/tribaxat/blood-torch/tree/1ca763aff9c5b8378539a8e2499b771ef4d4b86d) with the verification scripts in this checkout. [Results and raw trials](../benchmarks/v0.3.1/README.md) cover one Windows PC. The [v0.2.0 comparison](../GPU.md) and [v0.3.0 worker CSV](../benchmarks/rtx3090/workers-v0.3.0.csv) remain historical records. Neither PyTorch nor Python runs here.

## Repeat

Use a clean checkout containing this harness, PowerShell 7.4 or later, and the [Windows build prerequisites](../README.md#quick-start). Run `pwsh -NoProfile -File bootstrap.ps1` once if the pinned tools are absent. For GPU coverage install [CUDA 13 with cuBLAS](../GPU.md#gpu-setup) and use the first NVIDIA GPU in PCI order. Close competing training and benchmark jobs. Choose one command from the repository root.

```powershell
pwsh -NoProfile -File verify/baseline.ps1 -Gpu
pwsh -NoProfile -File verify/baseline.ps1
```

Both rebuild and run CPU tests with the verdict cache disabled, verify CPU replay, train and independently reload a small BT01 model, regenerate the story inputs and time three CPU group counts. The first also builds both CUDA paths, runs the direct library and five CPU comparisons, measures the native standalone trainer and includes CUDA in the worker rotation. An absent device fails a requested GPU run. CPU-only runs have nine worker windows and no CUDA results.

Every invocation creates a new ignored `runs/baseline-<id>` directory. Keep failures and partial runs there. Only a complete run that passes offline verification is eligible for comparison. Check for competing jobs even if the script succeeds. Process-name checks at trial boundaries cannot detect every other workload. Preserve the manifest, CPU log, replay JSON, worker CSV and, for GPU runs, the CUDA log and standalone CSV. Review these for private information before sharing. Keep build logs, fixtures and model files local.

```powershell
pwsh -NoProfile -File verify/check-baseline.ps1 -Directory benchmarks/v0.3.1
pwsh -NoProfile -File verify/test-baseline.ps1
```

Replace the directory in the first command with the printed run folder to validate a repeat. The [CPU workflow](../.github/workflows/cpu.yml) runs library tests, a five-update smoke and reload, exact CPU replay, and offline checks of the archived data including deliberately damaged copies. Tagged builds also check an external package installation. Live timings and CUDA require a separate local run.

## What must match

The [v1 protocol](../verify/baseline-v1.json) fixes the inputs, geometry, optimizer, units and thresholds. For a new workload give it a new protocol and keep the old evidence. For a code comparison record the new revision, any source changes and the toolchain. Compare like devices, thread counts and timing regions.

* **CPU** — Seed 42, four groups, five story updates. Both batch loss and held-out loss must fall, final validation must be below 5 nats/target, and the separate score must equal the in-process result. For replay, repeat the synthetic training text 16 times, enable memory and eight BPE merges, and use eight groups. Restore step 1 and require step 2 to reproduce both the loss and the entire saved training state, including moments and sampler, by SHA-256.
* **CUDA** — Compare the first FP32 update against CPU. Absolute differences must be below 0.0001 for loss, 0.0005 for the gradient norm, 0.00005 for every gradient and 0.0005 for every updated weight. The [direct example](../examples/one-step/cuda.blood.txt) uses seed 73 and rates 0.003 then 0.001. Its second loss must fall and replay within 0.0001.
* **Data** — [Regenerate](../verify/baseline-inputs.blood.txt) validation stories before training stories, sharing duplicate exclusion. Hash each complete token stream as little-endian unsigned 32-bit IDs. First-batch hashes use the same encoding for all 2,048 inputs then all targets. Memory checks use cyclic IDs modulo vocabulary, shifted by one for targets. These checks set the first memory gain weight to 0.03. Hash the worker documents as UTF-8 without a BOM or added newline. The standalone digest covers the initial BT01 weights and all 525 packed batches including bias corrections.
* **Worker** — The [synthetic fixture](../verify/workers.ps1) repeats one short passage 64 times and scores a different sentence after update 30. Require at most 3.12 bits per original byte on every trial. Each fresh process warms up on updates 1–5 and times 6–30 together, including JSON pipe round trips. The parent retains replies and validates all 30 after stopping the timer. Rotate case order each round. Divide 51,200 targets by elapsed seconds and take the median of three processes.
* **Standalone** — On each byte preset use three fresh processes with precomputed story batches. Warm up for 25 updates and time five successive windows of 100. Include input transfer, forward and backward passes, clipping, AdamW and synchronized loss readback. Exclude initialization, batch generation, evaluation and file I/O. Require the first loss within 0.0001 of the CPU check and every independent reload to match validation at step 525, at most 0.50 nats/target. Take the median milliseconds per update within each process and then across processes. Divide 2,048,000 by that time for targets/s. Score all 8,320 held-out targets.
* **Interpreting changes** — Flag a median throughput drop over 5% or an increased explicit CUDA workspace for investigation on the same host and shape. Repeat on an idle machine before attributing a difference to code. Workspace bytes exclude driver and library allocations. Report score changes even when they pass. These fixed-update thresholds are smoke checks on synthetic data. They do not demonstrate time to equal quality or generalization.
