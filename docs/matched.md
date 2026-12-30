# Matched worker and PyTorch comparison protocol

Run this optional reference experiment in an isolated environment on a single quiet CUDA device. Training and inference in BloodTorch have no Python dependency. Use the FP32 projection path to keep numerical precision consistent. The preset small model uses 16 rows and 8×320 uses four rows. Both use 128 positions, tied byte embeddings, standard rotary positions and no memory head.

## Before measuring

For seeds 42, 73 and 91 use the worker to export a versioned initial model before the first update. Load its exact FP32 parameters in order for both PyTorch modes. Generate 32 packed batches once per seed and case via Park–Miller draws on a fixed byte stream. Hash the starting checkpoint, all packed rows as little-endian uint16 IDs and the exact held-out UTF-8 bytes. Every row has 129 IDs, yielding 128 shifted targets. All targets are valid, with one optimizer application per batch. Use AdamW with learning rate 0.002, betas 0.9 and 0.95, epsilon 1e-8, decay 0.05 on all parameters, and global gradient clipping at one.

Set the quality target to at most **4.0 bits per byte** on a separate 127-byte text. Include the final marker in the 128 predictions. Evaluate every four updates. Stop at 32 updates even on a miss. Record the first crossing time and all later windows. Do not compare time to a target missed by either side as a speedup.

## Boundaries

- Time-to-quality includes training, scalar synchronization and each intervening validation, including graph capture. Exclude process initialization, initial validation and out-of-band memory probes. Both backends score the same IDs. The native worker uses its default host scorer and PyTorch uses its model on CUDA.
- Time each training window from host dispatch to synchronized loss. Report steady-state rates over the last six windows, excluding updates 1–8. PyTorch uses a manual CUDA graph with fused AdamW after five eager updates. Report fused eager separately. Use FP32 matmul with highest precision. Native LibTorch is outside this experiment. Its [historical comparison](../GPU.md) used different inputs.
- CUDA events report device intervals separately from caller time. The worker sends prebuilt JSON and reads one reply per update. PyTorch copies a prebuilt integer batch and synchronizes loss with item(). Device events exclude host input uploads, scoring and loss readback. Treat eager events as stream elapsed time, which can include host launch gaps.
- Report end-to-end command wall time and device-wide memory samples separately. Sampling can miss transient peaks. One process per case, mode and seed. Compare initial loss within 0.0001 nats per target and initial validation within 0.0001 bits per byte. Differences in GELU implementation, reductions, attention and floating-point order can change later trajectories. Report actual small-model throughput against the proposed 3–5M target range.

## Worker with GPU scoring

Mode `worker-cuda` was added on 30 December 2026 for [#106](https://github.com/tribaxat/blood-torch/issues/106), before its first run. It repeats the worker trial with `"cuda":true` on every score, so all programs evaluate on the GPU. Everything else is unchanged. Report it as a separate row. The `worker` row keeps the default CPU scorer, and the [v0.4.0 record](../benchmarks/matched/README.md) has no such variant. The [scoring record](../benchmarks/gpu-scoring-106/README.md) has the results before and after the change.

The mode saves its own initial checkpoint, whose hash must equal the one from `worker`. A reply without `backend:"cuda"` stops the trial. The initial validation stays outside time-to-quality for every mode, but the worker opens its scoring graph there. Each report therefore records it as `initial_score_ms`. State it next to the result.
