# Refactoring assessment

Reviewed BloodTorch 0.5.0 at `1c0a091` on 29 December 2026. The
[coverage map](test-coverage.md) lists the tests and their limits.

The worker keeps request validation, cache invalidation and backend synchronization
in the dispatcher. Read-only helpers now isolate the copies used for averaged
predictions and head ablation. Moving root modules solely for development
guides would force several builds to change together.

## CPU profiling refusal

**Fixed after reproducing the failure on `1c0a091`.** Run
`pwsh -NoProfile -File verify/profile-replay.ps1` after building the CPU worker.

Before the fix, with seed 42, one row and a 1×32 model, a CPU step with
`profile=true` returned `requires_cuda`. The step stayed at zero, yet the BTR3
sampler state changed from 42 to 2,027,382. The next loss was 5.4812555
instead of the control's 5.4865065. An explicit offset avoided the draw.

[The worker](../runtime/worker.blood) now draws from a local copy of the
sampler and commits it after a successful update. Both a profiling refusal
and a skipped update leave the sampler untouched. The CPU check compares
snapshots around the refusal, then the next loss and full snapshot against
an uninterrupted run.

## Priorities

| Priority and area | Evidence and benefit | Smallest useful change | Checks before and after |
| --- | --- | --- | --- |
| 1. Worker dispatch | [command](../runtime/worker.blood) handles 28 operations. The order of its guards matters. | Private helpers take an immutable job for `xray` and `ablated`. The dispatcher still selects the operation. | Compare averaged xray with the exported model, then compare the next loss and full snapshot to an uninterrupted run. |
| 2. Build staging | A root build can miss an omitted staged dependency. | [Shared module lists](../scripts/modules.ps1) keep parity minimal and CUDA tensor modules out of the CPU worker. | Build each consumer from empty staging directories. Run the CUDA library example and parity. A removed dependency must fail a clean build. |
| 3. Snapshot writers | The [library](../checkpoint.blood) and [worker](../runtime/worker.blood) must emit the same bytes. | Share weight selection, counters and borrowed vectors in disk order. Keep bounded I/O and validation in the worker. | Compare all six formats with [snapshot-writers.ps1](../verify/snapshot-writers.ps1). Retain legacy hashes, replay, malformed-file, budget and interruption checks. |
| 4. Training and inference | Raw logits, adapted scores and resumable saves need different state. | [Worker](../runtime/worker.blood) helpers isolate raw logits and projection export. Save requests share metadata handling. Only resumable saves download optimizer state. | Compare raw logits, scores with both adapter load orders, exports and cached CUDA results. |
| 5. Verification scripts | [Worker fixtures](../verify/worker-fixture.ps1) check finite CPU sessions. | The replay check shares the helper. Streaming and CUDA checks retain their own process handling. | Reject wrong reply counts, unexpected errors and failed exits. Preserve the replay report from `resume.ps1 -PassThru`. |
| 6. Tensor, tape and layout | CPU and CUDA have different ownership, allocation and dispatch constraints. Existing modules already separate views, operators, layers and tape rules. | Defer layout changes. Require a specific duplicated rule or correctness problem before moving a kernel or combining backends. | Run the corresponding Blood suites, compatibility matrix, CUDA tensors and the external examples. Preserve numerical bounds and allocation assertions. |

## Decision rules

- Recheck the [baseline](test-coverage.md) on the target revision. Newer
  operator and CUDA branches need their own results.
- Keep each refactor separate from test additions and defect fixes. Preserve
  worker defaults, stdout, checkpoint bytes, public names and precision rules.
- If a case is missing, fails or cannot run, hold changes to that behavior.
  Record the counterexample before deciding whether the behavior is a bug.
- Treat speed and memory claims as separate experiments under the
  [measurement protocols](README.md#measurement-protocols). No throughput
  conclusion follows from a correctness run.
