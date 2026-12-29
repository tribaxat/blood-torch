---
name: bloodtorch-code-review
description: Independently review BloodTorch implementation, build and test changes for correctness, compatibility and evidence. Use for Blood modules, workers, CUDA, PowerShell builds and verification scripts.
---

# Review code and tests

Start with the requested behavior, [root guide](../../../AGENTS.md), relevant local guides and actual changes against the agreed base. Include new files and compare tests with their previous versions. Review independently before relying on the implementation summary.

1. Trace a real input through the caller, validation, state changes and output. Check shapes, allocation limits, aliasing, resource release and failure ordering where relevant. Preserve existing APIs, [checkpoint readers](../../../docs/snapshots.md) and [session behavior](../../../runtime/README.md#session-protocol).
2. Choose a counterexample. For example, a refused CPU profiling request must preserve the next sampled loss and full snapshot. Checking the step number alone misses sampler drift. Inspect [the replay check](../../../verify/profile-replay.ps1) for both a refusal and an uninterrupted control.
3. Use the [coverage map](../../../docs/test-coverage.md) and [verification guide](../../../verify/AGENTS.md). Verify the tests exercise the changed path and would fail for the counterexample. Check discovery, exit codes, actual counts and fresh results on the reviewed tree. Distinguish an archive of committed HEAD from pending changes.
4. Check exact results where required. For changed summation order, require a tested error bound within existing limits. Check [CUDA evidence](../../../gpu/AGENTS.md) separately from CPU CI. Trace performance claims to [matched measurements](../../../benchmarks/AGENTS.md), including noise and failures.

Return findings in severity order with file and line, failing input, impact and supporting evidence. Report checks run or missing. Keep the review read-only and leave fixes and reruns to the implementer. Use [setup review](../bloodtorch-setup-review/SKILL.md) for policy changes and [documentation](../bloodtorch-docs/SKILL.md) on every change.
