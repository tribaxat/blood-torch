---
name: bloodtorch-failure-triage
description: Find the cause of a failing BloodTorch build, test or check before changing anything, and propose a fix to the owner. Use when a check fails after a change or merge, a port may have broken another platform, a result differs between devices, or the user asks whether a commit caused a failure.
---

# Find the cause of a failure

Follow the [root guide](../../../AGENTS.md). The failure is evidence. Do not widen a bound, loosen a tolerance, remove or skip a case, or work around it.

1. **Reproduce.** Run the failing command again on the same tree with `BLOOD_NO_VERDICT_CACHE=1`: for a commit in a clean worktree at that revision, for uncommitted work in its own checkout. Save the whole output under `runs/`. Note the device, driver and tool versions. Report a failure that does not repeat, with how often it occurred.
2. **Locate.** Run the same check at the parent of the suspected commit, then bisect between a passing and a failing revision until the first failing commit is known. When a commit cannot be the cause, show why, for example that the build of this platform does not use the files it changed.
3. **Explain.** Trace the failing case to the input and the line that cause it. Check whether the reference, a staged module, the bound or a pinned tool changed. Treat a difference between devices, such as a race that only one GPU exposes, as a fault in the code until a driver fault is shown.
4. **Propose.** Show the owner the error, its cause with the evidence and a proposed fix with the test that would have caught it. Wait for approval before changing code that this task did not write.
5. **Fix.** Add the missing test first, and confirm that it fails. Then fix the code and rerun the failed check and the checks of the [verification guide](../../../verify/AGENTS.md) for the changed behavior. Report the commands, their results and what was not tested.
