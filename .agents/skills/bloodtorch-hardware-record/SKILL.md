---
name: bloodtorch-hardware-record
description: Check the BloodTorch Vulkan backend on one machine and record the result in benchmarks/, or write the prompt that has another machine do it. Use when a Vulkan change needs a run on real hardware, a new GPU, driver or operating system is tried, or the user asks to test on the M1, the RTX 3090, the Radeon 780M or another PC.
---

# Record a check on one machine

Follow the [root guide](../../../AGENTS.md), the [benchmark guide](../../../benchmarks/AGENTS.md) and the [Vulkan guide](../../../vulkan/AGENTS.md). CUDA checks follow the [CUDA guide](../../../gpu/AGENTS.md) and its records instead. A record shows what one device did at one revision. Never edit its raw files. Its README changes only when a later finding limits it, as the [documentation skill](../bloodtorch-docs/SKILL.md) says.

1. **Revision.** Make a clean worktree under `runs/` at the revision to check with `git worktree add` and work only there. Note the full revision and confirm that `git status --short` is empty.
2. **Run.** Build with `vulkan/build.ps1`, then run `bloodtorch-vulkan devices` and `bloodtorch-vulkan check`. Save each output whole. Write the machine state before and after the check to `state.jsonl`. Where a validation layer is installed, run the check once more with `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` and report every message.
3. **Wrong versions.** Apply each `negative/*/mutation.diff.txt` of the latest record of the same code alone to a scratch copy with `git apply`, build, check and save the output. Each wrong kernel must fail at least one case or stop `check` with an error, as `norm-exact-size-refused` does. A variant that changes the inputs has no fixed result, so report what it does, as with `variant-random-tokens`. Report a wrong kernel that passes and keep it. Explain a result that differs from another device in its own anchored paragraph, like the layer norm tree without barriers, which passed on the Radeon 780M and failed on the RTX 3090 and the M1.
4. **Record.** Make a new folder `benchmarks/vulkan-<area>-<device>-<issue>/` laid out like the [RTX 3090 record](../../../benchmarks/vulkan-update-rtx3090-107/README.md):
   - `README.md` with the sections Machine, Check, Wrong kernels, Limits and Repeat. Every number in it comes from a file in the folder or a linked one.
   - `system.json` with the revision, whether it was clean, CPU, GPU, driver, memory, operating system and Blood version, and the SHA-256 of the Blood files in `vulkan/` and of the root modules its build stages as the reference.
   - `devices.txt`, `state.jsonl`, `check.txt`, `check-validation.txt` when a validation layer ran, `negative/<name>/mutation.diff.txt` with its `check.txt`, and `negative/summary.json` with `mutation`, `exit_code`, `failed`, `failed_cases` and `stopped` for each.
   - LF line endings and no usernames, host names or local paths.
5. **Claims.** Say only what this one device showed. Add it to the tested hardware in the Vulkan guide, the [backend page](../../../docs/vulkan.md) and the changelog entry of the issue, with a link to the record. A correctness record has no times. A timing follows a [measurement protocol](../../../docs/README.md#measurement-protocols) in its own record.
6. **Failures.** If a case fails, follow [failure triage](../bloodtorch-failure-triage/SKILL.md). Do not change code, a bound or a case before the owner has seen the error, its cause and a proposed fix.
7. **Finish.** Run `verify/test-baseline.ps1`, and `verify/candidate.ps1` after the commit, with `BLOOD_NO_VERDICT_CACHE=1`. Commit on a branch named after the folder, based on the branch under test. Push or open a pull request only when asked.

## Another machine

When the device is elsewhere, give the user one prompt per machine instead. Each prompt names:

- the branch and full commit to check, and the guides to read first,
- the setup of that system, such as the [macOS setup](../../../docs/vulkan.md#macos) on a Mac,
- steps 1 to 7 with the record folder and branch name,
- the expected result of each wrong version and what other devices showed,
- the rule of step 6.

End it with "Don't push, open a pull request or comment on GitHub until I say so", and ask for the commands, their results and what was not tested. If the branch merges before the run, the machine starts from `main` instead, as long as the diffs still apply.
