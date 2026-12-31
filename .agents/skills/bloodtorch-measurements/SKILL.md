---
name: bloodtorch-measurements
description: Use to run a BloodTorch benchmark, a PyTorch comparison or a check on certain hardware and record it under benchmarks/, for example "compare with PyTorch", "test on the GPU", "check this on the Radeon laptop" or "is this number still right". Covers the protocol, the run, wrong versions as controls, the record and the claims that change.
---

# Measure and record

Read the [benchmark guide](../../../benchmarks/AGENTS.md) for the rules and the [verification guide](../../../verify/AGENTS.md) for the script. This skill gives the order of work.

1. **Decide what the run must show.** A correctness check and a timing are different records. Find the [protocol](../../../docs/README.md#measurement-protocols), or write it before measuring. State the expected result beforehand, including the case you expect to fail.
2. **Commit first and measure a clean revision.** Try the driver with its smoke option if it has one. A smoke run is never evidence.
3. **Run.** Start long runs in the background and give an estimate only from earlier runs.
   - Timing: start the driver directly, with no other build or check running. Its idle guard decides. After a refusal keep the partial folder in `runs/`, report it and start a new run.
   - Correctness: run the unchanged code first. Then apply each wrong version alone in a scratch copy, for example with `git apply` on a `mutation.diff.txt` of the [RTX 3090 record](../../../benchmarks/vulkan-update-rtx3090-107/README.md). A wrong version that passes is a finding about the check or the device, so record it.
   - If the correct code fails, stop. Show the error, its cause and a proposed fix. Do not widen a bound or drop a case.
4. **Record it in a new directory** laid out like the nearest existing record. Use the [RTX 3090 record](../../../benchmarks/vulkan-update-rtx3090-107/README.md) for correctness and the [PyTorch comparison](../../../benchmarks/pytorch-comparison-v4-99/README.md) for timing. Search the raw files for the user name, home folder and drive paths before committing. Standard error output and process lists have contained them. Leave such a file out and say so in the README instead of editing it.
5. **State the result fairly.** Give the range, the slower rows and the limits: one device, one driver, how many runs. Check that both sides time the same work. In the [GPU scoring record](../../../benchmarks/gpu-scoring-106/README.md), 379 ms for PyTorch included start-up costs and about 169 ms remained without them by estimate, so the two numbers belong together.
6. **Update every claim the run changes.** Search all Markdown files for the device, the old number and phrases such as "not run on". The first check on the RTX 3090 made lines in the README, the changelog and two older records wrong. Follow the [documentation skill](../bloodtorch-docs/SKILL.md). Never edit raw files of an earlier record.

Run `verify/test-baseline.ps1`, commit, then run `verify/candidate.ps1`. Report the commands and results, every refused or failed run, and what was not measured.
