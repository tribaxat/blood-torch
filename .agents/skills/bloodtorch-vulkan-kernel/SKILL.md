---
name: bloodtorch-vulkan-kernel
description: Add or change a BloodTorch Vulkan kernel with a CPU reference, an error bound derived before the first run, check cases with refusals and deliberately wrong versions. Use for new GPU operations in vulkan/, changes to existing kernels, their dispatch limits, the SPIR-V generator or the training update.
---

# Add or change a Vulkan kernel

Follow the [Vulkan guide](../../../vulkan/AGENTS.md) and the [backend page](../../../docs/vulkan.md). The plan is [#107](https://github.com/tribaxat/blood-torch/issues/107).

1. **Reference.** Compare with the CPU, never the GPU with itself. A single operation is compared with a float64 result of the same inputs. An update is compared with the CPU model under the limits of the [CUDA check](../../../docs/baseline.md#what-must-match).
2. **Bound first.** Derive the error bound from the kernel's roundings, any approximation and the precision Vulkan requires of `exp`, `inversesqrt` and division. Write it in the [check section](../../../docs/vulkan.md#check) before the first run. When a case exceeds it, fix the kernel. Never widen the bound.
3. **Sums.** Sum in a fixed order without atomics, so the result does not depend on scheduling. Put a barrier between the steps of a tree sum in shared memory. A missing barrier passed on the Radeon 780M, probably because its 64 threads run together there, and failed on the RTX 3090 and the M1.
4. **Generator.** Emit SPIR-V with [spirv.blood](../../../vulkan/spirv.blood) and keep its assertions. No validator is installed on Windows, and the NVIDIA driver can crash on an invalid module instead of refusing it.
5. **Cases.** In [main.blood](../../../vulkan/main.blood), extend the case lists `vk_check_cases`, `vk_gelu_cases`, `vk_norm_cases` or `vk_update_shapes` with special values, every shape that training uses and lengths that leave a partial workgroup. Extend `vk_gelu_refusals`, `vk_norm_refusals` or `vk_train_refusals` with a refusal for each limit on buffer size, element count and dispatch, and a buffer of exact size that is accepted. Update the refusal count that `check` prints, and the counts quoted in the [backend page](../../../docs/vulkan.md), the Vulkan guide and the changelog. Benchmark records keep the counts they recorded.
6. **Wrong versions.** Write one small change for each way the kernel could be wrong, such as a missing term, a wrong constant, a dropped bounds check or limit, a missing barrier or a write one element too far. Save each as a diff and confirm that `check` fails it. Keep a change that passes, and explain why it passes.
7. **Record.** Record the check, the diffs under `negative/` and their results with [hardware record](../bloodtorch-hardware-record/SKILL.md). Claim support only for GPUs with a record. Before calling the kernel done, give the user prompts for the other tested GPUs.
8. **Reviews.** Apply [code review](../bloodtorch-code-review/SKILL.md) and [documentation](../bloodtorch-docs/SKILL.md). Say in the pull request which GPUs ran the change, because CI has no GPU.
