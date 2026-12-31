# Vulkan training update on a Radeon 780M (#107)

One full GPT training update ran on the Vulkan backend of [`vulkan/`](../../vulkan/AGENTS.md) on the integrated Radeon 780M of a Ryzen 7 7840S laptop. The update covers the forward pass, the loss, the backward pass, the gradient norm and AdamW. All 8 update cases of `check` passed, and the 70 products, 6 GELU cases and 19 layer norm cases passed as well. Each of 17 deliberately wrong kernels or host steps failed at least one case. On a batch of random tokens, 8 × 320 failed the weight limit, for the reason given [below](#random-tokens). Recorded at the clean revision `80ddc90` on 31 December 2026. This is a correctness record, not a timing.

## Machine

From [system.json](system.json), [devices.txt](devices.txt) and [state.jsonl](state.jsonl).

| Item | Value |
| --- | --- |
| CPU | AMD Ryzen 7 7840S with Radeon 780M Graphics, 16 logical cores |
| GPU | AMD Radeon(TM) 780M, integrated, Vulkan 1.4.367 |
| Driver | AMD proprietary driver 26.12.1 (LLPC), Windows driver 32.0.32031.5009 |
| Memory | 32 GiB, shared by CPU and GPU |
| Power | Mains, battery at 97 percent |
| Software | Windows 11 Pro 10.0.26300, Blood 0.0.25 |

`system.json` also holds the SHA-256 of every Blood file in `vulkan/`, the build script being pinned by the revision only, and of the root modules that `vulkan/build.ps1` stages as the reference: the model list, `adamw` and `stories`.

## Check

[check.txt](check.txt) is the full output of `bloodtorch-vulkan.exe check`. It ends with "checked 70 products, 6 GELU cases, 19 layer norm cases and 8 update cases, 0 failed". The cases are described in the [Vulkan guide](../../docs/vulkan.md#check).

Each update case runs two updates, at rates 0.003 and 0.001. Each is run on the device and with `GPT.forward`, `cross_entropy`, `GPT.backward` and `AdamW.update` on the CPU. Both start from the weights and batch of the CUDA check: seed 42 and the story corpus. The loss, every gradient, every updated weight and the gradient norm must stay within the limits of the CUDA check, 1e-4, 5e-5, 5e-4 and 5e-4. Both moments of AdamW must stay within 1e-5, and the second loss must be the lower. Each ratio below is the largest difference over its limit.

| Shape | Batch | Ratio | Largest gradient difference | Largest weight difference |
| --- | --- | --- | --- | --- |
| 2 × 64 | 16 × 128 | 0.025 | 6.3e-7 | 1.26e-5 |
| 4 × 128 | 16 × 128 | 0.094 | 2.7e-6 | 4.72e-5 |
| 6 × 192 | 16 × 128 | 0.166 | 2.2e-6 | 8.31e-5 |
| 8 × 320 | 16 × 128 | 0.274 | 1.37e-5 | 1.107e-4 |
| 2 × 96 | 3 × 99 | 0.125 | 6.2e-6 | 5.89e-5 |

- **Updates.** The worst ratio is the gradient of the second update of 8 × 320. The `update,` lines give the losses and norms of both updates. The CPU losses of the first update of the presets, 5.559721, 5.5635395 and 5.481331, equal those in the RTX 3090 logs of the CUDA check ([small](../rtx3090/small-check.log), [medium](../rtx3090/medium-check.log), [large](../rtx3090/large-check.log)). Both moments of AdamW differ by at most 1.8e-7. The batch of 3 × 99 leaves every kernel a partial workgroup.
- **AdamW alone.** It ran on 4,099 parameters, once clipped (0.32 of its bound) and once not (0.26). The bound is twice the first-order error of a float64 result from the same constants.
- **Refusals.** All 17 limits pass. Each of these is accepted at its limit and refused one past it: buffer sizes, the threads of one dispatch and the sum. The state refuses an input or target outside the vocabulary, rows that do not fill whole sequences, sequences of 0, weights one short, a vocabulary of 1,025, a width of 48, auxiliary memory and absolute positions. A vocabulary of 1,024 is accepted.

## Wrong kernels

Each folder in [negative](negative) holds a change to one file as `mutation.diff.txt` and the full output of `check` built with it. [summary.json](negative/summary.json) lists the failed cases. There are 5 update cases, 2 AdamW cases and 1 refusal case.

| Change | Cases failed |
| --- | --- |
| Attention without its softmax denominator, without its scale, rotary positions not inverted in the backward pass, query gradient without the mean, key and value pass skipping its own row | All 5 updates each |
| Cross entropy without the one-hot term, gradient norm not squared, embedding gradient overwritten, a biased projection dropping the residual, GELU slope added instead of multiplied | All 5 updates each |
| AdamW without clipping | 5 updates and AdamW clipped |
| First moment never decayed, second moment forgotten, no weight decay | 5 updates and both AdamW cases each |
| Half the weight decay | 6 × 192, 8 × 320 and both AdamW cases |
| `vk_run` without its size check, a state that accepts any token | The refusal case |

Half the weight decay passed 2 × 64 at 0.55, 4 × 128 at 0.88 and 2 × 96 at 0.74 of their limits. No decay at all failed the updates only by 1.11 to 2.72 times their limits. The first moment that was never decayed changed the second weights of 2 × 64 by only 7.5e-5, under the limit of 5e-4. It fails through its moments. The direct AdamW cases exist for these: they fail half the decay at 210 times their bound.

Two variants change the inputs rather than the code:

- **80 layers.** 80 layers of width 32 passed at 0.033. The forward pass is submitted one layer at a time, so no submission outgrows the 1,024 descriptor sets of the pool.
- <a id="random-tokens"></a>**Random tokens.** This run used weights of seed 73 and random tokens in place of the story batch. 2 × 64, 4 × 128, 6 × 192 and 2 × 96 passed. 8 × 320 failed at 1.55: its weights differed by up to 7.8e-4. Every gradient matched within 1.5e-6, and both moments within 1.5e-7. The first step of AdamW moves a weight by the rate times `g/(|g| + 1e-8)` of its clipped gradient, so a gradient near zero that rounds differently on the device moves its weight by a large part of the rate. The largest difference stays at 7.76e-4 in the second update, where the moments already hold the first gradient. The CUDA check uses the same limit and rate, and was not run on this batch.

## Limits

- One device. The update ran on the [RTX 3090](../vulkan-update-rtx3090-107/README.md) and the [M1](../vulkan-update-m1-107/README.md) later.
- No time was measured. The worker and the trainer do not use the update yet, and nothing saves or restores its state.
- The update needs rotary positions, no auxiliary memory, a vocabulary of at most 1,024 and rows that fill whole sequences.
- No SPIR-V validator was run, because none is installed on this laptop.

## Repeat

From a clean checkout of `80ddc90`:

```powershell
pwsh -NoProfile -File vulkan/build.ps1
.\bloodtorch-vulkan.exe devices
.\bloodtorch-vulkan.exe check
```

`.\bloodtorch-vulkan.exe update` runs only the update cases. For a wrong kernel or a variant, apply its diff in a scratch copy of the repository, for example `git apply benchmarks/vulkan-update-780m-107/negative/adamw-half-decay/mutation.diff.txt`, then build and check as above. `check` exits with an error when a case fails.
