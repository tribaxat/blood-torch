# Vulkan training update on an RTX 3090 (#107)

The Vulkan kernels and the training update first checked on [one Radeon 780M](../vulkan-update-780m-107/README.md) ran on one RTX 3090. An [Apple M1](../vulkan-update-m1-107/README.md) has its own record. The 70 products, 6 GELU cases, 19 layer norm cases and 8 update cases of `check` all passed. Each of the 17 deliberately wrong kernels or host steps of the 780M record failed at least one case, and the same cases as there. Two results differ from the 780M: a batch of random tokens [passed](#random-tokens), and layer norm without the barriers between the steps of its sum [failed](#barriers). Recorded at the clean revision `9e240a0` on 31 December 2026. This is a correctness record, not a timing.

## Machine

From [system.json](system.json), [devices.txt](devices.txt) and [state.jsonl](state.jsonl).

| Item | Value |
| --- | --- |
| CPU | AMD Ryzen 7 5700X 8-Core Processor, 16 logical cores |
| GPU | NVIDIA GeForce RTX 3090, 24 GiB, Vulkan 1.4.357 |
| Driver | NVIDIA 621.14, Windows driver 32.0.16.2114 |
| Memory | 64 GiB |
| Software | Windows 11 Pro 10.0.26300, Blood 0.0.25 |

`system.json` also holds the SHA-256 of every Blood file in `vulkan/`, the build script being pinned by the revision only, and of the root modules that `vulkan/build.ps1` stages as the reference: the model list, `adamw` and `stories`. All 15 equal those of the [780M record](../vulkan-update-780m-107/system.json).

## Check

[check.txt](check.txt) is the full output of `bloodtorch-vulkan.exe check`. It ends with "checked 70 products, 6 GELU cases, 19 layer norm cases and 8 update cases, 0 failed". The cases and bounds are described in the [Vulkan guide](../../docs/vulkan.md#check).

- **Products.** The largest error is 0.199 of its bound. All 70 lines are identical to the [check of the 780M](../vulkan-update-780m-107/check.txt).
- **GELU.** The largest error is 0.44 of its bound.
- **Layer norm.** The largest error is 0.40 of its bound, in the backward pass of constant rows.
- **AdamW alone.** 0.23 of its bound clipped and 0.24 not clipped.
- **Refusals.** The refusal cases of GELU, layer norm and the update pass.

Each update case runs two updates on the device and on the CPU, from the weights and batch of the CUDA check. Each ratio below is the largest difference over its limit.

| Shape | Batch | Ratio | Largest gradient difference | Largest weight difference |
| --- | --- | --- | --- | --- |
| 2 × 64 | 16 × 128 | 0.027 | 6.3e-7 | 1.35e-5 |
| 4 × 128 | 16 × 128 | 0.088 | 2.0e-6 | 4.42e-5 |
| 6 × 192 | 16 × 128 | 0.166 | 3.3e-6 | 8.31e-5 |
| 8 × 320 | 16 × 128 | 0.247 | 1.24e-5 | 8.07e-5 |
| 2 × 96 | 3 × 99 | 0.189 | 9.4e-6 | 8.63e-5 |

The worst ratio is the gradient of the second update of 8 × 320, as on the 780M. Both moments of AdamW differ by at most 2.7e-7.

## Wrong kernels

Each folder in [negative](negative) holds a change to one file as `mutation.diff.txt`, copied unchanged from the 780M records, and the full output of `check` built with it. Each change was applied alone to a scratch copy of `9e240a0`. [summary.json](negative/summary.json) lists the failed cases. There are 5 update cases, 2 AdamW cases and 1 refusal case of the update.

| Change | Cases failed |
| --- | --- |
| Attention without its softmax denominator, without its scale, rotary positions not inverted in the backward pass, query gradient without the mean, key and value pass skipping its own row | All 5 updates each |
| Cross entropy without the one-hot term, gradient norm not squared, embedding gradient overwritten, a biased projection dropping the residual, GELU slope added instead of multiplied | All 5 updates each |
| AdamW without clipping | 5 updates and AdamW clipped |
| First moment never decayed, second moment forgotten, no weight decay | 5 updates and both AdamW cases each |
| Half the weight decay | 6 × 192, 8 × 320 and both AdamW cases |
| `vk_run` without its size check, a state that accepts any token | The refusal case |
| Layer norm sum without the barriers between its steps | 16 layer norm cases and 5 updates |

Half the weight decay failed 6 × 192 by only 1.05 times its limit and 8 × 320 by 1.36 times. It passed 2 × 64 at 0.55, 4 × 128 at 0.87 and 2 × 96 at 0.80. The direct AdamW cases failed it at 210 times their bound.

- <a id="barriers"></a>**Barriers.** This change comes from the [GELU and layer norm record](../vulkan-kernels-780m-107/README.md#wrong-kernels), where it passed every case on the 780M, at a revision without the update cases. Here every forward and backward pass of layer norm failed except the single element, where all partial sums but one are zero, by at least 23,000 times its bound. The updates failed too: they contain layer norm, and their loss and gradient norm use the same sum. This fits a GPU that runs 32 threads together, so that half of the 64 threads of a workgroup can read a partial sum before it is written. The number of threads that run together was not measured here.

Two variants change the inputs rather than the code:

- **80 layers.** 80 layers of width 32 passed at 0.048.
- <a id="random-tokens"></a>**Random tokens.** Weights of seed 73 and random tokens in place of the story batch passed on all 5 shapes. 8 × 320, which failed at 1.55 on the 780M, came to 0.61 here, with weights that differed by up to 3.05e-4 against the limit of 5e-4. The [reason given there](../vulkan-update-780m-107/README.md#random-tokens), a first step of AdamW that magnifies the rounding of gradients near zero, applies to any device, so this pass does not show that other batches stay within the limit.

## Limits

- One device, one driver and one run of each build.
- No time was measured. The worker and the trainer do not use the update yet, and nothing saves or restores its state.
- The other 20 changes of the GELU and layer norm record were not repeated here.
- The update needs rotary positions, no auxiliary memory, a vocabulary of at most 1,024 and rows that fill whole sequences.
- No SPIR-V validator was run, because none is installed on this PC.

## Repeat

From a clean checkout of `9e240a0`:

```powershell
pwsh -NoProfile -File vulkan/build.ps1
.\bloodtorch-vulkan.exe devices
.\bloodtorch-vulkan.exe check
```

For a wrong kernel or a variant, apply its diff in a scratch copy of the repository, for example `git apply benchmarks/vulkan-update-rtx3090-107/negative/norm-tree-without-barriers/mutation.diff.txt`, then build and check as above. `check` exits with an error when a case fails.
