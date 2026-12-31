# Vulkan training update on an Apple M1 (#107)

GELU, layer norm and one full GPT training update ran on the Vulkan backend of [`vulkan/`](../../vulkan/AGENTS.md) on the Apple M1 of a MacBook Air, through KosmicKrisp. All 70 products, 6 GELU cases, 19 layer norm cases and 8 update cases of `check` passed, without a change to the code. Each of 17 deliberately wrong kernels or host steps failed the same cases as on the [Radeon 780M](../vulkan-update-780m-107/README.md). The tree sum without barriers, which passed on the Radeon, [failed here](#barriers). Recorded at the clean revision `9e240a0` on 31 December 2026. This is a correctness record, not a timing.

## Machine

From [system.json](system.json), [devices.txt](devices.txt) and [state.jsonl](state.jsonl).

| Item | Value |
| --- | --- |
| Computer | MacBook Air (MacBookAir10,1), 8 GiB, shared by CPU and GPU |
| GPU | Apple M1, 7 cores, Vulkan 1.4.370 |
| Driver | KosmicKrisp from the Vulkan SDK 1.4.370.0 |
| Power | Mains, battery at 100 percent, Low Power Mode off |
| Software | macOS 26.2 (25C56), Blood 0.0.25, PowerShell 7.7.1 |

`system.json` also holds the SHA-256 of every Blood file in `vulkan/` and of the root modules that `vulkan/build.ps1` stages as the reference. All 15 equal those of the [Radeon record](../vulkan-update-780m-107/system.json). The build script is pinned by the revision only. It built on macOS without a problem.

## Check

[check.txt](check.txt) is the full output of `./bloodtorch-vulkan check`. It ends with "checked 70 products, 6 GELU cases, 19 layer norm cases and 8 update cases, 0 failed". The cases and bounds are described in the [Vulkan guide](../../docs/vulkan.md#check).

- **Products.** The largest error is 0.199 of its bound. All 70 lines are identical to the [first check of this Mac](../vulkan-m1-110/check.txt) and to the Radeon's.
- **GELU.** The largest error is 0.44 of its bound.
- **Layer norm.** The largest error is 0.45 of its bound, in the backward pass of constant rows. On the Radeon the same case was the largest, at 0.40.
- **AdamW alone.** 0.23 of its bound clipped and 0.24 not clipped.
- **Refusals.** All three refusal cases pass.

Each update case runs two updates and compares them with the CPU. A ratio is the largest difference over its limit.

| Shape | Batch | Ratio | Largest gradient difference | Largest weight difference |
| --- | --- | --- | --- | --- |
| 2 × 64 | 16 × 128 | 0.018 | 6.3e-7 | 9.12e-6 |
| 4 × 128 | 16 × 128 | 0.070 | 2.5e-6 | 3.49e-5 |
| 6 × 192 | 16 × 128 | 0.128 | 4.2e-6 | 6.41e-5 |
| 8 × 320 | 16 × 128 | 0.240 | 1.20e-5 | 8.04e-5 |
| 2 × 96 | 3 × 99 | 0.285 | 1.42e-5 | 1.302e-4 |

The worst ratio is a gradient of the second update of 2 × 96, the batch that leaves every kernel a partial workgroup. Both moments of AdamW differ by at most 4.1e-7. The CPU losses and norms of all ten updates equal those of the Radeon record, so both GPUs were compared with the same reference.

[check-validation.txt](check-validation.txt) is the same check under the Khronos validation layer of the SDK. The layer gave no message, and the file is identical to `check.txt`. The loader's log confirmed that the layer was loaded. An [earlier control](../vulkan-m1-110/method/validation-control.txt) on this Mac shows that it reports a push constant range that is too short. This is the first run of GELU, layer norm and the training update under a validation layer.

## Wrong kernels

Each folder in [negative](negative) holds a change to one file as `mutation.diff.txt` and the full output of `check` built with it. [summary.json](negative/summary.json) lists the failed cases. The diffs are those of the Radeon records, each applied alone to a clean scratch copy.

| Change | Cases failed |
| --- | --- |
| Attention without its softmax denominator, without its scale, rotary positions not inverted in the backward pass, query gradient without the mean, key and value pass skipping its own row | All 5 updates each |
| Cross entropy without the one-hot term, gradient norm not squared, embedding gradient overwritten, a biased projection dropping the residual, GELU slope added instead of multiplied | All 5 updates each |
| AdamW without clipping | 5 updates and AdamW clipped |
| First moment never decayed, second moment forgotten, no weight decay | 5 updates and both AdamW cases each |
| Half the weight decay | 6 × 192, 8 × 320 and both AdamW cases |
| `vk_run` without its size check, a state that accepts any token | The refusal case of the update |
| Tree sum without barriers between its steps | 8 of 18 layer norm cases and all 5 updates |

Half the weight decay passed 2 × 64 at 0.55, 4 × 128 at 0.88 and 2 × 96 at 0.89 of their limits. No decay at all failed the updates only by 1.11 to 2.73 times their limits. The direct AdamW cases fail half the decay at 210 times their bound.

- <a id="barriers"></a>**Tree sum without barriers.** The forward and backward pass of all four layer norm shapes with 1,024 rows failed, by at least 178,000 times their bound. The five shapes with at most 5 rows passed. This fits a GPU that runs fewer than the 64 threads of the workgroup together, so that a thread can read a partial sum before it is written. The number of threads was not measured. The same function now also adds the loss and the gradient norm over 256 threads, which it did not when the [Radeon](../vulkan-kernels-780m-107/README.md#wrong-kernels) passed this change. So the failed updates may come from either sum, and they do not compare with the Radeon. The correct kernel passes all of these cases, so its barriers are needed and work here.
- **80 layers.** This variant changes the inputs, not the code. 80 layers of width 32 passed at 0.035.
- <a id="random-tokens"></a>**Random tokens.** This variant uses weights of seed 73 and random tokens. As on the Radeon, only 8 × 320 failed, at 1.41 against 1.55 there. Its weights differed by up to 7.04e-4, in the first update, while every gradient matched within 1.8e-6 and both moments within 1.8e-7. That is the pattern the [Radeon record](../vulkan-update-780m-107/README.md#random-tokens) explains by the first step of AdamW, which turns a rounding difference in a gradient near zero into a large part of the rate. The other four shapes passed, the largest at 0.56.

## Limits

- One MacBook Air and one driver version. Other Apple chips and MoltenVK are not tested. The [RTX 3090](../vulkan-update-rtx3090-107/README.md) has its own record.
- Each version ran once. A race such as the one without barriers can come out differently in another run, so the shapes that passed do not show that they are safe without them.
- No time was measured. The worker and the trainer do not use the update yet, and nothing saves or restores its state.
- The root library, the trainer and the workers were not built or tested on macOS. Only the modules that `vulkan/build.ps1` stages ran, as the reference.

## Repeat

After the [setup for macOS](../../docs/vulkan.md#macos), from a clean checkout of `9e240a0`:

```sh
pwsh -NoProfile -File vulkan/build.ps1
./bloodtorch-vulkan devices
./bloodtorch-vulkan check
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation ./bloodtorch-vulkan check
```

For a wrong kernel or a variant, apply its diff in a scratch copy of the repository, for example `git apply benchmarks/vulkan-update-m1-107/negative/norm-tree-without-barriers/mutation.diff.txt` from a checkout that has this record, then build and check as above. `check` exits with an error when a case fails.
