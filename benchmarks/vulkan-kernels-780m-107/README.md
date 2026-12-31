# Vulkan GELU and layer norm on a Radeon 780M (#107)

The first two operations of training after the matrix product, GELU and layer norm, ran on the Vulkan backend of [`vulkan/`](../../vulkan/AGENTS.md) on the integrated Radeon 780M of a Ryzen 7 7840S laptop. All 6 GELU cases and all 19 layer norm cases of `check` passed their bounds, and the 70 products are unchanged. Twenty of 21 deliberately wrong kernels failed. The one that passed is a race that this GPU cannot show. Recorded at the clean revision `c08af47` on 31 December 2026. This is a correctness record, not a timing.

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

`system.json` also holds the SHA-256 of every Blood file in `vulkan/` at that revision. The build script is pinned by the revision only.

## Check

[check.txt](check.txt) is the full output of `bloodtorch-vulkan.exe check`: 70 products, 6 GELU cases and 19 layer norm cases, 0 failed. The [bounds](../../docs/vulkan.md#check) are described in the Vulkan guide.

- **Products.** The largest error is 0.199 of its bound. All 70 lines are identical to the [check of the Apple M1](../vulkan-m1-110/check.txt).
- **GELU.** The largest error is 0.44 of its bound. The bound of each input is twice the first-order error of the kernel's own operations.
- **Layer norm.** The largest error is 0.40 of its bound, in the backward pass of constant rows. The other passes lie between 0.03 and 0.31.
- **Refusals.** Both refusal cases pass. Buffers of exactly the needed size and the largest dispatch are accepted, and one element or row more is refused.

## Wrong kernels

Each folder in [negative](negative) holds a change to one file as `mutation.diff.txt` and the full output of `check` built with it. [summary.json](negative/summary.json) lists the failed cases.

| Change | Cases failed |
| --- | --- |
| GELU in tanh form | 5 of 5 |
| GELU without the sign of `x` | 5 of 5 |
| Slope without `x*phi(x)` | 5 of 5 |
| `a3` = 1.4214, `a3` = 1.42142, `a5` = 1.0614 or `1/sqrt(2)` = 0.7071 | 4 of 5 each, all but the single element |
| No bounds check in the kernel | 3 of 5, the lengths that are not a multiple of 256 |
| GELU without its dispatch limit, or refusing a buffer of exact size | The refusal case |
| One-pass variance | 9 of 18, every forward pass |
| Variance over `n - 1` | 9 of 18, including the single element, where it divides 0 by 0 |
| Tree without its last step | 16 of 18 |
| No `eps` | 5 of 18 |
| Input gradient without its correction term | 7 of 18 |
| `dp` overwritten instead of added to | 9 of 18, every backward pass |
| A write loop one element past each row | 9 of 18, every forward pass |
| Layer norm without its row limit or its dispatch limit | The refusal case |
| Layer norm refusing buffers of exact size | `check` stops with `VkError` at the first case |
| Tree without barriers between its steps | None |

The last change passed all cases. Its 64 threads probably run as one wave on this GPU, so no thread reads a partial sum before it is written. The barriers are needed on GPUs that run 32 threads together, such as the RTX 3090 and the M1. The change later failed on both, the [RTX 3090](../vulkan-update-rtx3090-107/README.md#barriers) and the [M1](../vulkan-update-m1-107/README.md#barriers).

## Limits

- One device. The [RTX 3090](../vulkan-update-rtx3090-107/README.md) and the [M1](../vulkan-update-m1-107/README.md) were checked later.
- No time was measured. The worker and trainer do not use the kernels yet.
- No SPIR-V validator was run, because none is installed on this laptop.

## Repeat

From a clean checkout of `c08af47`:

```powershell
pwsh -NoProfile -File vulkan/build.ps1
.\bloodtorch-vulkan.exe devices
.\bloodtorch-vulkan.exe check
```

For a wrong kernel, apply its diff in a scratch copy of the repository, for example `git apply benchmarks/vulkan-kernels-780m-107/negative/gelu-no-sign/mutation.diff.txt`, then build and check as above. `check` exits with an error when a case fails.
