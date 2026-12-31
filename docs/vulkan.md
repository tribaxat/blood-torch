# Vulkan backend

GPU training on AMD, Intel and Apple hardware, through one Vulkan compute backend ([#107](https://github.com/tribaxat/blood-torch/issues/107)). CUDA stays the path for NVIDIA. This page describes what exists of the plan: the binding, the SPIR-V generator, the matrix product, GELU, layer norm and the rest of one training update. Nothing here is used by the worker or the trainer yet.

The code is in [`vulkan/`](../vulkan/AGENTS.md). On Windows it needs only a graphics driver with Vulkan 1.2, not the Vulkan SDK. macOS has [no driver of its own](#macos).

## Loading and fallback

`vulkan-1.dll` is delay-loaded, so a program starts on a PC without it. `vk_open` checks with `LoadLibraryA` and `GetProcAddress` before the first Vulkan call. It refuses with `VkError.Unavailable` when the loader is missing or older than Vulkan 1.2, and with `VkError.NoDevice` when no device offers Vulkan 1.2 and a compute queue. A caller then trains on the CPU. A program built against a missing, delay-loaded DLL started and took this path in a local test.

On macOS the loader is `libvulkan.1.dylib`. Blood cannot link a library weakly, so [`vulkan/build.ps1`](../vulkan/build.ps1) writes a small C file with one jump per Vulkan function. `vk_open` opens the loader with `dlopen` and sets the jumps before the first Vulkan call, and refuses in the same way. A Mac without the loader and one with the loader but no driver both took their path in a local test.

`vk_open` picks the first such device and creates one compute queue, a command buffer with a fence and a descriptor pool. Buffers are device-local. `vk_upload` and `vk_download` copy through a temporary host-visible buffer. Recorded work runs with `vk_submit`, which waits for the fence. `bloodtorch-vulkan.exe devices` prints the chosen device with its Vulkan version and the name and version the driver reports for itself.

## SPIR-V

[`spirv.blood`](../vulkan/spirv.blood) writes SPIR-V 1.3 compute modules: types, constants, storage buffers, push constants, workgroup memory, structured loops and selections, and `abs`, `exp`, `log`, `sqrt` and `inversesqrt` from the GLSL.std.450 set. No SPIR-V validator exists on the Windows build machine. The generator asserts that a merge instruction is followed by its branch, because the NVIDIA driver crashed on a module that broke this rule instead of refusing it. The drivers [listed below](#limits) accept all five modules of the matrix product, and those of GELU, layer norm and the training update. On the Mac all of them also gave no message under the [Khronos validation layer](../benchmarks/vulkan-update-m1-107/README.md#check).

## Matrix product

`vk_gemm` computes `C = alpha*A*B + beta*C` for any element strides and a batch, so one kernel covers plain, transposed and batched products. A workgroup of 16 × 16 threads computes a 64 × 64 tile of `C`, 4 × 4 elements per thread, over steps of 16 along `k` in workgroup memory. Which stride is 1 selects one of four load layouts.

When a product has fewer than 128 tiles and `k` is 384 or more, as the weight gradients of a small model do, the sum over `k` is split into chunks of at least 128. They run as separate workgroups into a scratch buffer, and a second kernel adds the chunks in chunk order. The result does not depend on scheduling.

## GELU

`vk_gelu` computes the exact GELU of the GPT, `y = x*Phi(x)`, and its slope `Phi(x) + x*phi(x)` for the backward pass, one thread per element, as `gelu` in [`kernels.blood`](../kernels.blood) does on the CPU. Vulkan has no `erf`, so `Phi` comes from the approximation 7.1.26 of Abramowitz and Stegun, within 1.5e-7 of `erfc`. Its `exp(-x*x/2)` also gives the density `phi`. From `|x| = 10*sqrt(2)` on, where that is below 4e-44, the kernel takes 0 instead, so a huge `x*x` never reaches `exp`. For negative inputs `Phi` is `erfc/2` itself rather than `(1 + erf)/2`, which avoids cancellation.

## Layer norm

`vk_norm` normalizes rows as `normalized` in [`kernels.blood`](../kernels.blood) does: the mean, then the variance around it, and `y = (x - mean)*inv*weight + bias` with `inv = 1/sqrt(variance + eps)`. It keeps `unit = (x - mean)*inv` and `inv` of each row for the backward pass. `vk_norm_back` gives the input gradient as `norm_back` does and adds the weight and bias gradients to `dp`. A workgroup of 64 threads handles one row. Each thread sums every 64th element, and a tree in workgroup memory adds the 64 partial sums in a fixed order. The weight and bias gradients add the rows of each column in row order, one thread per column, so their result does not depend on scheduling either.

## Training update

`vk_train_step` runs one update of the GPT as `GPT.forward`, `cross_entropy`, `GPT.backward` and `AdamW.update` in the [root modules](../gpt.blood) do: the embedding, rotary positions, causal attention, residual sums, softmax cross entropy, the gradient norm and AdamW with the defaults of `AdamW.update`, clipping included. `vk_train_state` holds its buffers on the device: the weights, the gradient, both moments and what each layer keeps for the backward pass. Every product is a call of `vk_gemm`, and a bias a product with a column of ones. Each other output belongs to one thread, which adds its terms in a fixed order, and the loss and the squared gradient norm are added by a fixed tree, so no result depends on scheduling and no atomics are needed. The order is that of the CPU loop, except that an inner product over the 32 channels of a head adds one channel at a time, where the CPU adds 8 lanes and then those. The backward pass of attention runs twice, once per query and once per key and value, so that each gradient has one writer. One thread handles one row and head of attention over its 32 channels. Each layer of the forward pass, the loss with the head, each layer of the backward pass and the optimizer are a submission of their own, so none holds more than about 30 dispatches, far under the 1,024 of the pool, whatever the depth.

## Check

`bloodtorch-vulkan.exe check` compares 70 products with a float64 CPU result: odd sizes, offsets, both transposes, `alpha` and `beta`, an empty `k`, a 1024 cube, and every product of one training update for widths 64, 128, 192 and 320 with 1,024 rows, including attention per head. An element passes when

`|gpu - ref| <= 2*gamma_k*|alpha|*sum|a*b| + 2^-23*(|ref| + |beta*c|)`, with `gamma_k = k*u/(1-k*u)` and `u = 2^-24`,

the bound of the CUDA tensor check. The first 69 passed on one RTX 3090 and on [one Radeon 780M](../benchmarks/vulkan-gemm-780m-108/README.md#check), with the largest error at 0.2 of its bound on both. With one value of each `k` step left out, 66 of the 69 failed on both. The 1024 cube was added later and passed on [the 780M](../benchmarks/vulkan-torch-780m-108/check-cubes.txt) and [the RTX 3090](../benchmarks/vulkan-update-rtx3090-107/check.txt). All 70 passed on [one Apple M1](../benchmarks/vulkan-m1-110/README.md#check), also with the largest error at 0.2 of its bound, and 67 of them failed without that value.

`check` also compares GELU and its slope on 1,573,150 inputs: zeros, a subnormal, tiny, saturating and huge values, one element, part of a workgroup and the hidden layer of 1,024 rows at widths 64 and 320. Each buffer holds 300 more elements than the kernel is given, and they must stay unchanged. With `u = 2^-24` and `E` twice the first-order error bound of `Phi` at that input, an element passes when

`|y - ref| <= |x|*E + 2^-23*|ref| + 2^-126` and `|slope - ref| <= E + |x|*phi(x)*(9 + 4*x*x)*u + 2^-23*|ref|`.

The first-order bound takes every rounding of the kernel at its largest, `exp` and division at the precision that Vulkan requires, and 1.5e-7 for the approximation. It is largest near `x = 0`, at about 22u. `2^-126` allows for a device that flushes subnormal numbers. A sixth case checks that buffers of exactly `n` elements and the most elements one dispatch covers are accepted, and that one element more of either is refused. All 6 cases passed on [one Radeon 780M](../benchmarks/vulkan-kernels-780m-107/README.md), [one Apple M1](../benchmarks/vulkan-update-m1-107/README.md#check) and [one RTX 3090](../benchmarks/vulkan-update-rtx3090-107/README.md#check), with the largest error at 0.44 of its bound on each. On the 780M, a tanh form of GELU, a kernel without the sign of `x` and a slope without `x*phi(x)` failed all 5 comparisons. Changing one constant, `a3` to 1.4214 or 1.42142, `a5` to 1.0614 or `1/sqrt(2)` to 0.7071, failed 4 each, all but the single element. A kernel without its bounds check failed the 3 whose length is not a multiple of 256.

`check` also runs the forward and backward pass of layer norm on 9 shapes: one element, rows of 5, rows of 1,000, constant rows, rows with a mean of 1,000, and 1,024 rows of widths 64, 128, 192 and 320. The backward pass takes the GPU's `unit` and `inv` as its inputs, and `dp` starts from random values. Each output passes within twice its first-order error bound, from the rounding of each sum, `inversesqrt` within 2 ulp and division within 2.5 ulp. A sum counts the additions any element passes through, at most `ceil(n/64) + 6` here, not `n` as on the CPU. A NaN fails every check. The bounds are written out in [`vulkan/main.blood`](../vulkan/main.blood) at `vk_norm_check_one`. As for GELU, the buffers have tails that must stay unchanged, and a nineteenth case checks the limits of rows and buffer sizes in the same way. All 19 cases passed on [one Radeon 780M](../benchmarks/vulkan-kernels-780m-107/README.md), with the largest error at 0.40 of its bound, on [one Apple M1](../benchmarks/vulkan-update-m1-107/README.md#check), at 0.45, and on [one RTX 3090](../benchmarks/vulkan-update-rtx3090-107/README.md#check), at 0.40. On the 780M, a one-pass variance, a variance over `n - 1`, a tree without its last step, a missing `eps`, an input gradient without its correction term, an overwritten `dp` and a loop that writes one element past each row each failed 5 to 16 of them. Without its barriers, the tree still passed on the 780M, probably because its 64 threads run as one wave there. On the M1 the same change [failed](../benchmarks/vulkan-update-m1-107/README.md#barriers) every layer norm case with 1,024 rows, and on the RTX 3090 it [failed](../benchmarks/vulkan-update-rtx3090-107/README.md#barriers) 16 of the 18 comparisons, all but the single element, so its barriers are needed on both.

`check` then runs the first two updates of the small, medium and large presets and of 8 layers of width 320 on the device and on the CPU. They start from the weights and the batch of the [CUDA check](baseline.md#what-must-match): seed 42 and 16 sequences of 128 tokens of the story corpus. A fifth shape, 2 layers of width 96 on 3 sequences of 99 tokens, leaves every kernel a partial workgroup. The rates are 0.003 and 0.001, as in the direct CUDA example. In each update the loss, every gradient, every updated weight and the gradient norm must be within the limits of the CUDA check, 1e-4, 5e-5, 5e-4 and 5e-4, and the second loss must be the lower. Both moments of AdamW must be within 1e-5, the limit of [accumulation.ps1](../verify/accumulation.ps1), because a first moment that was never decayed changed the second weights by only 7.5e-5 and passed the weight limit. The second update checks what the first leaves in the moments, which start at zero. The CPU losses and norms of the first update of the presets are those recorded for the RTX 3090 ([small](../benchmarks/rtx3090/small-check.log), [medium](../benchmarks/rtx3090/medium-check.log), [large](../benchmarks/rtx3090/large-check.log)). These limits passed half the weight decay on three of the five shapes, so AdamW also runs alone on 4,099 parameters, once clipped and once not, with zero and tiny gradients among them. Each parameter and both moments must be within twice the first-order bound of a float64 result from the same constants. A last case checks 17 limits of buffer sizes, threads and the batch, as for GELU. All 8 cases passed on [one Radeon 780M](../benchmarks/vulkan-update-780m-107/README.md). The updates stayed within 0.27 of their limits, a gradient of the second update of 8 × 320, and AdamW alone within 0.32 of its bound. They also passed on [one Apple M1](../benchmarks/vulkan-update-m1-107/README.md), the updates with the largest difference at 0.28 of its limit, a gradient of the second update of 2 × 96, and AdamW alone at 0.24 of its bound, and on [one RTX 3090](../benchmarks/vulkan-update-rtx3090-107/README.md), at 0.25, a gradient of the second update of 8 × 320, and 0.24. On all three, each of 17 wrong kernels or host steps failed at least one case, and 80 layers passed, so no submission outgrows the pool. On a batch of random tokens from other weights instead, 8 × 320 failed on the first two: weights differed by up to 7.8e-4 on the 780M and [7.0e-4 on the M1](../benchmarks/vulkan-update-m1-107/README.md#random-tokens), while every gradient matched within 1.5e-6 and 1.8e-6. On the RTX 3090 it [passed](../benchmarks/vulkan-update-rtx3090-107/README.md#random-tokens), with weights that differed by up to 3.0e-4. The first step of AdamW divides the gradient by `|g| + 1e-8`, so a gradient near zero that rounds differently moves its weight by a large part of the rate ([details](../benchmarks/vulkan-update-780m-107/README.md#random-tokens)).

## Speed

In [one run against cuBLAS](../benchmarks/vulkan-gemm-107/README.md) on the RTX 3090, the Vulkan product took 1.49 to 2.91 times as long on the dense products of training and 0.79 to 0.90 times on the batched attention products. Summed over the products of one layer, the head and one row's attention, it took 1.69 times as long at width 128 and 2.11 times at width 320. A larger tile per thread is the next step for the dense products.

In [three runs against PyTorch](../benchmarks/vulkan-torch-780m-108/README.md) with ROCm on the integrated Radeon 780M of a laptop, the Vulkan product took 0.54 to 0.97 times as long on the dense products of width 128, 0.37 to 0.71 times on those of width 320 and 0.99 to 1.65 times on the attention products. Summed as above, it took 0.74 times as long at width 128 and 0.51 times at width 320, or 0.82 and 0.52 times in a run with PyTorch first. These are single products by the wall clock, not training. The two comparisons use different protocols, so do not compare their ratios. Nothing was timed against the CPU.

In [three runs against PyTorch](../benchmarks/vulkan-m1-110/README.md) with MPS on an Apple M1, the Vulkan product was much slower. It took 5.85 to 13.52 times as long on the dense products and 1.94 to 6.27 times on the attention products. Summed as above, it took 10.2 times as long at width 128 and 11.0 times at width 320. On three products, the Metal code that KosmicKrisp generates took 2.2 to 2.5 times as long as another translation of the same shader, and that one still took 4.1 to 5.3 times as long as Apple's product. So most of the gap comes from a tile design that does not suit this GPU. Whether Apple gets a Metal matrix product is open in [#107](https://github.com/tribaxat/blood-torch/issues/107).

## macOS

macOS has no Vulkan driver of its own. The backend was tried with [KosmicKrisp](https://docs.mesa3d.org/drivers/kosmickrisp.html), a Vulkan 1.4 driver on top of Metal 4 that needs Apple silicon and macOS 26. The trial needs the Xcode Command Line Tools and three downloads in the ignored `.tools/`: [Blood 0.0.25](https://github.com/anomalyco/blood/releases/tag/v0.0.25) for macOS arm64 unpacked to `.tools/blood`, checked against its `SHA256SUMS.txt`, PowerShell 7 unpacked to `.tools/pwsh`, and the [macOS Vulkan SDK](https://vulkan.lunarg.com/sdk/home) with the loader and the driver. The SDK is for this trial only and not a requirement for users. Its installer copies nothing to system folders with `copy_only=1`:

```sh
./vulkansdk-macOS-1.4.370.0.app/Contents/MacOS/vulkansdk-macOS-1.4.370.0 --root "$PWD/.tools/vulkan-sdk" --accept-licenses --default-answer --confirm-command install copy_only=1
```

Then build and check from the repository root:

```sh
. .tools/vulkan-sdk/setup-env.sh
export PATH="$PWD/.tools/pwsh:$PATH"
pwsh -NoProfile -File vulkan/build.ps1
./bloodtorch-vulkan devices
./bloodtorch-vulkan check
```

`setup-env.sh` names the driver and the folder of the loader. Without it the program prints `vulkan unavailable`, unless `dlopen` finds a loader in the current directory or `/usr/local/lib`. The line of `devices` must name KosmicKrisp. `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` in front of a command adds the Khronos validation layer of the SDK.

## Timing protocol

[`verify/vulkan-benchmark.ps1`](../verify/vulkan-benchmark.ps1) times the products of `vk_bench_cases`: every product of one training update at widths 128 and 320 with 1,024 rows, attention per head, and two cubes. It records CPU, memory, power source and mode, drivers and hashes. With PyTorch installed it times the same offsets and strides there, through [vulkan-torch.py](../verify/vulkan-torch.py). Run it three times on an idle machine and report the median of the runs with their range.

- **Round.** The same number of back-to-back products on both sides: about 4e10 floating-point operations, at least 5 and at most 2,560 products. The wall clock runs from an idle GPU until it is idle again. For Vulkan this includes recording and submitting, at most 256 products at a time, and for PyTorch its dispatch from Python. GPU timestamps of Vulkan are reported next to it.
- **Warm-up.** Rounds of the first 0.5 s of each product are discarded. After idle time the Radeon 780M needed about 0.2 s of work to reach full speed, probably because it lowers its clock.
- **Result.** The median of 5 further rounds. Every one is printed.
- **Values.** Both sides multiply random values in [-1, 1). Unfilled buffers were up to 14 percent faster.
- **Order.** Vulkan runs first and PyTorch last. Run [vulkan-torch.py](../verify/vulkan-torch.py) before `bloodtorch-vulkan.exe bench` once as well, because the order changes ratios near 1.
- **Correctness.** `check` covers Vulkan, except the 4096 cube, whose CPU result takes more than ten minutes. PyTorch's products pass the same bound against a float64 CPU result before it is timed, on at most 128 rows each.

On macOS the same script runs after `setup-env.sh`, with PyTorch's MPS device. Run it on mains with Low Power Mode off, and once in reversed order as above, because a MacBook Air has no fan and heat can change the later side. Two things differ:

- KosmicKrisp takes both timestamps of a submission at its end, so the GPU time of Vulkan is 0. The comparison uses the wall clock anyway.
- PyTorch 2.16.0 writes wrong values on MPS when `baddbmm_` with `beta = 0` goes straight into a strided view, as for the attention values. That product is computed with `bmm` into a new tensor and copied, the fastest correct way that was found. [vulkan-torch-variants.py](../verify/vulkan-torch-variants.py) with `contiguous` times plain operands without the copy.

```sh
python3 -m venv .tools/torch-mps
.tools/torch-mps/bin/python -m pip install torch==2.16.0
```

PyTorch is a comparison tool and never a dependency. For a Radeon 780M, install AMD's build into the ignored `.tools/`, about 1.5 GB to download and 4.3 GB on disk:

```powershell
py -3.12 -m venv .tools/torch-rocm
.tools/torch-rocm/Scripts/python.exe -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1103]==2.15.0+rocm10.2.0"
```

`-TorchPython` names another environment. The cuBLAS side keeps the protocol of [its record](../benchmarks/vulkan-gemm-107/README.md), with 20 products per round and unfilled buffers, so the script gives no ratio for it.

## Limits

- Tested on three devices: an NVIDIA RTX 3090 with driver 621.14 and an AMD Radeon 780M (integrated, Ryzen 7 7840S) with Adrenalin 26.12.1, both on Windows 11, and an Apple M1 (MacBook Air, 7 GPU cores) with KosmicKrisp from the Vulkan SDK 1.4.370.0 on macOS 26.2. Other AMD and Apple GPUs and Intel are not tested, and no support is claimed for them.
- Since the port to macOS ([#110](https://github.com/tribaxat/blood-torch/issues/110)), `check` has been repeated on Windows on the Radeon 780M above, with Adrenalin 26.12.1 at revision `39827de`, and on the RTX 3090 above, with driver 621.14 at revision `9e240a0`. All 70 products passed on both.
- GELU, layer norm and the training update have been checked on all three devices: the Radeon 780M, GELU and layer norm at revision `c08af47` ([record](../benchmarks/vulkan-kernels-780m-107/README.md)) and the update at `80ddc90` ([record](../benchmarks/vulkan-update-780m-107/README.md)), and the Apple M1 ([record](../benchmarks/vulkan-update-m1-107/README.md)) and the RTX 3090 ([record](../benchmarks/vulkan-update-rtx3090-107/README.md)), everything at `9e240a0`. One call of `vk_gelu` covers at most 16,776,960 elements, and one call of `vk_norm` or `vk_norm_back` at most 65,535 rows. `vk_norm_back` also takes rows of at most 4,194,240. FP32 only.
- The training update needs rotary positions, no auxiliary memory, a vocabulary of at most 1,024 and rows that fill whole sequences. Each of its dispatches covers at most 16,776,960 threads. Its speed has not been measured. The worker and the trainer cannot use it yet, and nothing saves or restores its state.
- Each call allocates its descriptor set from one pool that `vk_submit` resets, so a recorded batch holds at most 1,024 dispatches.
