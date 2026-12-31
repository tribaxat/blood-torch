# Vulkan matrix products on an Apple M1 (#110)

The matrix product of [`vulkan/`](../../vulkan/AGENTS.md) runs correctly on the Apple M1 of a MacBook Air through KosmicKrisp, a Vulkan driver on top of Metal 4. All 70 products of `check` pass their bound without a change to the product, and the driver refused no shader. It is slow there. Summed over the products of one layer, the head and one row's attention, it took 10.2 times as long as PyTorch 2.16.0 with Apple's MPS device at width 128 and 11.0 times at width 320.

Both sides ran on the same GPU, with the same memory layouts and random values from the same range. Figures are medians of three runs of [`verify/vulkan-benchmark.ps1`](../../verify/vulkan-benchmark.ps1) at the clean revision `5676c5a` on 31 December 2026, unless stated otherwise. This compares single matrix products, not training.

## Metal decision

[#110](https://github.com/tribaxat/blood-torch/issues/110) proposes to stay with Vulkan alone if these sums are at most 1.5 times Apple's, and otherwise to evaluate Metal for the matrix product only ([#59](https://github.com/tribaxat/blood-torch/issues/59)). At 10.2 and 11.0 the rule points to evaluating Metal. The owner decides.

## Check

[devices.txt](devices.txt) names the Apple M1, Vulkan 1.4.370 and the driver KosmicKrisp. In [check.txt](check.txt) all 70 products pass, with the largest error at 0.2 of its bound. For a negative test, a scratch copy left out the last value of each `k` step, as in the [first Radeon record](../vulkan-gemm-780m-108/README.md#check). In that copy 67 of 70 products failed, see [check-negative.txt](check-negative.txt). The three that passed never use the last value.

[check-validation.txt](check-validation.txt) is the same check under the Khronos validation layer. It has no message. The layer does report a [push constant range](method/validation-control.txt) that was made 4 bytes too short on purpose. This is the first run of the backend under a validation layer.

## Results

Microseconds per product by the wall clock, lower is better. Shapes are m × n × k × batch. The last two columns give the ratios of the single runs, and of one more run in reversed order.

| Product | Shape | Vulkan | PyTorch | Vulkan / PyTorch | Single runs | Reversed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| w128 forward 128→384 | 1024×384×128 | 857.4 | 66.1 | 12.97 | 12.94 to 12.97 | 12.84 |
| w128 weight gradient 128×384 | 384×128×1024 | 591.0 | 80.7 | 7.33 | 7.28 to 7.33 | 7.32 |
| w128 input gradient 512→128 | 1024×128×512 | 1,173.7 | 90.1 | 13.02 | 12.90 to 13.08 | 13.13 |
| w128 attention scores | 128×128×32×4 | 70.0 | 36.2 | 1.94 | 1.89 to 1.94 | 1.95 |
| w128 attention values | 128×32×128×4 | 139.7 | 34.3 | 4.07 | 4.02 to 4.09 | 4.10 |
| w320 forward 320→1280 | 1024×1280×320 | 6,366.8 | 497.3 | 12.80 | 12.79 to 12.86 | 12.96 |
| w320 input gradient 960→320 | 1024×320×960 | 4,870.2 | 384.1 | 12.68 | 12.65 to 12.69 | 12.66 |
| w320 weight gradient 1280×320 | 320×1280×1024 | 4,501.8 | 564.9 | 7.97 | 7.96 to 8.11 | 8.14 |
| w320 attention scores | 128×128×32×10 | 137.3 | 36.1 | 3.81 | 3.69 to 3.83 | 3.89 |
| w320 attention values | 128×32×128×10 | 219.8 | 35.0 | 6.27 | 6.24 to 6.34 | 6.25 |
| 1024 cube | 1024×1024×1024 | 15,714.6 | 1,233.1 | 12.74 | 12.67 to 12.75 | 12.75 |
| 4096 cube | 4096×4096×4096 | 1,113,931.0 | 81,052.3 | 13.74 | 13.00 to 13.88 | 13.55 |

All 32 products are in [summary.csv](summary.csv). The dense products took 5.85 to 13.45 times as long at width 128 and 7.97 to 13.52 times at width 320. They reached 93 to 188 GFLOPS on Vulkan and 770 to 1,760 on PyTorch. The sums were 10.20 to 10.24 and 10.95 to 11.05 times as long in the single runs, and 10.28 and 11.10 times in the [reversed run](reversed-2/raw-torch.txt). With the attention of all eight rows of 1,024 tokens they were 7.86 and 10.43 times as long.

An [earlier reversed run](reversed/raw-torch.txt) overlapped the photo analysis of macOS, which used 251 s of CPU time meanwhile. It gave 10.26 and 11.06.

PyTorch with [plain row-major operands](raw-contiguous.txt), timed once, was 0.84 to 1.22 times as fast. Against the faster of the two for each product, the sums are 10.6 and 11.5.

## Where the time goes

Three products were timed again with the same shader outside Vulkan, in a [small Metal program](method/metal-bench.swift.txt) with [one helper](method/metal-bind.swift.txt), once each. GFLOPS from [metal.txt](method/metal.txt), and from [kosmickrisp-variants.txt](method/kosmickrisp-variants.txt) for the first row:

| | 1024×384×128 | 1024×960×320 | 1024 cube |
| --- | ---: | ---: | ---: |
| Vulkan through KosmicKrisp | 118 | 131 | 139 |
| [Metal code that KosmicKrisp generates](method/driver-shader.metal.txt), run without Vulkan | 113 | 131 | 137 |
| [The same shader from SPIRV-Cross](method/plain-shader.metal.txt), run without Vulkan | 278 | 307 | 296 |
| Apple's MPSMatrixMultiplication | 1,141 | 1,577 | 1,563 |

- **Driver.** Its own work around the shader costs nothing measurable. The Metal code it generates takes 2.2 to 2.5 times as long as the translation by SPIRV-Cross.
- **Kernel.** Even that translation takes 4.1 to 5.3 times as long as Apple's product. This tile design does not suit the M1, so a better driver alone would not reach the limit of 1.5. A Metal backend that keeps the design would not either.

What makes the generated code slow was not found. Two edited copies of it, reading without `coherent` and reading the buffer addresses only once, were not faster in Metal by more than 2 percent. Marking A and B as read-only in the SPIR-V did not help either. With all of KosmicKrisp's workarounds turned off by `MESA_KK_DISABLE_WORKAROUNDS=all` the three products took 17 to 21 percent less time. They exist to avoid wrong results, so that is no setting to use.

## Shipping the driver

An application can carry KosmicKrisp in its own bundle, about 10 MB with the loader.

- **Licence.** The two source files that were read, [`meson.build`](https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/kosmickrisp/meson.build) and [`kk_device.c`](https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/kosmickrisp/vulkan/kk_device.c), carry the MIT identifier. [Mesa](https://docs.mesa3d.org/license.html) says that most of its code is MIT and that single files may differ. The [loader](https://github.com/KhronosGroup/Vulkan-Loader) is Apache 2.0. Both licences require their notices in the application. The LunarG repository of the SDK binaries names no licence of its own, and the files compiled into the driver were not all checked. Do that before a release.
- **Permission.** The [guide of the SDK](https://vulkan.lunarg.com/doc/view/1.4.370.0/mac/getting_started.html) says that shipped applications should embed the loader and driver in their bundle instead of using a system-wide driver, and the [LunarG paper](https://www.lunarg.com/the-state-of-vulkan-on-apple-jan-2026) shows the folders.
- **Trial.** A scratch application with both libraries, the driver manifest and a run path to its `Frameworks` folder found the M1 with an empty environment, see [bundle.txt](method/bundle.txt). Its libraries kept the signatures of the SDK. Notarization and the App Store were not tried.

It needs Apple silicon and macOS 26 or later.

## Method

The [timing protocol](../../docs/vulkan.md#timing-protocol) and its rules for macOS were committed before the runs. PyTorch computed all 32 products within the bound before each run, on at most 128 rows of each, with the largest error at 0.07 of its bound.

- **Wrong values from PyTorch.** In a trial, two of the 32 PyTorch products missed the bound by a factor of about 40,000: the attention values of both widths. `baddbmm_` with `beta = 0` writes wrong values on MPS when its output is a strided view. The same call was correct with `beta` 0.5 and 1. The timed product uses `bmm` and a copy, which was faster than `baddbmm` and a copy. See [torch-baddbmm.txt](method/torch-baddbmm.txt).
- **No GPU time.** KosmicKrisp takes both timestamps of a submission at its end, so `vulkan_ns` and `vulkan_gflops` in results.csv are 0. All ratios use the wall clock. The GFLOPS in summary.csv do as well.
- **Idle machine.** Each run started after two samples of 5 s with the CPU at least 90 percent idle. [state.jsonl](state.jsonl) has power, load and the CPU time of the photo analysis around each run.

## Machine

MacBook Air (MacBookAir10,1) with Apple M1, 7 GPU cores and 8 GB of memory, without a fan. macOS 26.2 (25C56), KosmicKrisp and loader from the Vulkan SDK 1.4.370.0, Blood 0.0.25. On mains, Low Power Mode off, battery charging from 65 to 85 percent. macOS reported no thermal warning. Python 3.14.3, packages in [packages.txt](packages.txt).

## Limits

- One MacBook Air, one driver version and one PyTorch build. Other Apple chips and macOS 27 are not tested, and MoltenVK is not either.
- The Windows build was not run after the port, because no Windows machine was available. Code generated for Windows from the sources before and after it imports the same functions. `check` on Windows is still open.
- The 4096 cube has no `check` result on Vulkan, as in the [timing protocol](../../docs/vulkan.md#timing-protocol).
- GPU clocks and temperature were not recorded. The rounds of a product within one of the three runs stayed within 1.09 times of each other, and the medians of its three runs within 1.06 times on Vulkan and 1.03 times on PyTorch.
- The diagnosis used three products, one run each and single submissions of at most 64 products in the Metal program, against 256 in `bench`.
- Do not compare these times with the Radeon or cuBLAS records. The machines differ.

## Repeat

After the [setup for macOS](../../docs/vulkan.md#macos), on an idle Mac on mains:

```sh
./bloodtorch-vulkan check
pwsh -NoProfile -File verify/vulkan-benchmark.ps1
.tools/torch-mps/bin/python verify/vulkan-torch-variants.py contiguous
```
