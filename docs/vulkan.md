# Vulkan backend

GPU training on AMD, Intel and Apple hardware, through one Vulkan compute backend ([#107](https://github.com/tribaxat/blood-torch/issues/107)). CUDA stays the path for NVIDIA. This page describes the first three steps of the plan: the binding, the SPIR-V generator and the matrix product. Nothing here is used by the worker or the trainer yet.

The code is in [`vulkan/`](../vulkan/AGENTS.md). It needs only a graphics driver with Vulkan 1.2, not the Vulkan SDK.

## Loading and fallback

`vulkan-1.dll` is delay-loaded, so a program starts on a PC without it. `vk_open` checks with `LoadLibraryA` and `GetProcAddress` before the first Vulkan call. It refuses with `VkError.Unavailable` when the loader is missing or older than Vulkan 1.2, and with `VkError.NoDevice` when no device offers Vulkan 1.2 and a compute queue. A caller then trains on the CPU. A program built against a missing, delay-loaded DLL started and took this path in a local test.

`vk_open` picks the first such device and creates one compute queue, a command buffer with a fence and a descriptor pool. Buffers are device-local. `vk_upload` and `vk_download` copy through a temporary host-visible buffer. Recorded work runs with `vk_submit`, which waits for the fence. `bloodtorch-vulkan.exe devices` prints the chosen device with its Vulkan version and the name and version the driver reports for itself.

## SPIR-V

[`spirv.blood`](../vulkan/spirv.blood) writes SPIR-V 1.3 compute modules: types, constants, storage buffers, push constants, workgroup memory, structured loops and selections. No SPIR-V validator exists on the build machine. The generator asserts that a merge instruction is followed by its branch, because the NVIDIA driver crashed on a module that broke this rule instead of refusing it. The NVIDIA and AMD drivers [listed below](#limits) accept all five modules of the matrix product.

## Matrix product

`vk_gemm` computes `C = alpha*A*B + beta*C` for any element strides and a batch, so one kernel covers plain, transposed and batched products. A workgroup of 16 × 16 threads computes a 64 × 64 tile of `C`, 4 × 4 elements per thread, over steps of 16 along `k` in workgroup memory. Which stride is 1 selects one of four load layouts.

When a product has fewer than 128 tiles and `k` is 384 or more, as the weight gradients of a small model do, the sum over `k` is split into chunks of at least 128. They run as separate workgroups into a scratch buffer, and a second kernel adds the chunks in chunk order. The result does not depend on scheduling.

## Check

`bloodtorch-vulkan.exe check` compares 69 products with a float64 CPU result: odd sizes, offsets, both transposes, `alpha` and `beta`, an empty `k`, and every product of one training update for widths 64, 128, 192 and 320 with 1,024 rows, including attention per head. An element passes when

`|gpu - ref| <= 2*gamma_k*|alpha|*sum|a*b| + 2^-23*(|ref| + |beta*c|)`, with `gamma_k = k*u/(1-k*u)` and `u = 2^-24`,

the bound of the CUDA tensor check. All 69 passed on one RTX 3090 and on [one Radeon 780M](../benchmarks/vulkan-gemm-780m-108/README.md#check), with the largest error at 0.2 of its bound on both. With one value of each `k` step left out, 66 failed on both.

## Speed

In [one run against cuBLAS](../benchmarks/vulkan-gemm-107/README.md) on the RTX 3090, the Vulkan product took 1.49 to 2.91 times as long on the dense products of training and 0.79 to 0.90 times on the batched attention products. Summed over the products of one layer, the head and one row's attention, it took 1.69 times as long at width 128 and 2.11 times at width 320. A larger tile per thread is the next step for the dense products.

On the integrated Radeon 780M of a laptop on mains, the dense products reached 0.52 to 1.25 TFLOPS at width 128 and 1.01 to 1.99 TFLOPS at width 320, each as the median of [three runs](../benchmarks/vulkan-gemm-780m-108/README.md). Nothing was timed against the CPU there.

## Timing protocol

[`verify/vulkan-benchmark.ps1`](../verify/vulkan-benchmark.ps1) times the products of `vk_bench_cases`: every product of one training update at widths 128 and 320 with 1,024 rows, attention per head, and two cubes. It records CPU, memory, power source and mode, drivers and hashes. With PyTorch installed it times the same offsets and strides there, through [vulkan-torch.py](../verify/vulkan-torch.py). Run it three times on an idle machine and report the median of the runs with their range.

- **Round.** The same number of back-to-back products on both sides: about 4e10 floating-point operations, at least 5 and at most 2,560 products. The wall clock runs from an idle GPU until it is idle again. For Vulkan this includes recording and submitting, at most 256 products at a time, and for PyTorch its dispatch from Python. GPU timestamps of Vulkan are reported next to it.
- **Warm-up.** Rounds of the first 0.5 s of each product are discarded. The Radeon 780M lowers its clock when idle and takes about 0.2 s of work to raise it.
- **Result.** The median of 5 further rounds. Every one is printed.
- **Values.** Both sides multiply random values in [-1, 1). Unfilled buffers were up to 14 percent faster.
- **Correctness.** `check` covers Vulkan. PyTorch's products pass the same bound against a float64 CPU result before it is timed, on at most 128 rows each.

PyTorch is a comparison tool and never a dependency. For a Radeon 780M, install AMD's build into the ignored `.tools/`, about 1.5 GB:

```powershell
py -3.12 -m venv .tools/torch-rocm
.tools/torch-rocm/Scripts/python.exe -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1103]==2.15.0+rocm10.2.0"
```

`-TorchPython` names another environment. The cuBLAS side keeps the protocol of [its record](../benchmarks/vulkan-gemm-107/README.md).

## Limits

- Tested on two devices, both on Windows 11: an NVIDIA RTX 3090 with driver 621.14 and an AMD Radeon 780M (integrated, Ryzen 7 7840S) with Adrenalin 26.12.1. Other AMD GPUs, Intel and Apple are not tested, and no support is claimed for them.
- FP32 only. No other operation of training exists on Vulkan yet.
- Each call allocates its descriptor set from one pool that `vk_submit` resets, so a recorded batch holds at most 1,024 dispatches.
