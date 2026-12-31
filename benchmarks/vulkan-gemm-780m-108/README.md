# Vulkan matrix products on a Radeon 780M (#108)

The Vulkan backend of [`vulkan/`](../../vulkan/AGENTS.md) ran on an AMD GPU for the first time: the integrated Radeon 780M of a Ryzen 7 7840S laptop. The driver accepted all five generated SPIR-V modules without a change to the code, and all 69 products of `check` passed the unchanged bound. The dense products of training reached 0.52 to 1.25 TFLOPS at width 128 and 1.01 to 1.99 TFLOPS at width 320, each product as the median of three runs. Measured at the clean revision `e6d241d` on 31 December 2026.

## Machine

From [system.json](system.json) and [state.jsonl](state.jsonl).

| Item | Value |
| --- | --- |
| Laptop | Lenovo 83AA, BIOS M6CN45WW |
| CPU | Ryzen 7 7840S, 8 cores and 16 threads |
| GPU | AMD Radeon(TM) 780M, integrated, Vulkan 1.4.367 |
| Driver | AMD Adrenalin 26.12.1, Windows driver 32.0.32031.5009 of 13 December 2026 |
| Memory | 32 GiB LPDDR5-6400 shared by CPU and GPU, with 4 GiB of it reserved for the GPU |
| Power source | Mains, battery at 98 percent, neither charging nor discharging |
| Power mode | Windows power mode Best performance, power plan Balanced |
| Software | Windows 11 Pro 10.0.26300, Blood 0.0.25, MSVC 14.44.35207, Windows SDK 10.0.26100.0 |

## Check

[devices.txt](devices.txt) is the output of `devices`, and [check.txt](check.txt) the full output of `check`: 69 products, 0 failed. At `e6d241d` `devices` does not print the driver. The change that adds this report also adds the driver to that line, see [devices-driver.txt](devices-driver.txt). The largest error was 0.2 of its bound.

For a negative test, a scratch copy left out the last of the 16 values of each `k` step: in `vk_gemm_spirv`, the loop `for kk in 0..VK_STEP.to_u32()` became `for kk in 0..(VK_STEP-1).to_u32()`. In that copy 66 of 69 products failed and the program ended with `std.Malformed`, see [check-negative.txt](check-negative.txt). The three that passed never use the last value.

## Timing

Protocol, fixed before the first run: three runs of the unchanged [`verify/vulkan-benchmark.ps1`](../../verify/vulkan-benchmark.ps1), one after another, with the power state and load recorded before and after each. Every run reports the median of 5 rounds of 20 back-to-back products, from GPU timestamps. The table shows the median of the three runs in microseconds per product. Shapes are m × n × k × batch.

| Product | Shape | Median | Runs | GFLOPS |
| --- | --- | ---: | ---: | ---: |
| w128 forward 128→384 | 1024×384×128 | 159.3 | 159.0–159.6 | 632 |
| w128 weight gradient 128×384 | 384×128×1024 | 157.2 | 147.3–157.3 | 640 |
| w128 attention scores | 128×128×32×4 | 13.0 | 12.8–13.2 | 323 |
| w320 forward 320→1280 | 1024×1280×320 | 429.4 | 428.6–429.7 | 1,953 |
| w320 input gradient 960→320 | 1024×320×960 | 429.1 | 428.3–429.5 | 1,466 |
| w320 weight gradient 1280×320 | 320×1280×1024 | 514.4 | 511.2–516.3 | 1,631 |
| w320 attention scores | 128×128×32×10 | 24.3 | 24.2–24.4 | 432 |
| 1024 cube | 1024×1024×1024 | 1,024.8 | 1,022.6–1,028.7 | 2,095 |
| 4096 cube | 4096×4096×4096 | 77,128.3 | 76,846.2–77,435.0 | 1,782 |

All 32 products are in [summary.csv](summary.csv). The slowest of the three runs took at most 1.11 times as long as the fastest, for the width-128 attention values. The raw output, table and metadata of each run are in `run-1`, `run-2` and `run-3`, for example [run-1/results.json](run-1/results.json). The cuBLAS columns are empty because the laptop has no CUDA.

## Limits

- **Superseded timing.** Later trials on this laptop showed two faults in this protocol, described in the [PyTorch comparison](../vulkan-torch-780m-108/README.md#method). The GPU had not yet reached full speed during the shorter products, probably because it lowers its clock when idle, which made them slower, and the buffers were not filled, which made products up to 14 percent faster. Use the times there. The results of `check` are not affected.
- One laptop, one driver, on mains only. Speed on battery or in another power mode was not measured. A firmware power mode of the laptop, if set, is not visible in these files.
- The CPU matrix product was not timed, so this says nothing about Vulkan against the CPU on this machine.
- The program times one more round first, discards it and prints only the median, so the single round times are not recorded.
- GPU clocks and temperature were not recorded. Desktop programs were open, with CPU load at or below 2.2 percent and GPU load at or below 0.9 percent before and after each run.
- An accepted module is not a validated one. No SPIR-V validator has checked the modules.
- The 4096 cube submits 20 products at once, about 1.5 s on this GPU. Windows resets a GPU that does not respond for 2 s by default, so this case may fail on a slower one.

## Repeat

At `e6d241d` or later, on an idle machine with the [toolchain](../../docs/stack.md#toolchain) and the current AMD driver:

```powershell
pwsh -NoProfile -File vulkan/build.ps1
.\bloodtorch-vulkan.exe devices
.\bloodtorch-vulkan.exe check
pwsh -NoProfile -File verify/vulkan-benchmark.ps1
```

At `e6d241d` the script does not record memory or power, so note the memory size, the power mode in Windows Settings and whether the laptop runs on battery or mains. From `31103dd` on it records them and uses the newer timing protocol.
