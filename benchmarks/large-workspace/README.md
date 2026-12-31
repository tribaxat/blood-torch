# 20 GiB CUDA workspace on one RTX 3090

Record for issue [#130](https://github.com/tribaxat/blood-torch/issues/130). The protocol, including the norm error bound, was committed before the first run as `0a27877` in [large-workspace.md](../../docs/large-workspace.md). Nothing here is a timing.

## Result

The driver loaded a module with a 21,474,836,480-byte (20 GiB) `.global` workspace. One graph was captured and one replay ran. No fallback to several allocations was needed, so none was built.

| Item | Value |
| --- | --- |
| GPU, driver | RTX 3090, 24,576 MiB, driver 621.14, CUDA driver API 13050 |
| Workspace | 5,368,709,120 floats: weights, gradient and both moments of 1,280,000,000 elements, padded |
| Free VRAM before and after load and capture | 24,468,520,960 and 2,520,739,840 bytes (run 2) |
| Norm bound stated before the run | relative error at most 1e-4 |
| Norm relative error against FP64 | 2.26e-6 (run 2), 2.07e-6 (run 1), sum of squares 4.5e-6 and 4.1e-6 |
| Moments at 7 probed elements, the second moment spanning 2^32 elements | 0 relative error in FP32, limit 1e-6 |
| Counterexamples | 23 GiB, a count of 1,342,177,281 and a count that does not fit the workspace are refused with a nonzero exit and no success line |

The norm error is 44 times below the bound, so the norm kernel is unchanged and the small-model results are untouched. The device norm differs by a few ulps of the sum between runs (84653.93, 84653.95, 84653.92) because the 1,024 warp sums are added atomically in no fixed order. The FP64 reference, 84654.30370484441, is the same in every run. The moments are exact because they come from the same FP32 gradient and the device norm.

## Files

- `run2/` is the run of the committed `be76ce3`, from a clean checkout: `workspace.txt` (the program output), `planner-tests.txt` (the three planner tests, each executed once and passed) and `gpu.txt`.
- `run1/` is the first complete run of the same code before it was committed.
- One earlier smoke run at 1 GiB and 60,000,000 elements passed its norm check but failed at the probe of the 2^32 crossing, which does not exist in a smaller workspace. The check computed `2^32 - v` without testing that the second moment spans 2^32. It now probes the crossing only then. The output of that run was not kept as a file.

## Inputs and limits

The gradient is a synthetic function of the element index, defined in [large_workspace.blood](../../gpu/large_workspace.blood). The FP64 reference sums blocks of 2^24 values and then the blocks. Workspace sizes, offsets and the bound are in the [protocol](../../docs/large-workspace.md).

The check ran on one RTX 3090 with one driver, with sm_86 PTX, and compares nothing on other hardware. It tests the production norm and AdamW kernels in one graph, not a trained model. It was run with `pwsh -NoProfile -File verify/large_workspace.ps1 -Gpu` at `be76ce3` on Windows 11 with an AMD Ryzen 7 5700X and 64 GB of RAM, Blood 0.0.25.
