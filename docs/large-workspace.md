# Large CUDA workspace

Issue [#130](https://github.com/tribaxat/blood-torch/issues/130) checks the hard stops of one device workspace of 20 GiB before larger models are built. All device state of a module lives in one static `.global` array named `workspace` ([plan.blood](../gpu/plan.blood)). This page is the protocol, written before the first run. The [record](../benchmarks/large-workspace/README.md) holds the run.

## Rules the planner enforces

These hold on the CPU and are tested in [budget_tests.blood](../budget_tests.blood), which `build.ps1` runs.

| Quantity | Limit | Where |
| --- | --- | --- |
| Elements of the logits of one update (targets times vocabulary) | at most 2^32 - 1, so 65,535 targets of 65,536 entries are planned and 65,536 are refused | `attention_plan` in [budget.blood](../budget.blood) |
| Elements of the attention scores of one update | at most 2^32 - 1. Under the former 150,000,000 ceiling no plan reached it. With 1,400,000,000 parameters a width of 4,096 (128 heads) does: 127 rows of 512 keys hold 4,261,412,864 scores and are planned, 128 rows hold exactly 2^32 and are refused. Tested in `budget_tests` | the same |
| Logits of a supported CUDA geometry | at most 2^28 elements (1 GiB) | `GPT.batch_error` |
| Bytes of a plan | summed in u64, so a workspace above 2^32 bytes is planned exactly (a CUDA-supported 9-layer plan crosses it between two row counts), and `MemoryPlan.fits` admits it only when the budget is at least its size | `MemoryPlan.fits` |

Kernel indices are 32-bit within one buffer, but the offset of a buffer is a 64-bit byte immediate. A workspace of more than 2^32 elements is therefore addressable. A buffer whose offset is above 2^29 elements uses `add.u64`, see `Kernel.address` in [emit.blood](../gpu/emit.blood).

## Load and capture

`gpu/run.ps1 workspace GIB COUNT` builds one synthetic module with the production gradient norm and AdamW update over COUNT elements. Its workspace holds the weights, the gradient and both moments, and is padded to GIB GiB. It loads the PTX, captures one graph, replays it once, and prints the driver API version. If the driver refuses the module, the record states the status and the limit, and a fallback of several allocations is designed from it.

Run it alone on the GPU: `pwsh -NoProfile -File verify/large_workspace.ps1 -Gpu`. The default is 20 GiB and 1,280,000,000 elements. The reference norm uses the same 1.28e9 FP32 values on the host.

## Norm error bound, stated before the run

The global norm squares the gradient with a sequential FP32 `fma` per thread, `min(count, 32768)` threads, then a warp tree and one `red.global.add.f32` per warp ([ops.blood](../gpu/ops.blood)). For 1.28e9 elements each thread sums 39,063 terms, and 1,024 warp sums are added atomically in an unspecified order.

- Worst case, for a sum of positive terms with unit roundoff u = 2^-24: about (39,063 + 5 + 1,024) u = 2.4e-3 relative error of the sum of squares and half of that, 1.2e-3, of the norm.
- Expected case, with independent rounding errors: about sqrt(39,063) u = 1.2e-5 of the sum, at most 1e-5 of the norm.
- **Bound: the relative error of the device norm against the norm of the FP64 sum of the same FP32 values is at most 1e-4.** The norm kernel changes only if the measured error exceeds this. The FP64 reference sums each block of 2^24 values and then the blocks, which has a worst-case error of 2e-9.

Passing the bound shows the drift is small for this one synthetic, positive, heavy-tailed gradient. It does not exclude the worst case of 1.2e-3 on other value patterns; the bound is 100 times above the expected case and 12 times below the worst case.

The clip factor `min(1, 1/(norm + 1e-6))` is the only use of the norm, so the bound is also the relative error of the clipping of one update.

The check also compares both AdamW moments after the update at the first and last elements, at the element where the offset passes 2^32, and at the middle, within 1e-6 relative. They are computed from the device norm in FP32.

## What the check does not show

It runs on one RTX 3090 with one driver. It does not time anything. The gradient is synthetic. It does not test several devices, other hardware or the PTX target.
