# CUDA training precision

FP32 is the default. The v0.4.0 CUDA worker accepts two additional values for `dtype`. Use `bf16` for BF16 operands or `fp16` for loss-scaled FP16 operands. For example, after [building the worker](../runtime/README.md), send the following JSON lines and then `quit`.

```json
{"docs":["A paper bird flew across the garden. A paper bird flew across the garden. A paper bird flew across the garden. A paper bird flew across the garden."],"size":"1x32","rows":1,"dtype":"fp16","loss_scale":128}
{"op":"step","rate":0.002}
{"op":"plan"}
```

The opening reply reports the selected `dtype`, FP32 `storage` and `loss_scale`. A step or committed accumulation reports `mma_products`, the device count of completed Tensor Core projection kernels. It is zero in the default graph. With `recompute` it counts the replayed products too, 16 per layer instead of 12. The `plan` request reports storage costs. Changing context preserves the precision settings.

For a direct Blood consumer call `GpuTrainer.open_precision(g,p,opt,rows,context,accumulating,precision)` with `Precision { bf16: true }` or `Precision { fp16: true, scale: 128 }`. Explicit construction defaults to a scale of one. Existing constructors continue to select FP32.

## What changes

The [projection kernel](../gpu/precision.blood) computes QKV, attention output and both feed-forward projections, including their activation and weight gradients. Each warp owns a 16 × 8 output tile. It converts the two inputs to packed pairs in 32-bit registers, rounds to nearest even, and executes the [NVIDIA PTX matrix instruction](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma) `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` or its `bf16.bf16` variant. Accumulators and output are FP32. Attention score and value products, the classifier and optional auxiliary recall use the FP32 path. Normalization, probabilities, reductions, gradient sums, master weights and both AdamW moments stay FP32.

All arena offsets and global strides remain in four-byte floats. Allocations start on 256-byte boundaries. Projection row strides are multiples of 32 floats, including transposed views. The transfer API still moves four bytes per element. Two status words share the existing aligned gradient norm allocation. There is no extra global half-precision copy, and the [memory estimate](memory.md) is unchanged. These opt-in modes reduced throughput in the [recorded experiment](../benchmarks/precision/README.md).

CUDA checks compute capability before launching mixed products. The existing PTX target requires 8.6 or newer. Other devices, CPU mixed requests, unknown modes, invalid scales and simultaneous BF16 and FP16 flags are refused. The worker requires FP32 for teacher replay and `fit`. Select FP32 when these operations are needed. Mixed training accepts learning rates from 0.00001 through 0.1. In the direct API use decay from zero through one.

## Scaling, failure and restart

Only FP16 permits a scale other than one. The worker default is 128. A fixed power of two in [1, 2³⁰] multiplies the classifier gradient before backward. The reported loss stays unscaled. In accumulation the scaled gradients of all microbatches add up in the gradient buffer, every packet checks the running sum for nonfinite values, and the commit unscales it once before averaging, the global norm and clipping. Powers of two make this equal to unscaling each microbatch, unless the scaled sum overflows FP32, which skips the update.

On nonfinite loss, gradients or final norm, the graph suppresses every optimizer write. The worker returns `{"error":"nonfinite_update","skipped":true,"step":N}` with the previous step, rolls back random window selection, and drops any pending accumulation. It leaves weights, moments and EMA untouched. Direct callers receive `std.Malformed` with `trainer.skipped` set. Restart a partial accumulation with its first packet. An unmatched device dispatch count is a hard error.

Advance an external schedule only after a successful update. A BTR3 save contains the usual FP32 state. Supply the same dtype, scale, batch geometry and sampling policy when reopening. To recover from overflow, reopen the last safe state at a smaller scale and replay the rejected input. The worker does not adapt its scale automatically.
