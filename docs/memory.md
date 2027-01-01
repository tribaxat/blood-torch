# FP32 training memory

Run a dry estimate with the CPU CLI. It builds no graph and needs no driver.

```powershell
./bloodtorch.exe plan 8x320 16 128 257 4
./bloodtorch.exe plan small 8 256 768 4 memory teacher
./bloodtorch.exe plan small 1 4096 257 4
```

Arguments are shape, rows, context, vocabulary and CPU groups, optionally `plain` or `memory` and then `teacher`. Use `memory_plan(g,rows,context,workers,teacher)` in Blood or send `{"op":"plan","context":256}` to a running worker. A query leaves the current context and optimizer unchanged. The opening configuration accepts `host_budget_bytes` and `device_budget_bytes` as unsigned integer limits on the planned tensors. A `context` request may tighten those limits for the proposed change. A one-byte budget reproduces the refusal.

```json
{"op":"context","context":256,"device_budget_bytes":1,"host_budget_bytes":1}
```

Expect `{"error":"memory_budget"}` and the next step under the original context. An invalid context returns `unsupported_context`. The worker opens the replacement before dropping the original so both CUDA workspaces may briefly coexist. The driver check measures free memory while the old allocation is still live. A failed replacement returns `backend_unavailable`. Initialization failures terminate the new worker.

## Reading the report

All fields are bytes except counts and flags. These are FP32 plans. The optimizer has two moment vectors. Persistent bytes count weights and moments once. Each backend report describes one training session.

* CPU gradients include one full vector per independent group plus the final reduction vector when groups exceed one. The estimate combines these with forward caches, backward scratch, attention probabilities, classifier logits and host batch IDs. The optional teacher adds its host weights and a second logits tensor. It estimates tensor storage, without promising a process working-set bound.
* CUDA workspace includes persistent state, gradients (one vector, also with [accumulation](accumulation.md), which sums into it), all forward and backward activations and attention matrices, classifier and distillation logits, packet buffers, rotary tables and padding. All remain allocated between graph replays. A teacher adds its own forward-only graph. The worker also keeps host weights and moments plus input and loss staging. The graph builder checks its actual allocation against the formula. CUDA modules, driver, graph and cuBLAS overhead are outside the tensor totals. Before loading each module the driver check requires an extra 256 MiB of free VRAM. This margin cannot guarantee that every later allocation succeeds.
* Supported training geometries cap each output tensor at 1 GiB (268,435,456 FP32 elements). At 32,768 vocabulary entries, at most 8,192 targets fit this limit. Both backends overwrite logits with their gradients. CUDA reserves an additional output-sized buffer for teacher probabilities. See [measured examples](../benchmarks/vocabulary/README.md).
* [Long-context attention](attention.md) reuses score and derivative tiles across the entire CUDA graph. Both appear under `attention`. For example, a 1×32 model with one row of 4,096 uses 4,194,304 bytes for these tiles and 32,768 bytes for CPU head probabilities and backward scratch. The teacher needs only a score tile.
* The opt-in [decoder and scoring graph](decode.md) of the CUDA worker are outside the plan. Only one of them is open at a time. It must fit in `device_budget_bytes` after the planned workspace and teacher, and its reply reports the size as `arena_bytes`.
* Plans exclude model file buffers, saved averages, tokenizer and dataset storage, application-side state, adapters, allocator overhead and unrelated processes. Host limits apply to planned training tensors. Allow additional RAM for initialization and I/O.
* Planning permits up to 65,536 targets, 4,096 positions and 65,536 vocabulary entries within the parameter ceiling. It checks operand bounds and 32-bit tensor index limits before creating buffers: the logits of one update may have at most 2^32 - 1 elements, while the workspace itself is summed in 64-bit bytes ([limits and tests](large-workspace.md#rules-the-planner-enforces)). A [20 GiB workspace loads, is captured and replays on an RTX 3090](../benchmarks/large-workspace/README.md). A false CUDA support flag indicates a projection for an unsupported execution shape. A true flag indicates a compatible geometry, without establishing memory fit, numerical parity or successful training.

See the [measured comparison and full sweep](../benchmarks/memory/README.md).

## Recompute

The CUDA graph normally keeps every layer's forward buffers for its backward pass, 40 hidden-width buffers per layer (24 forward, 16 backward). Send `"recompute":true` in the opening request of the CUDA worker, or call `GpuTrainer.open_recompute` with `recompute: true`, to keep only each layer input. The graph replays the recorded commands of a layer's forward pass into one shared set of buffers before that layer's backward, so the 23 forward and 16 backward buffers are shared by all layers. With `n` targets and width `w` the activations become `(4 + layers + 39) * n * w * 4` bytes instead of `(4 + 40 * layers) * n * w * 4`. With square attention (contexts 128, 256 and 512) the score and derivative matrices are also shared, and `attention` drops from `2 * layers` matrices to 2. Tiled attention already shares them. `MemoryPlan.recomputing(g,tiled)` gives the plan, the `plan` request reports it when the job was opened with recompute, and the graph builder asserts that it equals the allocation.

| Shape, 1,024 targets | Activations, default | With recompute |
| --- | --- | --- |
| 24 layers of width 512 | 2,021,654,528 bytes (plan and allocation) | 140,509,184 bytes |
| 24 layers of width 2048 | 8,086,618,112 bytes, computed | 562,036,736 bytes, computed |

The first row was allocated on one RTX 3090 (`check-recompute 24x512 2 512`, part of `verify/recompute.ps1 -Gpu`). The second follows from the formula and could not be planned yet because the planner still refuses models above 150,000,000 parameters ([#133](https://github.com/tribaxat/blood-torch/issues/133)). This is one buffer smaller than the estimate `(4 + layers + 40)` of [#131](https://github.com/tribaxat/blood-torch/issues/131), because a layer's output goes straight into its stored input of the next layer.

The cost is one extra forward pass per step, about a third more arithmetic. At `24x512`, 2 rows and context 512 (1,024 targets) on one RTX 3090 the step took 78.10 ms with recompute against 59.09 ms without, 1.32 times ([record](../benchmarks/recompute-cost-131/README.md); FP32, one shape, one GPU). The workspace there was 1,422,504,704 instead of 4,847,153,920 bytes. Results match the default graph to the CUDA tolerance: in the check below the largest gradient difference was 7.7e-7 and the loss differed by 6e-6 or less. Because of floating-point atomics CUDA runs are not bit-exact, but without the flag the recorded commands and generated kernels are the same as in the previous release (`check small` reported 58,562,304 workspace bytes and 48 generated kernels on both the release and this change). A byte comparison of the 36 generated files (PTX and command list) of the 18 default graphs (small, medium, large; six graphs each) between v0.6.2 and this change found them identical ([record](../benchmarks/default-identity-131/README.md)); one ordinary step differs by at most 1.1e-7 in the weights, less than the spread between two runs of one build. With BF16 or FP16 the replay runs the Tensor Core products again, so `mma_products` is 16 per layer instead of 12. The CPU worker refuses recompute at open with the `open_failed` reply of the [opening refusals](../runtime/README.md#errors), `recompute requires the CUDA worker` on stderr and exit status 1. Learned memory and accumulation are checked against the plain graph. There is no selective or attention-only recompute, and `"recompute":false` is the default.

```powershell
pwsh -NoProfile -File gpu/run.ps1 check-recompute 4x128 16 128
pwsh -NoProfile -File verify/recompute.ps1 -Gpu
```

`check-recompute SIZE ROWS CONTEXT` opens both graphs, compares plans, gradients, updated weights and the next loss, and checks the recompute graph against the CPU model. `verify/recompute.ps1` without `-Gpu` checks the CPU refusal and a valid control.

## CUDA tensor cache

The [CUDA tensor API](cuda-tensors.md#ownership-and-transfer) has its own
allocator outside the specialized trainer's plan. Each open `CudaContext`
can retain up to 64 released device blocks totaling at most 32 MiB.
`live()` and `limit` count live tensor storage only. Cached blocks still
occupy VRAM in `nvidia-smi` and reduce the space reported by `free_bytes()`.
An exact-size request can reuse one. A driver allocation failure with a
nonempty cache triggers a flush and one retry. Release all live tensors
and clear all tapes before `close`, which frees the cache.

The [scalar sum kernel](cuda-tensors.md#scalar-sums) has a fixed 8 KiB
module buffer for 1,024 FP64 partials. It reuses a word in the existing
256-byte parameter block as the completion counter. Both are module
storage outside the live tensor count and cache.

The context tracks one device address per outstanding driver allocation
in a host vector. Its capacity follows the high-water count until close.
This lets close reclaim allocations whose handles were lost to a refused
foreign release. Reusing a cached block does not add an address. The sum
guard uses two extra 32-bit words in shared memory and two words inside
the parameter block.

Separately, backward can retain up to 32 MiB of gradient data in host
buffers between passes. This includes buffers from earlier graphs with
more leaves. A larger pass can temporarily use more while reading gradients.

[verify/cuda-tensors.ps1](../verify/cuda-tensors.ps1) checks the cache bound
directly. Its separate 64 MiB allowance for changes in device-wide free
memory covers other activity and does not increase the cache limit.

At `d5e579f` the [CUDA checks](../benchmarks/pytorch-comparison-91-101/verification.txt) closed with zero live bytes. The [two v3 runs](../benchmarks/pytorch-comparison-91-101/README.md) time the linear model with this cache enabled. They do not estimate peak VRAM or isolate the effect of caching.
