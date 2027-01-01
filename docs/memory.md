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
