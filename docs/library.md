# Blood library guide

The package name is `bloodtorch`. [The consumer package](../examples/one-step/package.blood) and [its complete program](../examples/one-step/main.blood) run during the CPU build. You can use the CPU API with your own token arrays, independently of the built-in stories.

## Install from GitHub

Pin the v0.6.2 tag in a Blood 0.0.25 project with Git installed. Code written for v0.6.0 or v0.6.1 needs no change. If you use an imported GPT-2 model, read [the v0.6.2 upgrade notes](release-0.6.2.md#upgrading). Review [upgrading from v0.5.0](release-0.6.0.md#upgrading) for the new output-shape error.

```powershell
blood pkg add github:tribaxat/blood-torch@v0.6.2 --name bloodtorch --caps Scheduler
blood check
```

For earlier upgrades, see [migration from v0.4.0](release-0.5.0.md#upgrade-from-v040) and [migration from v0.3.1](release-0.4.0.md#migration-from-v031).

Commit the generated `package.lock` to keep the resolved revision pinned. Blood checks the parallel CPU routines when importing the package. If you installed v0.3.0 without the flag, add `caps: [.Scheduler]` to the `bloodtorch` dependency in `package.blood` and run `blood check` again. This grants task scheduling. File and console access stay with the [CPU CLI](../cli/main.blood).

For direct GPU calls, use the [CUDA consumer example](../runtime/README.md#in-process-cuda-api). The [worker protocol](../runtime/README.md#session-protocol) supports applications written in other languages.

## Local dependency

For a project with sibling folders `blood-torch/` and `app/`, put a `workspace.blood` at their shared parent.

```blood
Workspace { members: ["blood-torch", "app"] }
```

In `app/package.blood`, declare the path relative to the app.

```blood
Package {
    name: "app"
    entry: "app.main"
    deps: [Dep { name: "bloodtorch", source: .Path { path: "../blood-torch" }, caps: [.Scheduler] }]
}
```

For an exact copy of the tested layout, clone this repository and add a sibling of `examples/one-step` to its root workspace. Use the same dependency path as the included example. Build from the workspace root with the Blood 0.0.25 toolchain and the compiler environment in [build.ps1](../build.ps1).

## Byte-model training contract

On the development branch, `TrainingState.advance_at` and `advance` check
the sampled input and target IDs against the model vocabulary. An
out-of-range ID in a selected window returns `std.Malformed` without
moving the sampler or updating the model. Only selected windows are
checked. Correct the data and retry to draw the same batch.

1. Call `bloodtorch.model(size)?` for `small`, `medium` or `large`. Call `g.init(seed)` once with an integer from 1 through 2,147,483,646. Keep one `bloodtorch.AdamW.new(g.count())` per training run.
2. Pack each batch as a flat row-major array of unsigned 64-bit token IDs. For B sequences of T tokens, both arrays have B times T elements. For direct CPU rotary inference T may be 1 through 4,096. Worker training uses the [validated batch geometry](../runtime/README.md#batch-geometry). IDs 0 through 255 represent bytes and 256 marks the beginning of each document. Shift the target array one token ahead within each sampled window.
3. `g.forward(weights, x, T)` caches the intermediate activations. Its flat logits have shape B by T by 257. Copy logits before computing loss if you need the original predictions.
4. `bloodtorch.cross_entropy(mut pred.logits, y, g.vocab)` returns the mean loss and **replaces the logits with their gradients**. Pass that same prediction, unchanged weights and the original inputs to `g.backward(weights, x, T, pred)`. It returns a gradient for each stored scalar.
5. `optimizer.update(mut weights, grad, rate)` returns the gradient norm before clipping. It updates the moments and weights. The tiny example uses 0.0001 for one microbatch. The CLI uses 0.003 for its 2,048-target batches.

Use `bloodtorch.objective(g, weights, x, y, T)` for loss alone. The low-level SIMD primitives assume widths divisible by eight and the attention kernels assume 32 channels per head. Use the supported model constructors. The CUDA executable has its own fixed-size graph and a separate build.

For longer contexts, BPE and learned memory, see the [session settings](../runtime/README.md#session-protocol). To continue optimization, save a [resumable snapshot](../runtime/README.md#files-and-recovery) with `resume` set to `true`. Keep the input documents and external sampling state separately.

## Cached CPU decoding

`CachedDecoder.new(g, context)` holds keys and values for a window of at most `context` tokens of a plain rotary model. `d.logits(p, stamp, ids)` returns the logits of the last token of `ids`, bit equal to the last row of `g.forward(p, ids, ids.len())`. If `ids` continue the cached tokens under the same `stamp`, only the new tokens are computed. Otherwise the cache is rebuilt. Pass a new `stamp` whenever the weights change or are restored: the decoder cannot see a change in `p`, and an unchanged stamp reuses the old keys. Rotary positions count from the start of the window, so a sliding window rebuilds on every token, as the uncached loop recomputes it. The cache grows with the window to `d.cache_bytes()` (2 × layers × width × context × 4). The decoder refuses absolute positions and auxiliary memory. See [cpu_decode.blood](../cpu_decode.blood) and its [tests](../cpu_decode_tests.blood).

## BT01 file format

All numbers are little-endian. A 12-byte header contains ASCII `BT01`, a uint32 block count and a uint32 width. The remainder is exactly `g.count()` float32 values in the order below. [The decoder](../model_io.blood) rejects unsupported shapes, incorrect lengths and nonfinite values.

| Region | Stored order |
| --- | --- |
| Embedding | 257 by width, shared with the output projection |
| Each block, in depth order | First and second normalization scale and bias, then packed QKV, attention output, MLP expansion and MLP contraction |
| Each affine map | Row-major weights in output by input order, followed by its bias |
| Final normalization | Scale, then bias |

The parameter count for width W and depth D is `257W + D(12W² + 13W) + 2W`. A small checkpoint is 466,188 bytes. The file has no text, gradients, optimizer moments, RNG position or authentication data. Loading a file restores inference weights. It cannot resume an identical optimizer trajectory.
