# CUDA scoring and greedy decoding

The CUDA worker accepts `prefill` and `decode` for one active prompt per session. These are opt-in FP32 operations on plain rotary models up to vocabulary 1,024. A separate inference graph stores one weight copy on the GPU and per-layer keys and values. It copies weights directly from the trainer without transferring moments or weights through the host. The worker calls the same single-token graph for each prompt token. This implementation favors bounded storage and reuse over batched prompt throughput.

A `score` with `"cuda":true` uses another forward-only graph with the session's context. It splits the text into the same windows as the CPU scorer and evaluates one batch of windows per replay. A batch has the session's rows, up to the default batch of 2,048 targets, or one row above context 2,048. The graph stays open while you train and copies the current weights from the trainer for each score. Without `cuda`, `score` still runs on the CPU.

```json
{"size":"small","docs":[],"context":128,"rows":1}
{"op":"prefill","prompt":"The kite"}
{"op":"decode","token":65}
{"op":"reset"}
{"op":"generate","prompt":"The kite","length":16,"temperature":0,"cuda":true}
{"op":"score","docs":["A red kite on the hill."],"cuda":true}
quit
```

Prefill starts a new prompt with marker 256. It keeps only the last context tokens, builds the cache, and returns a greedy ID. Send that ID to `decode` to continue or supply a different in-vocabulary ID. At capacity the worker recomputes the retained suffix at positions starting from zero before appending. This matches uncached sliding-window RoPE. Longer sequences therefore cost additional replays. The GPU computes the tied vocabulary projection, lowest-ID argmax and stable target loss. Host code handles tokenization, text assembly and summing score contributions.

- `reset`, training, a successful restore, adapter changes, accepted teacher changes, index changes and context rebuilds invalidate cached conversation state. A subsequent `decode` needs a new `prefill`. If snapshot validation rejects a live restore, decoding can continue from the previous prefix. Scoring and generation own independent prompts and clear the active prefix.
- The worker keeps either the decoder or the scoring graph open, never both. Scoring closes the decoder, and the next `prefill` or cached `generate` closes the scoring graph. A context change, or creating the rehearsal teacher, also closes it. The next score opens it again, so alternating the two reopens a graph each time.
- For a cache with L layers, width W and context T, live KV capacity is 2 × L × W × T × 4 bytes. The response also reports the whole aligned inference arena. It must fit the remaining device budget after training and teacher state and pass the free VRAM check. The same rule applies to the scoring graph. Its arena holds the weights, the activations of one layer and the logits of one batch, because all layers share their scratch. It has no KV cache and reports `cache_bytes` 0.
- Each replay uploads one FP32 token, position and target (12 bytes). A prediction downloads 8 bytes. The first invocation also transfers rotary tables and does a device-to-device weight copy. A scoring replay uploads 8 bytes per slot of the batch, used or not. A score downloads 4 bytes per scored token and copies the weights on the device once. The optional `logits:true` probe adds 4V bytes. The diagnostic `logits` request computes an uncached CPU reference from explicit IDs and the current weights.
- Use `cuda:true` for eligible `score` or greedy `generate`. The response includes `backend:"cuda"` if selected. Other calls retain host inference. The CPU path is used for sampling at positive temperature, auxiliary memory, EMA, adapters, indexes, wide vocabularies or insufficient headroom for the graph. Explicit cache requests return `unsupported_cache` if unavailable.

The CPU `generate` has its own cache, held for one call, with the same output as uncached generation and no request of its own. It is separate from `prefill` and `decode`, which stay CUDA only. See [cached CPU decoding](library.md#cached-cpu-decoding).

[Tests and timing methodology](../benchmarks/decode/README.md) cover prompt independence, boundary rollover, training, reload and fallbacks. The [scoring record](../benchmarks/gpu-scoring-106/README.md) compares the time to a held-out score with the CPU scorer, the previous GPU path and PyTorch.
