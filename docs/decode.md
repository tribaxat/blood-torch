# CUDA scoring and greedy decoding

The CUDA worker accepts `prefill` and `decode` for one active prompt per session. These are opt-in FP32 operations on plain rotary models up to vocabulary 1,024. A separate inference graph stores one weight copy on the GPU and per-layer keys and values. It copies weights directly from the trainer without transferring moments or weights through the host. The worker calls the same single-token graph for each prompt token. This implementation favors bounded storage and reuse over batched prompt throughput.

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
- For a cache with L layers, width W and context T, live KV capacity is 2 × L × W × T × 4 bytes. The response also reports the whole aligned inference arena. It must fit the remaining device budget after training and teacher state and pass the free VRAM check.
- Each replay uploads one FP32 token, position and target (12 bytes). A prediction downloads 8 bytes. The first invocation also transfers rotary tables and does a device-to-device weight copy. The optional `logits:true` probe adds 4V bytes. The diagnostic `logits` request computes an uncached CPU reference from explicit IDs and the current weights.
- Use `cuda:true` for eligible `score` or greedy `generate`. The response includes `backend:"cuda"` if selected. Other calls retain host inference. The CPU path is used for sampling at positive temperature, auxiliary memory, EMA, adapters, indexes, wide vocabularies or insufficient decoder headroom. Explicit cache requests return `unsupported_cache` if unavailable.

[Tests and timing methodology](../benchmarks/decode/README.md) cover prompt independence, boundary rollover, training, reload and fallbacks.
