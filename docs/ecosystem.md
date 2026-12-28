# BloodTorch ecosystem

BloodTorch owns the public tensor and autograd APIs, neural network modules, optimizers, training, checkpoints and device backends. The [working v0.4.0 implementation](https://github.com/tribaxat/blood-torch/tree/v0.4.0) remains available here. The five companion repositories currently contain plans and issue queues. Existing applications need no new dependencies.

## Where to work

| Project | Scope | Roadmap |
| --- | --- | --- |
| [FuseKiln](https://github.com/tribaxat/fusekiln) | Compile tensor graphs into reusable execution plans for BloodTorch. | [Work queue](https://github.com/tribaxat/fusekiln/blob/main/ROADMAP.md) |
| [GlyphRaft](https://github.com/tribaxat/glyphraft) | Convert local model weights, configurations and tokenizers into validated BloodTorch artifacts. | [Work queue](https://github.com/tribaxat/glyphraft/blob/main/ROADMAP.md) |
| [Hearthwit](https://github.com/tribaxat/hearthwit) | Run language models locally with CPU and CUDA inference, quantization and offline chat. | [Work queue](https://github.com/tribaxat/hearthwit/blob/main/ROADMAP.md) |
| [Stowfinch](https://github.com/tribaxat/stowfinch) | Package trained models as reproducible offline applications with upgrade and rollback support. | [Work queue](https://github.com/tribaxat/stowfinch/blob/main/ROADMAP.md) |
| [QueueHelm](https://github.com/tribaxat/queuehelm) | Serve language models with request isolation, streaming, continuous batching and bounded KV caches. | [Work queue](https://github.com/tribaxat/queuehelm/blob/main/ROADMAP.md) |

## Integration order

1. Start with [BloodTorch #24](https://github.com/tribaxat/blood-torch/issues/24) for tensor storage and ownership. The v0.5 API is complete with [BloodTorch #35](https://github.com/tribaxat/blood-torch/issues/35). Eager CPU use stays independent of any compiler.
2. GlyphRaft validates external model files and tokenizer identities. Hearthwit uses these for local inference and quantization, and [reads GGUF files](https://github.com/tribaxat/hearthwit/issues/5) itself. FuseKiln follows local inference, so that real models show which operations to compile. BloodTorch keeps LoRA and QLoRA training and the [model compatibility review](https://github.com/tribaxat/blood-torch/issues/46).
3. Stowfinch packages a verified predictor. QueueHelm uses the application interface for local serving. The [offline deployment review](https://github.com/tribaxat/blood-torch/issues/53) stays in BloodTorch.
4. BloodTorch coordinates [hardware support](https://github.com/tribaxat/blood-torch/issues/22), [distributed training](https://github.com/tribaxat/blood-torch/issues/23) and the [v1.0 acceptance review](https://github.com/tribaxat/blood-torch/issues/79). Serving concurrent clients and training across devices have separate requirements.

## Tracking changes

Use the [master roadmap](https://github.com/tribaxat/blood-torch/issues/2) for milestones. Implementation issues live in the repository that owns the change. Cross-repository blockers describe work order, not mandatory runtime dependencies. Pin tested revisions when integrating projects, and link both sides of an interface change.

## Transferred issues

| Issue | Deliverable | Direct prerequisites |
| --- | --- | --- |
| [FuseKiln #1](https://github.com/tribaxat/fusekiln/issues/1) | Prototype graph compilation, kernel fusion and reusable execution plans | [BloodTorch #33](https://github.com/tribaxat/blood-torch/issues/33), [BloodTorch #28](https://github.com/tribaxat/blood-torch/issues/28), [Hearthwit #2](https://github.com/tribaxat/hearthwit/issues/2), [Hearthwit #4](https://github.com/tribaxat/hearthwit/issues/4), [Hearthwit #5](https://github.com/tribaxat/hearthwit/issues/5) |
| [GlyphRaft #1](https://github.com/tribaxat/glyphraft/issues/1) | Read and write bounded safetensors files in Blood | [BloodTorch #24](https://github.com/tribaxat/blood-torch/issues/24) |
| [GlyphRaft #2](https://github.com/tribaxat/glyphraft/issues/2) | Map external model configurations and tokenizer identities | [BloodTorch #25](https://github.com/tribaxat/blood-torch/issues/25), [GlyphRaft #1](https://github.com/tribaxat/glyphraft/issues/1) |
| [GlyphRaft #3](https://github.com/tribaxat/glyphraft/issues/3) | Import a tiny GPT-2 fixture and prove prediction parity | [BloodTorch #32](https://github.com/tribaxat/blood-torch/issues/32), [GlyphRaft #2](https://github.com/tribaxat/glyphraft/issues/2) |
| [GlyphRaft #4](https://github.com/tribaxat/glyphraft/issues/4) | Qualify one named Llama variant with a generated fixture | [GlyphRaft #3](https://github.com/tribaxat/glyphraft/issues/3) |
| [GlyphRaft #5](https://github.com/tribaxat/glyphraft/issues/5) | Qualify one named Qwen variant with a generated fixture | [GlyphRaft #3](https://github.com/tribaxat/glyphraft/issues/3) |
| [Hearthwit #1](https://github.com/tribaxat/hearthwit/issues/1) | Implement an INT8 inference reference with calibration and error bounds | [GlyphRaft #3](https://github.com/tribaxat/glyphraft/issues/3) |
| [Hearthwit #2](https://github.com/tribaxat/hearthwit/issues/2) | Add packed INT4 weights and compare them with INT8 and FP32 | [Hearthwit #1](https://github.com/tribaxat/hearthwit/issues/1) |
| [Hearthwit #3](https://github.com/tribaxat/hearthwit/issues/3) | Qualify licensed 1B–7B inference in resource-bounded stages | [Hearthwit #2](https://github.com/tribaxat/hearthwit/issues/2), [GlyphRaft #5](https://github.com/tribaxat/glyphraft/issues/5), [GlyphRaft #4](https://github.com/tribaxat/glyphraft/issues/4) |
| [Hearthwit #4](https://github.com/tribaxat/hearthwit/issues/4) | Expose offline model loading and interactive chat through the native CLI | [BloodTorch #15](https://github.com/tribaxat/blood-torch/issues/15), [Hearthwit #1](https://github.com/tribaxat/hearthwit/issues/1), [GlyphRaft #3](https://github.com/tribaxat/glyphraft/issues/3) |
| [Stowfinch #1](https://github.com/tribaxat/stowfinch/issues/1) | Specify a portable inference bundle and runtime ABI | [GlyphRaft #3](https://github.com/tribaxat/glyphraft/issues/3) |
| [Stowfinch #2](https://github.com/tribaxat/stowfinch/issues/2) | Export a checkpoint to a reproducible offline folder | [BloodTorch #41](https://github.com/tribaxat/blood-torch/issues/41), [Stowfinch #1](https://github.com/tribaxat/stowfinch/issues/1) |
| [Stowfinch #3](https://github.com/tribaxat/stowfinch/issues/3) | Ship a Windows x64 CPU application using the embedding API | [Stowfinch #2](https://github.com/tribaxat/stowfinch/issues/2) |
| [Stowfinch #4](https://github.com/tribaxat/stowfinch/issues/4) | Select optional CUDA inference with a predictable CPU fallback | [BloodTorch #15](https://github.com/tribaxat/blood-torch/issues/15), [Stowfinch #3](https://github.com/tribaxat/stowfinch/issues/3) |
| [Stowfinch #5](https://github.com/tribaxat/stowfinch/issues/5) | Verify safe model upgrades and rollback after interrupted deployment | [Stowfinch #3](https://github.com/tribaxat/stowfinch/issues/3), [Stowfinch #2](https://github.com/tribaxat/stowfinch/issues/2) |
| [QueueHelm #1](https://github.com/tribaxat/queuehelm/issues/1) | Provide an opt-in local inference service with bounded requests | [Stowfinch #3](https://github.com/tribaxat/stowfinch/issues/3) |
| [QueueHelm #2](https://github.com/tribaxat/queuehelm/issues/2) | Prototype a concurrent inference server with continuous batching | [BloodTorch #15](https://github.com/tribaxat/blood-torch/issues/15), [Stowfinch #4](https://github.com/tribaxat/stowfinch/issues/4), [QueueHelm #1](https://github.com/tribaxat/queuehelm/issues/1) |
