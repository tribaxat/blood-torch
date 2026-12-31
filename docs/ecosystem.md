# BloodTorch ecosystem

BloodTorch owns the public tensor and autograd APIs, neural network modules, optimizers, training, checkpoints and device backends. The [working v0.4.0 implementation](https://github.com/tribaxat/blood-torch/tree/v0.4.0) remains available here. GlyphRaft is the one active companion repository. FuseKiln, Hearthwit, Stowfinch and QueueHelm were archived on 31 December 2026 with plans and issue queues only. Other Blood projects already run, serve and package language models, and BloodTorch concentrates on the training that the game Um Blood uses. Archived repositories and their issues stay readable. Existing applications need no new dependencies.

## Where to work

For the [multimodal roadmap](road-to-v1.md), BloodTorch owns paired tensor semantics, differentiable vision layers, training, versioned snapshots and a native reference consumer. Application code owns media import, consent and resource policy. The planned native export must work independently of optional format converters.

| Project | Scope | Roadmap |
| --- | --- | --- |
| [GlyphRaft](https://github.com/tribaxat/glyphraft) | Import outside models such as GPT-2 into BloodTorch, and export BloodTorch's own models to Hugging Face and GGUF files. | [Work queue](https://github.com/tribaxat/glyphraft/blob/main/ROADMAP.md) |

Archived on 31 December 2026:

| Project | Planned scope |
| --- | --- |
| [FuseKiln](https://github.com/tribaxat/fusekiln) | Compile tensor graphs into reusable execution plans for BloodTorch. |
| [Hearthwit](https://github.com/tribaxat/hearthwit) | Run language models locally with CPU and CUDA inference, quantization and offline chat. |
| [Stowfinch](https://github.com/tribaxat/stowfinch) | Package trained models as reproducible offline applications with upgrade and rollback support. |
| [QueueHelm](https://github.com/tribaxat/queuehelm) | Serve language models with request isolation, streaming, continuous batching and bounded KV caches. |

## Integration order

1. Start with [BloodTorch #24](https://github.com/tribaxat/blood-torch/issues/24) for tensor storage and ownership. The v0.5 API is complete with [BloodTorch #35](https://github.com/tribaxat/blood-torch/issues/35). Eager CPU use stays independent of any compiler.
2. GlyphRaft validates external model files and tokenizer identities, so a model can start from GPT-2. It is to [export BloodTorch's own models](https://github.com/tribaxat/glyphraft/issues/6) to Hugging Face and GGUF files, so that other runtimes such as llama.cpp can run them. BloodTorch keeps LoRA and QLoRA training and the [model compatibility review](https://github.com/tribaxat/blood-torch/issues/46).
3. The [offline deployment review](https://github.com/tribaxat/blood-torch/issues/53) stays in BloodTorch.
4. BloodTorch coordinates [hardware support](https://github.com/tribaxat/blood-torch/issues/22), including [GPU training through Vulkan](https://github.com/tribaxat/blood-torch/issues/107), [distributed training](https://github.com/tribaxat/blood-torch/issues/23) and the [v1.0 acceptance review](https://github.com/tribaxat/blood-torch/issues/79).

## Tracking changes

Use the [master roadmap](https://github.com/tribaxat/blood-torch/issues/2) for milestones. Implementation issues live in the repository that owns the change. Cross-repository blockers describe work order, not mandatory runtime dependencies. Pin tested revisions when integrating projects, and link both sides of an interface change.

## Transferred issues

The issues below were moved out of BloodTorch. Those of the archived repositories are read-only. GlyphRaft #4 and #5 were closed as not planned, because other Blood projects already run Llama and Qwen models.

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
