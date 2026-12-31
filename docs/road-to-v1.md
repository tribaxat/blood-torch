# BloodTorch roadmap to v1.0

The [master tracker](https://github.com/tribaxat/blood-torch/issues/2) and [milestones](https://github.com/tribaxat/blood-torch/milestones) carry live status. This plan describes proposed work. The release numbers below are sequencing targets, with no promised dates.

**Before v1.0, train a vision-language model from scratch on one GPU, recover it after interruption and reproduce its answers on an independent CPU host.** Keep text-only training, inference and the small CPU examples usable throughout.

## Baseline and release sequence

The [completed text ladder](../benchmarks/ladder/README.md) in [#16](https://github.com/tribaxat/blood-torch/issues/16) reached 123,253,600 parameters for 32 updates with a 257-token vocabulary. That is evidence of short text training and replay. The new qualification requires visual input, paired learning and independent deployment. Keep the current [configuration limits](configuration.md) and [snapshot limits](snapshots.md) visible when selecting a shape.

| Milestone | Work to complete | Evidence required |
|---|---|---|
| v0.6.x · [#20](https://github.com/tribaxat/blood-torch/issues/20) | Resolve the remaining adapter and interoperability work in [#41](https://github.com/tribaxat/blood-torch/issues/41), [#44](https://github.com/tribaxat/blood-torch/issues/44) and [#46](https://github.com/tribaxat/blood-torch/issues/46). | Record compatibility by family and operation. Existing releases keep their historical scope. |
| v0.7.0 · [#21](https://github.com/tribaxat/blood-torch/issues/21) | Native deployment with a clean offline Windows consumer in [#53](https://github.com/tribaxat/blood-torch/issues/53). | Recover the tokenizer and predictions on CPU, test optional CUDA and rollback. |
| [v0.7.5](https://github.com/tribaxat/blood-torch/milestone/8) · [#115](https://github.com/tribaxat/blood-torch/issues/115) | Pair image tensors with text and train a small model end to end. | CPU gradients, grounded answers, saved state and exact restart fixtures. |
| v0.8.0 · [#22](https://github.com/tribaxat/blood-torch/issues/22) | Add a single-device multimodal ladder alongside backend portability, including [#107](https://github.com/tribaxat/blood-torch/issues/107). | CPU/CUDA conformance, bounded streams, measured costs, native export and a 125M-class demonstration. Qualify other backends independently. |
| v0.9.0 · [#23](https://github.com/tribaxat/blood-torch/issues/23) | Extend the distributed recovery protocol to paired examples. | Keep image, prompt, target mask and cursor together on each rank. Verify single-device equivalence and recover a lost rank. |
| v1.0.0 · [#2](https://github.com/tribaxat/blood-torch/issues/2) | Freeze the tested interfaces and reproduce deployment. | Independent review under [#79](https://github.com/tribaxat/blood-torch/issues/79), including the gates below. |

### Ownership and blockers

BloodTorch owns the tensor and training APIs, worker semantics, checkpoints and native reference consumers. Applications own codecs, dataset selection, consent, scheduling and user interfaces. Read the [ecosystem boundaries](ecosystem.md) before proposing a dependency. GlyphRaft owns optional external conversions. Native multimodal inference must work without them.

The original [#21](https://github.com/tribaxat/blood-torch/issues/21) and [#53](https://github.com/tribaxat/blood-torch/issues/53) plans refer to archived Stowfinch and QueueHelm work. [#46](https://github.com/tribaxat/blood-torch/issues/46) also lists an archived Hearthwit dependency. Preserve those records. Review the smallest local manifest, loader, offline consumer and compatibility evidence in the active trackers. Do not assume an archived issue delivered a runtime. Explicitly resolve any outstanding ownership or scope decision before signing off those gates.

## v0.7.5 · Paired training

| Issue | Deliverable | Depends on |
|---|---|---|
| [#116](https://github.com/tribaxat/blood-torch/issues/116) | Normalized RGB tensors, deterministic public fixtures, paired text, split identities and target masks. | [#24](https://github.com/tribaxat/blood-torch/issues/24) |
| [#117](https://github.com/tribaxat/blood-torch/issues/117) | Patch extraction, learned projection and two-dimensional positions with gradient tests. | [#116](https://github.com/tribaxat/blood-torch/issues/116) |
| [#118](https://github.com/tribaxat/blood-torch/issues/118) | Reusable vision encoder with non-causal attention inside each image and padding isolation. | [#117](https://github.com/tribaxat/blood-torch/issues/117) |
| [#119](https://github.com/tribaxat/blood-torch/issues/119) | Continuous visual prefixes, causal text positions and token-only parity. | [#118](https://github.com/tribaxat/blood-torch/issues/118) |
| [#120](https://github.com/tribaxat/blood-torch/issues/120) | Joint optimization, held-out answer generation and image ablations. | [#119](https://github.com/tribaxat/blood-torch/issues/119) |
| [#121](https://github.com/tribaxat/blood-torch/issues/121) | Versioned session, inference and resume contracts with compatibility fixtures. | [#119](https://github.com/tribaxat/blood-torch/issues/119), [#7](https://github.com/tribaxat/blood-torch/issues/7) |

Start with 64 × 64 RGB images, 64 patches of 8 × 8 pixels and 192 values per patch. Train the projection and encoder, then condition the decoder on those vectors and the question. Mask non-answer positions in the loss. Gradients must reach the image projection, encoder and language blocks. Compare the next update after a fresh-process restart with the uninterrupted control.

The host supplies real pixels and text. The model must never receive scene labels, filenames, answer keys or generated descriptions in place of the image. Test the same prompt on different scenes and several prompts on the same scene. Audio, video and image synthesis remain outside this milestone.

## v0.8 · Scale and deploy

| Issue | Deliverable | Depends on |
|---|---|---|
| [#122](https://github.com/tribaxat/blood-torch/issues/122) | CPU reference versus CUDA forward, backward, optimizer and replay. | [#120](https://github.com/tribaxat/blood-torch/issues/120), [#121](https://github.com/tribaxat/blood-torch/issues/121), [#55](https://github.com/tribaxat/blood-torch/issues/55) |
| [#123](https://github.com/tribaxat/blood-torch/issues/123) | Stream paired shards, deterministic shuffle, refusal on changed sources and committed cursors. | [#116](https://github.com/tribaxat/blood-torch/issues/116), [#121](https://github.com/tribaxat/blood-torch/issues/121), [#10](https://github.com/tribaxat/blood-torch/issues/10) |
| [#124](https://github.com/tribaxat/blood-torch/issues/124) | Plan memory, precision, effective batch and disk budgets including recovery. | [#121](https://github.com/tribaxat/blood-torch/issues/121), [#11](https://github.com/tribaxat/blood-torch/issues/11), [#12](https://github.com/tribaxat/blood-torch/issues/12), [#13](https://github.com/tribaxat/blood-torch/issues/13) |
| [#125](https://github.com/tribaxat/blood-torch/issues/125) | Independent native inference from an offline image-and-text export. | [#120](https://github.com/tribaxat/blood-torch/issues/120), [#121](https://github.com/tribaxat/blood-torch/issues/121) |
| [#126](https://github.com/tribaxat/blood-torch/issues/126) | Run and publish the single-GPU multimodal ladder. | [#122](https://github.com/tribaxat/blood-torch/issues/122), [#123](https://github.com/tribaxat/blood-torch/issues/123), [#124](https://github.com/tribaxat/blood-torch/issues/124), [#125](https://github.com/tribaxat/blood-torch/issues/125), [#16](https://github.com/tribaxat/blood-torch/issues/16) |

Progress from a 1–2M reference through 10M, 32M and 64M to **120–130 million unique trainable parameters**. Count the visual encoder, projection and decoder once, including shared weights only once. Report the exact count. Frozen backbones, optimizer state and external indexes do not count. Choose supported shapes within actual limits. The earlier text ladder already needed about 1.48 GB for its largest resume file. Explicitly budget snapshots and free disk space.

Before collecting results, register the data identities, unseen scene families, seeds, workload, quality thresholds, tolerances, stopping rules and compute allowance. On at least three seeds, require better held-out answers than matched text-only, absent-image and shuffled-image controls, plus at least 95% of prior skill performance on every earlier form. Report counts, denominators and all failed attempts. Use practice data alone for selection.

At the final size, require sustained training beyond a smoke update, measured learning, interruption and recovery, a matching next update and independent image-conditioned inference. Publish host peaks, sampled whole-card use and cadence, disk use, elapsed time, update throughput and actual device. Cover memory pressure, nonfinite values, partial files, corrupt metadata and missing inputs. Routine CPU CI uses small fixtures. Large-device evidence is a separate pre-v1.0 requirement.

## v0.9 and v1.0 · Acceptance

- Retain the backend contract and hardware matrix in [#54](https://github.com/tribaxat/blood-torch/issues/54), [#55](https://github.com/tribaxat/blood-torch/issues/55) and [#62](https://github.com/tribaxat/blood-torch/issues/62). Report support for paired operations separately. Never infer Vulkan training support from an individual kernel.
- Extend [#63](https://github.com/tribaxat/blood-torch/issues/63) through [#71](https://github.com/tribaxat/blood-torch/issues/71) with paired sharding, reduction by valid targets, recovery and single-device fallback without making distributed execution mandatory.
- Include the new model family in the API policy [#72](https://github.com/tribaxat/blood-torch/issues/72), compatibility fixtures [#73](https://github.com/tribaxat/blood-torch/issues/73), clean deployment [#74](https://github.com/tribaxat/blood-torch/issues/74), hardware review [#76](https://github.com/tribaxat/blood-torch/issues/76), licensing [#77](https://github.com/tribaxat/blood-torch/issues/77) and guide [#78](https://github.com/tribaxat/blood-torch/issues/78). Keep the independent classifier in [#75](https://github.com/tribaxat/blood-torch/issues/75).
- In [#79](https://github.com/tribaxat/blood-torch/issues/79) reconcile every claim with a tested revision, clean consumer, reproducible commands and limitations. Keep feature approval, tagging and publication separate.

The implementation issues name proposed verification scripts. Existing [verification guidance](../verify/AGENTS.md) and [test coverage](test-coverage.md) describe what can run today. New public interfaces, formats and dependency changes still require separate review.
