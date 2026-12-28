# BloodTorch 0.4.0 candidate review

**Proposed scope** — one Windows x64 CPU or one CUDA device, configurable rotary GPTs, bounded recovery and FP32 reference training. Source-only distribution under the [MIT license](../LICENSE). No binaries, weights, training corpus, toolchain or third-party runtime ships with the source archive. Blood 0.0.25, LLVM-MinGW, Visual Studio Build Tools, the Windows SDK and optional CUDA libraries are separate prerequisites under their own licenses. PyTorch and native LibTorch are optional comparison tools.

## Tested combinations

| Path | Evidence | Boundary |
| --- | --- | --- |
| CPU and CUDA FP32 | [Reference trials](../benchmarks/v0.3.1/README.md), [variable batches](../benchmarks/batches/README.md) | Three original byte presets and explicit dimensions. The default is 16×128. |
| Training memory | [Planner and observations](../benchmarks/memory/README.md) | Tensor estimates exclude driver and application overhead. |
| Checkpointing | [Schema, restart and interruption](snapshots.md) | Preserve the previous verified file. Use NTFS or another hard-link-capable volume for staged worker saves. |
| Effective batches | [Accumulation](../benchmarks/accumulation/README.md) | Host-provided windows, binary target masks and a completed-step checkpoint boundary. |
| Streaming | [Bounded host and three passes](../benchmarks/stream/README.md) | UTF-8 shards, fixed byte tokenizer and separate cursor. No streamed BPE fitting. |
| New single-GPU model | [Two 9,946,560-parameter runs](../benchmarks/pilot/README.md) | Four 128-token rows, FP32. Exact CPU restart and bounded GPU replay. |
| Larger model sizes | [31.66M, 65.31M, 123.25M](../benchmarks/ladder/README.md) | 32 updates per model, FP32, four rows at context 128. |
| Wider BPE | [Through 32,768 IDs](../benchmarks/vocabulary/README.md) | 1×32 GPT with one 128-token row. Per-logits-array limit 1 GiB. |
| Long context | [Through 4,096 tokens](../benchmarks/attention/README.md) | 1×32 model with byte vocabulary. Auxiliary memory supports 128, 256 and 512 only. Tiling traded throughput for memory. |
| Experimental precision | [BF16 and FP16 projection inputs](../benchmarks/precision/README.md) | FP32 storage and optimizer. The two measured mixed paths were slower than FP32. |
| Experimental cached inference | [Greedy and score parity](../benchmarks/decode/README.md) | Plain rotary models, at most 1,024 IDs. CPU fallback for unsupported features. |
| Time to quality | [Matched PyTorch measurements](../benchmarks/matched/README.md) | Small and 8×320, three seeds. The proposed 3–5M worker targets/s was not reached. [Older standalone numbers](../GPU.md) have different timing boundaries. |

The tests varied features separately. Simultaneous maxima, multi-GPU execution and general autograd are outside this candidate. Live GPU checks used one RTX 3090. No second physical GPU or non-Windows platform is qualified.

## Migration from v0.3.1

Existing byte presets, default batches and legacy readers remain. Keep the Scheduler grant. For the candidate, resolve the exact commit recorded in the [verification issue](https://github.com/tribaxat/blood-torch/issues/18). From a fresh Blood project with the [one-step example](../examples/one-step/main.blood), run the following with that SHA in `$revision`.

```powershell
blood pkg add github:tribaxat/blood-torch --rev $revision --name bloodtorch --caps Scheduler
blood check
blood build demo.main --release -o demo.exe
./demo.exe
```

Commit the resolved lockfile. Use [explicit versioned saves](snapshots.md) for new geometries and keep a legacy copy for v0.3.1. A version 3 file requires the new reader. Preserve the same worker count, row count, context, dataset identity, external scheduling and precision settings for continuation. Check for error replies including recoverable budget refusals and skipped nonfinite mixed updates. Keep the existing default FP32 path if changing precision is unnecessary.

## Reproducing the candidate

Use a fresh checkout and follow the [Windows setup](../README.md#quick-start). The following commands verify the tracked archive, a fresh package consumer and optional GPU support. Run the last command only on a supported CUDA host. The archive test starts from a git archive in a new directory, copies only the bootstrapped tools and limits the executable search path to Windows system tools before building. A separate Windows CI step checks the pushed revision outside the workspace. The immutable SHA, check links, measured limits and final artifact audit belong in issue #18.

```powershell
./verify/candidate.ps1
./verify/consumer.ps1 -Revision (git rev-parse HEAD)
./verify/candidate.ps1 -Gpu
```

## Proposed release notes and tag checks

The [changelog](../CHANGELOG.md) lists the proposed changes. Resolve all blocking checks before tagging the documented merge on main. Verify that the target tag is unused and that the final commit matches the tested main SHA. Follow the repository signing policy. Verify the tag's peeled target with `git ls-remote`, check the tag-triggered Windows workflow and repeat the external installation using the tag plus `--caps Scheduler`. Confirm the lockfile resolves to the same commit, then compile and run the example. Preserve immutable tags. Publication of a GitHub release or package requires separate approval.
