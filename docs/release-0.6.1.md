# BloodTorch v0.6.1 · GPU scoring during training

30 December 2026 · [Changelog](../CHANGELOG.md) · [Changes since v0.6.0](https://github.com/tribaxat/blood-torch/compare/v0.6.0...v0.6.1)

## Since v0.6.0

- **GPU scoring.** A CUDA worker `score` with `"cuda":true` evaluates whole batches of held-out windows in one GPU pass. Before, it replayed the single-token decoder for every token and reopened it after every update. The [scoring graph](decode.md) stays open while training and copies the current weights for each score.
- **Safer context changes.** The worker closes the scoring graph before a context change allocates the next trainer.
- **Comparison.** The [matched protocol](matched.md#worker-with-gpu-scoring) has a separately labelled worker mode that scores on the GPU.

The library API, the training code, checkpoint formats and worker requests are unchanged. Scoring still runs on the CPU unless a request asks for the GPU.

## Upgrading

Pin the [library dependency](library.md#install-from-github) to `v0.6.1` and commit the updated lockfile. Code written for v0.6.0 needs no change. From v0.5.0, follow the [v0.6.0 upgrade notes](release-0.6.0.md#upgrading) first.

Rebuild the CUDA worker. If you read the counters in the reply to a GPU `score`, their meaning changed:

| Field | v0.6.0 | v0.6.1 |
| --- | --- | --- |
| `replays` | Scored tokens | Batches of windows |
| `cache_bytes` | Decoder cache | 0, because scoring has no cache |
| `upload_bytes` | 12 per token, plus rotary tables when the decoder was opened | 8 per slot of each batch, used or not, plus rotary tables when the graph is opened |
| `download_bytes` | 8 per token | 4 per token |
| `device_copy_bytes` | Weights, only when the decoder was opened | Weights, on every score |

The scoring graph usually needs more device memory than the decoder did. If it does not fit, the worker scores on the CPU and the reply has no `"backend":"cuda"`. The worker keeps either the decoder or the scoring graph open, so alternating GPU scores with `prefill` or cached `generate` reopens a graph each time.

## Measurements

On one RTX 3090 the 8×320 model reached four bits per byte in a median 113 ms with GPU scoring, against 441 ms with the v0.6.0 GPU path and 1,034 ms with the default CPU scorer. One score of 128 targets took 1.81 ms, down from 65.93 ms. These are three seeds with a score after every four updates. Rarer scoring gains less.

PyTorch with CUDA Graphs took 379 ms in the same run, including its first-use costs and graph capture. Without them it would need about 169 ms by our estimate.

[Raw data, method and limits](../benchmarks/gpu-scoring-106/README.md)

GPU and CPU scores of the same weights agree within 0.0001 bits per byte in `verify/decode.ps1`. The CUDA checks ran locally on one RTX 3090, because CI has no GPU. [CI and external consumers](https://github.com/tribaxat/blood-torch/actions/runs/52750069140) passed on the evidence commit.

Source only. Windows x64 and Blood 0.0.25. CUDA 13 with cuBLAS is optional. No binary, model, data, Python, LibTorch or oneMKL runtime is bundled.
