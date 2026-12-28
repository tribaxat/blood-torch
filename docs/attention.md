# Long-context rotary attention

The development worker accepts whole sequences at multiples of 32 from 128 through 4,096. A single row of length 4,096 has 4,096 next-token targets. It uses one rotary index range and a single causal mask. Each new row starts at position zero. A query sees itself and all earlier positions within the row, including across tile boundaries. The first query therefore returns its own value.

## Implementation

* CUDA retains the [square graph](../gpu/attention_gpu.blood) at 128, 256 and 512. All other supported lengths use [query tiles](../gpu/tiled.blood) of at most 128 rows. A 544-position sequence ends with 32 queries attending to a prefix of 544 keys. The score reduction ignores future positions when computing the maximum and assigns them zero probability. Forward and backward reuse the existing 32-channel RoPE packing and its transpose.
* Backward recomputes masked probabilities. It writes disjoint query gradients and accumulates key and value gradients over increasing prefixes, clearing those accumulators on every replay. For B rows, H heads and T positions the two shared FP32 tiles need 2 × B × H × T × 128 floats. The square path keeps 2 × layers × B × H × T² floats. A frozen teacher needs just the forward half. The [planner](memory.md) includes both paths and checks the actual graph allocation.
* [CPU](../attention.blood) keeps the full probability matrix through 512. Beyond 512 it retains the final probability vector per head for inspection and recomputes earlier rows for backward. That uses H × T floats per layer plus T temporary floats per active CPU group. Partial evaluation windows, including lengths that are not multiples of 32, use their actual length. Scoring still runs on CPU after CUDA updates.

Auxiliary recall (`memory`) has separate square attention and supports only 128, 256 and 512. Frozen absolute-position models remain CPU-only at 128. A batch over 65,536 targets is rejected. A supported context alone provides no guarantee of fit for a chosen width, vocabulary and layer count. Check the [configuration](configuration.md) and memory plan first.

See the [RTX 3090 measurements](../benchmarks/attention/README.md) for a matched memory and throughput comparison.

## Checks

Build the CLI and CPU worker first. The CUDA checks also require a CUDA worker and standalone GPU trainer. Run the timing comparison without competing jobs.

```powershell
./build.ps1
./runtime/build.ps1
./verify/attention.ps1
# CUDA
./gpu/build.ps1
./runtime/build.ps1 -Gpu
./verify/attention.ps1 -Gpu
./gpu/run.ps1 check-batch small 3 544
./verify/attention-benchmark.ps1
```

The worker check uses a synthetic byte document of T−1 bytes. A leading document marker gives T inputs, with a final marker as the last label. The script compares the pre-update score of exactly one window against a training packet with those same targets. It also checks rejected context changes, improvement after the update, teacher replay and inspection. The standalone `attention SIZE ROWS CONTEXT square|tiled [NEW.bin]` command forces either CUDA path solely for comparisons. The optional file contains the initial encoded model, 65 packed FP32 training packets and the held-out T+1 IDs as FP32. The comparison script checks paired SHA-256 hashes before accepting results.
