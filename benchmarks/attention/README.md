# FP32 attention on one RTX 3090

At 4,096 positions in a single row, a 1×32 model used **84 MiB of sampled additional GPU memory with tiles and 204 MiB with the square graph**. Tiling reduced throughput by 52% in this test. The development worker selects the square graph at 128, 256 and 512, where forcing tiles also cost throughput.

These are [development measurements](manifest.json) at `a0cb798` from 28 December 2026. Both paths used FP32, vocabulary 257, auxiliary memory off, seed 42, learning rate 0.003 and identical initial weights and synthetic inputs within each pair. The machine had a Ryzen 7 5700X, a GeForce RTX 3090 with 24 GiB, driver 621.14, Blood 0.0.25 and CUDA 13. The local cuBLAS DLL had SHA-256 `91200C2FF57B8477E94254A4501030D75E1BB35A2DE3A476E7AB66DF897CB046`.

## Matched runs

Rates are median targets per second. Each peak is the sampled increase in device memory in MiB. Each row compares two fresh processes. [All 48 windows](windows.csv) include timing, memory samples in bytes, SHA-256 hashes, first-update errors against CPU and held-out loss in nats per target.

| Model | Rows × context | Square rate | Tiled rate | Change | Square peak | Tiled peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1×32 | 1 × 128 | 521,417 | 516,046 | −1.0% | 12 | 12 |
| 1×32 | 1 × 256 | 1,005,045 | 852,807 | −15.1% | 48 | 48 |
| 1×32 | 1 × 512 | 1,727,483 | 1,223,695 | −29.2% | 52 | 50 |
| 1×32 | 1 × 1,024 | 2,637,646 | 1,498,928 | −43.2% | 62 | 54 |
| 1×32 | 1 × 2,048 | 3,320,955 | 1,646,494 | −50.4% | 92 | 62 |
| 1×32 | 1 × 4,096 | 2,840,903 | 1,363,173 | −52.0% | 204 | 84 |
| 2×64 | 3 × 544 | 1,439,852 | 828,101 | −42.5% | 110 | 86 |
| 2×64 | 16 × 128 | 2,580,515 | 2,457,271 | −4.8% | 100 | 96 |

The [comparison script](../../verify/attention-benchmark.ps1) alternates mode order by shape. Each process ran five warmups followed by three windows of 20 updates. Time covers the precomputed packet upload, training graph, synchronization and scalar loss download. Setup, fixture export, CPU checks, validation and the causal probe are outside the timer. After 65 updates the first complete validation window at 4,096 scored 2.3975832 nats per target on square and 2.397582 on tiled. This is a fixed-update comparison on one host. Each context uses its own validation length. Throughput and memory for larger models and vocabularies remain unmeasured here.

The baseline free-memory reading follows primary context creation. The smallest free-memory reading after graph preparation, the first update and the final timed update determines the reported increase. This samples device-wide usage, including changes from desktop activity. It can miss transients. At 4,096 the explicit CUDA arena fell from 167,142,144 to 37,118,720 bytes. The score and derivative buffers inside it fell from 134,217,728 to 4,194,304 bytes.

## Correctness and reproduction

For the 4,096-position tiled run the CPU and CUDA first losses were 5.545327 and 5.5453105. Maximum absolute differences were 2.8014183e−6 for gradients and 8.529518e−6 for updated weights. Every process passed the existing CPU comparison limits in the manifest. Replacing the latter half of row one changed suffix losses in all cases. The unchanged prefix and the other rows had zero loss difference.

[Worker results](workers.csv) cover a separate single-document test on both backends. Both reported one scoring window and one training row at each length. [Direct checks](checks.txt) also cover a ragged final tile with three rows and two heads, all five legacy shapes and the CUDA library example. These checks preceded the benchmark fixture export change.

Run the [build and verification commands](../../docs/attention.md#checks) from the repository root. For the direct checks use `./gpu/run.ps1 check-batch 1x32 1 4096`, `./gpu/run.ps1 check-batch small 3 544`, `./gpu/run.ps1 check SIZE` for each preset, `./gpu/run.ps1 check small 768 256`, `./gpu/run.ps1 check small 1024 512` and `./gpu/library.ps1 -Run`. Keep timing runs separate from other training.
