# Host-fed stream checks

28 December 2026 · [Recipe](../../verify/stream.ps1) · [Input hashes](manifest.json) · [Cursor contract](../../docs/stream.md) · [CPU metadata](cpu-run.json) · [CUDA metadata](cuda-run.json)

The fixture contains four training documents and one validation document. It includes UTF-8 crossing a 128-position boundary, full rows and masked tails. Over three shuffled epochs, all 30 windows matched the worker's in-memory tokenizer. Restarting at step 2 reproduced subsequent draws, CPU losses and the entire final CPU snapshot. The largest CUDA loss difference was 0.0000024 nats per target. CUDA snapshot bytes differed. Negative tests cover outstanding requests, incorrect model pairing, changed or missing files, unexpected tokenizer, changed seed, invalid UTF-8 and overlapping splits.

## Throughput

[CPU windows](cpu-windows.csv) · [CUDA windows](cuda-windows.csv). Blood 0.0.25, Ryzen 7 5700X, RTX 3090 driver 621.14, FP32, 1×32 model, four groups, 4×128 capacity. Medians of three independent processes per mode, 30 updates and 11,415 valid targets each. Both modes include JSON serialization, updates and synchronous replies. Resident mode reuses prebuilt packets. Streaming includes shard reads after the initial preflight, hashing, window construction and acknowledgements. Startup, initial manifest verification and final scoring are excluded. There is no warmup. Local filesystem caches may be warm.

| Device | Resident targets/s | Streamed targets/s | Held-out bits/byte |
| --- | ---: | ---: | ---: |
| CPU | 77,840 | 70,901 | 5.91486 |
| CUDA | 273,334 | 193,745 | 5.91486 |

## Large reader test

The [larger manifest](large-manifest.json) describes 33 generated documents totaling 135,432,089 original bytes. Each [pass](large.csv) visited 135,432,122 targets with 128 rows of 512 positions and one outstanding packet. The host process high-water working set was 353,480,704 bytes in each of three passes, including PowerShell, GC and fixture generation. The fixed 4 MiB shard limit bounds the resident document, independently of total corpus size. This portion exercised reading and batching only.

At c433d13 build the CPU and CUDA workers, then run these on a quiet machine. Both commands generate external synthetic data under a new ignored folder. The source was clean except for an unrelated untracked planning document.

```powershell
pwsh -NoProfile -File verify/stream.ps1 -Measure -Large
pwsh -NoProfile -File verify/stream.ps1 -Gpu -Measure
```
