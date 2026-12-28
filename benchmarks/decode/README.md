# Cached decode measurements

[Parity and hardware](parity.json) · [Six timing windows](windows.csv) · [API and limits](../../docs/decode.md)

On 28 December 2026, revision 1133817 used Blood 0.0.25, a Ryzen 7 5700X and RTX 3090 driver 621.14. The FP32 small byte model used seed 42, a single 128-token row and no memory head. Run `./build.ps1`, `./runtime/build.ps1 -Gpu` and `pwsh -NoProfile -File verify/decode.ps1 -Measure` on a quiet host.

Three independent workers each ran a cold prefill and a warm prefill with a fresh prompt. The prompt `The kite` has eight bytes plus a leading marker. Cold includes lazy inference graph creation and weight copy after opening the worker. Warm reuses that graph but rebuilds every prompt position. Each subsequent window feeds the predicted ID back for 32 successive decode requests. Timing includes JSON generation, pipe round trips, synchronization and parsing. There is no training in these timing windows.

| Median | Time to first token | Decode tokens/s | Prefill upload / download | Device weight copy |
| --- | ---: | ---: | ---: | ---: |
| Cold | 10.9961 ms | 2,570 | 32,876 / 8 bytes | 466,176 bytes |
| Warm | 1.2725 ms | 2,909 | 108 / 8 bytes | 0 |

The cache stores 131,072 bytes in a 642,560-byte inference arena separate from the trainer. Every 32-token window transferred 384 bytes up and 256 down. Counts describe explicit CUDA payloads, excluding driver traffic and JSON. Prefill currently processes tokens sequentially.

The [test](../../verify/decode.ps1) compared all 257 logits at 20 positions across five prompts after an update, including lengths just below, at and above capacity. Largest absolute difference from uncached CPU inference was 2.5e-7 (limit 0.0001). Greedy output matched. Across 181 held-out targets the CPU scored 7.4522912154 bits/byte and CUDA 7.4522910549. Restore reproduced the original logits. Reset, adapter clearing, context changes and training rejected use of stale prefixes. Memory heads and an exhausted cache budget used CPU fallback. During development an out-of-range PTX sentinel failed module loading. An explicit negative infinity bit pattern fixed it.
