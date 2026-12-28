# Training memory measurements

28 December 2026 · [Source ce465a8](https://github.com/tribaxat/blood-torch/tree/ce465a83d24b67f441b3ce3508acbb63049e9767) · [Manifest](manifest.json) · [Raw readings](observed.csv) · [All 16 plans](plans.jsonl) · [Field definitions and limits](../../docs/memory.md)

On Windows 11 with Blood 0.0.25, a Ryzen 7 5700X and RTX 3090 driver 621.14, each fresh worker trained two FP32 updates with seed 42, 16×128 targets, four CPU groups and AdamW at 0.002. No other training ran during sampling. An untracked planning document was present. The code and scripts matched the recorded revision.

| Model | Backend | Estimated host tensor bytes | Peak process working set, bytes | Graph arena, bytes | Sampled GPU increase, bytes |
| --- | --- | ---: | ---: | ---: | ---: |
| small | CPU | 37,431,296 | 36,450,304 | — | — |
| 3×96 | CPU | 76,707,840 | 73,506,816 | — | — |
| small | CUDA | 1,488,728 | 440,532,992 | 58,562,304 | 338,690,048 |
| 3×96 | CUDA | 4,414,808 | 444,444,672 | 126,426,880 | 407,896,064 |

The host column uses Windows PeakWorkingSet64 through step 2. CPU estimates assume overlapping caches and gradients. Actual buffer lifetimes can reduce simultaneous residency. CUDA host estimates count model, moments and staging only. Loading CUDA, cuBLAS and the generated graph brings additional pages into the process. The graph arena is the exact aligned tensor allocation checked against the graph builder. The last column is the largest whole-device memory.used reading after initialization or either update, minus the prelaunch reading of 2,334 MiB. Sampling used nvidia-smi at MiB resolution. It includes device context and library allocations and can miss temporary peaks or include desktop activity. No per-process VRAM peak is claimed.

A one-byte host limit on CPU or device limit on CUDA refused a proposed change to context 256. All four sessions rejected context zero too, then completed step 2 at the original 16 rows. The harness also checks a startup refusal and four invalid plans including an out-of-range index.

## Size ladder projections

These are dry runs using four CPU groups, 16×128, vocabulary 257 and no teacher. Neither training nor available memory at these sizes was verified in this experiment.

| Layers × width | Parameters | CPU estimated bytes | CUDA arena bytes |
| --- | ---: | ---: | ---: |
| 8×320 | 9,946,560 | 792,492,032 | 1,180,532,480 |
| 10×512 | 31,656,448 | 1,938,128,896 | 2,540,815,104 |
| 12×672 | 65,306,976 | 3,523,537,920 | 4,242,094,848 |
| 16×800 | 123,253,600 | 6,174,813,184 | 7,035,706,112 |

The JSON lines also vary context through 4,096, vocabulary through 32,768 and include a memory and teacher plan. To repeat, use a quiet host with the [build prerequisites](../../README.md#quick-start) and [CUDA setup](../../GPU.md#gpu-setup).

```powershell
./build.ps1
./runtime/build.ps1
./runtime/build.ps1 -Gpu
pwsh -NoProfile -File verify/memory.ps1 -Gpu
```

CPU CI omits both `-Gpu` calls and runs `./verify/memory.ps1` after the CPU builds. The worker reports are correctness and accounting checks. Timings belong to the [separate baseline](../v0.3.1/README.md).
