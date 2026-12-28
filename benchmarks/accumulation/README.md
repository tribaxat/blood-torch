# Effective-batch measurements

28 December 2026 · [Manifest](manifest.json) · [24 process windows](trials.csv) · [CPU parity](cpu.csv) · [CUDA parity](cuda.csv) · [Protocol](../../docs/accumulation.md)

## Throughput and storage

Each process used the small GPT, seed 42, FP32, the same explicit 2,064 IDs (16 rows of 129), 2,048 effective targets per update and fixed AdamW rate 0.002. The caller sent the same packet contents for 30 updates. SHA-256 covers the comma-separated decimal IDs and the held-out UTF-8 text separately. This fixture stresses the wire protocol. It has different inputs from the [v0.3.1 baseline](../v0.3.1/README.md).

Medians of three process windows per case on a Ryzen 7 5700X with eight groups and an RTX 3090, driver 621.14. The timer covers every JSON request and reply for updates 6–30. It excludes startup, parsing replies, memory probes, evaluation and shutdown. Useful targets/s divides 51,200 by the measured seconds. The CUDA delta is a whole-device nvidia-smi sample after timing minus the prelaunch sample. Driver overhead and desktop activity can affect it. The host peaks are Windows process working sets through training. The arena is the exact aligned graph allocation.

| Mode | Packets/update | CPU targets/s | CPU peak bytes | CUDA targets/s | CUDA arena bytes | GPU delta MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Before (#8) | 1 | 65,150 | 39,530,496 | 1,685,120 | 58,562,304 | 323 |
| Disabled | 1 | 65,068 | 39,424,000 | 1,758,894 | 58,562,304 | 323 |
| Enabled, 16 rows | 2 | 63,462 | 39,940,096 | 1,682,174 | 59,036,672 | 325 |
| Enabled, 8 + 8 | 3 | 59,190 | 25,600,000 | 1,198,639 | 30,700,544 | 297 |

With accumulation off, CPU throughput was 0.13% lower and GPU throughput 4.38% higher than before. The windows overlap. Three short trials cannot isolate small overhead from timing variation. Splitting the batch reduced storage and throughput. All median held-out scores were about 8.54 bits per byte on a sentence unrelated to the repeated training packet. No quality or speed gain is inferred.

## Numerical checks

The separate 1×32 tests use four rows, context 128, two CPU groups, two updates, seed 42, rate 0.002 and EMA fraction 0.25. Equal means 2+2 and uneven means 1+3. The boolean suffix identifies a mask that drops the last row and every fifth target among the other rows, leaving 307 useful targets versus 512 unmasked. Compare each to the corresponding full batch. The workspace columns in both parity CSVs are CUDA plans. All norms exceeded one, exercising clipping. Maxima across the eight split comparisons were 4.06e-6 or less for absolute loss error, 5.01e-7 for norm, 7.23e-7 for any updated weight or average, and 1.31e-8 for either optimizer moment. The unmasked full update also matched the ordinary path within the test tolerances.

## Repeat

Use separate checkouts with the [build prerequisites](../../README.md#quick-start) and [CUDA setup](../../GPU.md#gpu-setup). Build both workers with `./runtime/build.ps1` and `./runtime/build.ps1 -Gpu` at 2e19f97 and 08d7fb7. From the latter on a quiet host, point BeforeBin at the former's runs directory.

```powershell
./verify/accumulation.ps1
./verify/accumulation.ps1 -Gpu
./verify/accumulation-benchmark.ps1 -BeforeBin ../before/runs -Gpu
```

The recorded checkout had an untracked planning document. The measured code was clean. Keep generated executable hashes and all windows from a repeat.
