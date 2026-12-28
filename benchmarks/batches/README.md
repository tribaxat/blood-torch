# Variable training batches

[Raw first-update comparisons](parity.log) · [Worker integration test](../../verify/batches.ps1)

28 December 2026, RTX 3090 driver 621.14, Ryzen 7 5700X, Blood 0.0.25 release builds. Each FP32 check used the same seed-42 initialization and the same inputs within its CPU/CUDA pair. Byte checks used generated stories. Memory checks used cyclic input and shifted target IDs. Workspace is the aligned allocation, excluding driver overhead. Compare losses only within each row.

| Model | Rows × context | Targets | CUDA bytes | CPU loss | CUDA loss | Max gradient error | Max weight error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1×32 | 1×128 | 128 | 1,486,080 | 5.5460887 | 5.546089 | 2.38e-7 | 7.45e-7 |
| small | 3×128 | 384 | 12,522,752 | 5.565261 | 5.565258 | 2.98e-7 | 2.24e-5 |
| small + memory, V=768 | 3×256 | 768 | 32,273,152 | 6.659444 | 6.6594453 | 7.85e-8 | 9.50e-5 |
| small + memory, V=1024 | 2×512 | 1,024 | 55,117,568 | 6.9389887 | 6.9389877 | 6.71e-8 | 2.19e-5 |
| small | 17×128 | 2,176 | 62,103,808 | 5.5582323 | 5.558226 | 4.77e-7 | 4.94e-6 |

After building the GPU CLI and both workers, repeat from the repository root.

```powershell
./gpu/run.ps1 check-batch 1x32 1 128
./gpu/run.ps1 check-batch small 3 128
./gpu/run.ps1 check-batch small 3 256 768
./gpu/run.ps1 check-batch small 2 512 1024
./gpu/run.ps1 check-batch small 17 128
./verify/batches.ps1
./verify/batches.ps1 -Gpu
```

The worker used 1×32 with three rows. Changing context from 128 to 256 and back without a step produced byte-identical BTR3 snapshots on each backend. After restore, the 768-target update replayed at 5.5451074 on CPU and 5.5451093 on CUDA (original CUDA loss 5.545107). Scoring covered 258 targets as a window of 256 plus two more. A separate teacher step used the same 3×256 geometry as its student. One row of 4,096 is a planning test only.
