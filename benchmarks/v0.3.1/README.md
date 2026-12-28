# BloodTorch v0.3.1 reference measurements

28 December 2026 · [Training revision 1ca763a](https://github.com/tribaxat/blood-torch/tree/1ca763aff9c5b8378539a8e2499b771ef4d4b86d) · [Manifest](manifest.json) · [Repeat and validate](../../docs/baseline.md)

The [manifest](manifest.json) records a dirty checkout because verification and documentation changes and an untracked planning file were present. The training sources were unchanged. The harness digests identify the scripts used. Blood 0.0.25 and Clang 23.1.8 built release executables on Windows 11 with an eight-core Ryzen 7 5700X and one RTX 3090 (24,576 MiB, driver 621.14). The GPU reported 0% utilization before CUDA checks. Clocks were unlocked. Other training was paused during measurements. An earlier CPU-only diagnostic overlapped another trainer and is excluded.

## Correctness

All 13 Blood tests passed. [CPU training](cpu.log) reduced validation from 5.5540905 to 4.1427197 nats/target over five updates and a separate reload scored 4.1427197. [CPU replay](resume.json) returned 5.0917215 before and after restoring step 1. Both step-2 snapshot hashes matched. The [direct CUDA example and first-step comparisons](cuda.log) passed. Its second loss was 5.2014947 and replay was 5.201493.

| Model · vocabulary · context | CPU loss | CUDA loss | CPU norm | CUDA norm | Max gradient error | Max weight error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Small · 257 · 128 | 5.559721 | 5.559720 | 3.934689 | 3.9346886 | 3.58e-7 | 1.75e-5 |
| Medium · 257 · 128 | 5.5635395 | 5.5635414 | 9.914587 | 9.914572 | 5.96e-7 | 6.59e-5 |
| Large · 257 · 128 | 5.481331 | 5.4813266 | 13.679024 | 13.678939 | 4.77e-7 | 6.57e-5 |
| Small + memory · 768 · 256 | 6.6567984 | 6.6568027 | 0.65616035 | 0.6561594 | 1.10e-7 | 3.81e-5 |
| Small + memory · 1024 · 512 | 6.9389887 | 6.9389834 | 0.5640324 | 0.5640319 | 7.17e-8 | 1.53e-5 |

## Worker round trips

[All 12 process windows and held-out scores](workers.csv) use the small byte model and 2,048 targets per update. Timings cover updates 6–30 including one request and reply per update. Each column reports a median across three independent worker processes.

| Device | CPU groups | ms per 25 updates | Targets/s | Held-out bits/byte |
| --- | ---: | ---: | ---: | ---: |
| CPU | 1 | 3,106.0846 | 16,484 | 3.1099694 |
| CPU | 4 | 1,307.9284 | 39,146 | 3.1099722 |
| CPU | 8 | 785.1928 | 65,207 | 3.1099715 |
| CUDA | — | 23.5325 | 2,175,714 | 3.1099698 |

## Native standalone CUDA trainer

[All 45 windows](standalone.csv) cover five 100-update intervals per process after 25 warmups. Each row repeats its process's first loss, fixture hash and independent CPU validation after update 525. All nine packed input hashes match the corresponding [historical native fixtures](../rtx3090/results.csv). The times below are medians of three process medians. Validation uses the median of three scores.

| Preset | ms/update | Targets/s | Held-out nats/target | Score range |
| --- | ---: | ---: | ---: | ---: |
| Small | 0.788242 | 2,598,187 | 0.349314 | 0.348054–0.349549 |
| Medium | 2.481810 | 825,204 | 0.372307 | 0.369174–0.391721 |
| Large | 5.967772 | 343,177 | 0.362145 | 0.346842–0.365680 |

These are fixed-update rates on synthetic inputs. The worker and standalone runs differ in data, learning rate, timed work and scoring units. No framework comparison was run. See the [separate v0.2.0 comparison](../../GPU.md) for historical results.
