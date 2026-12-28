# FP32, BF16 and FP16 projection trials

On one GeForce RTX 3090 both mixed modes ran about **29% slower** than FP32 for a 2×64 model with vocabulary 257, 16 rows and context 128. All modes used 58,562,304 bytes of explicit CUDA workspace. Sampled additional device usage was 69,206,016 bytes in every trial. These modes round only the inputs to block projection products and retain FP32 global storage.

## Results

The [manifest](manifest.json) identifies a clean build at `da51484`, Blood 0.0.25, Ryzen 7 5700X, 24 GiB RTX 3090 and driver 621.14 on Windows with CUDA 13. All nine fresh processes used the same SHA-256 verified starting model, training packets and held-out IDs. The FP32 reference is a separate CUDA update on those same inputs. Minor differences within FP32 come from unordered reductions.

| Product operands | Scale | Targets/s | Maximum first loss difference | Maximum gradient difference | Largest relative L2 error | Median held-out nats at 205 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 1 | 2,296,657 | 1.4e−6 | 3.28e−7 | 3.39e−7 | 0.6156583 |
| BF16 | 1 | 1,632,824 | 7.4e−6 | 0.001465 | 0.001974 | 0.5648344 |
| FP16 | 128 | 1,632,703 | 5.0e−6 | 0.000165 | 0.000237 | 0.5723663 |

[All windows and validation points](windows.csv) include FP32 reference losses, both gradient error measures, dispatch counts, memory samples in bytes and durations in nanoseconds. Rotation order changed each round. After five warmups, each process timed four 50-update windows. The table uses 102,400 targets divided by the median window duration in each process, then the median of the three process rates. Time includes host packet construction from preselected batches, upload, graph replay, synchronization, loss download and mixed status readback. Fixture generation, the FP32 reference, compilation, graph setup and validation are excluded. The device-wide free-memory baseline precedes trainer creation. The smallest reading after graph preparation, step one and step 205 determines the sampled increase. Activity from the desktop and unsampled transients can affect these figures.

The CPU scored the same 8,320 held-out targets at steps 5, 55, 105, 155 and 205. Loss is in nats per target. All three rounds met the absolute first-step loss and gradient limits of 0.003 and 0.005, relative gradient L2 limit of 0.02 and final validation tolerance of 0.15 nats against the same round's FP32 run. These fixed-update trajectories do not establish a general quality advantage. The trials used one seed, one batch shape and no auxiliary memory.

## Execution and recovery checks

The [kernel generator](../../gpu/precision.blood) emits the explicit FP16 or BF16 `mma.sync` instruction. Thread zero increments a device completion counter after storing the resulting tile. The graph clears the counter each replay and checks it before optimizer writes. The host also compares it to the expected four projections × three products × layers. All mixed trials returned 24 completed products per step. This is executed-kernel evidence, with no claim about hardware utilization or instruction counts.

[Worker checks](checks.txt) used a 1×32 model with vocabulary 257, one row and 128 positions. Both mixed modes reported 12 completed products. Two identical microbatches agreed with a single mean update. Checkpoint next-step losses agreed within 0.000002 after a fresh restore. At FP16 scale 2³⁰ a random-window update and a partial accumulated update were both rejected at step one. SHA-256 matched before and after, including nonzero moments, EMA and sampler state. A 16 × 8 × 16 product of 2⁻²⁷ by one returned zero in unscaled FP16 and the exact 2⁻²³ in scaled FP16 and BF16. Unsupported capabilities were exercised by the capability predicate unit test. Only the supported RTX 3090 was available for live execution. [FP32 checks](fp32.txt) include all five legacy graph shapes and the direct library example.

## Reproduction

Run the following from the checkout root, with no competing training jobs during the benchmark. See the [precision guide](../../docs/precision.md) for scope, refusal behavior and restart settings.

```powershell
./build.ps1
./runtime/build.ps1
./verify/precision.ps1
./gpu/build.ps1
./runtime/build.ps1 -Gpu
./verify/precision.ps1 -Gpu
./verify/precision-benchmark.ps1
```

The [benchmark script](../../verify/precision-benchmark.ps1) creates a fresh ignored directory containing input fixtures, raw per-process logs, a manifest and a combined CSV. Step five has no timed duration. Keep every subsequent window when recomputing rates.
