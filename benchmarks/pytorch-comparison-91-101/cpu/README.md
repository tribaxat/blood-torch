# Where a dedicated CPU training step spends time

The four-layer trainer spent nearly half its update computing gradients for dense layers. Reusing the existing matrix kernel cut the **complete update by 27.4% and 30.0%** in two comparisons against its parent. The same inputs gave the same update, including the optimizer state. The comparison covers a Ryzen 7 5700X running on the Balanced power plan. It excludes worker communication, evaluation and checkpointing.

[Paired medians and ranges](summary.csv) · [Every window](windows.csv) · [Process order and output checks](processes.csv) · [Raw output](transcripts.txt) · [Build identities and load retries](builds.csv) · [Input hashes](fixtures.csv)

## The path through the worker

[Backend.learn](../../../runtime/cpu/backend.blood) calls [parallel_gradient](../../../training.blood). It assigns whole sequences to at most eight groups, computes a mean gradient per group and combines them in order. [GPT.backward](../../../gpt.blood) calls [project_back](../../../kernels.blood) four times per layer and once for the vocabulary. It also adds the input contribution to the tied embedding gradient. [AdamW](../../../adamw.blood) clips the merged gradient and updates both moments and the weights. The composed model builds a separate tape.

Each output gradient used to trigger one pass over an input row and another over a weight row. The new path keeps four rows by 16 columns of the result in registers and reuses its inputs. It computes the input gradient as the output gradient times the weights and accumulates the weight gradient as the transposed output gradient times the inputs. Each individual sum still sees its terms in the original order. Small cases keep the original loop. Bias, the vocabulary tail, grouping and the ordered merge are unchanged.

## Where time went before the change

The [full profile](profile.csv) covers 30 sample updates at four layers, width 128, eight rows of 128 and eight groups. The last group to finish determines when the caller can continue. The indented work in the table is part of that group's time. Each row is a separate median.

| Interval | ms per step |
| --- | ---: |
| Whole update inside the caller probes | 74.13 |
| Dispatch through group completion | 67.89 |
| Last group, total | 67.84 |
| ↳ Forward projections | 17.47 |
| ↳ Backward projections | 35.11 |
| ↳ Forward attention | 3.39 |
| ↳ Backward attention | 2.65 |
| ↳ Everything else in the group | 10.02 |
| Ordered merge | 2.52 |
| Norm and clip factor | 0.65 |
| AdamW update including applying that factor | 3.14 |

The groups started within 0.011 ms of each other and finished 14.05 ms apart at the median. Every group finished last at least once. The eight durations summed to 474.94 ms of overlapping work. That sum and the finish spread cannot be added to elapsed time. Scheduling, memory contention and instruction costs were not separated. The [reduced probe](reduced.csv) measured 33.97 ms in backward projections, with 74.37 ms inside the caller probes. On one thread the two probes measured 198.23 and 198.30 ms for that phase. On the long-context control attention in both directions together took more time than backward projections.

## Plain release builds

[Control](https://github.com/tribaxat/blood-torch/commit/2ec9c9ec1dcad3e7d8a02a5704320644a6b2938f) vs [candidate](https://github.com/tribaxat/blood-torch/commit/d5e579f2b4dbed140e53bdda714eeceea067b26b). All figures are pooled medians of 15 sample windows in milliseconds per complete specialized update. A and B in the unchanged pair were independent builds with identical executable hashes. The second comparison reversed which build went first in each pair.

| Layers × width | Rows × context | Groups | Unchanged A / B | First A → B | Reverse A → B |
| --- | --- | ---: | ---: | ---: | ---: |
| 4 × 128 | 8 × 128 | 8 | 76.77 / 74.53 | 77.01 → 55.90 | 77.99 → 54.57 |
| 4 × 128 | 8 × 128 | 1 | 393.27 / 393.76 | 401.52 → 279.24 | 402.38 → 279.53 |
| 2 × 64 | 4 × 512 | 4 | 51.23 / 50.81 | 53.14 → 43.97 | 53.08 → 43.22 |
| 2 × 64 | 4 × 512 | 1 | 182.22 / 182.12 | 190.15 → 155.29 | 190.12 → 153.95 |
| 2 × 64 | 16 × 128 | 8 | 24.31 / 23.96 | 24.61 → 18.84 | 24.87 → 18.77 |
| 2 × 64 | 16 × 128 | 1 | 132.63 / 132.62 | 136.51 → 100.68 | 136.46 → 100.56 |
| 2 × 64 | 16 × 32 | 8 | 6.73 / 6.72 | 6.32 → 4.68 | 6.71 → 4.47 |
| 2 × 64 | 16 × 32 | 1 | 30.65 / 30.64 | 30.91 → 22.06 | 31.24 → 22.11 |

The unchanged four-layer default medians differed by 2.91%, with round differences up to 3.86%. Full and reduced probes shifted the pooled default median by −2.27% and −2.75% respectively. Other measurements were more sensitive. For example the full probes shifted one short default round by −10.75% and both probes shifted the long one-thread median by about −2%. Use the probes to locate expensive work only. In the uninstrumented comparisons every four-layer default round improved by more than 27%, above the proposed 10% target. The short control improved in both comparisons. None of these tests measures time to a quality target.

## Correctness and backend choices

All 320 processes matched [per-file hashes](outputs.txt) for their case and group count. Each check saved all four unclipped gradients, row losses, weights and first and second moments, checked the step counter and compared four losses and norms. The [actual backend](replay.txt) also matched all four fixture updates with one and eight workers. The JSON protocol accepts shifted targets, while the fixture supplies independent inputs and targets. The separate JSON replay used generated documents at the same geometry and rate, restored after step three, and reproduced the next reply and complete snapshot bytes across versions at each worker count.

A [dispatch check](dispatch.txt) of a PyTorch 2.16.0+cu132 eager update showed 51 eight-thread and 3,584 single-thread Intel oneMKL SGEMMs. It also showed eight oneDNN GELU calls. PyTorch dispatched CPU flash attention and native layer normalization. The check used MKL_VERBOSE and ONEDNN_VERBOSE followed by an operator trace after reset. Counts do not measure a library's contribution to the remaining gap.

An isolated Windows x64 experiment replaced only the two backward products with [oneMKL SGEMM](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2025-2/cblas-gemm-001.html) from Intel's [2026.2.0 package](https://pypi.org/project/mkl/2026.2.0/), build 20260915. Each Blood group called sequential LP64 SGEMM with row-major operands, no transpose for the input gradient and a transposed left operand for the weight gradient. It retained the existing bias sum and merge. At eight groups the maximum first-gradient difference was about 1.10 × 10⁻⁷, yet 31,136 of 826,240 weights differed after one step. [All differences](onemkl.csv) include both worker settings. It failed the exact-state requirement before timing. No speed claim or dependency change follows from that experiment. This compares different implementations. It does not establish whether oneMKL can reproduce its own results.

## How to repeat the diagnostic

Use clean copies of the two revisions above and Blood 0.0.25 on the same desktop with an RTX 3090 and driver 621.14. Use the [v3 fixture](../../../verify/pytorch-comparison.blood.txt), build settings and [CPU guards](../../../verify/pytorch-comparison.ps1) in separate scratch folders. The local driver replaced the Python side with a second release build. For the untimed check save each update's state as described above. Generate all 38 inputs and compare [their manifest](fixtures.csv). Keep the composed windows interleaved, alternating the first variant. Use four rotating batches, learning rate 0.003, clipping at 1, decay 0.05 and fresh AdamW state per timing process. The four table shapes use 2, 2, 3 and 10 updates per window respectively. Run three rounds with two warmup and five sample windows per round. Alternate launch order by job and round. Keep every window. The script used an independent scratch copy for each attempt.

For the probes on the control revision, read the nanosecond clock around calls on the group thread and around each caller stage. Record into preallocated storage and print after the window. In the [transcripts](transcripts.txt), step lines give window, call, start, join, merge end, return, clip end and update end. Group lines give window, call, group, start, finish and accumulated forward projection, backward projection, forward attention and backward attention times. In the reduced probe only backward projections were timed within a group. Zeros for disabled fields are placeholders. Both probe variants passed the state checks. The reduced run retried the CPU guard once. Two setup attempts failed before profiling due to a missing clock argument and a script substitution error. The oneMKL prototype needed explicit service wiring and a shareable service declaration. These failed setups produced no timing samples.
