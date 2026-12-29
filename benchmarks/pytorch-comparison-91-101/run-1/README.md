# Protocol v3 run 1 at d5e579f

The four-layer specialized CPU update at defaults took 54.77 ms against 38.35 ms for PyTorch eager. [Full report](report.md) · [All 152 verdicts](report.csv) · [Paired results and repeat instructions](../README.md).

The [environment and plan](environment.json) record the clean commit, program hashes, hardware, compiler, threads and seven load retries. All [38 fixtures](fixtures.csv) matched the historical manifests. There were [1,968 passing checks](checks.csv) including 492 before timing, [no unavailable variants](unavailable.csv) and [4,452 windows](windows.csv) including 1,272 warmups. The report flags 18 rows with a round spread above 1.6×. [Thread and clock records](info.csv) and [12,137 GPU samples](gpu-activity.csv) cover the run, including all 72 timed CUDA processes. The [raw directory](raw/) contains 544 process transcripts and 72 timestamped activity traces.

Reproduce with the [v3 protocol](../../../docs/pytorch-comparison.md#version-3) on the recorded revision. The GPT figures compare fixed updates. There is no held-out quality target. For the caller-allocated variant only BloodTorch allocates its output before timing.
