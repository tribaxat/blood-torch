# 9,946,560-parameter single-GPU pilot

[Preregistered protocol](https://github.com/tribaxat/blood-torch/blob/c5d12f734dbb2ee32fac5a35cd356f818acd9e11/docs/pilot.md) · [Measured revision](https://github.com/tribaxat/blood-torch/tree/6fa7633ee88e61b9381d82a0a132b78f5ea772d5) · [Reproduction script](../../verify/pilot.ps1)

On 28 December 2026, the FP32 8×320 model trained on one RTX 3090 (driver 621.14) in 32 updates of 4×128, totaling 16,384 targets. The CPU reference used a Ryzen 7 5700X. Run 2 rebuilt the executables and regenerated the dataset in a fresh local clone on the same PC. The first checkout had an untracked planning document. Neither run changed training sources. Both used the same seed and split.

## Results

| Run | Initial bits/byte | Final and reloaded bits/byte | Training ms | Training targets/s | Elapsed ms | CUDA worker peak host bytes | Sampled GPU increase |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1](run-1/manifest.json) | 8.237108 | 1.087432 | 212.2264 | 77,201 | 7,871.529 | 680,239,104 | 699 MiB |
| [2](run-2/manifest.json) | 8.237108 | 1.089744 | 209.4731 | 78,215 | 6,580.393 | 668,155,904 | 705 MiB |

Training totals sum the first CUDA step and the resumed steps 2–32. The duplicate control update is excluded. Elapsed time includes the control, two CUDA process starts, checkpoint I/O, evaluation, probes, CPU reload and generation. Peak host bytes are the largest observed per-process working-set high-water mark for CUDA workers. VRAM is sampled device-wide use above the prelaunch reading. It includes driver overhead and may miss short peaks. The accumulating arena itself used 454,305,280 bytes.

- Run 1 · [input hashes](run-1/dataset.json) · [all updates](run-1/steps.csv) · [memory](run-1/memory.csv) · [full gradient comparison](run-1/check.log)
- Run 2 · [input hashes](run-2/dataset.json) · [all updates](run-2/steps.csv) · [memory](run-2/memory.csv) · [full gradient comparison](run-2/check.log)

Both runs cleared the predeclared 0.5 bits/byte improvement on 576 held-out bytes. On CPU, the next loss was exactly 4.291742016095668 before and after a fresh-process restore and the complete snapshot hashes matched. On CUDA the absolute loss difference was below 0.000001 in both runs. The ten first-step gradient probes differed by at most 2.11e-8. Their flat indices in manifest order are 0, 1024, 20800, 81920, 82240, 83520, 1000000, 5000000, 9945920 and 9946559.

Greedy continuation after the first export produced ` a has a holue. ha a a a hoas a has a has a hoas`. The tiny, repetitive dataset shares its vocabulary and grammar with evaluation. The scores demonstrate a functioning training, recovery and export path. Generation remains repetitive and malformed.

## Failed attempt

The [first CUDA check](failed-check.log) at c5d12f7 stopped before training. The norm differed by 0.003655 despite small per-gradient differences. The reduction added one FP32 atomic per 32 parameters. Revision 6fa7633 instead sums strided contributions locally before at most 1,024 warp additions. Both reruns passed the original 0.0005 norm tolerance without changing the fixture, quality gate or optimizer.
