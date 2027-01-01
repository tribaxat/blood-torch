# FP32 scale qualification protocol

Run the [ladder script](../verify/ladder.ps1) on a quiet, single GPU. This protocol fixes the byte vocabulary at 257, rotary positions, four independent 128-token rows per update, 512 useful targets, four host groups, no auxiliary memory or averaging, and one microbatch. Stage the sizes in order. These estimates exclude driver allocations and file mapping.

| Size | Parameters | Device workspace bytes | Host staging and state bytes |
| --- | ---: | ---: | ---: |
| 10×512 | 31,656,448 | 1,015,106,304 | 379,924,520 |
| 12×672 | 65,306,976 | 1,844,232,960 | 783,730,856 |
| 16×800 | 123,253,600 | 3,237,995,264 | 1,479,090,344 |

Use seed 42, a fixed 0.0003 AdamW rate and a synthetic text packet. Train for one smoke step, save a resume snapshot, measure the uninterrupted next step, then restart from disk and replay step 2 (absolute loss error ≤0.0001). Continue the replayed trajectory through step 32. Score identical held-out bytes before and after, require an improvement of at least 0.1 bits per byte and require an independent CPU reload to reproduce the final score. Exclude the duplicate control step from throughput. Save timing windows, working sets, sampled whole-device increases and SHA-256 digests.

Beyond these sizes, the parameter ceiling is 1,400,000,000 ([#133](https://github.com/tribaxat/blood-torch/issues/133)). The [memory plan](memory.md#model-ceiling) lists the three 1.28-billion candidates (`24x2048`, `20x2240`, `32x1792` at vocabulary 32,768). Each plans at about 21.5 GB on the device with recompute and one gradient vector, and is refused without recompute on a 24 GiB device. The ladder does not run them: this protocol stops at `16x800`, and a plan that fits is not a qualified run.

Set explicit host and device tensor budgets of 8 GiB and 12 GiB, with a 1,600,000,000-byte file budget. Refuse a stage if less than 8 GiB of host memory is free, available VRAM is less than the arena plus 1 GiB or the working volume has less than 8 GiB free. Stop at the first failed stage including any nonfinite update, failed reload, changed step or unmet quality gate. Preserve failed attempts and report the last passing shape. These short synthetic runs cannot qualify every context, precision or vocabulary combination.
