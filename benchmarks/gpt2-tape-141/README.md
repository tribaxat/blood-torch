# Frozen GPT-2 on the tape (#141)

Status: **criterion 1 of #141 is met** at the original bound of 2e-5 absolute on GPT-2-small-shape weights of GPT-2 scale (run 2 below). The earlier record of this directory (run 1) used a perturbed fixture and failed that bound at 1.3e-4. A float64 reference showed FP32 rounding and not a bug, and the owner decided on 2027-01-01 to keep 2e-5, use the realistic fixture for the criterion and keep the perturbed fixture as a recorded stress case with its own bound against float64.

Record of [`verify/gpt2_tape.ps1`](../../verify/gpt2_tape.ps1) for [`gpt2_tape.blood`](../../gpt2_tape.blood). It is a correctness and memory record, not a speed benchmark: the seconds in the result lines are not a measurement.

## Result, run 2 (current)

Files: [run2/raw.txt](run2/raw.txt) (realistic fixture, control, results), [run2/stress.txt](run2/stress.txt) (stress case), [run2/results.json](run2/results.json) (metadata and both outputs). The derivation of the stress bound was committed with the script and the documentation in `e5bb857`, and the run was made on that clean commit.

| Item | Value |
| --- | --- |
| Revision | `e5bb857777756039169aa55d2eeae94b0fbcd1b0`, checkout clean (`dirty` false) |
| Command | `pwsh -NoProfile -File verify/gpt2_tape.ps1`, alone, under the bigmem lock |
| Compiler | blood 0.0.25 |
| Shape | 12 layers, 768 channels, 50257 tokens, 123,751,680 parameters, rank 8 adapter on every layer (24 entries) |
| Program SHA-256 | `71C29F3A96F999791287FDB47FF78C31349262332487881E5859B05E23CCAFDC` (`verify/gpt2_tape.blood.txt`) |
| Model source SHA-256 | `1D9627A8D7B92561013653D760D124035280ECAB79C172EA28E1B0BEC118A544` (`gpt2_tape.blood`, unchanged) |
| Realistic fixture (`Gpt2Tape.init_flat`, gains 1, biases 0), logits against the frozen CPU forward, context 128 | maximum difference 6.676e-6 for logits up to 2.81 (mean 8.9e-7), under the bound of 2e-5 |
| Same, loss | difference 0 (bound 1e-5) |
| Control (nonzero biases up to 0.02, gains up to 0.05 from 1), context 128 | 87,723 nonzero biases and 17,455 gains not equal to 1; logits move by 2.18 against the plain weights; tape against frozen 5.72e-6, loss difference 0 |
| Context 128 | loss 10.98533, gradient norm 0.180, 24 of 24 adapter entries with a gradient, 0 non-finite values, peak 2,682,032,128 bytes |
| Context 1024 | loss 10.971029, gradient norm 0.0457, 24 of 24 adapter entries with a gradient, 0 non-finite values, peak 3,992,776,704 bytes |

### Stress fixture

The weights of run 1: the same `init_flat` with a periodic offset of up to 0.02 on every entry, gains and biases included. The residual stream reaches 537, where one FP32 step is 6e-5. The bound `B` is derived in the [guide](../../docs/gpt2-tape.md#the-stress-bound-derived-before-the-run) and at the top of the script from FP32 epsilon 2^-23 and the measured stream size, before the run. The run-1 probe differences and the stream values were already known when the formula was written, and its factor 2 for roundings inside a block is an assumption this run tests, not a proof. Measured on the float64 reference: stream maximum 536.87, smallest row standard deviation 102.02, largest embedding row norm 0.7222. With `L` 12, `W` 768 and gain 1.02, `B` = 3.074e-4.

| Quantity, context 128, logits up to 8.54 | Value | Against `B` |
| --- | --- | --- |
| Tape against float64 | 5.87e-5 | within (19% of `B`) |
| Frozen forward against float64 | 8.81e-5 | within (29% of `B`) |
| Tape against frozen forward | 1.318e-4 | recorded, not bounded (at most `2B` by the model) |

The numbers equal those of the float64 probe of run 1 (5.87e-5, 8.81e-5, 1.318e-4): the fixture and the weights are the same.

## Limits

- At 1024 positions the program only checks that the loss and every adapter gradient are finite and that every adapter entry has a gradient. There is no reference to compare with: BTP1 stores 128 positions, so the position table is generated. Causality at 1024 positions and gradients there are tested in `gpt2_tape_tests.blood` on a 1-layer model.
- Weights are generated, not a trained GPT-2. Nothing here says the model matches OpenAI's weights. Gains and biases of the control are synthetic values at GPT-2 scale.
- `B` is a worst-case style model with one assumption (roundings inside a block are no larger than the addition that follows them). It passed with a margin of 3.5 to 5; it says the two forwards are as accurate as FP32 allows for this stream size, not that they are equally accurate: the tape is closer to float64 because it takes layer-norm statistics in f64.
- One thread, one run. Run 1 repeated to every printed digit; run 2 was made once.

## Run 1, kept as recorded

Run 1 is the raw output of revision b66b269 ([raw.txt](raw.txt), [results.json](results.json)), made with the perturbed fixture and a logits bound widened to 1e-4 of the largest logit, which the owner did not accept. Its numbers: logits difference 1.318e-4, loss difference 1.9e-6, peak 1,917,165,568 bytes at context 128 and 3,992,788,992 at 1024. The script of that revision no longer exists: the bound is back at 2e-5 for the realistic fixture, and the perturbed fixture is the stress case above. [first-run-failed-raw.txt](first-run-failed-raw.txt) is the earlier run that stopped at the 2e-5 bound on the perturbed fixture ("Logits differ from the frozen forward by 0.00013184547"), written from an uncommitted state, so it has no revision.

## Float64 reference

Question: is the 1.3e-4 a rounding effect or a wrong operation in one of the two forwards? Program: [`f64_probe_lib.blood.txt`](f64_probe_lib.blood.txt) (added to the library, so it can call the tape's block code) and [`f64_probe_main.blood.txt`](f64_probe_main.blood.txt), built and run like `verify/gpt2_tape.ps1`, on the same generated weights and the same token ids at context 128, revision 737e710 (no library file changed). It computes the whole forward in float64 from the same f32 weights (same tanh GELU with the same constant, epsilon 1e-5, causal softmax over 64-channel heads, learned positions, tied head), keeps the residual stream after every layer, and compares three things per depth: the tape's stream, the frozen forward (`GPT.forward_prefix` at that depth) and the float64 stream, each passed through the final layer norm so the three share one space. No Python is involved. Raw output: [f64-raw.txt](f64-raw.txt). Run under the bigmem lock.

Weights of run 1 (perturbed, now the stress fixture of `verify/gpt2_tape.ps1`), differences of the normalized stream from float64, maximum over the 128 positions:

| Depth | Largest stream value | Tape against float64 | Frozen against float64 | Tape against frozen |
| --- | --- | --- | --- | --- |
| 0 (embedding) | 0.115 | 1.5e-7 | 1.7e-6 | 1.7e-6 |
| 1 | 33.6 | 5.1e-6 | 1.5e-5 | 1.6e-5 |
| 3 | 97.6 | 1.2e-5 | 3.5e-5 | 3.1e-5 |
| 6 | 238 | 1.3e-5 | 3.2e-5 | 3.1e-5 |
| 9 | 388 | 2.0e-5 | 2.9e-5 | 3.0e-5 |
| 12 | 537 | 2.1e-5 | 2.8e-5 | 4.3e-5 |
| Logits (largest 8.54) | | 5.9e-5 | 8.8e-5 | 1.318e-4 |

All 13 depths are in the raw file. Reading: both forwards stay near float64 at every depth; neither jumps at one layer. The tape is closer to the exact result than the frozen forward (5.9e-5 against 8.8e-5), as expected: the tape takes layer-norm statistics in f64, the frozen forward in f32. The two roundings are independent, so their difference (1.3e-4) is about the sum of their distances from the exact result. The residual stream of these weights is large (537 at the end, because the script adds a periodic offset to every weight, gains and biases included), where one f32 step is 6e-5, so an absolute bound of 2e-5 cannot hold for any f32 forward here. Conclusion: f32 rounding, not a bug. No GELU, epsilon, position or reduction difference was found; the 1.3e-4 is not reduced by any change in the tape.

Control (run 1 probe), same shape with unperturbed `Gpt2Tape.init_flat` weights (GPT-2 scales, gains 1, biases 0; residual stream up to 1.3, logits up to 2.8), [f64-raw-plain.txt](f64-raw-plain.txt): tape against float64 5.9e-6, frozen against float64 2.5e-6, tape against frozen 6.7e-6, under 2e-5. The tape is less accurate than the frozen forward there (probably because its matrix products add in a different order from the eight-lane dot of the frozen forward; not checked), still within the bound. This showed that the bound of 2e-5 holds at GPT-2 small size for weights of realistic scale and fails only for the perturbed weights. The owner then decided to use the realistic weights for the criterion (run 2, which reproduces 6.7e-6) and keep the perturbed ones as the stress case.

## The failed first run (before run 1)

The first version of the script held the logits to 2e-5 absolute, the bound of the unit tests, and stopped with "Logits differ from the frozen forward by 0.00013184547". Its output is kept in [first-run-failed-raw.txt](first-run-failed-raw.txt): the same 1.3184547e-4 and the same loss difference of 1.9073486e-6, with the sizes and gradients of the two contexts. That run was made while the script was being written, from an uncommitted state, so it has no revision or metadata. The same program and weights gave the same logits difference in the final run.

## Repeat

Build once with `build.ps1 -CheckOnly`, then run `pwsh -NoProfile -File verify/gpt2_tape.ps1` alone. It needs about 4 GB of memory and takes about a minute. It writes a new folder in `runs/`. `-Small` checks only the script.
