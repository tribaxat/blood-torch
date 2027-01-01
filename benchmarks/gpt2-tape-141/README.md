# Frozen GPT-2 on the tape (#141)

Status: **criterion 1 of #141 is not met at GPT-2 small size.** The logits bound is 2e-5 absolute, as the unit tests and imports. The measured difference is 1.3e-4. A float64 reference shows that this is f32 rounding and not a bug (section below). The bound was not loosened; an earlier revision of this record and script had widened it to 1e-4 of the largest logit, which the owner did not accept, and that is undone.

Record of [`verify/gpt2_tape.ps1`](../../verify/gpt2_tape.ps1) for [`gpt2_tape.blood`](../../gpt2_tape.blood). It is a correctness and memory record, not a speed benchmark: the seconds in the result lines were taken with other builds running and are not a measurement.

## Result

| Item | Value |
| --- | --- |
| Revision | `b66b2697ddc127a8bddead4406cf86b2eec11a20`, checkout clean (`dirty` false in [results.json](results.json)) |
| Command | `pwsh -NoProfile -File verify/gpt2_tape.ps1` |
| Compiler | blood 0.0.25 |
| Shape | 12 layers, 768 channels, 50257 tokens, 123,751,680 parameters, generated weights (seeded), rank 8 adapter on every layer (24 entries) |
| Program SHA-256 | `915D960A56C687B37CF4F44260F3A28AF2A79FFE253B501A1703DEABE4B6AB21` (`verify/gpt2_tape.blood.txt`) |
| Model source SHA-256 | `1D9627A8D7B92561013653D760D124035280ECAB79C172EA28E1B0BEC118A544` (`gpt2_tape.blood`) |
| Logits against the frozen CPU forward, context 128 | maximum difference 1.318e-4 for logits up to 8.54 (mean 4.0e-6): above the bound of 2e-5, not met |
| Loss against the frozen CPU forward, context 128 | difference 1.9e-6 |
| Context 128 | loss 13.10175, gradient norm 0.631, 24 of 24 adapter entries with a gradient, 0 non-finite values, peak 1,917,165,568 bytes |
| Context 1024 | loss 11.474952, gradient norm 0.100, 24 of 24 adapter entries with a gradient, 0 non-finite values, peak 3,992,788,992 bytes |

Raw output of the run of revision b66b269 with the former, wider bound: [raw.txt](raw.txt), with the metadata in [results.json](results.json).

## Limits

- The logits bound is 2e-5 absolute and the script fails at 1.318e-4. See the float64 reference below for why.
- At 1024 positions the program only checks that the loss and every adapter gradient are finite and that every adapter entry has a gradient. There is no reference to compare with: BTP1 stores 128 positions, so the position table is generated. Causality at 1024 positions and gradients there are tested in `gpt2_tape_tests.blood` on a 1-layer model.
- Weights are generated, not a trained GPT-2. Nothing here says the model matches OpenAI's weights.
- One thread, one run. The two runs gave the same differences to every printed digit, so the numbers repeat.

## Float64 reference

Question: is the 1.3e-4 a rounding effect or a wrong operation in one of the two forwards? Program: [`f64_probe_lib.blood.txt`](f64_probe_lib.blood.txt) (added to the library, so it can call the tape's block code) and [`f64_probe_main.blood.txt`](f64_probe_main.blood.txt), built and run like `verify/gpt2_tape.ps1`, on the same generated weights and the same token ids at context 128, revision 737e710 (no library file changed). It computes the whole forward in float64 from the same f32 weights (same tanh GELU with the same constant, epsilon 1e-5, causal softmax over 64-channel heads, learned positions, tied head), keeps the residual stream after every layer, and compares three things per depth: the tape's stream, the frozen forward (`GPT.forward_prefix` at that depth) and the float64 stream, each passed through the final layer norm so the three share one space. No Python is involved. Raw output: [f64-raw.txt](f64-raw.txt). Run under the bigmem lock.

Weights of the script (perturbed, as in `verify/gpt2_tape.ps1`), differences of the normalized stream from float64, maximum over the 128 positions:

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

Control, same shape with unperturbed `Gpt2Tape.init_flat` weights (GPT-2 scales, gains 1, biases 0; residual stream up to 1.3, logits up to 2.8), [f64-raw-plain.txt](f64-raw-plain.txt): tape against float64 5.9e-6, frozen against float64 2.5e-6, tape against frozen 6.7e-6, under 2e-5. The tape is less accurate than the frozen forward there (probably because its matrix products add in a different order from the eight-lane dot of the frozen forward; not checked), still within the bound. This shows the bound of 2e-5 holds at GPT-2 small size for weights of realistic scale and fails only for the script's perturbed weights. It is not used to pass: the script still uses the perturbed weights, which exercise the biases and gains, and the criterion is recorded as not met. A smaller perturbation or a different fixture is the owner's decision.

## The failed first run

The first version of the script held the logits to 2e-5 absolute, the bound of the unit tests, and stopped with "Logits differ from the frozen forward by 0.00013184547". Its output is kept in [first-run-failed-raw.txt](first-run-failed-raw.txt): the same 1.3184547e-4 and the same loss difference of 1.9073486e-6, with the sizes and gradients of the two contexts. That run was made while the script was being written, from an uncommitted state, so it has no revision or metadata. The same program and weights gave the same logits difference in the final run.

## Repeat

Build once with `build.ps1 -CheckOnly`, then run `pwsh -NoProfile -File verify/gpt2_tape.ps1` alone. It needs about 4 GB of memory and takes about a minute. It writes a new folder in `runs/`. `-Small` checks only the script.
