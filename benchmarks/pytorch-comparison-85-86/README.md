# CPU matmul layouts and operator costs against PyTorch, issues 85 and 86

The same [PyTorch comparison protocol](../../docs/pytorch-comparison.md) as the [v0.5.0 baseline](../pytorch-comparison-v0.5.0/README.md), rerun after [#85](https://github.com/tribaxat/blood-torch/issues/85) and [#86](https://github.com/tribaxat/blood-torch/issues/86).

- **#85:** every layout of `matmul` now reaches a vector kernel, and `b` is copied into scratch when its rows are not contiguous. Four rows of `b` are added per pass.
- **#86:** the 8-lane loop of elementwise rows no longer branches on the operation or checks bounds per vector, and `sum` and `mean` add independent results side by side.

The fixtures, the cases, the windows and the PyTorch environment are the same as in the baseline, and the fixture hashes in [`fixtures.csv`](fixtures.csv) are identical. Only the BloodTorch library differs.

## Result

All 380 correctness checks passed before timing ([`checks.csv`](checks.csv)), under the same bounds as the baseline. Of 96 report rows, 3 are faster than PyTorch, 2 are equal and 91 are slower ([`report.md`](report.md)). In the baseline, 2 were faster, 3 equal and 91 slower.

The table below compares BloodTorch's own median time per call with v0.5.0 on the same case, from [`before-after.csv`](before-after.csv). That file is computed from this directory's `report.csv` and the baseline's [`report.csv`](../pytorch-comparison-v0.5.0/report.csv). Below 1, the call now takes less time.

| Cases | Now / v0.5.0 | Ratio to PyTorch, v0.5.0 → now (one thread) |
| --- | ---: | --- |
| `matmul_tt` (both operands transposed), large | 0.06 | 98.4 → 5.78 |
| `matmul_tt`, small | 0.10 | 57.1 → 5.60 |
| `matmul_nn` and `matmul_tn` | 0.76 to 0.81 | 6.3–7.1 → 4.9–5.6 |
| `matmul_nt` (unchanged `dot` path) | 0.97 to 1.00 | 6.8–7.7 → 6.8–7.5 |
| `sum` over the first or the last axis | 0.20 to 0.31 | 2.4–5.9 → 0.64–1.37 |
| `add` and `mul`, small | 0.84 to 0.92 | 8.1–11.0 → 6.8–9.7 |
| `add` and `mul`, large | 0.96 to 1.07 | 2.9–3.8 → 2.9–3.8 |
| Composed GPT update | 0.92 to 0.96 (one thread), 0.92 to 1.00 (all) | 4.1–6.0 → 3.8–5.4 against eager |
| Specialized GPT update, CUDA cases | 0.95 to 1.07 | unchanged within noise |

- The large `matmul_tt` takes 23.4 ms against 21.7 ms for `matmul_nn` on one thread, 1.07 times as long. #85 asked for at most 1.2.
- `sum_axis0_l` on one thread is now faster than PyTorch: 1.98 ms against 3.09 ms, ratio 0.64.
- Large `add` and `mul` barely moved. #86 measured that most of their time is the first write to the freshly allocated result, about 0.6 us per 4 KiB page above 512 KiB. Closing that needs buffer reuse or an output supplied by the caller, which is an API decision.
- `mul_contiguous_l` with the `all` setting took 1.07 times as long as in v0.5.0, while the same code on one thread took 0.99 times as long. Neither setting changes the BloodTorch side, which runs on one thread in both. So 1.07 shows the run-to-run spread of this case, not a change of code.
- The specialized trainer and the CUDA paths do not use the changed code. Their changes of 0.95 to 1.07 are the spread between the two runs.

## Conditions

From [`environment.json`](environment.json):

- **Code:** revision `e31ca81facd2072d3c5a82fa061c49bd1f11b6b0`, clean checkout.
- **Machine and software:** the same as the baseline, with the same versions of Blood, clang, PyTorch, CUDA, cuBLAS, MKL and Triton.
- **Run:** 3 rounds of 2 warmup and 5 sample windows. It started at 04:30 UTC on 2026-12-29 and took 2,365 s. The idle guard retried twice.
- **GPU clock at the start of each timed CUDA process:** 36 started at 210 MHz and 36 at 1,725 MHz ([`info.csv`](info.csv)).

The raw output of every process is in [`raw/`](raw/), every window is in [`windows.csv`](windows.csv), and [`unavailable.csv`](unavailable.csv) is empty.

## Limits

- One machine, two runs: the baseline and this one. The "now / v0.5.0" column compares medians from different runs on different days, so differences of a few percent are within their spread, as the unchanged paths show.
- The `tt` layout now rounds in a different order than in v0.5.0: within the tested bounds, and exact on the lattice fixtures. The `nn` and `tn` layouts and every sum keep the same bits.
- The CPU operators still run on one thread. Multithreading needs a public API decision.

## Repeat

As for the [baseline](../pytorch-comparison-v0.5.0/README.md#repeat), at the revision above.
