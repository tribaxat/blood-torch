# BloodTorch 0.5.0 against PyTorch, CPU and CUDA, issue 84

The v0.5 tensor API, the composed GPT and the specialized CPU trainer against PyTorch 2.16 eager and `torch.compile`, on the same fixtures, under the protocol in [PyTorch comparison](../../docs/pytorch-comparison.md). The protocol was committed before this run. This is the baseline: it measures 0.5.0 as released, before any work on the gaps it shows.

## Result

BloodTorch 0.5.0 is slower than PyTorch in almost every case. Of 96 report rows, 2 are faster, 3 are equal and 91 are slower. No case was unavailable. The full table is in [`report.md`](report.md) and [`report.csv`](report.csv), computed from [`windows.csv`](windows.csv) by `verify/pytorch-comparison-report.ps1`.

| Threads | Faster | Equal | Slower |
| --- | ---: | ---: | ---: |
| 1 (one thread on both sides) | 0 | 0 | 40 |
| all (the default of each side) | 0 | 2 | 38 |
| device (RTX 3090) | 2 | 1 | 13 |

Ratio is BloodTorch time divided by PyTorch time, median of 15 sample windows each (5 per round, 3 rounds). Above 1, BloodTorch takes longer.

| Workload | One thread | All threads |
| --- | --- | --- |
| Elementwise add and mul, contiguous and broadcast | 2.9 to 11.0 | 2.7 to 19.7 |
| Sums over the first and last axis | 2.4 to 5.9 | 12.6 to 24.4 |
| Matrix product, plain or one operand transposed | 6.3 to 7.7 | 14.3 to 24.2 |
| Matrix product, both operands transposed | 57.1 and 98.4 | 117.2 and 326.6 |
| GPT update, specialized trainer against eager | 3.1 to 4.8 | 0.98 (equal) to 2.7 |
| GPT update, specialized trainer against compiled | 1.8 to 2.5 | 0.98 (equal) to 1.7 |
| GPT update, composed GPT against eager | 4.1 to 6.0 | 4.5 to 12.4 |
| GPT update, composed GPT against compiled | 2.4 to 3.1 | 4.5 to 8.3 |

On the GPU, the operators are 1.4 to 1.9 times slower, except the small matrix product, which is equal (1.02). The small forward pass is faster than PyTorch: 0.80 against eager, with overlapping ranges, and 0.73 against compiled. The small backward pass is 1.27 and 1.36 times slower. The large forward and backward passes are 4.0 to 6.2 times slower.

What this shows about 0.5.0:

- The CPU operators run on one thread. PyTorch uses 8 threads in the `all` rows, so the gap widens there. In the `1` rows, both sides use one thread, and BloodTorch is still slower.
- The elementwise operators take about 0.9 ns per element on the small size (256 x 1024), for example 242 us for 262,144 values. PyTorch takes 22 to 29 us on one thread. The BloodTorch loops already use 8-lane SIMD for these steps, so the cause of the gap is not known yet.
- A matrix product with both operands transposed runs a scalar loop: 398 ms against 4.0 ms on one thread for the large size.
- The specialized trainer with `parallel_gradient` equals PyTorch at context 32. It is 1.1 to 2.7 times slower at the other sizes. The composed GPT has the extra cost already reported in [composable GPT](../composable-gpt/README.md), and it runs on one thread in both settings.
- On CUDA, every BloodTorch call waits for its kernel and frees its result, while PyTorch queues calls and keeps freed memory. The protocol records this difference and does not remove it. The large forward and backward passes also include host copies and the extra kernels of the CUDA tape.
- `torch.compile` was slower than eager on the CPU with one thread for every GPT size, for example 73.6 ms against 35.1 ms at context 128. These numbers are reported as measured.

## Quality

Before any timing, the driver checked every case against PyTorch ([`checks.csv`](checks.csv)). All 380 checks passed, and they passed again before each timed process: 1,520 check rows in all. The operator results were bit-equal to PyTorch, except where the protocol sets a bound. For the GPT, the loss and gradient norm of four AdamW updates agreed within the protocol bounds for all four variants. Every gradient was within 1e-4 of the largest gradient of its parameter. Clipping fired in every GPT case. The CUDA matrix product of full-mantissa inputs was within 1e-5 of a float64 product on both sides, so neither used TF32. This run times equal updates from equal weights. It does not train to a quality target.

## Conditions

From [`environment.json`](environment.json):

- **Code:** revision `3d888d4a239c4359d64b7914d3d30c0075c36421`, clean checkout. The library sources are those of v0.5.0, and their hashes are recorded.
- **Toolchain:** Blood 0.0.25, clang 23.1.8, `blood build --release` for the default CPU target.
- **Machine:** AMD Ryzen 7 5700X (8 cores, 16 logical), 64 GiB, Windows NT 10.0.26300, Balanced power plan.
- **GPU:** RTX 3090, driver 621.14, cuBLAS 13.4.1 on both sides.
- **PyTorch:** 2.16.0+cu132 with CUDA 13.2, cuDNN 9.28, Triton 3.9.0, oneAPI MKL 2026.2, Python 3.14.6, MSVC 19.44 for CPU `torch.compile`. Default threads 8, float32 matmul precision `highest`, TF32 off.
- **Run:** 3 rounds of 2 warmup and 5 sample windows. It started at 02:47 UTC and took 2,396 s.

The fixture files are not committed: they are 88 MB and the driver regenerates them. [`fixtures.csv`](fixtures.csv) has the SHA-256 of each file. The raw output of every process is in [`raw/`](raw/). Thread counts and the SM clock at the start of each timed CUDA process are in [`info.csv`](info.csv). [`unavailable.csv`](unavailable.csv) is empty.

## Limits

- One machine, one run. The verdicts use the 5% band and the overlap rule fixed in the protocol. Five rows are faster or slower with overlapping ranges, and the report marks them.
- GPU clocks are not controlled. 37 of the 72 timed CUDA processes started at the idle clock of 210 MHz and 32 at 1,725 MHz ([`info.csv`](info.csv)). The small CUDA cases are short, so their first windows may include the boost ramp-up. The side that goes first alternates by round.
- The power plan was Balanced, not High performance.
- The `all` rows compare each library's default. BloodTorch's operators and composed GPT have no thread setting in 0.5.0, so they use one thread there too.
- No BloodTorch GPT runs on the CUDA tape in 0.5.0, so there is no CUDA GPT case. The specialized CUDA trainer is compared in the [matched comparison](../matched/README.md), under its own protocol.
- The `machine_guards` text in `environment.json` describes the earlier guard. This run used the guard of `3d888d4`, which retries a busy sample set every 2 s for up to 30 s. It retried once (`idle_guard_retries`).

Two earlier measured attempts stopped before any timing and are not in this directory. The first stopped on its first idle check, at one CPU sample of 40%. The second stopped after the correctness checks of 51 of the 68 cases, at samples of 24, 30, 18 and 35%. This happened right after a compiled PyTorch case. The CPU was at 8% five seconds later, with no other program using it. That led to the retrying guard in `3d888d4`. Neither attempt recorded a timing window, and no timing window was dropped from this run.

## Repeat

From the repository root with the [PyTorch reference environment](../../docs/pytorch-comparison.md#running-it) at `.tools/torch-reference`, a CUDA 13 toolkit and an idle machine:

```powershell
pwsh -NoProfile -File verify/pytorch-comparison.ps1
pwsh -NoProfile -File verify/pytorch-comparison-report.ps1 -Run runs/pytorch-comparison-<id>
```

The run writes a new directory under `runs/`. Copy it to a new directory here; do not overwrite this one.
