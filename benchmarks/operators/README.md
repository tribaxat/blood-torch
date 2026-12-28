# CPU tensor operator measurements

[Results and environment](results.json) · [Every window](windows.csv) · [Allocations](allocations.csv) · [Operator guide](../../docs/operators.md)

On 28 December 2026, clean revision 8251e4f used Blood 0.0.25 on a Ryzen 7 5700X with Windows x64. Each operator ran against a plain Blood loop on the same generated FP32 fixture, on one thread. Before timing, the program checks that both give the same result for every element. A window repeats the call and includes allocating and freeing the result. Each case has two warmup windows and five sample windows, and the order alternates. The table gives medians of the samples.

| Operation | Case | Operator, µs | Plain loop, µs | Speedup |
| --- | --- | ---: | ---: | ---: |
| `matmul`, `b` stored transposed | `matmul_nt_128x256x128` | 331.2 | 3,758.7 | 11.35x |
| `matmul`, `a` stored transposed | `matmul_tn_128x256x128` | 498.9 | 4,610.5 | 9.24x |
| `matmul`, both contiguous | `matmul_nn_128x256x128` | 538.3 | 4,338.2 | 8.06x |
| `matmul`, odd sizes | `matmul_nn_odd_65x255x127` | 328.5 | 1,885.2 | 5.74x |
| `matmul`, both stored transposed | `matmul_tt_128x256x128` | 4,263.3 | 4,327.3 | 1.02x |
| `max` over the last axis | `max_axis1_contiguous_256x1024` | 24.1 | 116.1 | 4.82x |
| `sum` over the first axis | `sum_axis0_contiguous_256x1024` | 183.3 | 749.0 | 4.09x |
| `sum` over the first axis, larger than cache | `sum_axis0_contiguous_16384x768` | 10,610.2 | 20,668.9 | 1.95x |
| `sum`, transposed view | `sum_axis1_strided_256x1024` | 205.0 | 435.2 | 2.12x |
| `sum` over the last axis | `sum_axis1_contiguous_256x1024` | 173.8 | 175.4 | 1.01x |
| `add` of a repeated column | `add_column_256x1024` | 228.0 | 461.8 | 2.03x |
| `add`, one operand transposed | `add_strided_256x1024` | 640.5 | 623.5 | 0.97x |
| `add`, contiguous | `add_contiguous_256x1024` | 230.9 | 207.6 | 0.90x |
| `mul`, contiguous | `mul_contiguous_255x1021` | 244.4 | 207.0 | 0.85x |

## Slower or no faster

- Contiguous `add` and `mul` are slower than the plain loop. The compiler vectorizes that loop itself.
- `matmul` with both operands stored transposed, `add` with a transposed operand and `sum` over the last axis gain nothing. They use scalar code.

## Memory

Every operator made one allocation, the result, in each case. No operator copied an operand or allocated temporary storage. The counter reports requested bytes, not a live peak. Reductions over a leading axis also use a fixed buffer of 32 FP64 values on the stack.

## Earlier run

[The run before the last changes](before/windows.csv) used revision 51798c4. It showed `max` at 0.41 and `sum` over the last axis at 0.74 of the speed of the plain loop. The inner loop was rewritten because of it.

## Limits

The plain loop is a baseline, not an optimized library. These results do not compare BloodTorch with PyTorch or NumPy. They cover one machine, one thread and small matrices. The instruction set that the compiler chose was not inspected. Another program's paused test process stayed in memory during the run, and measured CPU load just before it was 6 percent.

## Repeat

```powershell
pwsh -NoProfile -File verify/operators-benchmark.ps1
```
