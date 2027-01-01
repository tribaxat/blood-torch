# Grouped-query attention with rotary positions

[`grouped_attention.blood`](../grouped_attention.blood) computes causal attention with separate query and key/value head counts and the rotary layout pinned by the [Qwen3-4B descriptor](qwen3.md#conventions), forward and backward, in FP32 on the CPU ([#157](https://github.com/tribaxat/blood-torch/issues/157)). It is native Blood: no Python or PyTorch is used in it or in its tests.

It is a building block. No model, trainer, worker or CUDA path calls it yet, and the [GPT attention](attention.md) and `GradTape.rotary` are unchanged.

## Use

```blood
let s = bloodtorch.GqaShape.from_qwen3(bloodtorch.Qwen3Config.qwen3_4b())
s.check()?
let f = s.forward(q,k,v,start,rows)?   // GqaForward, with f.y
let g = f.backward(dy)?                // GqaGrads: dq, dk, dv
```

| Field of `GqaShape` | Meaning |
| --- | --- |
| `heads` | Query heads |
| `kv_heads` | Key and value heads. `heads` must be a whole multiple |
| `head_dim` | Channels per head, even. `heads * head_dim` need not equal the model width |
| `theta` | Rotary base, float64 |
| `context` | Positions `0..context` that a window may use |

`from_qwen3` copies these five from a `Qwen3Config`. For Qwen3-4B they are 32, 8, 128, 1,000,000 and 40,960.

## Windows

A call covers the queries of positions `start..start+rows` and the keys and values of positions `0..start+rows`. All are row-major: queries `[rows, heads, head_dim]`, keys and values `[start+rows, kv_heads, head_dim]`, the output `y` and its gradient `[rows, heads * head_dim]`. `start` 0 is a whole sequence. A larger `start` is a later window over stored keys and values, such as the last tokens of a prompt.

- Queries and keys are the projections after any per-head norm and before the turn. The function turns them itself, keys from position 0 and queries from `start`. Values are not turned.
- The query of position `p` sees the keys of positions `0..=p`. The first query of a sequence returns its own value.
- The rows of a window equal the same rows of the whole sequence bit for bit, whether its keys and values end at its last query or the window is a shorter sequence from position 0. The tests check every window of an 11-position sequence at one shape, not every shape.
- Gradients are those of the inputs before the turn. `dk` and `dv` add up every query head of a group, and only the queries of this window. For a sequence split into windows, `dq` is the windows' rows and `dk` and `dv` are the sum of the windows' gradients.

## Conventions

- **Groups.** Query head `h` reads key and value head `h / (heads / kv_heads)`, rounded down.
- **Rotary positions.** In each head, channel `j` pairs with channel `j + head_dim / 2`, at the angle `position / theta^(2j / head_dim)`: `a' = a cos - b sin`, `b' = a sin + b cos`. The angle is computed in float64 and its cosine and sine are rounded to FP32 once. Backward turns by the negative angle, the transpose.
- **Scores.** `q · k / sqrt(head_dim)` in FP32. The softmax subtracts the peak, sums the exponentials in float64 and leaves exact zeros past each query.
- **Memory.** The forward keeps the turned queries and keys, the values, the output and the probabilities, `rows * heads * (start + rows)` FP32 values. At Qwen3-4B's 32 heads a 4,096-position window keeps 2 GiB of probabilities, so long windows need a tiled path that does not exist yet.

## Refusals

Each is a `GqaError` with a `message()`, raised before anything is computed. The head ratio is checked first, then the sizes, the window and the lengths.

| Error | When |
| --- | --- |
| `HeadRatio { heads, kv_heads }` | Either count is zero or `heads` is not a whole multiple of `kv_heads` |
| `Shape` | `head_dim` zero, odd or above 1,024, more than 1,024 heads, a context of zero or above 1,048,576, a theta that is not finite or below 1 |
| `Positions { start, rows, limit }` | `rows` is zero, or `start + rows` is above `context`. A start near 2^64 does not wrap |
| `Length { input, expected, actual }` | Queries (0), keys (1), values (2) or the output gradient (3) with another number of values, for example keys of the window only |

Theta must be at least 1, which is stricter than the descriptor's `Qwen3Config.check`. Below 1 the inverse frequency `theta^(-2j / head_dim)` grows with `j`. At theta 1e-307 and head width 1,024 the last pair's angle overflows float64 from position 128, and a smaller theta overflows the exponential itself, so the turn returns NaN. From theta 1 every inverse frequency is at most 1, so every angle is below the context, at most 2^20.

## Check

[`grouped_attention_tests.blood`](../grouped_attention_tests.blood) runs with `build.ps1`. After the [session setup](stack.md#commands), run the build and the focused tests with fresh verdicts.

```powershell
$env:BLOOD_NO_VERDICT_CACHE = '1'
pwsh -NoProfile -File build.ps1
if ($LASTEXITCODE) { throw 'Build failed' }
.tools\bin\blood.exe test --list
if ($LASTEXITCODE) { throw 'Test discovery failed' }
.tools\bin\blood.exe test -k "grouped attention"
if ($LASTEXITCODE) { throw 'Focused grouped attention tests failed' }
```

The inputs are generated: value `i` of input `s` (0 queries, 1 keys, 2 values, 3 output gradient) is `((37i + 13 floor(i/7) + 101s + 5) mod 127 - 63) / 64`, exact in FP32. Theta is 1,000,000 and the context 32. The test prints the BLAKE3 identity of the 4-over-2-head, `head_dim` 8, 12-position fixture as `measure gqa fixture v1`: the bytes `BTGQ`, heads, key heads, head width, context, start and rows as unsigned 64-bit little-endian, theta as eight IEEE 754 bytes, then the FP32 bits of queries, keys and values.

| Comparison | Bound, set before the first run |
| --- | --- |
| FP32 forward against a dense float64 reference (repeated key heads, `rotate_half`, the whole masked score matrix) and against the attention of the [Qwen3 reference](qwen3.md), for 4 over 4, 2 and 1, 6 over 3 and 2, and 8 over 2 heads, `head_dim` 4 to 16, 1, 2, 5 and 12 positions | 1e-5 |
| All 66 windows `start..end` of an 11-position sequence at 6 over 2 heads, `head_dim` 8, each with the keys and values of positions `0..end` only (prefixes, suffixes, windows in the middle and the whole sequence), against the dense reference | 1e-5 |
| The same 66 windows against the same rows of the whole sequence | Equal bits |
| `dq`, `dk` and `dv` of a whole sequence and of an offset window against central differences (step 1e-6) of the dense reference | 1e-4 |
| Shared `dk` and `dv` against the sum of the copies in an attention with one key head per query head, and against the sum over two windows | 1e-5 |
| Adjacent rotary pairs, theta 10,000, key heads dealt out in turn, queries of a window turned from position 0 (every suffix window from positions 1 to 10), a suffix window against the whole sequence's first rows, no causal mask, and the gradients of such references | A value must move by more than 1e-3 |
| Earlier outputs after a changed later key and value, gradients outside the causal cone | Equal bits, exact zeros |
| Theta 1e-307 at head width 1,024: the turn at position 128 is not finite and the shape is refused. Theta 1 and 1e308 at head width 1,024: the turn at position 1,048,575 is finite and turns back, and the attention at positions 127 and 128 and its key gradient are finite | Refused; turned back within 1e-5 |

Both float64 references follow the conventions on this page and the descriptor, so they would share a wrong reading of the architecture. No comparison with PyTorch or with real Qwen3 weights has been made.

## Build record

| Commit | Command | Exit code | Recorded lines |
| --- | --- | --- | --- |
| 4f241fb | `pwsh -NoProfile -File build.ps1` | 0 | Only the example's output (`ok: built tensor_demo.main -> runs/tensor.exe` and the tensor demo lines). No `measure gqa` line |
| 094c4e3 | `pwsh -NoProfile -File build.ps1` | 0 | `ok: built tensor_demo.main -> runs/tensor.exe`, `owner 9.0, alias 9.0, copy 5.0`, `oversized: TensorError.Oversized`, `dtype: TensorError.UnsupportedDType { dtype: DType.F16 }`, `device: TensorError.UnavailableDevice { device: TensorDevice.Cuda { index: 0 } }`. No `measure gqa` line |
| 67177ab | `pwsh -NoProfile -File build.ps1` | 0 | The same five lines as at 094c4e3. No `measure gqa` line |
| 67177ab | `pwsh -NoProfile -File coordinator:focused-tests.ps1 grouped attention` | 0 | `picked=8 executed=8 passed=8 failed=0 skipped=0 refused=0` and the `measure gqa` lines below |
| 67177ab | `pwsh -NoProfile -File runtime/build.ps1` | 0 | `ok: check`, CPU worker built |
| 67177ab | `pwsh -NoProfile -File runtime/build.ps1 -Gpu` | 0 | `ok: check`, CUDA worker built, not run |
| 67177ab | `pwsh -NoProfile -File gpu/build.ps1` | 0 | `ok: check`, CUDA trainer built, not run |
| 67177ab | `pwsh -NoProfile -File vulkan/build.ps1 -CheckOnly` | 0 | `ok: check` |

The run at 4f241fb is from before the theta bound and its test. The run at 094c4e3 includes the theta bound but is from before the window test covered every window and prefix. The runs at 67177ab include both. `coordinator:focused-tests.ps1` is the maintainer's test runner, which is not in this repository. The `blood.exe test -k "grouped attention"` command above selects the same tests by name.

### Measured at 67177ab

Full revision `67177ab60e5cda8f132525b9f26e38f79fba6e8f`. Fixture v1 has the BLAKE3 identity `6fa6a97976938fc22decf96e41233cb948a604a4d5a0eff75b9da4c67e204793`. It names the 4-over-2-head fixture only. The other shapes use the same input formula and have no printed identity.

| Largest absolute difference | Measured | Bound |
| --- | --- | --- |
| Forward against the dense float64 reference | 9.349519380918991e-8 | 1e-5 |
| Forward against the Qwen3 reference attention | 9.349519380918991e-8 | 1e-5 |
| 66 windows against the dense float64 reference | 7.06851353005078e-8 | 1e-5 |
| `dq`, `dk` and `dv` against central differences | 2.8893532899587626e-7 | 1e-4 |
| Shared `dk` and `dv` against the sum over repeated heads | 2.980232238769531e-7 | 1e-5 |
| Shared `dk` and `dv` against the sum over two windows | 2.384185791015625e-7 | 1e-5 |

All eight focused tests passed, with no failures, skips or refusals. The equal-bits checks, the refusals and the counterexamples, including the wrong rotation, are assertions in those tests and print no number.
