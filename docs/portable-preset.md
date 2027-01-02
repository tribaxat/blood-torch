# Portable scratch-training preset

This is a fixed native training target for downstream converters
([#154](https://github.com/tribaxat/blood-torch/issues/154)). The preset is
version 1 (`PORTABLE_VERSION` in [portable.blood](../portable.blood)). It gives a
name to the layout that `small` already uses and always writes it in the
versioned file family. Current defaults stay as they are. `model("small")`, the
CLI presets and `checkpoint()` still write the legacy files for this geometry:
BT01 for inference, BTR1 to resume, and BTR2 to resume a state with averaged
weights. You only get the preset by calling the functions below. Training, export, loading
and the trace check all run natively, without Python or PyTorch.

## Configuration

| Setting | Value |
| --- | --- |
| Blocks and width | 2 × 64, two 32-channel heads, MLP width 256 |
| Vocabulary | 257 IDs: bytes 0 to 255 and the document marker 256, with no merges |
| Positions | Rotary on adjacent channel pairs of Q and K, base 10,000. There is no learned position table |
| Normalization | Pre-layer norm, epsilon 1e-5, a final norm and an output projection tied to the embedding |
| Parameters | 116,544 |
| Training window | Context 128 and 8 gradient groups, both recorded in the file header, and 16 rows, which the header leaves [implicit](#files) |
| Default seed | 42 (`PORTABLE_SEED`) |

`portable_model()` returns this `GPT`. `portable_state(seed)` starts a run. The
seed sets every initial weight through the [initialization](configuration.md#model)
of `small`. Weights are normal draws with standard deviation 0.02 from Park-Miller
and Box-Muller, in embedding, qkv, out, up, down order per block. The out and down
weights use 0.02 divided by the square root of 4. Normalization scales start at 1
and all biases at 0. The same seed then drives the batch generator.

Initialization is deterministic within one build: the tests create the state twice
from seed 42 in one process and require equal bits. Equal bits across builds,
compilers or machines are not promised. The normal draws in
[random.blood](../random.blood) use `ln`, `sin` and `cos`, whose last digits can
differ between math libraries even when FP32 rounding is the same. To give
another build or a converter the same weights, pass it the BT03 or BTR3 file, not
the seed.

Train with `TrainingState.advance(ids, rate, PORTABLE_WORKERS)`. An exact resume
needs the same build, the same documents in order, the same rates and the same
group count.
The [snapshot guide](snapshots.md) lists what the file owns and what the
application owns.

## Files

`portable_file(state, resume)` writes the [versioned layout](snapshots.md#binary-layout)
with context 128 and 8 groups:

| Call | File | Contents | Bytes |
| --- | --- | --- | ---: |
| `portable_file(s, false)` | BT03, inference | The averaged weights when there are any, otherwise the live weights | 466,224 |
| `portable_file(s, true)` | BTR3, resume | Live weights, optimizer step, batch generator state, both moments and the average if present (flag bit 1) | 1,398,592 without average, 1,864,768 with |

The header holds the context at byte 32 and the group count at byte 36, but no row
count. `portable_file` leaves flag bit 2 clear, so the header is 48 bytes long and
the weights start at byte 48. A converter derives the rows from the context:
2,048 / 128 = 16.

`portable_load(bytes, resume, seed)` accepts only the family it is asked for. A
BTR3 file given as inference input is refused, and so is a BT03 file given as resume
input. Legacy BT01, BT02, BTR1 and BTR2 files are refused too, even when they hold the
same weights. An inference load starts the optimizer again and seeds the batch
generator with `seed`. A resume load takes the generator state from the file.

Another writer may set flag bit 2 and store the row count as a u32 at byte 48,
which moves the weights to byte 52. `portable_load` accepts such a file only with
a count of 16.

## Unsupported graphs

Export and load name the first thing the preset cannot express with a
`PortableError`. A refused export writes nothing.

| Error | Cause |
| --- | --- |
| `Positions` | An imported GPT-2 base (BTP1, BTP2) with absolute positions. These bases are inference-only |
| `Memory` | Learned auxiliary memory. Its 17 × width weights and its lookup are not part of the preset |
| `Readout` | A rank-four or recall adapter, or a BTA1 translation readout. Their weights are kept outside the model file, so an export would change the predictions |
| `Vocabulary` | BPE merges or an external (GPT-2) tokenizer |
| `Shape` | A depth, width or epsilon other than 2, 64 and 1e-5 |
| `Batch` | Load only. A file whose context, group count or row count is not 128, 8 or 16 |
| `Values` | Export only. A weight, moment or average that is not finite, or a negative second moment |
| `Format` | Bytes the reader refuses, a legacy file, the wrong family, or vectors of the wrong length. On load this includes non-finite weights, moments or averages and a negative second moment |
| `Seed` | A seed outside 1 to 2,147,483,646, from `portable_state` or `portable_load` |
| `Trace { error }` | The reference trace could not be captured or differs. `error` is the [`ReferenceError`](reference-fixtures.md) |

The first failing check names the error. The table is not that order.

`portable_file` checks, in order:

1. `Positions`, `Memory`, `Readout`, `Vocabulary`, `Shape`
2. `Format` when the weights or the average have the wrong length
3. `Values` for the weights the file would hold: in BT03 the average when there is one, otherwise the live weights; in BTR3 the live weights
4. for BTR3 only, `Format` for moments of the wrong length, a step above the limit or an invalid generator state
5. for BTR3 only, `Values` for both moments and the average

A frozen GPT-2 with merges therefore reports `Positions`. A non-finite weight in
a state with an average of the wrong length reports `Format`. A non-finite moment
is refused only in BTR3, because BT03 does not store it.

`portable_load` checks, in order:

1. `Seed`, before the bytes are read
2. `Format` when the header is refused, the file is not versioned, or the family differs from `resume`
3. `Memory`, `Vocabulary`, `Shape`, then `Batch`, all from the header
4. `Format` for everything the reader refuses after the header, including a non-finite value and a negative second moment

An invalid seed reports `Seed` even for damaged or legacy bytes. A legacy memory
file reports `Format`, not `Memory`. A file with context 256 and a non-finite
weight reports `Batch`. A load never reports `Values`, because the reader refuses
these bytes without saying which vector failed.

## Reference trace

`portable_trace(state)` captures the [reference fixture](reference-fixtures.md)
of a preset state at context 128. Its `model_blake3` is the BLAKE3 of
`checkpoint(state, false)`, which is the BT01 file. BT01 holds the same weight
bytes as the BT03 export, behind a 12-byte header instead of a 48-byte one. As a
result, `reference-check` and `reference_check_model` refuse a BT03 export with
`Model`.

`portable_trace_check(text, bt03, tolerance)` loads the export with
`portable_load`, captures every case again and compares it with the fixture.
IDs, positions and greedy continuations must match exactly. `tolerance` is the
largest absolute logit difference it accepts. At tolerance 0 the bits must be
equal and the JSON bytes must match. This check skips the negative controls of
`reference_check`: whether swapping positions in a freshly trained preset moves a
logit by more than 0.001 has not been measured. Use `reference_check` on the
loaded state when you need the controls.

## Tests and record

[portable_tests.blood](../portable_tests.blood) covers these behaviours:

- the layout, with bit-equal initialization against `small` and the raw draws, and another seed as a counterexample
- BT03 and BTR3 next to the BT01 and BTR1 files that the existing writers still produce for this geometry, each refused in the wrong family
- the implicit row count, an explicit count of 16 that loads to the same file, and explicit counts of 8, 32 and 0 as counterexamples
- an exact resume after one update on a generated story corpus, with the same next loss and resume bytes
- the trace of the reloaded inference file, against the file from one update earlier and a damaged logit, version and tolerance
- averaged files: the average alone in BT03, both vectors in BTR3, and the BTR2 file that `checkpoint()` writes for the same state, which restores as before and is refused as a preset file
- every refusal of export and load named above
- the order of those refusals: `Seed` before any byte check on load, header errors before the reader, non-finite loaded values as `Format`, and on export `Format` for wrong lengths before `Values`

After the [session setup](stack.md#commands):

```powershell
.tools\bin\blood.exe test -k "portable"
.tools\bin\blood.exe test -k "reference"
```

To recheck existing preset checkpoints against the recorded v0.3.1 hashes, build
the CPU CLI and worker and run the [snapshot check](snapshots.md#verification):

```powershell
pwsh -NoProfile -File build.ps1
pwsh -NoProfile -File runtime/build.ps1
pwsh -NoProfile -File verify/snapshots.ps1
```

`portable_file` shares its in-memory writer with `checkpoint()`. To compare that
writer with the worker's, run this after the CPU worker build:

```powershell
pwsh -NoProfile -File verify/snapshot-writers.ps1
```

A record of a run should keep the build revision, the commands with their exit
codes, the names of the tests that ran, the tolerance (0 for a repeat of one
build) and any failure. The `reference-check` results from the CPU run at
`39b8422` apply to the synthetic 264-ID model and do not cover this preset.

### Recorded runs

| Revision | Command | Exit code | Measured lines |
| --- | --- | ---: | --- |
| `de37858` | `pwsh -NoProfile -File build.ps1` | 0 | `ok: built tensor_demo.main -> runs/tensor.exe`; `owner 9.0, alias 9.0, copy 5.0`; `oversized: TensorError.Oversized`; `dtype: TensorError.UnsupportedDType { dtype: DType.F16 }`; `device: TensorError.UnavailableDevice { device: TensorDevice.Cuda { index: 0 } }` |
| `0fc9942` | `pwsh -NoProfile -File build.ps1` | 0 | The same five lines as at `de37858` |
| `507e1ae` | `pwsh -NoProfile -File build.ps1` | 0 | The same five lines as at `de37858` |
| `507e1ae` | The coordinator's focused run of the `portable` tests | 0 | `ok listed=0 picked=8 executed=8 passed=8 failed=0 skipped=0 refused=0` |
| `507e1ae` | `pwsh -NoProfile -File runtime/build.ps1` | 0 | `ok: check`; `ok: built bloodtorch.main -> runs\bloodtorch-cpu.exe` |
| `507e1ae` | `pwsh -NoProfile -File verify/snapshots.ps1` | 0 | `step=1 train=5.542479 grad_norm=2.3148973`; `updates=1 tokens=2048 validation=5.3263383 [...] reload=verified`; `validation=5.3263383` |
| `6a80d3a` | `pwsh -NoProfile -File build.ps1` | 0 | The same five lines as at `de37858` |
| `6a80d3a` | The coordinator's focused run of the `portable` tests | 0 | `ok listed=0 picked=8 executed=8 passed=8 failed=0 skipped=0 refused=0` |
| `6a80d3a` | `pwsh -NoProfile -File runtime/build.ps1` | 0 | The same two lines as at `507e1ae` |
| `6a80d3a` | `pwsh -NoProfile -File verify/snapshots.ps1` | 0 | The same losses, gradient norm and `reload=verified` as at `507e1ae` |
| `6a80d3a` | `pwsh -NoProfile -File verify/snapshot-writers.ps1` | 0 | `BT01 and BTR1 match the library byte for byte`; `BT02 and BTR2 match the library byte for byte`; `BT03 and BTR3 match the library byte for byte` |
| `6a5ae59` | `pwsh -NoProfile -File build.ps1` | 0 | The same five lines as at `de37858` |
| `6a5ae59` | The coordinator's focused run of the `portable` tests | 0 | `ok listed=0 picked=8 executed=8 passed=8 failed=0 skipped=0 refused=0` |
| `6a5ae59` | `pwsh -NoProfile -File runtime/build.ps1` | 0 | The same two lines as at `507e1ae` |
| `6a5ae59` | `pwsh -NoProfile -File verify/snapshots.ps1` | 0 | The same losses, gradient norm and `reload=verified` as at `507e1ae` |
| `6a5ae59` | `pwsh -NoProfile -File verify/snapshot-writers.ps1` | 0 | The same three lines as at `6a80d3a` |
| `6a5ae59` | The coordinator's comparison with v0.4.0 checkpoints | 0 | `v0.4.0 checkpoints: 30 comparisons, 23 identical, 7 with every old value equal and new fields added, 0 changed` |

`build.ps1` stops with an error if `blood test` fails, but its records keep only
the example output. The focused run names the tests it executed. None failed:

| Passed test at `6a80d3a` and `6a5ae59` | Fixture and tolerance |
| --- | --- |
| `portable training resumes one update exactly and the reloaded inference file repeats the reference trace` | Story corpus with seed 51037, 16 documents, state seed 42, rate 0.003, tolerance 0 |
| `portable preset is the 257-ID rotary small layout and initializes deterministically from its seed` | State seed 42, equal bits. Seed 43 as the counterexample |
| `portable files are versioned BT03 and BTR3 while preset checkpoints keep BT01 and BTR1` | State seed 42, equal bits |
| `portable inference files store the average and resume files keep both weight vectors` | State seed 42, equal values of the changed weight and an equal trace. The BTR2 file of the same state restores both values and is refused as a preset file |
| `portable headers leave 16 rows implicit and load accepts an explicit count of 16 only` | State seed 42, equal bytes |
| `portable export refuses memory, readouts, imported positions, merges, other shapes and bad values by name` | State seed 42, exact error |
| `portable load refuses memory, merged, resized, rebatched and damaged files by name` | State seed 42, exact error |
| `portable refusals follow the documented order and a load reports non-finite values as Format` | State seed 42, exact error |

The tests compare values without printing them, so the record holds no loss or
logit of the preset. The losses in the `verify/snapshots.ps1` row belong to its
custom `1x32` model. That script stops if a BT01, BT02, BTR1 or BTR2 file differs
from its v0.3.1 hash or does not reload, so exit code 0 covers the existing preset
checkpoints. Its BT01 case has the geometry of this preset. The other three use
memory and 8 merges.

At `6a80d3a` and `6a5ae59` the library and worker writers agreed byte for byte in all three
checkpoint generations, for inference and resume files. Each
`verify/snapshot-writers.ps1` case trains two updates from seed 42 at rate 0.002
with 8 groups on one synthetic document, `A little tree. ` repeated 64 times. The
comparison allows no difference. BT01 and BTR1 use `small` without memory, which
is the geometry of this preset. BT02 and BTR2 use `small`, and BT03 and BTR3 use
`1x32`, both with memory, 8 merges and averaged weights. The script calls
`checkpoint()`, not `portable_file`, so it does not compare a BT03 or BTR3 file
of the preset itself with the worker.
