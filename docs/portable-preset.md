# Portable scratch-training preset

This is a fixed native training target for downstream converters
([#154](https://github.com/tribaxat/blood-torch/issues/154)). The preset is
version 1 (`PORTABLE_VERSION` in [portable.blood](../portable.blood)). It gives a
name to the layout that `small` already uses and always writes it in the
versioned file family. Current defaults stay as they are. `model("small")`, the
CLI presets and `checkpoint()` still write BT01 and BTR1 for this geometry. You
only get the preset by calling the functions below. Training, export, loading
and the trace check all run natively, without Python or PyTorch.

## Configuration

| Setting | Value |
| --- | --- |
| Blocks and width | 2 × 64, two 32-channel heads, MLP width 256 |
| Vocabulary | 257 IDs: bytes 0 to 255 and the document marker 256, with no merges |
| Positions | Rotary on adjacent channel pairs of Q and K, base 10,000. There is no learned position table |
| Normalization | Pre-layer norm, epsilon 1e-5, a final norm and an output projection tied to the embedding |
| Parameters | 116,544 |
| Training window | Context 128, 16 rows and 8 gradient groups, recorded in the file header |
| Default seed | 42 (`PORTABLE_SEED`) |

`portable_model()` returns this `GPT`. `portable_state(seed)` starts a run. The
seed sets every initial weight through the [initialization](configuration.md#model)
of `small`. Weights are normal draws with standard deviation 0.02 from Park-Miller
and Box-Muller, in embedding, qkv, out, up, down order per block. The out and down
weights use 0.02 divided by the square root of 4. Normalization scales start at 1
and all biases at 0. The same seed then drives the batch generator. One seed gives
the same bits in every build that rounds FP32 the same way.

Train with `TrainingState.advance(ids, rate, PORTABLE_WORKERS)`. An exact resume
needs the same documents in order, the same rates and the same group count.
The [snapshot guide](snapshots.md) lists what the file owns and what the
application owns.

## Files

`portable_file(state, resume)` writes the [versioned layout](snapshots.md#binary-layout)
with context 128 and 8 groups:

| Call | File | Contents | Bytes |
| --- | --- | --- | ---: |
| `portable_file(s, false)` | BT03, inference | The averaged weights when there are any, otherwise the live weights | 466,224 |
| `portable_file(s, true)` | BTR3, resume | Live weights, optimizer step, batch generator state, both moments and the average if present (flag bit 1) | 1,398,592 without average, 1,864,768 with |

`portable_load(bytes, resume, seed)` accepts only the family it is asked for. A
BTR3 file given as inference input is refused, and so is a BT03 file given as resume
input. Legacy BT01, BT02, BTR1 and BTR2 files are refused too, even when they hold the
same weights. An inference load starts the optimizer again and seeds the batch
generator with `seed`. A resume load takes the generator state from the file. An
explicit row count of 16 in the header (bit 2) is accepted. Any other row count
is refused.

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
- an exact resume after one update on a generated story corpus, with the same next loss and resume bytes
- the trace of the reloaded inference file, against the file from one update earlier and a damaged logit, version and tolerance
- averaged files
- every refusal of export and load named above
- the order of those refusals: `Seed` before any byte check on load, header errors before the reader, non-finite loaded values as `Format`, and on export `Format` for wrong lengths before `Values`

After the [session setup](stack.md#commands):

```powershell
.tools\bin\blood.exe test -k "portable"
.tools\bin\blood.exe test -k "reference"
```

A record of a run should keep the build revision, the commands with their exit
codes, the names of the tests that ran, the tolerance (0 for a repeat of one
build) and any failure. The `reference-check` results from the CPU run at
`39b8422` apply to the synthetic 264-ID model and do not cover this preset.

### Recorded runs

| Revision | Command | Exit code | Measured lines |
| --- | --- | ---: | --- |
| `de37858` | `pwsh -NoProfile -File build.ps1` | 0 | `ok: built tensor_demo.main -> runs/tensor.exe`; `owner 9.0, alias 9.0, copy 5.0`; `oversized: TensorError.Oversized`; `dtype: TensorError.UnsupportedDType { dtype: DType.F16 }`; `device: TensorError.UnavailableDevice { device: TensorDevice.Cuda { index: 0 } }` |

The build at `de37858` ran the discovered tests and exited 0, but its record
lists only the example output. It names neither the portable tests nor their
results. No focused run of the two commands above and no recheck of preset
checkpoints has been recorded. The resume, reload and trace comparison in the
generated-corpus test (fixture: story corpus with seed 51037, 16 documents,
seed 42, tolerance 0), the legacy BT01 and BTR1 recheck and the refusal order
have no measured result yet. They are not claimed to pass.
