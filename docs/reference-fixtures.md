# Reference tokens and logits

Use this fixture to check another runtime against BloodTorch's CPU path
([#153](https://github.com/tribaxat/blood-torch/issues/153)). It holds the exact
token IDs, every logit at every position and a greedy continuation for five short
texts, with fingerprints of the model and tokenizer that produced them.

## Create and check

Build with `pwsh -NoProfile -File build.ps1`, then use two fresh paths:

```powershell
.\bloodtorch.exe reference runs/reference.bt runs/reference.json
.\bloodtorch.exe reference-check runs/reference.bt runs/reference.json
```

The first command writes a synthetic BT03 model and its fixture, and prints the
BLAKE3 of both files. The second is a separate process. It compares the BLAKE3 of
the model file's original bytes with `model_blake3` before loading them, captures
everything again, requires equal bytes, runs the
[negative controls](#negative-controls) and prints both BLAKE3 values and the
control distances. A difference gives `Reference refused:` with the reason, and a
nonzero exit code. Any changed byte of the model file gives `Model`, including a
header field such as the worker count that does not affect the logits.
Neither command needs a GPU, Python or PyTorch, and existing files are never
replaced.

The model has 2 layers of width 32, a vocabulary of 264 (bytes, the document
marker and seven merges) and seeded weights. It is not trained, so its
continuations are not meaningful text. Its weights are eight times wider than
the training initialization, which makes attention and its positions visible in
the logits.

## Cases

The CLI uses the synthetic tokenizer and a context of 128 tokens.

| Name | Text | Checks |
| --- | --- | --- |
| `empty` | No bytes | The document marker 256 alone gives one row |
| `multilingual` | English, French, Chinese, Russian, Hebrew and a joined emoji | Multi-byte characters, with and without merges |
| `whitespace` | Repeated spaces, tab, CR, LF and U+3000 | The space before `a` merges with it. U+3000 keeps all three UTF-8 bytes as separate IDs |
| `context_full` | 127 digits | Exactly 128 IDs, one full window |
| `context_crossed` | 130 digits | 131 IDs, so a second window of 3 starts again at position 0 |

For a custom tokenizer, the two boundary cases still require exactly `context`
and `context + 3` IDs, including the leading 256. Each starts with the repeating
digits `0123456789` up to one byte fewer than its target count. If merges shorten
the encoding, capture appends one character per missing ID from the repeating
sequence `!0`. Each change between a digit and punctuation starts a new word,
so merges cannot cross it. Capture checks the final ID count and returns
`Tokenizer` if it differs. Regenerate older fixtures that missed a boundary.

## Layout

The file is one line of JSON. `reference_version` is 1. A change to any rule
below needs a new version.

| Field | Meaning |
| --- | --- |
| `context` | Window length in tokens |
| `model_blake3` | BLAKE3 of the weight-only model file, as written by `reference` |
| `tokenizer_blake3` | BLAKE3 of the tokenizer kind and merge pairs in rank order (`Tokenizer.identity` in [lora.blood](../lora.blood)) |
| `scoring` | Raw logits for the next token, before softmax. Windows are consecutive without overlap, and positions restart at 0 in each, as in the worker's `score` |
| `greedy` | At most 16 tokens at temperature 0. The lowest ID wins a tie. Each step reads the newest `context` tokens from position 0, as in the worker's `generate`. ID 256 ends the text and is not stored |
| `precision` | FP32 arithmetic and storage. Each logit is the unsigned integer value of its IEEE 754 binary32 bits |
| `predictor` | The [predictor descriptor](../runtime/README.md#predictor-descriptor) of the model as loaded from the weight-only file |
| `cases` | `name`, `text`, `ids`, `positions`, `logits`, `greedy` and `stop` (`length` or `eos`) |

`ids` starts with the document marker. `positions[i]` is the position of `ids[i]`
in its window. `logits[i]` is the whole vocabulary row after reading `ids[i]`.

## Compare another runtime

1. Check `model_blake3` against the model file before loading it.
2. Encode each `text` and require equal `ids`.
3. Run the windows given by `positions` and compare each row with `logits`.
4. Continue greedily and require equal `greedy` and `stop`.

IDs, positions and continuations must be exact. `reference-check` uses tolerance
0, which compares bits and is meant for repeats of one build on one machine.
Another runtime, compiler or processor may round differently, so choose and
record an absolute logit tolerance for it. Keep it below both distances that
`reference-check` prints. Otherwise it would also accept wrong positions or
tokens. No tolerance for another runtime has been measured here.

In Blood, `reference_check_model(text, model_bytes, tolerance)` takes that
tolerance, checks the fingerprint of the given file bytes before loading them and
returns a `ReferenceError` naming the first mismatch. `reference_check(text, state, tolerance)`
checks a state already in memory. It hashes `checkpoint(state, false)`, so it
cannot notice a header field that loading discards. Use the first for files.

`reference_fixture(state, context)` captures these five cases for your own model.
Its `model_blake3` is that of `checkpoint(state, false)`, so write the model file
with that function. A worker snapshot of the same weights can have another header
and is then refused. For a state with averaged weights, the fixture and that file
both describe the average, stored as plain weights, so `predictor` records
`"average":false`. The capture refuses learned memory, adapters,
translation readouts and imported GPT-2 models. See [reference.blood](../reference.blood).
The [portable preset](portable-preset.md#reference-trace) explains how to check
a versioned BT03 export, whose header differs from the file that is fingerprinted.

## Negative controls

`reference_positioned` is a second forward pass with an explicit position for
each token. With the recorded positions it must reproduce every first window bit
for bit. The check then makes one change at a time in each case that has two
different neighbouring tokens after the marker in its first window. For the
synthetic model this includes all cases except `empty`.

- **Token order.** Swap the two tokens and keep the positions.
- **Position mapping.** Swap the two positions and keep the tokens.

Each must move at least one logit by more than 0.001, and by more than the
tolerance in use. The printed `order_distance` (token order) and
`position_distance` (position mapping) are the smallest such distances over the
cases. Adding one offset to all positions is not a control:
rotary attention depends on relative positions, so the logits stay the same up to
rounding.

## Tests and record

[reference_tests.blood](../reference_tests.blood) checks hand-written IDs, both
context boundaries with and without a merge for `01`, rejection of the shortened
115- and 118-ID cases, bit equality with the [cached decoder](library.md#cached-cpu-decoding),
a byte-identical repeat after a reload, a round trip of an averaged state through
its exported file, both controls fed to the checker as
fixtures, a refusal for each damaged field, and a refusal of model files whose
header, weights or length changed. After the
[session setup](stack.md#commands):

```powershell
.tools\bin\blood.exe test -k "reference fixture"
.tools\bin\blood.exe test -k "reference check"
.tools\bin\blood.exe test -k "reference rows"
.tools\bin\blood.exe test -k "reference capture"
```

When recording a run, keep the build revision, both BLAKE3 values, the commands,
the tolerance and the full output of `reference-check`, including any failure.

### CPU run at `39b8422f5b3007ee8f94ba775350cd3dd598c347`

The coordinator recorded exit code 0 for both `pwsh -NoProfile -File build.ps1`
and `pwsh -NoProfile -File coordinator:blood-torch-153.ps1`. The latter ran
the separate capture and check processes and reported the following results.

```text
reference reference model_blake3=d5785f862a24b0e5b4f0323b11d629d34c9b836a3b236ce62927618298df0414 fixture_blake3=27ffd21499de8c7c567945b5f03e35cbcb3e08b49c2bd7206605066b34e7ffa3
reference-check reference verified model_blake3=d5785f862a24b0e5b4f0323b11d629d34c9b836a3b236ce62927618298df0414 fixture_blake3=27ffd21499de8c7c567945b5f03e35cbcb3e08b49c2bd7206605066b34e7ffa3 cases=5
reference-check negative controls refused=4 margin=0.001 order_distance=3.0983653 position_distance=0.18850803 rows=322 tolerance=0
focused tests passed: reference fixture
focused tests passed: reference check
focused tests passed: reference rows
focused tests passed: reference capture
```

No unexpected failures were reported. Both perturbations exceeded the margin
in each of the four eligible cases. This run used the synthetic tokenizer and
predates the regression test for the `01` merge.

### Earlier CPU run at `711bd7de0ec0ba2ef485693c568fb7bbe3b441e4`

| Item | Result |
| --- | --- |
| `pwsh -NoProfile -File build.ps1` | Exit code 0 |
| `model_blake3` from `reference` | `d5785f862a24b0e5b4f0323b11d629d34c9b836a3b236ce62927618298df0414` |
| `fixture_blake3` from `reference` | `27ffd21499de8c7c567945b5f03e35cbcb3e08b49c2bd7206605066b34e7ffa3` |
| `reference-check` in a second process, tolerance 0 | Verified, 5 cases, the same two BLAKE3 values |
| The four focused test commands above | Passed |

No failure was reported. The retained output of this run lacks the control
distances, so none are given here. The check passes only if both exceed the
margin of 0.001. That commit printed them as `token_order` and `positions`. It is
older than the averaged-state round trip, which this run therefore does not cover.
