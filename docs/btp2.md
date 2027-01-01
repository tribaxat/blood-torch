# BTP2: a frozen base of several gigabytes

BTP2 is the frozen GPT-2 interchange for bases that BTP1 cannot hold: a 1.56 billion parameter GPT-2 XL base is 6.23 GB in FP32. It stores the position count, the head width, epsilon, the dtype and a tokenizer identity, and it is read by path in chunks so that the parameter buffer is the only large allocation ([#142](https://github.com/tribaxat/blood-torch/issues/142)). [BTP1](../runtime/README.md#files-and-recovery) is unchanged and stays readable byte for byte. The importer that writes BTP2 from safetensors is [glyphraft#18](https://github.com/tribaxat/glyphraft/issues/18); this repository has a writer for tests and generated files only.

## Layout

Little endian. The header is 56 bytes, the merge pairs follow, then the values.

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 4 | The bytes `BTP2`. BTP1 starts with `BTP1`: any `BTP` plus another digit is a version error |
| 4 | 4 | Layers, 1 to 128 |
| 8 | 4 | Width, 1 to 4,096, a multiple of the head width |
| 12 | 4 | Head width, a multiple of 8 |
| 16 | 4 | Epsilon, an FP32 that is finite and positive |
| 20 | 4 | Merges, at most 65,279. The vocabulary is 257 plus this |
| 24 | 4 | Positions stored, 1 to 1,024 |
| 28 | 4 | Dtype. 1 is F32. Everything else is reserved and refused (no F16 or BF16 in this version) |
| 32 | 8 | Tokenizer identity: an opaque 64-bit value that the writer chooses. The reader compares it with the identity the caller names and does not derive it from the merges |
| 40 | 8 | Stored values, which must equal the count the shape implies |
| 48 | 8 | File length, which must equal 56 plus 8 times the merges plus 4 times the stored values |

After the header come the merges, each a left and a right token as 32-bit values, as in BTP1. Then the FP32 values in the layout of BTP1 (the embedding, the blocks with transposed projections, the final norm), then the position table of `positions` rows of `width` values, in place of the 128 rows of BTP1. The stored value count is `GPT.count - 128 * width + positions * width`. Non-finite values are refused. There are no shards. Limits: at most 2,000,000,000 parameters, so at most 8 GB for the buffer.

## Loading

```blood
let m = bloodtorch.btp2_load(path, identity, limit)?     // Btp2Model
let model = bloodtorch.Gpt2Tape.with_positions(m.g, m.flat, m.wpe)?
```

`identity` is the tokenizer identity the adapter names and `limit` the largest file the caller accepts. `btp2_inspect` checks the header only. `Btp2Model.flat` is the BTP1 layout of `GPT.count` with 128 position rows: the first `min(positions, 128)` rows of the file and zero after them, never invented rows. `wpe` holds all the stored rows, up to 1,024, for `Gpt2Tape.with_positions`. `Btp2Model.frozen(seed)` gives the worker's frozen state and needs 128 rows or more. Writers are `btp2_save` for a model in memory and `btp2_create`, `btp2_append` and `btp2_finish` for weights that are generated in segments.

### Refusals

Each comes before the parameter buffer is allocated, with its own `Btp2Error`. Checks run in this order.

| Error | When |
| --- | --- |
| `Truncated { length, needed }` | Fewer than 56 bytes, or the file is shorter than its declared length |
| `Format` | The first bytes are not `BTP` and a digit, or the path is not a regular file |
| `Version { found }` | `BTP` and a digit other than 2 (`found` is 1 for a BTP1 file) |
| `Dtype { code }` | A dtype other than F32 |
| `Shape` | A field outside the limits above |
| `Size { declared, expected }` | The stored value count or the file length disagrees with the shape |
| `Oversized { length, limit }` | The declared length exceeds the caller's limit, or the file is longer than declared |
| `Tokenizer { stored, expected }` | The file's identity is not the one the caller names |
| `Merges` | The merge pairs do not build a tokenizer |
| `Value { at }` | A weight is NaN or infinite, at this value index (this one is found while reading) |
| `Io`, `Unsupported` | The file cannot be read through `btp2_frozen_state`; the model does not fit the consumer |

A BTP1 reader (`frozen_model`) refuses a BTP2 file with `std.Malformed` at offset 0, because the magic differs. A BTP2 reader refuses a BTP1 file with `Version { found: 1 }`.

## Memory

The loader reads the file in chunks of 1,048,576 bytes (`BTP2_CHUNK`). Its peak is bounded by the peak before the load, plus `4 * GPT.count` bytes for the parameter buffer, plus `4 * positions * width` for the position table, plus one chunk, plus about 64 MiB for the merge table, the tokenizer and the allocator. The bound is checked by [`verify/btp2.ps1`](../verify/btp2.ps1). On a generated GPT-2 XL shape file (48 layers, width 1,600, 25 heads of 64, 1,024 positions, 50,257 tokens, 6,230,844,856 bytes) the measured peak RSS was 6,242,267,136 bytes against a parameter buffer of 6,224,710,400 (17.6 MB above it), with refusals peaking at 4.4 MB. The [record](../benchmarks/btp2-142/README.md) has the revision and the hashes. A model built on the tape then needs its own tensors on top, so an XL model on the tape is a separate question from this loader.

## Worker

The CPU worker opens a base whose `base` path ends in `.btp2`, with `tokenizer_identity` (a number, required: a missing or other identity is a refusal) in the opening request. It is frozen like BTP1 and uses the first 128 positions, so a table of fewer rows is refused. The file must be within `snapshot_budget_bytes` (default 521,000,000), so an XL file needs a raised budget. A refusal writes `BTP2 refused: <reason>` to stderr, answers `open_failed` and ends the worker. `teacher` takes the same field. The CUDA worker builds with the same code and has not been run.

## Check

- Tests in [`btp2_tests.blood`](../btp2_tests.blood): values and positions round trip at 1, 64, 128 and 200 rows, each header field refused by its own edit, declared sizes against the file, a header that declares 6 GB in a 56 byte file, the writer's refusals and BTP1 against BTP2 state.
- [`verify/btp2.ps1`](../verify/btp2.ps1) generates a small file, loads it within the bound, edits it ten ways, checks the BTP1 reader and opens it in the CPU worker beside the same BTP1 weights. `-Xl` does the same for the XL shape under the bigmem lock and needs about 7 GB of disk and 9 GB of memory.
