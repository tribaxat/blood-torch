# Model files and restart

BloodTorch v0.4.0 reads v0.3.1 files and keeps preset writes byte-compatible by default. Use `train-v3` on the CPU CLI or request `versioned` in the worker to save a configurable model. Use fresh paths for every save.

```powershell
./bloodtorch.exe train-v3 1x32 5 runs/new-shape.bt 42
./bloodtorch.exe score runs/new-shape.bt
```

For example, send these lines to a built worker. The short document is only for demonstrating the file protocol.

```json
{"size":"1x32","docs":["Synthetic input."],"seed":42,"workers":4,"context":128}
{"op":"save","path":"runs/new-shape.btr","versioned":true,"resume":true}
{"op":"restore","path":"runs/new-shape.btr"}
quit
```

To continue in a fresh process, send the same opening request with `base` pointing to the resumable file and `resume` set to true. Supply the same documents in order, tokenization, CPU group count, context, batch selection and learning rates. The checkpoint owns weights, tokenizer, internal batch RNG, optimizer step and both moment vectors. The application owns the input stream and external sampler cursor, schedules, adapters, retrieval index, teacher, task-specific sampling and evaluation split. No paths or input documents are embedded. Learned merge pairs still reflect the training distribution.

## Binary layout

All numeric values are little-endian. The [header reader](../model_io.blood) checks the geometry and exact total size before allocating parameter vectors.

| Byte offset | Type | Meaning |
| ---: | --- | --- |
| 0 | 4 ASCII bytes | BT03 for inference, BTR3 for continuation |
| 4, 8 | u32 each | Layers and width |
| 12 | u32 | Bit 0 enables memory, bit 1 records a moving average in BTR3. Bit 2 adds an explicit row count. All other bits must be zero. |
| 16 | u32 | Merge count M, at most 32,511. Vocabulary is 257 + M. |
| 20 | u32 | Dtype 1 means FP32 weights and moments |
| 24, 28 | u32 each | Head width 32 and rotary mode 1 with layer norm epsilon 1e-5 |
| 32, 36 | u32 each | Training context and worker count for restart |
| 40 | u64 | Tied parameter count P, checked against the resolved shape |
| 48 | optional u32 | Rows when bit 2 is set. Otherwise use 2,048 divided by context. Header length H is 52 or 48 bytes respectively. |
| H | M pairs of u32 | Left and right IDs, in merge order |
| H + 8M | P floats | Weights in [library order](library.md#bt01-file-format), followed within P by 17×width memory weights if enabled |

BT03 ends there and uses averaged weights when present. BTR3 stores the live weights, then the optimizer step and Park–Miller RNG state as two u64 values, then P first moments, P nonnegative second moments and optionally P averaged weights. Vectors must be finite. Resume uses the worker's AdamW settings and the caller's next rate. Loading a resume file for inference uses its average if present and resets the optimizer.

BT01 is the original 12-byte byte-model header and weights. BT02, BTR1 and BTR2 use the first 20 bytes of the layout with their own magic and only the memory bit. The two BTR variants include counters and moments. BTR2 always includes the average. Legacy context and worker count remain caller-owned. Legacy writes require preset geometry and at most 8,192 merges. Use `"versioned":true` above this limit. Older readers reject [wide vocabularies](../benchmarks/vocabulary/README.md). The frozen BTP1, [BTP2](btp2.md) and adapter readers have independent formats and limits. The worker applies the same file budget to a BTP2 base, so its hard maximum also caps BTP2 there: a larger file, such as GPT-2 XL, loads with `btp2_load` but cannot be opened by the worker.

In the CPU API, `checkpoint(state,resume)` uses legacy encodings when possible and otherwise records the default 128 positions and eight workers. `restore_training` accepts either family. The worker checks rows, context and group count on versioned continuation, plus depth, width, memory and the complete ordered merge list before replacing a running state. A refused live restore returns an error and preserves the active state.

## Limits and recovery

The last resumable optimizer step is 1,000,000,000,000. At that step
you can still load, evaluate and save the model. Another `TrainingState.advance_at`
or worker `step` fails with `std.Malformed` before sampling. As with other
fatal requests, the worker exits. An accumulation `begin` returns
`invalid_update` and leaves the session unchanged.

The worker defaults to 521,000,000 bytes per file. Set `snapshot_budget_bytes` in the opening request for a larger model, on both writer and reader. The hard maximum is derived from the [model ceiling](memory.md#model-ceiling) of 1,400,000,000 parameters: 16 × 1,400,000,000 + 68 + 8 × 32,511 = 22,400,260,156 bytes, the largest continuation file the planner allows (four FP32 vectors, the maximum merge table, a 52-byte header and two counters). Until [#134](https://github.com/tribaxat/blood-torch/issues/134) it was 2,400,260,156 bytes, sized for 150 million parameters. The opening reply reports it as `limits.snapshot_max`. For example, `24x2048` at vocabulary 32,768 has 1,275,711,488 parameters, and its continuation file with the default row count has 15,308,798,008 bytes, or 20,411,643,960 bytes with a moving average. A BTP2 base keeps the earlier cap of 2,400,260,156 bytes in the worker ([BTP2](btp2.md)). The separate [training budget](memory.md) applies to tensors. Allow headroom for the mapped file and old and incoming states during a live restore: the reader materializes every vector it loads, so a reload holds all four vectors of a continuation file. Only the memory beyond them is bounded.

Files above the earlier cap use the same formats. BTR3 and BT03 store the parameter count as a u64, and every length and offset is a 64-bit count, so no format version changed. Identify the version by the magic at byte 0 (table above). A worker released before #134 refuses a BTR3 or BT03 file above 2,400,260,156 bytes at open, because of its cap rather than the format. A client can read `limits.snapshot_max` in the opening reply to know which cap a worker applies.

The reader checks a regular, non-symlink file descriptor and its size before mapping. A save larger than the budget answers `{"error":"snapshot_budget","bytes":N,"limit":L}` with the file's size N and the applied limit L, before any file is created. Otherwise the worker creates an exclusive sibling file and gives it the final length before the first byte. On NTFS this allocates the whole file, so a volume without the space answers `{"error":"disk_space","bytes":N}`, removes the sibling and leaves the session unchanged. The worker then streams vectors in 64 KiB chunks into the reserved file, flushes and closes it, then creates the final hard link without replacing existing files, so an earlier snapshot is never touched. Use a local NTFS volume. A file system that extends files sparsely reserves nothing, and a full disk then fails the write itself: the worker ends, removes the sibling and creates no final file. A crash can leave an unreferenced temporary file of the full length. Its first four bytes, the magic, are written last, so such a file starts with zeros and every reader refuses it. Keep the previous verified snapshot until the new one reloads and replays. No power-loss guarantee or authenticity check is implied. The CPU byte CLI bounds input at 600,000,048 bytes and serializes its one weight vector in memory.

## Verification

Run `pwsh -NoProfile -File verify/snapshot-writers.ps1` after building the CPU worker. It saves both files after two steps, restores the training state, and checks the library output byte for byte against the worker for all three format generations. The writers share weight selection, counter encoding and vector order. The worker still validates each value and stages at most 64 KiB of vector data per write.

After the CPU builds, run `pwsh -NoProfile -File verify/snapshots.ps1`. CI checks legacy byte hashes, inference, next-step replay, refusal paths and custom CLI reload. The four reference hashes came from building the unmodified v0.3.1 worker and feeding the synthetic requests in the script. The Blood tests cover truncation, impossible shapes, unknown dtype, nonfinite values and averaged continuation.

The script also stages [`runtime/snapshot_file.blood`](../runtime/snapshot_file.blood) with its tests in a package that grants file access and runs them on the volume: a reservation of 10 TiB is refused with no file left, and a reservation that fits sets the final length before the data fills it from offset zero. The tests assume NTFS with 4 KiB clusters and less than 10 TiB free. A full volume is not produced in CI, so the worker's `disk_space` reply itself is covered by these tests of the reservation it calls, not by a worker session.

After building the CUDA worker, add `-Gpu -Large` for the optional integration run. It writes a 535,154,368-byte BTR3 file for 10×608 (44,596,192 parameters, step zero), checks default refusal and explicit reload at 560,000,000 bytes, and interrupts a separate writer during staging. The interrupted writer leaves an unreferenced temporary file of the reserved final length, no final file and the earlier file unchanged. The test requires space for two copies. This checks I/O, without claiming large-model training. The smaller restart test checks step 2 across processes. CPU requires equal loss and SHA-256 of the whole continuation file. CUDA accepts absolute loss error at most 0.0001. Both compare the held-out score of the exported predictor with the live score.

`pwsh -NoProfile -File verify/snapshot_large.ps1` is the local check of a large file, never run in CI. It needs the CPU worker build, about 43 GB of free disk and 26 GB of free memory, so hold the bigmem lock and run it alone. A generated `24x2048` model at vocabulary 257 (1,209,128,960 parameters) trains two steps with a moving average on the CPU worker, so that the weights, both moments and the average all differ, and saves a 19,346,063,428-byte BTR3 file. A new process reloads it, must return the same logits bit for bit and saves it again, and both files must be byte-identical. This covers vector data across each 2^32-byte offset of the file. The bounds were stated before the first run: the reloading worker's peak private bytes stay within 16 bytes per parameter (the four vectors it must hold) plus the peak of a worker opening the `1x32` control plus 256 MiB, and its save raises that peak by at most 64 MiB. The mapped file is file-backed, so the peak working set is recorded and not bounded. The [first record](../benchmarks/snapshot-large-134/README.md) passed: identical files, equal logits, a reader peak of 19,425,361,920 private bytes against a limit of 19,617,161,216, and no growth during its save. Its peak working set was 38,696,013,824 bytes, about two file sizes.
