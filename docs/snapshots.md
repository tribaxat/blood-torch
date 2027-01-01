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

The worker defaults to 521,000,000 bytes per file. Set `snapshot_budget_bytes` in the opening request for a larger model, on both writer and reader. The hard maximum of 2,400,260,156 bytes accommodates 150 million parameters, four vectors, 32,511 merges, a 52-byte header and two counters. The training ceiling is 1,400,000,000 parameters ([model ceiling](memory.md#model-ceiling)), but this snapshot cap is unchanged: a larger model trains in the worker and cannot be saved or resumed until [#134](https://github.com/tribaxat/blood-torch/issues/134) raises it. The separate [training budget](memory.md) applies to tensors. Allow headroom for the mapped file and old and incoming states during a live restore.

The reader checks a regular, non-symlink file descriptor and its size before mapping. The worker streams vectors in 64 KiB chunks to an exclusive sibling file, flushes and closes it, then creates the final hard link without replacing existing files. Use a local volume with hard links such as NTFS. A crash can leave an unreferenced temporary file. Keep the previous verified snapshot until the new one reloads and replays. No power-loss guarantee or authenticity check is implied. The CPU byte CLI bounds input at 600,000,048 bytes and serializes its one weight vector in memory.

## Verification

Run `pwsh -NoProfile -File verify/snapshot-writers.ps1` after building the CPU worker. It saves both files after two steps, restores the training state, and checks the library output byte for byte against the worker for all three format generations. The writers share weight selection, counter encoding and vector order. The worker still validates each value and stages at most 64 KiB of vector data per write.

After the CPU builds, run `pwsh -NoProfile -File verify/snapshots.ps1`. CI checks legacy byte hashes, inference, next-step replay, refusal paths and custom CLI reload. The four reference hashes came from building the unmodified v0.3.1 worker and feeding the synthetic requests in the script. The Blood tests cover truncation, impossible shapes, unknown dtype, nonfinite values and averaged continuation.

After building the CUDA worker, add `-Gpu -Large` for the optional integration run. It writes a 535,154,368-byte BTR3 file for 10×608 (44,596,192 parameters, step zero), checks default refusal and explicit reload at 560,000,000 bytes, and interrupts a separate writer during staging. The test requires space for two copies. This checks I/O, without claiming large-model training. The smaller restart test checks step 2 across processes. CPU requires equal loss and SHA-256 of the whole continuation file. CUDA accepts absolute loss error at most 0.0001. Both compare the held-out score of the exported predictor with the live score.
