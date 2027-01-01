# BloodTorch training workers

The CPU and CUDA builds expose the same long-lived training session. The host owns the dataset, job queue, controls, energy accounting and evaluation split. Each child owns one predictor and its optimizer. All code in the training and inference path is Blood. The CUDA child also loads the NVIDIA driver and cuBLAS.

Run the following commands in PowerShell after `bootstrap.ps1`.

```powershell
pwsh -NoProfile -File runtime/build.ps1
pwsh -NoProfile -File runtime/build.ps1 -Gpu
```

The outputs are `runs/bloodtorch-cpu.exe` and `runs/bloodtorch-cuda.exe`. Select an alternate directory with `-OutputDirectory`. For CUDA set `BLOODTORCH_CUDA` or pass `-Cuda` with the CUDA toolkit root. Place the cuBLAS DLLs alongside the executable or on the child process PATH. The [worker notices](../docs/worker-notices.md) list what a host must ship or require. The regular byte training CLI and the standalone GPU benchmark remain separate.

## Example

Run the child in a working directory where the output names are unused. Each line on stdin is one request, each line on stdout is one reply. The literal line `quit` or EOF closes the process. Only the controlling local program should be allowed to send commands or choose filesystem paths.

```powershell
$docs = @('The red kite is over the hill. Mia picks it up and walks home. ' * 16)
@(
  (ConvertTo-Json -Compress -InputObject @{ docs=$docs; seed=42; memory=$true; merges=8 })
  '{"op":"step","rate":0.002}'
  '{"op":"save","path":"training.btr","resume":true}'
  '{"op":"step","rate":0.001}'
  '{"op":"restore","path":"training.btr"}'
  '{"op":"save","path":"trained.bt"}'
  '{"op":"score","docs":["Tom took the blue kite."]}'
  '{"op":"generate","prompt":"Mia","length":40}'
  'quit'
) | .\runs\bloodtorch-cpu.exe
```

## Session protocol

For opt-in CUDA BF16 and FP16 training, see [precision, scaling and skipped updates](../docs/precision.md). FP32 remains the default.

Use the [memory planner](../docs/memory.md) for budget fields, the read-only `plan` request and recoverable context refusals.

The opening object accepts an optional `"device"`: `auto`, `cpu`, `cuda` or `cuda:N`, the [`DeviceRequest`](../docs/backend.md#choosing-the-device) names. It is the one place where a caller names a device, chosen over a command-line flag because the CLI is CPU-only and takes positional arguments, while a worker is built for one device and the opening request already carries every other per-session option. The worker serves the device it was built for and never falls back: the CPU worker serves `auto` and `cpu`, the CUDA worker serves `cuda` and `cuda:0` (it trains on device 0 only). Anything else, such as `cuda` on the CPU worker, also on a machine with a GPU, `cpu` on the CUDA worker, `cuda:1` or a value that does not parse, is refused before the base file, budgets or driver are touched: `open_failed` on the reply stream, `Device <name> is unavailable in the <cpu|cuda> worker.` or `Use device auto, cpu, cuda or cuda:N.` on standard error, exit status 1, and no file or session. Without `device` the worker behaves as before. [worker_device.ps1](../verify/worker_device.ps1) checks this.

The opening object accepts `"recompute":true` on the CUDA worker. The graph then stores one input per layer and replays the layer forward before its backward, as described under [recompute](../docs/memory.md#recompute). Steps, `plan`, `context` and the other requests are unchanged, the opening reply adds `"recompute"` among its default fields and `plan` reports the smaller activations. The CPU worker refuses `recompute:true` at open like every other [opening refusal](#errors): `{"error":"open_failed"}` once on the reply stream, `recompute requires the CUDA worker` on standard error and exit status 1. A following session without the flag opens as usual. The default is `false` and the graph is then the one of the previous release. The setting is not stored in a checkpoint, so send it again when resuming.

In v0.4.0, `size` also accepts a [validated shape](../docs/configuration.md#model-shapes) such as `"1x32"`. The opening reply adds `config` with the resolved dimensions, positions, context, vocabulary, memory and parameter count. An omitted size still selects small. For a base file the stored model determines geometry. For custom shapes or more than 8,449 IDs, request `"versioned":true` on save. See [snapshot formats and recovery](../docs/snapshots.md) for file budgets, compatibility and exact CPU continuation.

The opening object requires an array of UTF-8 strings named `docs`. For inference, pass an empty array and `base` pointing at the chosen checkpoint. For a new run, select a supported `size`, `seed`, a [BPE merge limit](../benchmarks/vocabulary/README.md) from 0 through 32,511 in v0.4.0 (767 in v0.3.1) and an optional `memory` boolean. The default batch has 16 sequences of length 128. Contexts of 256 and 512 use 8 and 4 rows to preserve 2,048 predictions. The CPU backend defaults to eight independent groups. Its fixed-order gradient reduction precedes one global norm clip and one AdamW update.

| Command | Effect |
| --- | --- |
| `describe` | Return the current [predictor descriptor](#predictor-descriptor) without changing the session |
| `stream`, `encode` | Return delivered token IDs or encode new documents with the same token table |
| `step` | Draw a batch or consume explicit start offsets or packed windows. Return step, average loss, per-row losses and predicted byte count |
| `context` | Rebuild for a different context while retaining weights and moments |
| `score`, `read` | Measure bits per original UTF-8 byte through the last partial window, or return four answer losses for each question |
| `logits` | Return the last position's raw logits for `ids`, using inference weights without the external index or adapter readouts |
| `generate`, `xray`, `ablated` | Sample, inspect the next-token distribution or score with a selected head muted. `generate` decodes with a [key and value cache](../docs/library.md#cached-cpu-decoding) held for the call unless an index, adapter, translation or auxiliary memory needs the full forward pass. The text is the same either way |
| `save`, `restore` | Write an unused file, or restore a resumable snapshot with matching shape and tokenization |
| `index` | Attach a validated external continuation table for prediction, including scoring and generation |
| `adapt`, `load_adapter`, `save_adapter`, `clear_adapter` | Train or manage rank-four, story recall and translation readouts separately from the base |
| `teacher`, `fit` | Fit a copy using an optional frozen teacher for rehearsal. CUDA uses a second forward-only graph |
| `projection`, `quiz` | Train and fold a rank-four final attention update, or evaluate exact synthetic completions |

Check [worker.blood](worker.blood) for field names. A rejected context change or live restore returns an error without replacing the active job. Other invalid requests and failed writes can terminate the worker, as listed under [errors](#errors). A controller must reject incomplete replies and failed exits. The protocol contains private model data and is intended for a local pipe, never a public endpoint.

## Errors

An invalid request in the table below returns one `{"error":"<name>"}` reply and leaves the session usable. The step counter, optimizer moments, sampler and random state, weights, the active job and every file on disk are unchanged, so the next valid request behaves as if the refused one was never sent. The refusal is the same as before and only its report changes.

| Request | Error |
| --- | --- |
| An `op` that is missing, not a string or unknown | `unknown_op` |
| `generate` with `length` above 2,048, a negative or non-finite `temperature`, a `seed` outside 1 to 2,147,483,646, or a field of the wrong type | `invalid_generate` |
| `score` with no `docs`, `docs` that is not an array of strings, or no bytes in it | `invalid_docs` |
| `save` or `projection` to a path that exists | `path_exists` |
| `save` or `projection` of a file larger than `snapshot_budget_bytes` | `snapshot_budget`, with the file's `bytes` and the applied `limit` |
| `save` or `projection` when the volume cannot reserve the whole file | `disk_space`, with the file's `bytes` |
| `step` or `fit` with a `rate` outside its range, or a `step` `rate` that is not a number | `invalid_rate` |
| `teacher` whose model differs in depth, width, memory, vocabulary or parameter count | `teacher_shape` |

The existing names such as `unsupported_cache`, `teacher_requires_fp32`, `invalid_windows`, `invalid_snapshot` and `nonfinite_update` are unchanged. Every other invalid request still ends the worker with a `std.Malformed`, `std.json.Bad` or I/O failure, for example `logits` with an empty `ids`, a `fit` with zero steps or a `save` of a legacy checkpoint with a custom shape. A failed or interrupted write or read, and any failure after the state may have changed, also end it. Discard the session after them.

The opening request is the second exception. When it is refused for any reason, such as an unknown size, a base file that cannot be read or a budget that does not fit, the worker writes `{"error":"open_failed"}` to the reply stream and then exits with the original failure on standard error. A controller can rely on that line, but must still treat the exit status as the result. [worker_errors.ps1](../verify/worker_errors.ps1) checks every refusal against an uninterrupted control, and the boundary check covers the failures that remain fatal.

### Opening reply fields

The opening reply keeps its original fields in their original order and appends six more default fields, so a client that ignores unknown fields runs unchanged. `worker_version` is the package version as a string. `protocol` is an integer, 1 here. It rises only when a request changes meaning, never for added reply fields. `limits` holds `max_params`, `max_context` and `max_vocab`, the same constants that the planner and the open path enforce, `snapshot_budget`, the byte limit this session applies to snapshot files (the request's `snapshot_budget_bytes`, capped), and `snapshot_max`, that cap, derived from `max_params` as the largest [continuation file](../docs/snapshots.md#limits-and-recovery) the planner allows. `device_info` is `{"kind":"cpu"}` on the CPU worker. On the CUDA worker it also holds the device `name` and its `total_bytes` and `free_bytes`, as the driver reports them when the reply is written, after the job is open. If the memory query fails, the byte fields are left out and the worker keeps running. `device` is unchanged. `recompute`, added by the [recompute](../docs/memory.md#recompute) option, is `false` unless the CUDA worker opened with it on. `requested` is the last default field: the opening request's `device` as sent, or `"default"` when it had none. It shows the request next to `device` and `device_info`, which name the hardware that runs the job.

A worker that lacks `worker_version`, `protocol` or `limits` is older. A host detects that by their absence and must not assume any limit then. A request beyond a reported limit is refused as before. The reported limits are not a list of accepted requests: memory budgets and `rows` can still refuse a request within them. Run [worker_handshake.ps1](../verify/worker_handshake.ps1), with `-Gpu` after the CUDA build, to check names, order, source constants and refusals.

### Predictor descriptor

Send `"predictor_version":1` in the opening object to append `predictor` after the default fields, after `requested`. Omitting it preserves the default reply, including its size for large vocabularies. In either session, send `{"op":"describe"}` to get just `{"predictor":{…}}` with the current values. The request follows the usual `update_pending` rule. It reads no files and leaves the sampler, weights and cache alone.

After the [example session](#example) saves `trained.bt`, open a new worker in the same directory and send these lines. The two `predictor` objects should be identical.

```json
{"base":"trained.bt","docs":[],"predictor_version":1}
{"op":"describe","predictor_version":1}
```

The descriptor has its own version. Worker `protocol` remains 1. Both requests accept only the integer 1 when the field is present. An unsupported version or malformed field fails the open with `open_failed` and a nonzero exit. On `describe` it ends the session with the corresponding malformed input or JSON error. An unknown model format still fails at open. Older workers can ignore the opening option or return `unknown_op` for `describe`. If a descriptor is required, stop on a missing reply or field, an unsupported descriptor or architecture version, or an unfamiliar component kind. Never infer a base predictor from missing metadata.

| Field in `predictor` version 1 | Meaning |
| --- | --- |
| `architecture` | `name` is `gpt` for rotary models or `gpt2` for frozen absolute positions. Both use architecture `version` 1. `config` has the same fields as the opening configuration, with the active context, layers, width, heads, head width, MLP width, vocabulary, position scheme, learned memory flag and parameter count. `epsilon` is the normalization epsilon. `tied_weights:true` means the token embeddings also project the output. |
| `dtype`, `storage` | The session projection precision and FP32 weight storage, as at open. Host inference uses FP32. |
| `tokenizer` | `kind` is `byte`, native `byte_bpe` or imported `gpt2_bpe` with GPT-2 word boundaries. UTF-8 bytes map directly from `byte_first` 0 through `byte_last` 255. `document_id` and `eos_id` both equal 256. Each zero-based entry i of `merges` has `left` and `right` token IDs and creates ID `merge_first` (257) plus i. The array is empty for bytes. `identity` is the verified BTP2 identity as a decimal string, or `"0"` when the format has none. |
| `components.average` | True when the worker selects a separate moving average for inference. A model export folds the average into its base weights. A resumable save can retain both vectors. |
| `components.index` | `loaded` reports attachment. `active` requires positive suffix depth. A loaded index also reports its format `version`, `depth` and stored `crc32`. |
| `components.adapter`, `components.translation` | Respectively `absent`, `rank4` or `rank4_recall`, and `absent` or `BTA1`. Both readouts can be present together. |
| `prediction`, `logits` | `prediction` describes `score`, `read` and `generate`. Values are `base`, `indexed`, `adapted` or `indexed_adapted`. The worker applies the active index, translation, then rank-four readout in that order. Raw `logits` always reports `base`. Learned memory belongs to the base in every mode. |

Keep the live descriptor alongside the host's list of required side files. A fresh open has `components.index.loaded` set to false and both readouts `absent`, even if they were active at save time. Attach the required files with `index` and `load_adapter`, then compare `describe` with the saved descriptor at the same context and precision. Allow for a folded average on model export. Stop if a required file is missing or fails to load. The checkpoint contains no side file names. Verify the actual weights and side file contents separately.

A live `restore` retains the job's index and replaces the state, clearing both readouts. Query again after a restore or a context change.

## Batch geometry

For effective batches larger than the worker capacity, see [gradient accumulation](../docs/accumulation.md). For bounded shuffling, tail masks and cursor recovery, use the [PowerShell streaming host](../docs/stream.md).

Set `rows` independently of `context` in the opening request, `plan`, or `context`. The opening reply reports both rows and targets. No more than 65,536 targets fit one supported batch. Check memory first. Changing the context without specifying rows selects `max(1, floor(2048 / context))` rows. Plain rotary models accept multiples of 32 from 128 through 4,096. A 4,096-position step uses one continuous sequence by default. With `memory` enabled choose 128, 256 or 512. See [attention](../docs/attention.md) for scratch sizes and checks. A query or request at the current context retains the active row count.

```json
{"docs":["A small model."],"size":"1x32","context":128,"rows":3}
{"op":"plan","context":256,"rows":3}
{"op":"context","context":256,"rows":3}
quit
```

Each step draws one offset per row or accepts exactly that many `offsets`. Alternatively send a flat `windows` array of rows × (context + 1) token IDs, one shifted target per position. Empty or malformed packets return an error before the optimizer moves. Replies retain the `rows` array of row losses and include `targets` and `context`. The arithmetic mean covers all targets. The causal mask and rotary positions restart at each row. Score includes the final partial window, weighted by actual tokens. Generation, reading and scoring use the active context. Teacher replay and the student use the same batch geometry. Request versioned resume files for non-default rows.

The automatic sampler advances only after a successful update. On CPU, a step with `profile=true` returns `requires_cuda` and leaves the next batch unchanged. Run `./verify/profile-replay.ps1` to compare the snapshots and next loss with a control session.

At the [last resumable step](../docs/snapshots.md#limits-and-recovery)
you can still save or score. A further `step` is fatal and `begin` returns
`invalid_update`. The [boundary check](../verify/worker-boundaries.ps1)
verifies the last update, reload and refusal.

The teacher must match the student's depth, width, memory setting,
vocabulary and ordered merges. Different architectures can have the
same parameter count. The [boundary check](../verify/worker-boundaries.ps1)
exercises such a pair. Replacing a teacher takes effect at the next rehearsal, even if the CUDA
worker has already built the teacher graph. The worker uploads the new
weights into that graph. Run [batches.ps1](../verify/batches.ps1) with
and without `-Gpu` to compare a replacement with a fresh graph and an
unchanged teacher.

With a moving average, `read`, `xray` and `ablated` use the averaged model. Ablation mutes the selected head on a private copy. A `projection` request fits and exports the folded update on the live training weights, even when an ordinary model save would export the average. Neither operation changes the next training step. Run `./verify/inspection.ps1` to check both paths.

In Blood use `TrainingState.advance_at` or `GpuTrainer.open_batch` for explicit rows and context. The original methods retain their defaults. Run `./verify/batches.ps1` and repeat with `-Gpu` to check reconfiguration, rejected packets, teacher updates and exact CPU replay. See the [variable-batch GPU checks](../benchmarks/batches/README.md).

## Inference on CUDA

Use [cached prefill and decode](../docs/decode.md) or add `"cuda":true` to eligible score and greedy generation requests. Check the returned backend for selection. A CUDA score evaluates whole batches of windows and keeps its graph open across updates, which suits frequent validation. The default host path transfers only weights for inference.

A refused live restore preserves the current prefix. An accepted restore
or teacher replacement invalidates it. Run [decode.ps1](../verify/decode.ps1)
to compare the next token and logits with an uninterrupted session.

## Files and recovery

- BT01 retains the original 257-token inference layout. BT02 adds a memory flag, merge count and ordered merge pairs before the weights. Neither format stores input documents.
- BTR1 adds the optimizer step, batch RNG position and both moment arrays. BTR2 also stores a moving average for evaluation. Supply the same dataset when resuming. External samplers and training policies must restore their own state.
- BTP1 is the frozen CPU interchange for converted GPT-2 weights with absolute positions. It uses the first 128 positions, transposed projection matrices and a byte-first vocabulary. The supported head width is divisible by eight. Text is split with the GPT-2 pattern and the letter and number categories of Unicode 16. It cannot be used for full-backbone updates.
- BTP2 is the frozen interchange for bases beyond BTP1's limits (up to 2,000,000,000 parameters, 1 to 1,024 stored positions, F32 only). The CPU worker opens a `base` path ending in `.btp2` with `tokenizer_identity` in the opening request, a required nonzero number for such a base (a missing field fails the open, 0 or another value than the file's is refused), uses its first 128 positions and reads it in chunks. It must fit the snapshot budget, `snapshot_budget_bytes`, and a separate hard cap of 2,400,260,156 bytes, the earlier `snapshot_max`, which [#134](https://github.com/tribaxat/blood-torch/issues/134) did not raise for BTP2. So a 6 GB file cannot be opened even when `limits.snapshot_budget` is larger. `teacher` takes the same field for a `.btp2` path. The file access is in [`btp2_file.blood`](btp2_file.blood), staged by `build.ps1`; it has run on small files only, and the CUDA worker refuses absolute-head bases. See the [format guide](../docs/btp2.md).
- BTA1 stores a vocabulary-restricted translation readout. Ordinary rank-four factors are stored separately in JSON. Both can contribute to scoring together. When both are loaded, `save_adapter` writes the translation readout and `clear_adapter` clears both. Keep each adapter and the external index separately from a base export. For a BTP1 model, retrain or rebuild those made with v0.6.1 or earlier from text with non-ASCII numbers, combining marks or circled letters, because its [token IDs changed](../CHANGELOG.md). Loading does not detect this.

Floating-point atomic reductions on CUDA can give slightly different trajectories. Exact CPU continuation requires the same worker count, batch selection and optimizer settings.

## In-process CUDA API

For a direct Blood dependency, run the following from the BloodTorch root with the same toolkit configuration.

```powershell
pwsh -NoProfile -File gpu/library.ps1 -Run
```

This builds a standalone [consumer example](../examples/one-step/cuda.blood.txt). The generated workspace under `runs/cuda-sdk` contains a `lib` package without either CLI, a consumer manifest granting the CUDA FFI and a cuBLAS import library. Use the generated folder as a workspace member. Apps should initialize CUDA explicitly and call `GpuTrainer.open`, `update`, `download`, `restore` and `close` on the same thread. On a normal cross-entropy step, pass `false` as the distillation flag. A distillation step requires a populated target buffer. Keep the model weights and optimizer together whenever training continues. The example verifies a real 2,048-target update, downloads the weights and moments, and checks the next update both before and after restoration.

## Worker benchmark

From the repository root, build both workers as shown above and run the following in PowerShell 7.4 or later. Omit `-Gpu` for CPU-only trials.

```powershell
./verify/workers.ps1 -Gpu | Export-Csv runs/workers.csv
```

| Device | Median time for 25 updates | Median targets/s | Held-out bits/byte |
| --- | ---: | ---: | ---: |
| Ryzen 7 5700X, one group | 3,165.903 ms | 16,172 | 3.110 |
| Ryzen 7 5700X, four groups | 1,324.797 ms | 38,647 | 3.110 |
| Ryzen 7 5700X, eight groups | 790.613 ms | 64,760 | 3.110 |
| RTX 3090 | 24.206 ms | 2,115,169 | 3.110 |

The [12 recorded trials](../benchmarks/rtx3090/workers-v0.3.0.csv) used the [Windows test machine](../docs/configuration.md#machine-and-software) with driver 621.14, Blood 0.0.25 and FP32. Each of three rounds rotated the execution order. The [script](../verify/workers.ps1) starts a fresh small byte model for each trial, uses seed 42, context 128, batch 16 and AdamW at 0.002. Five warmup updates precede one 25-update timing window. Each window contains 51,200 prediction targets and includes one JSON request and reply per update. Setup, evaluation and file I/O are outside the timer.

The input repeats one synthetic sentence 64 times. Evaluation scores a different sentence using the same vocabulary. The CSV records both UTF-8 input hashes, each timing window, final training loss and held-out score. This checks short-run throughput and consistency on a narrow example. There is no PyTorch baseline for this worker test. The [earlier standalone comparison](../GPU.md) uses a different timing protocol.
